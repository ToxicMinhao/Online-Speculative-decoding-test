"""Exact schedules and failure/resume accounting with a CPU-only fake backend."""
from copy import deepcopy
import json
import signal
import sys
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments.opencode_native_comparison.contract import digest
from experiments.tail_adapt_confirmation.runtime import WorkLedger, work_summary
from online_feedback.storage import write_json
from . import serving


def inputs():
    def rows(role, count, offset):
        return [dict(request_id=f'{role}{index}', source_id=f'{role}{index}',
            request_index=index, panel_ordinal=index, prompt_ids=[offset + index],
            stop_token_ids=[151645, 151643], max_new_tokens=2048) for index in range(count)]
    return rows('r', 1024, 1), rows('w', 2, 2000)


def references(requests):
    result = {}
    for request in requests:
        value = dict(request, response_ids=[151645], finish_reason='eos',
                     reference_kind='frozen_DFlash', verified=True, provenance={})
        value['binding_digest'] = digest(value)
        result[request['request_id']] = value
    return result


class Backend:
    def __init__(self):
        self.checkpoint = None
        self.malformed = False
        self.calls = 0

    def generate(self, prompt_ids, **kwargs):
        self.calls += 1
        if self.malformed:
            return dict(response_ids=[151645], metadata={})
        return dict(record_id=kwargs['request_id'], session_id=kwargs['session_id'],
            request_index=kwargs['request_index'], checkpoint_id=self.checkpoint,
            purpose='evaluation', prompt_ids=prompt_ids, response_ids=[151645], finish_reason='eos',
            max_new_tokens=2048, stop_token_ids=[151645, 151643], metadata=dict(
                request_latency_s=.2, native_generate_s=.1, block_size=16, context_limit=4096,
                verification_calls=0, accepted_draft_tokens=0, committed_progress=0, trace=[],
                cache_policy='idle_full_flush_before_every_request_and_publication', runtime='pinned_SGLang_FA3',
                feedback_capture_in_timed_request=False, capture=dict(collect_features=False,
                    feature_bytes=0, native_capture_validated=True, prompt_ids=prompt_ids,
                    response_ids=[151645], blocks=[], cache_maintenance_s=.01)))


class ScheduleTests(unittest.TestCase):
    def test_exact_rotation_all_declared_baseline_combinations(self):
        requests, _ = inputs()
        for baselines in [('F',), ('F', 'OSD'), ('F', 'AREPO'), ('F', 'OSD', 'AREPO')]:
            methods = ('CURRENT', 'COMMON_SCORE', *baselines)
            rows = serving.schedule(requests, methods)
            actual = serving.schedule_summary(rows, methods)
            self.assertEqual(actual['activations'], 12 * len(methods))
            self.assertEqual(actual['scored_generations'], 3072 * len(methods))
            self.assertEqual(actual['warmup_generations'], 24 * len(methods))
            for repeat in range(3):
                for group in range(4):
                    pair = ['CURRENT', 'COMMON_SCORE'] if (repeat + group) % 2 == 0 else ['COMMON_SCORE', 'CURRENT']
                    ordered = list(baselines[repeat % len(baselines):] + baselines[:repeat % len(baselines)])
                    units = [pair] + [[name] for name in ordered]
                    shift = (4 * repeat + group) % len(units)
                    expected = [name for unit in units[shift:] + units[:shift] for name in unit]
                    selected = [row for row in rows if row['repeat'] == repeat and row['group'] == group]
                    self.assertEqual([row['method'] for row in selected], expected)
                    self.assertEqual(selected[0]['request_ids'], [f'r{i}' for i in range(group * 256, (group + 1) * 256)])
        self.assertEqual(actual['activations'], 60)
        self.assertEqual(actual['scored_generations'], 15360)
        self.assertEqual(actual['warmup_generations'], 120)

    def test_schedule_rejects_changed_order_and_request_coverage(self):
        rows = serving.schedule(inputs()[0])
        for mutate in (lambda values: values[0].update(method='F'),
                       lambda values: values[-1]['request_ids'].__setitem__(0, 'r0')):
            changed = deepcopy(rows)
            mutate(changed)
            with self.assertRaises(ValueError):
                serving.schedule_summary(changed)
        with self.assertRaises(ValueError):
            serving.schedule(inputs()[0], ('CURRENT', 'COMMON_SCORE', 'OSD'))


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.requests, self.warmups = inputs()
        self.checkpoints = {name: name + '_export' for name in serving.METHODS}
        self.entries = serving.schedule(self.requests)
        self.schedule_path = self.root / 'SCHEDULE.json'
        write_json(self.schedule_path, self.entries)
        self.plan = dict(serving_methods=list(serving.METHODS), serving_schedule=str(self.schedule_path),
            execution_commit='fixture', devices={'A': 'GPUfixture'}, canonical_provenance={})
        self.backend = Backend()
        self.ledger = WorkLedger(self.root / 'WORK.jsonl')

    def activate(self, activate, checkpoint, method, entry, root, **kwargs):
        self.backend.checkpoint = checkpoint
        return self.backend

    def execute(self, resume=False):
        with patch.object(serving, '_activation', self.activate):
            return serving.execute(self.plan, self.root / 'evaluation', self.requests, self.warmups,
                references(self.requests), references(self.warmups), self.checkpoints,
                activate=None, boundary=lambda entry: {}, ledger=self.ledger, resume=resume)

    def test_malformed_return_is_saved_and_invalid_not_unknown(self):
        self.backend.malformed = True
        original = serving.measured_return
        def check_saved(record, request, checkpoint, canonical, slot):
            path = self.root / 'evaluation/raw' / (serving.label_for(slot) + '.json')
            self.assertEqual(json.loads(path.read_text()), record)
            return original(record, request, checkpoint, canonical, slot)
        with patch.object(serving, 'measured_return', check_saved), self.assertRaisesRegex(ValueError, 'Native output'):
            self.execute()
        status = serving.read(self.root / 'evaluation/STATUS.json')
        self.assertEqual((status['attempted'], status['returned'], status['invalid'], status['unknown']), (1, 1, 1, 0))
        self.assertEqual(status['unattempted'], 15479)
        self.assertEqual(work_summary(self.ledger.path)['completed']['production.warmup_generation'], 1)
        with self.assertRaisesRegex(ValueError, 'unknown/invalid'):
            self.execute(resume=True)
        self.assertEqual(self.backend.calls, 1)

    def test_unknown_attempt_stops_resume_without_regeneration(self):
        with patch.object(self.backend, 'generate', side_effect=RuntimeError('disconnected')):
            with self.assertRaisesRegex(RuntimeError, 'disconnected'):
                self.execute()
        status = serving.read(self.root / 'evaluation/STATUS.json')
        self.assertEqual((status['attempted'], status['returned'], status['invalid'], status['unknown']), (1, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, 'unknown/invalid'):
            self.execute(resume=True)
        self.assertEqual(len(work_summary(self.ledger.path)['unresolved']), 1)

    def test_canonical_mismatch_preserves_returned_record_and_stops(self):
        original = self.backend.generate
        def different_output(*args, **kwargs):
            record = original(*args, **kwargs)
            record['response_ids'] = [123]
            return record
        with patch.object(self.backend, 'generate', different_output), self.assertRaisesRegex(ValueError, 'Native output'):
            self.execute()
        saved = [json.loads(line) for line in (self.root / 'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
        self.assertFalse(saved[0]['valid_measurement'])
        self.assertEqual(serving.read(saved[0]['raw_path'])['response_ids'], [123])
        self.assertEqual(serving.read(self.root / 'evaluation/STATUS.json')['unknown'], 0)

    def test_repeat_counter_disagreement_stops_after_saving_raw(self):
        entries = [dict(self.entries[0], activation=repeat, repeat=repeat, request_ids=['r0'])
                   for repeat in range(2)]
        write_json(self.schedule_path, entries)
        balance = dict(scored_generations=2, warmup_generations=4)
        original = serving.measured_return
        def changed_count(record, request, checkpoint, canonical, slot):
            row, errors = original(record, request, checkpoint, canonical, slot)
            # Supply a different validated counter to isolate the outer repeat
            # gate from the independently retained native record validator.
            if slot['repeat'] == 1 and slot['phase'] == 'scored':
                row['verification_calls'] += 1
            return row, errors
        with patch.object(serving, 'schedule', return_value=entries), patch.object(serving, 'schedule_summary', return_value=balance), patch.object(serving, 'measured_return', changed_count):
            with self.assertRaisesRegex(ValueError, 'repeat_count_mismatch'):
                self.execute()
        status = serving.read(self.root / 'evaluation/STATUS.json')
        self.assertEqual((status['attempted'], status['returned'], status['completed_valid'], status['invalid']), (6, 6, 5, 1))
        rows = [json.loads(line) for line in (self.root / 'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
        self.assertEqual(rows[-1]['errors'], ['repeat_count_mismatch'])
        self.assertTrue(Path(rows[-1]['raw_path']).is_file())

    def test_returned_valid_zero_round_record_and_partial_resume_are_counted(self):
        # The production order is tested above. This smaller execution fixture keeps
        # the same native validator, contract binding and partial-activation logic.
        entries = [dict(self.entries[0], request_ids=['r0'])]
        write_json(self.schedule_path, entries)
        balance = dict(scored_generations=1, warmup_generations=2)
        with patch.object(serving, 'schedule', return_value=entries), patch.object(serving, 'schedule_summary', return_value=balance):
            result = self.execute()
            self.assertEqual(result['completed_valid'], 3)
            # Retain the first warmup as a clean interruption, then resume only the
            # two unattempted slots. Two rewarmups are charged outside the plan.
            directory = self.root / 'evaluation'
            rows = [json.loads(line) for line in (directory / 'MEASUREMENTS.jsonl').read_text().splitlines()]
            for row in rows[1:]:
                Path(row['raw_path']).unlink()
            (directory / 'MEASUREMENTS.jsonl').write_text(json.dumps(rows[0]) + '\n')
            write_json(directory / 'STATUS.json', dict(status='interrupted', pending=None, invalid=0, wall_s=1.))
            # _activation is mocked, so provide the one durable activation receipt
            # that the mature resume path uses to name separate retry records.
            (directory / 'ACTIVATIONS.jsonl').write_text('{}\n')
            result = self.execute(resume=True)
            self.assertEqual((result['completed_valid'], result['attempted'], result['unattempted']), (3, 3, 0))
            self.assertEqual(result['resume_warmup_generations'], 2)
            self.assertEqual(len((directory / 'RETRY_MEASUREMENTS.jsonl').read_text().splitlines()), 2)
            self.assertEqual(len((directory / 'MEASUREMENTS.jsonl').read_text().splitlines()), 3)
            self.assertEqual(self.backend.calls, 7)


class LifecycleTests(unittest.TestCase):
    def test_sigterm_closes_owned_worker_without_requesting_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            endpoints = {}
            for arm in ('CURRENT', 'COMMON_SCORE', 'F'):
                export = root / arm
                export.mkdir()
                (export / 'model.safetensors').write_bytes(arm.encode())
                endpoints[arm] = {'checkpoint': str(export)}
                if arm != 'F':
                    write_json(root / 'arms' / arm / 'STATUS.json', dict(status='completed', events_completed=58,
                        global_step=7424, presentations=14848, checkpoint=str(export)))
            requests, warmups = inputs()
            write_json(root / 'inputs.json', dict(evaluation_requests=requests, warmup_requests=warmups))
            plan = dict(root=str(root), evaluation_inputs=str(root / 'inputs.json'),
                serving_methods=['CURRENT','COMMON_SCORE','F'], endpoints=endpoints, draft=endpoints['F']['checkpoint'])
            backend = SimpleNamespace(failed=False, loading_s=1., publish=Mock(return_value={}),
                                      close=Mock(), _call=Mock(side_effect=AssertionError('No RPC after SIGTERM')))
            def canonical(*args, activate, **kwargs):
                activate('F', endpoints['F']['checkpoint'], {'phase':'canonical'})
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            modules = {
                'experiments.repair_conditional_kl_pilot.campaign': SimpleNamespace(create_backend=lambda *args: backend),
                'experiments.repair_conditional_kl_pilot.production': SimpleNamespace(quiet_evaluation=lambda *args: {}),
            }
            previous = signal.getsignal(signal.SIGTERM)
            with patch.dict(sys.modules, modules), patch.object(serving, 'execute_canonicals', canonical):
                with self.assertRaisesRegex(KeyboardInterrupt, 'SIGTERM'):
                    serving.run(plan)
            self.assertTrue(backend.failed)
            backend.close.assert_called_once()
            backend._call.assert_not_called()
            self.assertIs(signal.getsignal(signal.SIGTERM), previous)
            work = work_summary(root / 'SERVING_WORK.jsonl')
            self.assertEqual(work['completed'], {'production.canonical_activation': 1})


if __name__ == '__main__':
    unittest.main()
