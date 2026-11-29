"""Warm wrapper contracts and real tiny BF16 Adam restoration; CPU only."""
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from experiments.tail_adapt_confirmation import training as T
from experiments.ok_continuation.test_resume import runtime
from online_feedback.rng import capture_rng, restore_rng
from test_full_k_training import own_state


def attach_observations(event, arm, contract):
    allocation = dict.fromkeys(('changed_positions', 'changed_blocks', 'weight_moved',
        'prefix_weight_before', 'prefix_weight_after', 'mass_error_abs_sum', 'delta_numerator',
        'mass_violations', 'bounds_violations', 'support_violations', 'nonfinite_values'), 0.)
    event.update(method=arm, dataset='OpenCodeInstruct', **{T.SCHEMA: contract})
    for row in event['records']:
        row['response_observation'] = dict(record_id=row['record_id'],
            sampled_anchors=deepcopy(row['sampled_anchors']), loss=1.,
            ratio_metrics={'repair_pair_auxiliary': [.2, 1.]}, sum_metrics={},
            prefix_allocation=deepcopy(allocation),
            continuation_repair={'continuation_active_response': 0.})


def continuation_state(arm='TAIL', event=4):
    state, _ = own_state('K', event)
    contract = {'arm': arm, 'binding': 'b' * 64}
    trainer = SimpleNamespace(arm=arm, config_text=state['config_text'],
        contract={T.SCHEMA: contract}, parent_events=deepcopy(state['events'][:3]))
    for row in state['events'][3:]:
        attach_observations(row, arm, contract)
    state['algorithm_contract'] = trainer.contract
    return state, trainer


def live_fixture(state, root):
    trainer = runtime(state)
    trainer.__class__ = T.WarmConfirmationTrainer
    trainer.arm = 'TAIL'
    trainer.cfg = SimpleNamespace(run_id='fixture')
    trainer.strategy = SimpleNamespace(checkpoint_state_filter=lambda values: dict(values))
    trainer.backend.state_dict = lambda: dict(model=trainer.bundle.draft_model.state_dict(),
        optimizer=trainer.backend.optimizer.state_dict())
    trainer.events_root = root / 'events'
    trainer.events_root.mkdir()
    trainer.response_records, trainer.window_records, trainer.work = [], [], {}
    trainer.adam_ledger = None
    trainer.bundle.model.objective = 'osd_first_error'
    trainer.bundle.model.costs = {'forwards': 0}
    trainer.bundle.model.begin_event = lambda: None
    trainer.bundle.model.end_event = lambda: dict(trainer.bundle.model.costs)
    trainer.bundle.model.continuation_repair = SimpleNamespace(
        _rows=[], _prefix_rows=[], last_summary=None, score_provider=None)
    trainer._load_scientific(state)
    return trainer


class WarmTrainingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        rng = capture_rng()
        self.addCleanup(lambda: restore_rng(rng))

    def test_input_slices_are_original_stream_and_fixed_horizon(self):
        self.assertEqual(T.event_input_slice(4), slice(384, 512))
        self.assertEqual(T.event_input_slice(58), slice(7296, 7424))
        self.assertEqual(sum(T.event_input_slice(e).stop - T.event_input_slice(e).start
                             for e in range(4, 59)), 7040)
        for event in (3, 59, 4., True):
            with self.assertRaises(ValueError):
                T.event_input_slice(event)

    def test_boundaries_preserve_three_original_events_and_own_anchors(self):
        for arm, number in (('TAIL', 4), ('ADAPT', 16), ('ADAPT', 58)):
            state, trainer = continuation_state(arm, number)
            before = deepcopy(state)
            receipt = T.validate_boundary_metadata(state, trainer, number)
            self.assertEqual(receipt['global_step'], number * 128)
            self.assertEqual(receipt['presentations'], number * 256)
            self.assertFalse(T.native.differences(state, before))
            # Different current trajectories need not copy the other arm's anchors.
            row = state['events'][-1]['records'][0]
            row['sampled_anchors'][0]['positions'] = [[7, 11]]
            row['response_observation']['sampled_anchors'] = deepcopy(row['sampled_anchors'])
            self.assertTrue(T.validate_event(state['events'][-1], trainer)['own_feedback'])

    def test_rewritten_history_foreign_arm_gap_and_partial_counter_fail(self):
        for mutate in (
                lambda s: s['events'][0].update(event_id='rewritten'),
                lambda s: s['events'][3].update(method='TAIL'),
                lambda s: s['events'][3].update(event_id='event_005'),
                lambda s: s.update(global_step=513),
                lambda s: s.update(presentations=1023)):
            state, trainer = continuation_state('ADAPT', 4)
            mutate(state)
            with self.assertRaises(ValueError):
                T.validate_boundary_metadata(state, trainer, 4)

    def test_unchanged_native_and_pair_allocation_checks_remain_required(self):
        for mutate in (
                lambda e: e['records'][1].update(learning_rate=1e-4),
                lambda e: e['records'][0]['response_observation']['ratio_metrics'].clear(),
                lambda e: e['records'][0]['response_observation']['prefix_allocation'].update(mass_violations=1),
                lambda e: e['records'][0]['response_observation']['continuation_repair'].update(value=float('nan'))):
            state, trainer = continuation_state()
            mutate(state['events'][-1])
            with self.assertRaises(ValueError):
                T.validate_event(state['events'][-1], trainer)

    def test_real_bf16_restore_preserves_warm_adam_rng_and_source_payload(self):
        source, _ = own_state('K', 3)
        original = deepcopy(source)
        trainer = live_fixture(source, self.root)
        self.assertFalse(T.native.differences(source['rng'], capture_rng()))
        random.random(); np.random.rand(); torch.rand(3)
        for parameter in trainer.bundle.draft_model.parameters():
            parameter.grad = torch.full_like(parameter, .3)
        trainer.backend.optimizer.step()
        self.assertTrue(all(s['step'].item() == 385
            for s in trainer.backend.optimizer.optimizer.state.values()))
        self.assertFalse(T.native.differences(source, original))
        trainer._load_scientific(source)
        restored = T.native.live_state(trainer)
        self.assertFalse(T.native.differences(T.scientific_state(restored), T.scientific_state(source)))
        self.assertEqual(trainer.core._micro, 768)
        self.assertTrue(all(p.grad is None for p in trainer.bundle.draft_model.parameters()))

    def test_original_parent_is_validated_and_export_checked_before_restore(self):
        source, _ = own_state('K', 3)
        trainer = live_fixture(source, self.root)
        trainer.output_root = self.root
        trainer.parent_recovery = self.root / 'parent.pt'
        torch.save(source, trainer.parent_recovery)
        export = self.root / 'export'; export.mkdir()
        save_file(source['draft_state_dict'], export / 'model.safetensors')
        trainer.plan = {'parents': {'TAIL': {'export': str(export)}}}
        trainer.parent_config_text = source['config_text']
        trainer.original_config_text = source['config_text']
        trainer.pilot_contract = source['algorithm_contract']
        trainer.parent_algorithm_contract = {'old': True}
        trainer.pilot_plan = {'binding': 'original-binding'}
        trainer.completed_event = 3
        checked = []
        def original_gate(state, context):
            self.assertFalse(T.native.differences(state, source))
            self.assertEqual(context.contract, trainer.pilot_contract)
            self.assertEqual(context.config_text, source['config_text'])
            checked.append('original_metadata')
            return {'status': 'passed', 'global_step': 384}
        with patch.object(T.pilot, 'validate_boundary', original_gate):
            trainer._restore(trainer.parent_recovery)
        self.assertEqual(checked, ['original_metadata'])
        self.assertEqual(trainer.parent_events, source['events'])
        self.assertTrue(json.loads((self.root / 'RESUME_CHECK.json').read_text())[
            'exact_weights_optimizer_rng_counters_history'])

    def test_native_event_receives_no_forced_presentation_schedule(self):
        trainer = object.__new__(T.WarmConfirmationTrainer)
        trainer.events = [{}, {}, {}]
        def native_event(instance, event_id, paths, passes):
            self.assertIs(instance, trainer)
            self.assertEqual((event_id, paths, passes), ('event_004', ['own-packet'], 2))
            instance.events.append({'event_id': event_id})
            return {'event_id': event_id}
        with patch.object(T.SpecForgeEventTrainer, 'train_event', native_event), \
                patch.object(T, 'validate_event'):
            trainer.train_event('event_004', ['own-packet'])
        self.assertEqual(trainer.completed_event, 4)

    def test_disposable_real_adam_step_restores_complete_state_even_on_failure(self):
        for fail in (False, True):
            root = self.root / str(fail); root.mkdir()
            state, _ = own_state('K', 3)
            trainer = live_fixture(state, root)
            paths = []
            for index in range(2):
                path = root / f'{index}.pt'
                torch.save({'record_id': f'event4-{index}'}, path)
                paths.append(path)
            before = deepcopy(T.native.live_state(trainer))
            trainer._batch = lambda raw: raw
            def train_step(raw, context):
                self.assertEqual(context.total_steps, 7424)
                trainer.core._micro += 1
                trainer.work['backwards_completed'] = trainer.work.get('backwards_completed', 0) + 1
                trainer._anchor_observations.append({'positions': torch.randperm(8)[:2].tolist()})
                for parameter in trainer.bundle.draft_model.parameters():
                    grad = torch.full_like(parameter, .1)
                    parameter.grad = grad if parameter.grad is None else parameter.grad + grad
                stepped = trainer.core._micro % 2 == 0
                if stepped:
                    trainer.backend.optimizer.step()
                return SimpleNamespace(optimizer_stepped=stepped,
                    materialize_metrics=lambda: {'loss': float('nan') if fail and stepped else 1.})
            trainer.core.train_step = train_step
            with patch.object(T.pair_training, 'discarded_startup', return_value={'adam_steps': 0}), \
                    patch('experiments.functional_step_geometry.qualify.runtime_state', return_value={}), \
                    patch('experiments.functional_step_geometry.qualify.restore_runtime'):
                if fail:
                    with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                        trainer.run_loader_check(paths, root / 'qualification')
                else:
                    result = trainer.run_loader_check(paths, root / 'qualification')
                    self.assertEqual(result['temporary_counters'], [385, 770, 3])
            receipt = json.loads((root / 'qualification/RESULT.json').read_text())
            self.assertEqual(receipt['status'], 'failed' if fail else 'passed')
            self.assertEqual(receipt['temporary_updates'], 1)
            self.assertEqual(receipt['temporary_presentations'], 2)
            self.assertTrue(receipt['restoration']['exact_resume'])
            self.assertFalse(T.native.differences(T.native.live_state(trainer), before))
            self.assertFalse((trainer.events_root / 'disposable_loader').exists())
            self.assertTrue((root / 'qualification/response_observations').exists())

    def test_failed_startup_is_saved_without_an_extra_loader_update(self):
        state, _ = own_state('K', 3)
        trainer = live_fixture(state, self.root)
        with patch.object(T.pair_training, 'discarded_startup', side_effect=RuntimeError('startup stopped')):
            with self.assertRaisesRegex(RuntimeError, 'startup stopped'):
                trainer.run_loader_check(['first', 'second'], self.root / 'failed')
        result = json.loads((self.root / 'failed/RESULT.json').read_text())
        self.assertEqual(result['phase'], 'disposable_startup')
        self.assertEqual((trainer.global_step, trainer.presentations), (384, 768))


if __name__ == '__main__':
    unittest.main()
