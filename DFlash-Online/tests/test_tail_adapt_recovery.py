"""Prepared-window recovery cannot repeat collection or a committed update."""
from types import SimpleNamespace

import pytest

from experiments.tail_adapt_confirmation.recovery import admit_prepared_window, finish_prepared_update
from experiments.tail_adapt_confirmation.runtime import WorkLedger, read, write_json, work_summary
from online_feedback.buffer import FeedbackBuffer
from online_feedback.controller import OnlineController


ERROR = repr(AttributeError("'WarmConfirmationTrainer' object has no attribute 'config'"))


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path/'run'
    base = root/'arms/TAIL'
    loop = base/'events/event_004/loop'
    buffer = FeedbackBuffer(loop/'feedback_buffer', capacity=128)
    requests, records = [], []
    for index in range(384, 512):
        request = dict(request_index=index, prompt_ids=[100, index])
        record = dict(request, record_id=f'response_{index}', purpose='serving',
            session_id='training', checkpoint_id='own_TAIL3_export', response_ids=[101, 102])
        requests.append(request)
        records.append(buffer.add(record))
        path = loop/'features'/(record['record_id']+'.pt')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([index % 256])*32)
        write_json(path.with_suffix('.json'), dict(status='prepared', record_id=record['record_id'],
            input_ids=record['prompt_ids']+record['response_ids'], feature_path=str(path),
            teacher_preparation_s=.1, feature_persistence_s=.01))
    buffer.seal_event('event_004', 128)
    buffer.fail_event('event_004', ERROR)
    plan = dict(root=str(root), manifest=str(root/'manifest.json'),
        diagnostic_inputs=str(root/'indices.json'), parents={'TAIL': {'export': 'own_TAIL3_export'}})
    write_json(plan['manifest'], dict(train_requests=[{}]*384+requests))
    indices = list(range(384, 400))
    write_json(plan['diagnostic_inputs'], {'4': indices})
    diagnostic = root/'diagnostics/TAIL/event004'
    (diagnostic/'before').mkdir(parents=True)
    write_json(diagnostic/'BINDINGS.json', dict(input_indices=indices, features=[
        dict(record_id=records[i]['record_id'], anchors=[1, 2]) for i in range(16)]))
    status = dict(status='failed', phase='training', events_completed=3, current_event=4, error=ERROR)
    write_json(root/'STATUS.json', dict(status='blocked', error='worker failed'))
    write_json(base/'STATUS.json', status)
    write_json(base/'qualification/RESULT.json', dict(status='passed', temporary_updates=1,
        temporary_presentations=2, restoration=dict(status='passed', exact_resume=True,
        global_step=384, presentations=768)))
    for name in ('trainer/RESUME_CHECK.json', 'RUNTIME_COMPATIBILITY.json', 'ADMISSION.json',
                 'events/event_004/RESOURCE_COSTS.json'):
        write_json(base/name, dict(status='passed'))
    write_json(root/'CLOCK.json', dict(first_model_load_epoch=10., processes=[
        dict(started_epoch=10., ended_epoch=420., physical_gpus=['A', 'B'])]))
    ledger = WorkLedger(base/'WORK.jsonl')
    ledger.call(dict(feedback_generation=128, teacher_preparation=128), 'prepared_pool', lambda: None)
    WorkLedger(base/'WORK.jsonl', 'qualification').call(
        dict(adam=1, presentation=2), 'warm_loader_check', lambda: None)
    operation = ledger.reserve_counts({'diagnostic_response_forward': 16}, 'pre_event_readout')
    ledger.append(dict(state='failed', operation=operation, error=ERROR))
    return SimpleNamespace(root=root, base=base, loop=loop, buffer=buffer,
        diagnostic=diagnostic, plan=plan, records=records, operation=operation)


def test_admission_reuses_packets_and_qualification_preserving_failure_and_clock(prepared):
    case = prepared
    preserved = [case.root/'CLOCK.json', case.base/'qualification/RESULT.json',
                 case.diagnostic/'BINDINGS.json', *sorted((case.loop/'features').iterdir())]
    original = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in preserved}
    original_buffer = (case.loop/'feedback_buffer/state.json').read_bytes()
    result = admit_prepared_window(case.plan, 'TAIL')
    assert result['reused_feedback'] == result['reused_prepared_features'] == 128
    assert result['repeat_qualification_adam'] == result['failed_production_adam'] == 0
    assert result['failed_diagnostic_actual_forwards'] == 0
    assert all((path.read_bytes(), path.stat().st_mtime_ns) == state for path, state in original.items())
    archive = case.root/'recovery/readout_setup_001'
    assert (archive/'arms/TAIL/events/event_004/loop/feedback_buffer/state.json').read_bytes() == original_buffer
    assert read(archive/'arms/TAIL/STATUS.json')['status'] == 'failed'
    assert case.buffer.records([row['record_id'] for row in case.records]) == case.records
    assert case.buffer.event('event_004')['status'] == 'sealed'
    assert read(case.base/'STATUS.json')['phase'] == 'pending_prepared'
    assert not (case.diagnostic/'before').exists()
    work = work_summary(case.base/'WORK.jsonl')
    assert work['attempted']['production.diagnostic_response_forward'] == 16
    assert 'production.diagnostic_response_forward' not in work['completed']
    assert work['completed']['qualification.adam'] == 1
    assert len(work['failures']) == 1 and not work['unresolved']
    assert work['reconciled_failures'][0]['actual_counts'] == {'diagnostic_response_forward': 0}
    with pytest.raises(ValueError, match='pre-training interface failure'):
        admit_prepared_window(case.plan, 'TAIL')


@pytest.mark.parametrize('completed', [False, True])
def test_admission_rejects_any_production_adam_attempt(prepared, completed):
    ledger = WorkLedger(prepared.base/'WORK.jsonl')
    operation = ledger.reserve('TAIL')
    if completed:
        ledger.complete(operation)
    original = (prepared.loop/'feedback_buffer/state.json').read_bytes()
    with pytest.raises(ValueError, match='pre-training interface failure'):
        admit_prepared_window(prepared.plan, 'TAIL')
    assert not (prepared.root/'recovery').exists()
    assert (prepared.loop/'feedback_buffer/state.json').read_bytes() == original


@pytest.mark.parametrize('changed', ['before_receipt', 'before_record', 'trainer_event',
                                   'sidecar', 'missing_packet', 'unknown_operation'])
def test_admission_rejects_unexpected_work_or_changed_packet(prepared, changed):
    case = prepared
    if changed == 'before_receipt':
        write_json(case.diagnostic/'before.json', dict(status='running'))
    elif changed == 'before_record':
        write_json(case.diagnostic/'before/000.json', dict(status='passed'))
    elif changed == 'trainer_event':
        (case.base/'trainer/events/event_004').mkdir(parents=True)
    elif changed == 'sidecar':
        path = case.loop/'features/response_384.json'
        receipt = read(path); receipt['input_ids'].append(999); write_json(path, receipt)
    elif changed == 'missing_packet':
        (case.loop/'features/response_384.pt').unlink()
    else:
        WorkLedger(case.base/'WORK.jsonl').reserve_counts({'response_forward': 1}, 'unknown_forward')
    with pytest.raises(ValueError):
        admit_prepared_window(case.plan, 'TAIL')
    assert case.buffer.event('event_004')['status'] == 'failed'
    assert not (case.root/'recovery').exists()


def controller_for(case, *, failure=None):
    calls = []
    trainer = SimpleNamespace(global_step=384, presentations=768)
    backend = SimpleNamespace(checkpoint_id='own_TAIL3_export')
    def forbidden(*args, **kwargs):
        raise AssertionError('Recovery must not regenerate, prepare targets or repeat qualification')
    backend.generate = backend.prepare_feedback = trainer.run_loader_check = forbidden
    def train(event_id, paths, *, passes):
        calls.append(('train', event_id, list(paths), passes))
        if failure == 'train':
            raise RuntimeError('training failure')
        trainer.global_step += 128
        trainer.presentations += 256
        return dict(checkpoint_path='event4_export', optimizer_steps=128, response_presentations=256)
    def publish(checkpoint):
        calls.append(('publish', checkpoint))
        if failure == 'publish':
            raise RuntimeError('publication failure')
        backend.checkpoint_id = checkpoint
        return dict(status='published', checkpoint_id=checkpoint)
    trainer.train_event, backend.publish = train, publish
    return OnlineController(backend, trainer, case.loop, buffer_capacity=128), calls


def test_finish_prepared_runs_normal_tail_once_without_collection_or_teacher(prepared):
    admit_prepared_window(prepared.plan, 'TAIL')
    controller, calls = controller_for(prepared)
    before = {path: path.read_bytes() for path in (prepared.loop/'features').iterdir()}
    qualified = (prepared.base/'qualification/RESULT.json').read_bytes()
    result = finish_prepared_update(controller, 'event_004', prepared.records)
    assert [row[0] for row in calls] == ['train', 'publish']
    assert calls[0][3] == 2 and len(calls[0][2]) == 128
    assert calls[0][2] == [prepared.loop/'features'/(row['record_id']+'.pt') for row in prepared.records]
    assert (controller.trainer.global_step, controller.trainer.presentations) == (512, 1024)
    assert controller.buffer.event('event_004')['status'] == 'committed'
    assert controller.buffer.event('event_004')['receipt'] == result
    assert all(path.read_bytes() == data for path, data in before.items())
    assert (prepared.base/'qualification/RESULT.json').read_bytes() == qualified
    assert read(prepared.loop/'events/event_004.costs.json')['reused_prepared_features'] == 128
    with pytest.raises(ValueError, match='admitted sealed buffer'):
        finish_prepared_update(controller, 'event_004', prepared.records)
    assert len(calls) == 2 and controller.trainer.global_step == 512


def test_finish_rejects_reordered_records_before_training(prepared):
    admit_prepared_window(prepared.plan, 'TAIL')
    controller, calls = controller_for(prepared)
    with pytest.raises(ValueError, match='original order'):
        finish_prepared_update(controller, 'event_004', prepared.records[::-1])
    assert calls == [] and controller.trainer.global_step == 384


@pytest.mark.parametrize('failure', ['train', 'publish'])
def test_finish_failure_keeps_reserved_buffer_and_original_error(prepared, failure):
    admit_prepared_window(prepared.plan, 'TAIL')
    controller, calls = controller_for(prepared, failure=failure)
    with pytest.raises(RuntimeError):
        finish_prepared_update(controller, 'event_004', prepared.records)
    event = controller.buffer.event('event_004')
    assert event['status'] == 'failed' and event['error'].startswith('RuntimeError:')
    count = len(calls)
    with pytest.raises(ValueError, match='admitted sealed buffer'):
        finish_prepared_update(controller, 'event_004', prepared.records)
    assert len(calls) == count
