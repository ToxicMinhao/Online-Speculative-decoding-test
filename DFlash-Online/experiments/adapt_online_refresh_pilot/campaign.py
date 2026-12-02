"""Seven physical own-feedback events with explicit completed-boundary resume."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import signal
import time
import traceback

from experiments.full_k_gsm8k.campaign import online_record_check
from experiments.full_k_gsm8k.costs import begin_event_profile, finish_event_profile
from experiments.repair_conditional_kl_pilot.campaign import create_backend, check_publication
from experiments.repair_conditional_kl_pilot.training import discarded_startup
from experiments.prefix_guard.qualify import pin_retained_graph_runtime
from experiments.tail_adapt_confirmation.runtime import WorkLedger, read, write_json, work_summary
from experiments.tail_adapt_confirmation.storage import save_boundary, retire_files
from online_feedback.controller import OnlineController
from .training import ARMS, WarmRefreshTrainer, arm_events, event_input_slice

PHASES = ('prepared', 'before_ready', 'training', 'trained', 'labels_ready',
          'predictor_published', 'completed')


class CampaignInterrupted(InterruptedError):
    """A supervisor stop must unwind owned runtimes before process exit."""

    def __init__(self, signum):
        self.signum = signum
        super().__init__(f'Campaign interrupted by {signal.Signals(signum).name}; no automatic retry')


@contextmanager
def termination_cleanup():
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        # Let the first signal unwind cleanup without a second SIGTERM
        # interrupting an owner's close; the supervisor retains its kill cap.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise CampaignInterrupted(signum)

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def phase_at_least(record, phase):
    return PHASES.index(record['phase']) >= PHASES.index(phase)


def save_phase(path, record, phase, **fields):
    if phase not in PHASES:
        raise ValueError('Unknown event boundary phase')
    if record.get('phase') in PHASES and PHASES.index(phase) < PHASES.index(record['phase']):
        raise ValueError('Completed event work cannot move backwards')
    record.update(fields, phase=phase)
    write_json(path, record)


def completed_readout(path, function, *args, **kwargs):
    """Reusing a completed receipt never repeats a diagnostic model forward."""
    if Path(path).exists():
        result = read(path)
        if result.get('status') != 'completed':
            raise ValueError('Incomplete diagnostic work requires explicit reconciliation: ' + str(path))
        return result
    return function(*args, **kwargs)


def publish_history(event, record, history, bucket, path, *, history_type=None):
    """One atomic receipt binds the next model and post-insertion rolling buffer."""
    from .predictor import PredictorHistory
    history_type = history_type or PredictorHistory
    path = Path(path)
    if path.exists():
        published = read(path)
        if published['event'] != event or published['deployed_version'] != record['predictor_version']:
            raise ValueError('Predictor publication belongs to another completed event')
        restored = history_type.from_dict(published['history'])
        # complete_event is idempotent for the identical bucket and rejects a
        # conflicting duplicate; it does not refit an already inserted event.
        restored.complete_event(event, bucket)
        return restored, published
    refresh = history.complete_event(event, bucket)
    published = dict(event=event, deployed_version=record['predictor_version'],
        next_version=history.version, refresh=refresh, history=history.to_dict())
    write_json(path, published)
    return history, published


def reconcile_training_commit(base, record):
    """Recover a committed native checkpoint if interruption preceded phase save.

    A partial optimizer event is rejected, never automatically replayed.
    """
    if record['phase'] != 'training':
        return record
    import os
    import torch
    base = Path(base)
    event = record['event']
    result_path = base/'trainer/events'/f'event_{event:03d}'/'RESULT.json'
    latest = base/'trainer/training_state.pt'
    if not result_path.exists() or not latest.exists() or (base/'trainer/training_state.pending.pt').exists():
        raise ValueError('Training was not committed; preserve partial work and reconcile before retry')
    result = read(result_path)
    state = torch.load(latest, map_location='cpu', weights_only=False, mmap=True)
    if (result.get('status') != 'completed'
            or (state['global_step'], state['presentations'], len(state['events'])) != (event*128,event*256,event)
            or state['events'][-1]['event_id'] != f'event_{event:03d}'
            or state.get('experiment_arm') != record['arm']
            or state.get('predictor_version') != record['predictor_version']):
        raise ValueError('The committed native checkpoint does not match this event boundary')
    export = Path(result['checkpoint_path'])
    if not (export/'model.safetensors').is_file():
        raise ValueError('Committed training has no complete serving export')
    recovery = export.parent/'training_state.pt'
    if not recovery.exists():
        os.link(latest, recovery)
    marker = dict(status='completed', event=event, global_step=event*128,
        presentations=event*256, state=str(recovery), export=str(export),
        state_bytes=recovery.stat().st_size, weight_bytes=(export/'model.safetensors').stat().st_size)
    write_json(base/'boundaries'/f'event_{event:03d}.json', marker)
    ledger_path = base/'WORK.jsonl'
    if ledger_path.exists():
        # A durable checkpoint proves all event updates completed even if the
        # process stopped between an update and its ledger completion append.
        rows = [json.loads(line) for line in ledger_path.read_text().splitlines()]
        starts = [i for i, row in enumerate(rows) if row.get('state') == 'attempted'
                  and row.get('phase') == 'production' and row.get('label') == f'event_{event:03d}']
        if len(starts) != 1:
            raise ValueError('Committed event has an ambiguous work-ledger attempt')
        attempts = [row for row in rows[starts[0]:] if row['state'] == 'attempted'
                    and row['phase'] == 'production']
        if sum(row['counts'].get('adam', 0) for row in attempts) != 128:
            raise ValueError('Committed event does not have exactly 128 recorded Adam attempts')
        completed = {row['operation'] for row in rows if row['state'] == 'completed'}
        ledger = WorkLedger(ledger_path)
        for row in attempts:
            if row['operation'] not in completed:
                ledger.append(dict(state='reconciled', operation=row['operation'], event=event,
                    evidence=str(recovery), reason='Complete native event checkpoint is durable'))
                ledger.complete(row['operation'])
    record.update(phase='trained', training=result, boundary=marker,
        recovered_committed_training=True)
    return record


def _initial_boundary(plan, arm):
    if arm == 'BOOTSTRAP':
        return dict(event=3, state=plan['parents']['ADAPT']['recovery'],
                    export=plan['parents']['ADAPT']['export'])
    shared = read(Path(plan['root'])/'arms/BOOTSTRAP/STATUS.json')
    if shared.get('status') != 'completed' or shared.get('events_completed') != 4:
        raise ValueError('Both comparison arms require the complete shared event-four state')
    return dict(event=4, state=shared['recovery'], export=shared['checkpoint'])


def _load_history(plan, arm, previous):
    from .predictor import PredictorHistory, load_historical_bucket
    if previous.get('history_publication'):
        return PredictorHistory.from_dict(read(previous['history_publication'])['history'])
    if arm != 'BOOTSTRAP':
        return PredictorHistory.from_dict(read(Path(plan['root'])/
            'arms/BOOTSTRAP/events/event_004/PREDICTOR_PUBLICATION.json')['history'])
    initial = Path(plan['root'])/'INITIAL_HISTORY.json'
    if initial.exists():
        return PredictorHistory.from_dict(read(initial))
    history = PredictorHistory(read(plan['discount_model']), load_historical_bucket(plan['historical_records']))
    write_json(initial, history.to_dict())
    return history


def _retire_features(plan, event_root, record):
    """Keep compact observations and complete boundaries before releasing packets."""
    evidence = ['PREPARED.json', 'STATE.json']
    if record['arm'] != 'FROZEN':
        evidence += ['TRANSITION.json', 'PREDICTOR_PUBLICATION.json']
    if any(not (event_root/name).is_file() for name in evidence):
        raise ValueError('Required compact evidence is missing before feature retirement')
    retained = [str(event_root/name) for name in evidence]
    retirement = event_root/'FEATURE_RETIREMENT.json'
    if not retirement.exists() or read(retirement)['status'] != 'completed':
        retire_files(plan['root'], [row['path'] for row in read(event_root/'PREPARED.json')['features']],
            retirement,
            'Event complete and post-event labels retained where scheduled; transient teacher packets retired. '
            'Retained evidence: ' + ', '.join(retained) + '. These deleted packets are not archived.')


def _retire_predecessor(plan, base, record):
    """Keep BOOTSTRAP4 permanently and one full current comparison boundary."""
    event = record['event']
    if record['arm'] == 'BOOTSTRAP' or event <= 5:
        return
    previous = read(base/'boundaries'/f'event_{event-1:03d}.json')
    retirement = base/'retirement'/f'event_{event-1:03d}.json'
    if retirement.exists() and read(retirement)['status'] == 'completed':
        return
    current = record['boundary']
    if not Path(current['state']).is_file() or not (Path(current['export'])/'model.safetensors').is_file():
        raise ValueError('Current complete recovery/export is missing before predecessor retirement')
    retire_files(plan['root'], [previous['state'], Path(previous['export'])/'model.safetensors'],
        retirement, 'Superseded comparison endpoint; current recovery/export and compact event evidence retained. '
        'The previous event can no longer be resumed or served; shared bootstrap is retained separately.')


def event_costs(event_root, record):
    prepared = read(event_root/'PREPARED.json')
    result = dict(event=record['event'], predictor_version=record['predictor_version'],
        training=record['training']['costs'], collection_s=prepared['collection_s'],
        teacher_preparation_s=sum(row['teacher_preparation_s'] for row in prepared['preparation']),
        feature_persistence_s=sum(row['feature_persistence_s'] for row in prepared['preparation']))
    if record['arm'] != 'FROZEN':
        result.update(readout_before=read(event_root/'diagnostics/before.json')['wall_s'],
            readout_after=read(event_root/'diagnostics/after.json')['wall_s'],
            refresh=read(event_root/'PREDICTOR_PUBLICATION.json')['refresh'])
    return result


def run_arm(plan, arm, *, resume=False):
    with termination_cleanup():
        return _run_arm(plan, arm, resume=resume)


def _run_arm(plan, arm, *, resume=False, continuation=None):
    from .readout import seal_bindings, read_boundary, complete_transition
    from .runtime import boundary

    # Optional continuation keeps the qualified loop, receipt phases and
    # cleanup unchanged while explicitly supplying a different warm origin.
    events = continuation.events if continuation is not None else arm_events(arm)
    initial_boundary = continuation.initial_boundary if continuation is not None else _initial_boundary
    load_history = continuation.load_history if continuation is not None else _load_history
    trainer_type = continuation.trainer if continuation is not None else WarmRefreshTrainer
    history_type = continuation.history_type if continuation is not None else None
    refresh_predictor = continuation.refresh if continuation is not None else arm == 'ONLINE'
    input_slice = event_input_slice
    retire_predecessor = _retire_predecessor
    if continuation is not None:
        boundary = continuation.boundary
        read_boundary = getattr(continuation, 'read_boundary', read_boundary)
        complete_transition = getattr(continuation, 'complete_transition', complete_transition)
        seal_bindings = getattr(continuation, 'seal_bindings', seal_bindings)
        input_slice = getattr(continuation, 'event_input_slice', input_slice)
        retire_predecessor = getattr(continuation, 'retire_predecessor', retire_predecessor)
    root, base = Path(plan['root']), Path(plan['root'])/'arms'/arm
    base.mkdir(parents=True, exist_ok=resume)
    previous = read(base/'STATUS.json') if resume and (base/'STATUS.json').exists() else {}
    if previous.get('status') == 'completed':
        return previous
    origin = initial_boundary(plan, arm)
    history = load_history(plan, arm, previous)
    p0 = read(plan['discount_model'])
    completed = previous.get('events_completed', origin['event'])
    current_export = previous.get('checkpoint', origin['export'])
    recovery = previous.get('recovery', origin['state'])
    pending = None
    if previous.get('current_event') and previous['current_event'] > completed:
        pending_path = base/'events'/f"event_{previous['current_event']:03d}"/'STATE.json'
        if not pending_path.exists():
            raise ValueError('Interrupted collection/preparation is not an automatic retry boundary')
        pending = reconcile_training_commit(base, read(pending_path))
        write_json(pending_path, pending)
        if phase_at_least(pending, 'trained'):
            recovery, current_export = pending['boundary']['state'], pending['boundary']['export']
        if pending['phase'] == 'completed':
            # Commit was durable but the worker status write was interrupted.
            # Finish metadata/retention without requiring retired teacher tensors.
            event_root = pending_path.parent
            _retire_features(plan, event_root, pending)
            retire_predecessor(plan, base, pending)
            completed = pending['event']
            costs = event_costs(event_root, pending)
            previous['event_costs'] = [r for r in previous.get('event_costs', [])
                                       if r['event'] != completed] + [costs]
            previous.update(events_completed=completed, checkpoint=current_export,
                recovery=recovery, global_step=completed*128, presentations=completed*256,
                history_publication=pending.get('history_publication', previous.get('history_publication')))
            history = load_history(plan, arm, previous)
            pending = None
    loaded_event = pending['event'] if pending and phase_at_least(pending, 'trained') else completed
    model = p0 if arm in ('BOOTSTRAP', 'FROZEN') else history.model
    version = 'P0' if arm in ('BOOTSTRAP', 'FROZEN') else history.version
    if pending:
        model, version = pending['predictor_model'], pending['predictor_version']
    inputs = read(plan['manifest'])['train_requests']
    choices = read(plan['diagnostic_inputs'])
    ledger = WorkLedger(base/'WORK.jsonl')
    startup_ledger = WorkLedger(base/'WORK.jsonl', 'startup')
    attempt = previous.get('load_attempt', -1) + 1
    backend = trainer = None
    interrupted = False
    started = time.perf_counter()
    old_wall = previous.get('worker_wall_s', 0.)
    progress = dict(previous, status='running', arm=arm, events_completed=completed,
        binding=plan['binding'], execution_commit=plan['execution_commit'],
        load_attempt=attempt, phase='loading', event_costs=previous.get('event_costs', []))
    progress.pop('error', None)
    progress.pop('traceback', None)
    write_json(base/'STATUS.json', progress)
    try:
        pin_retained_graph_runtime(base)
        write_json(base/f'ADMISSION_LOAD_{attempt:03d}.json', boundary(plan))
        backend = create_backend(plan, base/'native'/f'load_{attempt:03d}')
        progress['backend_loading_s'] = previous.get('backend_loading_s', 0.) + backend.loading_s
        loading = time.perf_counter()
        trainer = trainer_type(plan, arm, base/'trainer', resume_state=recovery,
            completed_event=loaded_event, predictor_model=model, predictor_version=version, adam_ledger=ledger)
        progress['trainer_loading_s'] = previous.get('trainer_loading_s', 0.) + time.perf_counter()-loading
        progress['activation'] = check_publication(backend, current_export, base/f'ACTIVATION_LOAD_{attempt:03d}.json')
        needs_startup = True
        generate = backend.generate
        backend.generate = lambda *args, **kwargs: ledger.call({'feedback_generation': 1},
            'own_feedback', generate, *args, **kwargs)
        for event in events:
            if event <= completed:
                continue
            event_id = f'event_{event:03d}'
            event_root = base/'events'/event_id
            event_root.mkdir(parents=True, exist_ok=pending is not None and pending['event'] == event)
            state_path = event_root/'STATE.json'
            write_json(event_root/f'ADMISSION_{attempt:03d}.json', boundary(plan))
            progress.update(current_event=event, phase='collecting', event_root=str(event_root))
            write_json(base/'STATUS.json', progress)
            controller = OnlineController(backend, trainer, event_root/'loop', buffer_capacity=128)
            if pending and pending['event'] == event:
                record = pending
                prepared = read(event_root/'PREPARED.json')
            else:
                requests = inputs[input_slice(event)]
                if len(requests) != 128 or [r['request_index'] for r in requests] != list(range((event-1)*128,event*128)):
                    raise ValueError('Original chronological input window changed')
                collection_start = time.perf_counter()
                records = []
                for request in requests:
                    response = controller.serve(request['prompt_ids'], request_id=request['request_id'],
                        session_id='opencode_refresh_'+arm, request_index=request['request_index'], max_new_tokens=2048)
                    online_record_check(response, request, current_export, capture=True)
                    records.append(response)
                controller.buffer.seal_event(event_id, 128)
                prepared = dict(features=[], preparation=[], collection_s=time.perf_counter()-collection_start)
                for ordinal, response in enumerate(records):
                    path = event_root/'loop/features'/(response['record_id']+'.pt')
                    preparation = ledger.call({'teacher_preparation': 1}, 'aligned_teacher',
                        backend.prepare_feedback, response, path)
                    if preparation.get('status') != 'prepared' or preparation.get('eligible') is False:
                        raise ValueError('Ineligible served response is retained without replacement')
                    prepared['features'].append(dict(path=str(path), record_id=response['record_id'],
                        source_index=response['request_index'], local_ordinal=ordinal))
                    prepared['preparation'].append(preparation)
                    # Aligned packet is durable; capture/terminal duplicates can go.
                    retire_files(root, [response['metadata']['capture']['feature_path'],
                        preparation['terminal_feature']['tensor_path']],
                        event_root/'duplicate_retirement'/(response['record_id']+'.json'),
                        'Aligned teacher packet retained for training and paired diagnostics')
                    write_json(event_root/'PREPARED.json', prepared)
                record = dict(event=event, arm=arm, predictor_version=trainer.predictor_version,
                    predictor_model=deepcopy(trainer.predictor_model))
                save_phase(state_path, record, 'prepared')
            paths = [row['path'] for row in prepared['features']]
            if len(paths) != 128:
                raise ValueError('A complete event needs exactly 128 prepared responses')
            if needs_startup:
                progress['startup'] = startup_ledger.call({'response_forward':2,'response_backward':2,'adam':0},
                    'disposable_compile', discarded_startup, trainer, paths[:2], base/f'startup_{attempt:03d}')
                needs_startup = False
            diagnostic = event_root/'diagnostics'
            bindings = None
            if arm != 'FROZEN':
                binding_path = diagnostic/'BINDINGS.json'
                bindings = (read(binding_path) if binding_path.exists() else
                    seal_bindings(trainer, prepared['features'], choices[str(event)], binding_path, event=event))
            if not phase_at_least(record, 'before_ready'):
                if bindings is not None:
                    output = diagnostic/'before.json'
                    completed_readout(output, ledger.call,
                        {'diagnostic_response_forward':sum(bool(row['anchors']) for row in bindings['features'])},
                        'pre_event_readout', read_boundary, trainer, bindings, output, phase='before', event=event,
                        p0_model=p0, deployed_model=record['predictor_model'], predictor_version=record['predictor_version'],
                        **(continuation.before_kwargs(history, event) if continuation is not None
                           and hasattr(continuation, 'before_kwargs') else {}))
                save_phase(state_path, record, 'before_ready')
            if not phase_at_least(record, 'trained'):
                if record['phase'] == 'training':
                    raise ValueError('Partial optimizer work must be reconciled before any continuation')
                save_phase(state_path, record, 'training')
                progress['phase'] = 'training'
                write_json(base/'STATUS.json', progress)
                profile = begin_event_profile()
                try:
                    training = ledger.call({'response_forward':256,'response_backward':256,'presentation':256},
                        event_id, trainer.train_event, event_id, paths, passes=2)
                finally:
                    write_json(event_root/'RESOURCE_COSTS.json', finish_event_profile(profile))
                marker = save_boundary(base, trainer, training['checkpoint_path'])
                save_phase(state_path, record, 'trained', training=training, boundary=marker)
            if not phase_at_least(record, 'labels_ready'):
                if bindings is not None:
                    output = diagnostic/'after.json'
                    completed_readout(output, ledger.call,
                        {'diagnostic_response_forward':sum(bool(row['anchors']) for row in bindings['features'])},
                        'post_event_readout', read_boundary, trainer, bindings, output, phase='after', event=event)
                    transition_path = event_root/'TRANSITION.json'
                    if not transition_path.exists():
                        write_json(transition_path, complete_transition(diagnostic, event=event))
                save_phase(state_path, record, 'labels_ready')
            publication_path = event_root/'PREDICTOR_PUBLICATION.json'
            if arm != 'FROZEN':
                history, publication = publish_history(event, record, history,
                    read(event_root/'TRANSITION.json'), publication_path, history_type=history_type)
                write_json(event_root/f'PREDICTOR_AFTER_{event:03d}.json', history.model)
                record['history_publication'] = str(publication_path)
            if not phase_at_least(record, 'predictor_published'):
                save_phase(state_path, record, 'predictor_published')
            # Publication/commit can be replayed at a completed boundary; no
            # predictor fitting, label forward, or drafter update is repeated.
            receipt_path = event_root/'loop/events'/f'{event_id}.json'
            if receipt_path.exists():
                receipt = read(receipt_path)
            else:
                activation = check_publication(backend, record['training']['checkpoint_path'], event_root/'ACTIVATION.json')
                receipt = dict(event_id=event_id, preparation=prepared['preparation'],
                    training=record['training'], activation=activation)
                write_json(receipt_path, receipt)
            controller.buffer.commit_event(event_id, str(record['training']['checkpoint_path']), receipt)
            if not phase_at_least(record, 'completed'):
                save_phase(state_path, record, 'completed')
            _retire_features(plan, event_root, record)
            retire_predecessor(plan, base, record)
            current_export, recovery = record['boundary']['export'], record['boundary']['state']
            if refresh_predictor:
                trainer.replace_predictor(history.model, history.version)
            completed = event
            event_cost = event_costs(event_root, record)
            progress['event_costs'] = [row for row in progress['event_costs'] if row['event'] != event] + [event_cost]
            progress.update(events_completed=event, checkpoint=current_export, recovery=recovery,
                global_step=event*128, presentations=event*256, phase='idle_boundary',
                history_publication=record.get('history_publication', progress.get('history_publication')),
                worker_wall_s=old_wall+time.perf_counter()-started)
            write_json(base/'STATUS.json', progress)
            pending = None
            print(f'{arm} event {event} complete; cumulative Adam {event*128}', flush=True)
        progress['final_state_check'] = trainer.verify_boundary(current_export)
        progress.update(status='completed', phase='idle_boundary')
    except BaseException as error:
        if trainer is not None:
            trainer.failed = True
        if isinstance(error, CampaignInterrupted):
            interrupted = True
            state_path = Path(progress['event_root'])/'STATE.json' if progress.get('event_root') else None
            failed_phase = read(state_path)['phase'] if state_path and state_path.exists() else progress['phase']
            progress.update(interrupted_signal=signal.Signals(error.signum).name,
                failed_phase=failed_phase, automatic_retry=False)
        progress.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        progress.update(worker_wall_s=old_wall+time.perf_counter()-started, work=work_summary(base/'WORK.jsonl'))
        write_json(base/'STATUS.json', progress)
        errors = []
        if backend is not None and not backend.failed and not interrupted:
            try:
                write_json(base/f'PHYSICAL_WORK_{attempt:03d}.json', backend._call('work_receipt'))
            except BaseException as error:
                errors.append(repr(error))
        # The serving worker owns a separate session; close it first on a
        # supervisor interruption before cleaning up the training controller.
        owners = (backend, trainer) if interrupted else (trainer, backend)
        for owner in owners:
            if owner is not None:
                try:
                    owner.close()
                except BaseException as error:
                    errors.append(repr(error))
        if errors:
            was_failed = progress['status'] == 'failed'
            progress.update(status='failed', cleanup_errors=errors)
            write_json(base/'STATUS.json', progress)
            if not was_failed:
                raise RuntimeError('Owned worker cleanup failed: ' + repr(errors))
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run_arm(read(args.plan), args.arm, resume=args.resume)


if __name__ == '__main__':
    main()
