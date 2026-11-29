"""Continue each own-feedback trajectory, with one persistent warm optimizer."""
import argparse
from pathlib import Path
import time
import traceback

from experiments.full_k_gsm8k.campaign import online_record_check
from experiments.full_k_gsm8k.costs import begin_event_profile, finish_event_profile
from experiments.repair_conditional_kl_pilot.campaign import create_backend, check_publication
from experiments.repair_conditional_kl_pilot.training import discarded_startup
from experiments.prefix_guard.qualify import pin_retained_graph_runtime
from online_feedback.controller import OnlineController
from .runtime import ARMS, WorkLedger, read, write_json, boundary, work_summary
from .storage import save_boundary, retire_window, retire_files, compress_completed_records


def run_arm(plan, arm, *, resume=False):
    from .training import WarmConfirmationTrainer, event_input_slice
    from .readout import seal_bindings, read_boundary

    root = Path(plan['root'])
    base = root/'arms'/arm
    base.mkdir(parents=True, exist_ok=resume)
    previous = read(base/'STATUS.json') if resume else {}
    completed = previous.get('events_completed', 3)
    if previous.get('status') == 'completed':
        return previous
    if previous and previous.get('phase') not in ('idle_boundary','pending_prepared'):
        raise ValueError('Reconcile interrupted work before resuming a complete boundary')
    if arm == 'ADAPT' and read(root/'arms/TAIL/STATUS.json').get('status') != 'completed':
        raise ValueError('Complete TAIL before ADAPT')
    prepared_resume = read(previous['prepared_resume']) if previous.get('phase') == 'pending_prepared' else None
    attempt = previous.get('resume_attempt',0)
    load_label = f'{completed:03d}' + (f'_attempt{attempt:03d}' if attempt else '')
    ledger = WorkLedger(base/'WORK.jsonl')
    qualification = WorkLedger(base/'WORK.jsonl', 'qualification')
    startup_ledger = WorkLedger(base/'WORK.jsonl', 'startup')
    inputs = read(plan['manifest'])['train_requests']
    stage_indices = read(plan['diagnostic_inputs'])
    backend = trainer = None
    started = time.perf_counter()
    progress = dict(previous, status='running', arm=arm, phase='initializing',
        events_completed=completed, binding=plan['binding'], execution_commit=plan['execution_commit'],
        event_costs=previous.get('event_costs', []))
    progress.pop('error', None)
    progress.pop('traceback', None)
    old_wall = previous.get('worker_wall_s', 0.)
    current_export = previous.get('checkpoint', plan['parents'][arm]['export'])
    try:
        pin_retained_graph_runtime(base)
        write_json(base/'ADMISSION.json', boundary(plan))
        backend = create_backend(plan, base/'native'/f'load_{load_label}')
        progress['backend_loading_s'] = previous.get('backend_loading_s', 0.)+backend.loading_s
        trainer = WarmConfirmationTrainer(plan, arm, base/'trainer',
            resume_state=previous.get('recovery'), completed_event=completed, adam_ledger=ledger)
        progress['parent_activation'] = check_publication(backend, current_export,
            base/f'ACTIVATION_{load_label}.json')
        generate, prepare = backend.generate, backend.prepare_feedback
        backend.generate = lambda *a, **k: ledger.call({'feedback_generation':1},
            'own_feedback', generate, *a, **k)

        def prepare_once(record, path):
            receipt = ledger.call({'teacher_preparation':1}, 'aligned_teacher', prepare, record, path)
            # The qualified preparation has committed the aligned packet. Its
            # capture and terminal intermediates are now redundant.
            retire_files(root, [record['metadata']['capture']['feature_path'],
                receipt['terminal_feature']['tensor_path']],
                Path(progress['event_root'])/'feature_retirement'/(record['record_id']+'.json'),
                'Aligned prepared feedback retained; duplicate capture/terminal tensors retired')
            return receipt
        backend.prepare_feedback = prepare_once
        native_train = trainer.train_event
        needs_startup = True
        records = []

        def train_event(event_id, paths, *, passes=2):
            nonlocal needs_startup
            event = int(event_id.split('_')[1])
            if needs_startup:
                if completed == 3 and prepared_resume is None:
                    progress['loader_check'] = qualification.call(
                        {'response_forward':2,'response_backward':2,'presentation':2},
                        'warm_loader_check', trainer.run_loader_check, paths[:2],
                        base/'qualification', adam_ledger=qualification)
                    startup_ledger.append(dict(state='observation', label='loader_compile_startup',
                        counts={'response_forward':2,'response_backward':2,'adam':0}))
                else:
                    progress['startup'] = startup_ledger.call({'response_forward':2,'response_backward':2},
                        'disposable_compile', discarded_startup, trainer, paths[:2],
                        base/f'startup_resume_{load_label}')
                needs_startup = False
            features = [dict(path=str(path), record_id=row['record_id'],
                source_index=row['request_index'], local_ordinal=i)
                for i,(path,row) in enumerate(zip(paths,records))]
            diagnostic = root/'diagnostics'/arm/f'event{event:03d}'
            if str(event) in stage_indices:
                bindings = (read(diagnostic/'BINDINGS.json') if prepared_resume and event == prepared_resume['event']
                    else seal_bindings(trainer, features, stage_indices[str(event)],
                        diagnostic/'BINDINGS.json', arm=arm, event=event))
                diagnostic_forwards = sum(bool(row['anchors']) for row in bindings['features'])
                ledger.call({'diagnostic_response_forward':diagnostic_forwards}, 'pre_event_readout',
                    read_boundary, trainer, bindings, diagnostic/'before.json',
                    phase='before', arm=arm, event=event, discounts=read(plan['discount_model']))
            result = ledger.call({'response_forward':256,'response_backward':256,'presentation':256},
                event_id, native_train, event_id, paths, passes=passes)
            if str(event) in stage_indices:
                ledger.call({'diagnostic_response_forward':diagnostic_forwards}, 'post_event_readout',
                    read_boundary, trainer, bindings, diagnostic/'after.json',
                    phase='after', arm=arm, event=event, discounts=read(plan['discount_model']))
            return result
        trainer.train_event = train_event

        for event in range(completed+1, 59):
            event_id = f'event_{event:03d}'
            event_root = base/'events'/event_id
            reuse_prepared = prepared_resume is not None and event == prepared_resume['event']
            event_root.mkdir(parents=True, exist_ok=reuse_prepared)
            write_json(event_root/'ADMISSION.json', boundary(plan))
            progress.update(phase='collecting', current_event=event, event_root=str(event_root))
            write_json(base/'STATUS.json', progress)
            controller = OnlineController(backend, trainer, event_root/'loop')
            records = []
            if reuse_prepared:
                saved_event = controller.buffer.event(event_id)
                records = controller.buffer.records(saved_event['record_ids'])
                for record, request in zip(records, inputs[event_input_slice(event)]):
                    online_record_check(record, request, current_export, capture=True)
            else:
                for request in inputs[event_input_slice(event)]:
                    record = controller.serve(request['prompt_ids'], request_id=request['request_id'],
                        session_id='opencode_train_'+arm, request_index=request['request_index'], max_new_tokens=2048)
                    online_record_check(record, request, current_export, capture=True)
                    records.append(record)
            progress['phase'] = 'training'
            write_json(base/'STATUS.json', progress)
            profile = begin_event_profile()
            try:
                if reuse_prepared:
                    from .recovery import finish_prepared_update
                    receipt = finish_prepared_update(controller,event_id,records)
                else:
                    receipt = controller.update(event_id)
            finally:
                write_json(event_root/'RESOURCE_COSTS.json', finish_event_profile(profile))
            if (trainer.global_step, trainer.presentations, len(trainer.events)) != (event*128,event*256,event):
                raise ValueError('Committed cumulative event accounting differs')
            current_export = receipt['training']['checkpoint_path']
            marker = save_boundary(base, trainer, current_export)
            paths = [Path(event_root/'loop/features')/(r['record_id']+'.pt') for r in records]
            costs = dict(read(event_root/f'loop/events/{event_id}.costs.json'),
                **receipt['training']['costs'], activation=receipt['activation'],
                teacher_preparation_s=sum(r['teacher_preparation_s'] for r in receipt['preparation']),
                feature_persistence_s=sum(r['feature_persistence_s'] for r in receipt['preparation']))
            retire_window(root, base, event, records, receipt['preparation'], paths)
            progress['event_costs'].append(dict(event=event, costs=costs,
                resources=read(event_root/'RESOURCE_COSTS.json')))
            progress.update(events_completed=event, global_step=trainer.global_step,
                presentations=trainer.presentations, checkpoint=str(current_export), recovery=marker['state'],
                phase='idle_boundary', worker_wall_s=old_wall+time.perf_counter()-started)
            write_json(base/'STATUS.json', progress)
            compress_completed_records(base, event, records)
            print(f'{arm} event {event}/58 complete; cumulative Adam {trainer.global_step}', flush=True)
        progress['final_state_check'] = trainer.verify_boundary(current_export)
        progress.update(status='completed', phase='idle_boundary')
    except BaseException as error:
        progress.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        # Write failure evidence before cleanup, which can itself fail.
        progress.update(worker_wall_s=old_wall+time.perf_counter()-started,
                        work=work_summary(base/'WORK.jsonl'))
        write_json(base/'STATUS.json', progress)
        cleanup_errors = []
        if backend is not None and not backend.failed:
            try:
                write_json(base/f'PHYSICAL_WORK_{load_label}.json', backend._call('work_receipt'))
            except BaseException as error:
                cleanup_errors.append(repr(error))
        for owner in (trainer,backend):
            if owner is not None:
                try:
                    owner.close()
                except BaseException as error:
                    cleanup_errors.append(repr(error))
        if cleanup_errors:
            was_failed = progress['status'] == 'failed'
            progress.update(status='failed',cleanup_errors=cleanup_errors)
            write_json(base/'STATUS.json',progress)
            if not was_failed:
                raise RuntimeError('Owned worker cleanup failed: '+repr(cleanup_errors))
    return progress


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run_arm(read(args.plan), args.arm, resume=args.resume)
