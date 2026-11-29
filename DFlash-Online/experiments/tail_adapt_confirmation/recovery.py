"""Resume the verified prepared window after a pre-training readout setup failure."""
import argparse
from pathlib import Path
import shutil
import time

from .runtime import WorkLedger, read, write_json, work_summary


def admit_prepared_window(plan, arm):
    """Preserve the failed attempt, then reopen only its untrained prepared buffer.

    This admission is deliberately limited to the observed pre-forward interface
    failure. It cannot approve an interrupted optimizer step or an unknown readout.
    """
    root = Path(plan['root']); base = root/'arms'/arm
    status = read(base/'STATUS.json')
    event = status['current_event']; event_id = f'event_{event:03d}'
    loop = base/'events'/event_id/'loop'
    buffer_path = loop/'feedback_buffer/state.json'
    buffer = read(buffer_path)
    work = work_summary(base/'WORK.jsonl')
    qualified = read(base/'qualification/RESULT.json')
    if (status['status'] != 'failed' or status['phase'] != 'training'
            or (status['events_completed'],event) != (3,4)
            or status.get('error') != 'AttributeError("\'WarmConfirmationTrainer\' object has no attribute \'config\'")'
            or (qualified['status'],qualified['temporary_updates'],qualified['temporary_presentations']) != ('passed',1,2)
            or not qualified['restoration']['exact_resume']
            or (qualified['restoration']['global_step'],qualified['restoration']['presentations']) != (384,768)
            or work['attempted'].get('production.adam',0) != 0
            or work['completed'].get('production.feedback_generation') != 128
            or work['completed'].get('production.teacher_preparation') != 128):
        raise ValueError('This recovery requires the preserved pre-training interface failure')
    diagnostic = root/'diagnostics'/arm/'event004'
    bindings = read(diagnostic/'BINDINGS.json')
    if ((diagnostic/'before.json').exists() or list((diagnostic/'before').iterdir())
            or (base/'trainer/events'/event_id).exists()
            or len(work['unresolved']) != 1 or work['unresolved'][0]['label'] != 'pre_event_readout'):
        raise ValueError('Unexpected model/update work needs separate reconciliation')
    records = buffer['records']; events = buffer['events']
    requests = read(plan['manifest'])['train_requests'][384:512]
    if (len(records) != 128 or len(events) != 1 or events[0]['status'] != 'failed'
            or events[0]['event_id'] != event_id
            or events[0]['record_ids'] != [r['record_id'] for r in records]
            or bindings['input_indices'] != read(plan['diagnostic_inputs'])['4']):
        raise ValueError('Saved buffer or diagnostic schedule changed')
    features = []
    for record, request in zip(records, requests):
        path = loop/'features'/(record['record_id']+'.pt')
        receipt = read(path.with_suffix('.json'))
        if (record['prompt_ids'] != request['prompt_ids']
                or record['request_index'] != request['request_index']
                or record['checkpoint_id'] != plan['parents'][arm]['export']
                or receipt['record_id'] != record['record_id'] or receipt['status'] != 'prepared'
                or receipt['input_ids'] != record['prompt_ids']+record['response_ids']
                or Path(receipt['feature_path']) != path or not path.is_file()):
            raise ValueError('Saved own-feedback/prepared identity differs')
        features.append(dict(path=str(path), bytes=path.stat().st_size))
    archive = root/'recovery'/'readout_setup_001'
    archive.mkdir(parents=True,exist_ok=False)
    for path in (root/'STATUS.json',base/'STATUS.json',buffer_path,
                 base/'trainer/RESUME_CHECK.json',base/'RUNTIME_COMPATIBILITY.json',base/'ADMISSION.json',
                 base/'events'/event_id/'RESOURCE_COSTS.json'):
        destination = archive/path.relative_to(root)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,destination)
    receipt = dict(status='admitted',event=event,arm=arm,original_status=str(archive/'arms'/arm/'STATUS.json'),
        preserved_qualification=str(base/'qualification/RESULT.json'),features=features,
        reused_feedback=128,reused_prepared_features=128,repeat_qualification_adam=0,
        failed_diagnostic_actual_forwards=0,failed_production_adam=0,
        reason='Incorrect configuration attribute raised before ReadOnlyEndpoint construction or any model forward',
        original_clock_preserved=True,epoch=time.time())
    write_json(archive/'ADMISSION.json',receipt)
    # The original failed buffer remains in the archive. Only its state-machine
    # label changes; records, order and prepared tensors remain at their paths.
    events[0].update(status='sealed',error=None,recovery_admission=str(archive/'ADMISSION.json'))
    write_json(buffer_path,buffer)
    (diagnostic/'before').rmdir()  # Verified empty; no scientific observation existed.
    WorkLedger(base/'WORK.jsonl').append(dict(state='reconciled',
        operation=work['unresolved'][0]['operation'],actual_counts={'diagnostic_response_forward':0},
        receipt=str(archive/'ADMISSION.json')))
    status.update(status='resume_ready',phase='pending_prepared',
        prepared_resume=str(archive/'ADMISSION.json'),resume_attempt=1)
    write_json(base/'STATUS.json',status)
    return receipt


def finish_prepared_update(controller, event_id, records):
    """Run the normal train/publish/commit tail, with no collection or teacher replay."""
    event = controller.buffer.event(event_id)
    if event['status'] != 'sealed' or event['record_ids'] != [r['record_id'] for r in records]:
        raise ValueError('Resume only the admitted sealed buffer in its original order')
    started = time.perf_counter()
    paths = [controller.root/'features'/(r['record_id']+'.pt') for r in records]
    preparation = [read(path.with_suffix('.json')) for path in paths]
    try:
        training = controller.trainer.train_event(event_id, paths, passes=controller.passes_per_event)
        activation = controller.backend.publish(training['checkpoint_path'])
        receipt = dict(event_id=event_id,preparation=preparation,training=training,activation=activation)
        write_json(controller.root/'events'/(event_id+'.json'),receipt)
        controller.buffer.commit_event(event_id,controller.backend.checkpoint_id,receipt)
    except BaseException as error:
        controller.buffer.fail_event(event_id, f'{type(error).__name__}: {error}')
        raise
    write_json(controller.root/'events'/(event_id+'.costs.json'),dict(update_call_s=time.perf_counter()-started,
        includes='resumed training/export, activation and commit; prior teacher/preparation/startup costs retained separately',
        reused_feedback=128,reused_prepared_features=128,cost_receipt_write_is_diagnostic=True))
    return receipt


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    parser.add_argument('--arm',choices=('TAIL','ADAPT'),required=True)
    args=parser.parse_args()
    print(admit_prepared_window(read(args.plan),args.arm))
