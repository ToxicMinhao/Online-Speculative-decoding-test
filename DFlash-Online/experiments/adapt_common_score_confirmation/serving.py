"""Matched five-endpoint serving on the sealed input-only confirmation panel.

Reuse the qualified native record validator and frozen-reference collector. The
continuation adapter changes only the declared endpoint order and work budget.
"""
from collections import Counter, defaultdict
import json
import signal
from pathlib import Path
import time

from experiments.kw_v1.evaluate import append_json
from experiments.ok_coding.storage import identity
from experiments.opencode_native_comparison.contract import validate_requests
from experiments.opencode_native_comparison.evaluation import (
    COUNT_FIELDS, SESSION, check_reference, label_for,
)
from experiments.tail_adapt_confirmation.serving import (
    _activation, _persist_contract, execute_canonicals, measured_return, read, slots_for,
)
from online_feedback.storage import write_json

PRIMARY = ('CURRENT', 'COMMON_SCORE')
BASELINES = ('F', 'OSD', 'AREPO')
METHODS = (*PRIMARY, *BASELINES)
REQUESTS, REPEATS, GROUP_SIZE = 1024, 3, 256


def activation_order(repeat, group, methods):
    """Rotate the adjacent primary pair as one unit among retained baselines."""
    methods = tuple(methods)
    baselines = tuple(name for name in BASELINES if name in methods)
    if methods != (*PRIMARY, *baselines) or 'F' not in baselines:
        raise ValueError('Serving requires the primary pair, F, and declared OSD/AREPO baselines')
    pair = list(PRIMARY if (repeat + group) % 2 == 0 else PRIMARY[::-1])
    offset = repeat % len(baselines)
    baselines = baselines[offset:] + baselines[:offset]
    units = [pair] + [[name] for name in baselines]
    offset = (4 * repeat + group) % len(units)
    return [name for unit in units[offset:] + units[:offset] for name in unit]


def schedule(requests, methods=METHODS):
    validate_requests(requests, count=REQUESTS, role='evaluation')
    entries = []
    for repeat in range(REPEATS):
        for group in range(4):
            identifiers = [row['request_id'] for row in requests[group * GROUP_SIZE:(group + 1) * GROUP_SIZE]]
            for position, method in enumerate(activation_order(repeat, group, methods)):
                entries.append(dict(activation=len(entries), repeat=repeat, group=group,
                    position=position, method=method, warmups=2, request_ids=identifiers))
    return entries


def schedule_summary(entries, methods=METHODS):
    methods = tuple(methods)
    count = REPEATS * 4 * len(methods)
    if len(entries) != count:
        raise ValueError('Incorrect number of planned activations')
    coverage, groups, positions = Counter(), {}, Counter()
    for number, row in enumerate(entries):
        repeat, offset = divmod(number, 4 * len(methods))
        group, position = divmod(offset, len(methods))
        expected = (number, repeat, group, position, activation_order(repeat, group, methods)[position], 2)
        if tuple(row[key] for key in ('activation', 'repeat', 'group', 'position', 'method', 'warmups')) != expected:
            raise ValueError('Prespecified primary-pair/baseline rotation changed')
        identifiers = tuple(row['request_ids'])
        if len(identifiers) != GROUP_SIZE or len(set(identifiers)) != GROUP_SIZE:
            raise ValueError('Every activation requires 256 unique requests')
        if group in groups and groups[group] != identifiers:
            raise ValueError('Request order changed between endpoint activations')
        groups[group] = identifiers
        coverage.update((key, repeat, row['method']) for key in identifiers)
        positions[row['method'], position] += 1
    expected_scores = REQUESTS * REPEATS * len(methods)
    if (len(set(key for values in groups.values() for key in values)) != REQUESTS
            or len(coverage) != expected_scores or set(coverage.values()) != {1}):
        raise ValueError('Scored request coverage differs from the sealed panel')
    return dict(activations=count, scored_generations=expected_scores, warmup_generations=2 * count,
        canonical_generations=REQUESTS, groups=12, requests=REQUESTS, repeats=REPEATS,
        group_size=GROUP_SIZE, methods=list(methods),
        position_counts={name: {str(position): positions[name, position] for position in range(len(methods))}
                         for name in methods})


def execute(plan, root, requests, warmups, canonicals, warmup_canonicals, checkpoints,
            *, activate, boundary, ledger, resume=False):
    """Resume validated slots only; uncertain native calls require reconciliation.

    A partial activation receives two explicitly charged retry warmups. They are
    outside the planned warmup slots and never enter scored timing reductions.
    """
    root=Path(root); root.mkdir(parents=True,exist_ok=resume)
    if resume and (root/'MEASUREMENTS.jsonl').exists() and not (root/'PROTOCOL.json').exists():
        raise ValueError('Cannot reconstruct a missing historical protocol around existing measurements')
    methods=tuple(plan['serving_methods'])
    entries=read(plan['serving_schedule'])
    if entries != schedule(requests, methods):
        raise ValueError('Sealed serving schedule differs from the prescribed input/order contract')
    balance=schedule_summary(entries, methods)
    planned_count=balance['scored_generations']+balance['warmup_generations']
    validate_requests(warmups,count=2,role='warmup')
    if (set(checkpoints)!=set(methods) or len(set(map(str,checkpoints.values())))!=len(methods)
            or len({tuple(r['prompt_ids']) for r in requests+warmups})!=1026
            or len({r['request_id'] for r in requests+warmups})!=1026):
        raise ValueError('Require declared distinct exports and disjoint panel/warmups')
    for group,refs in ((requests,canonicals),(warmups,warmup_canonicals)):
        if set(refs)!={r['request_id'] for r in group}:
            raise ValueError('Incomplete native frozen-F references')
        for request in group:
            check_reference(request,refs[request['request_id']],plan['canonical_provenance'],method='F')
    contract=dict(schema='adapt_common_score_confirmation_serving_v1',schedule=entries,balance=balance,
        checkpoints=checkpoints,execution_commit=plan['execution_commit'],gpu=plan['devices']['A'],
        canonical_provenance=plan['canonical_provenance'],native_record_session=SESSION,
        canonical_policy='All declared endpoints match fresh native frozen F; no target-only AR claim',
        feedback_capture=False,initial_prefill_token_excluded_from_committed_progress=True,
        native_and_stop_clipped_acceptance_separate=True)
    for name,value in [('PROTOCOL',contract),('INPUTS',dict(panel=requests,warmup=warmups)),
                       ('REFERENCES',dict(panel=canonicals,warmup=warmup_canonicals))]:
        _persist_contract(root/(name+'.json'),value,resume)
    planned=[(slot,request) for entry in entries for slot,request in slots_for(entry,requests,warmups)]
    rows=[json.loads(line) for line in (root/'MEASUREMENTS.jsonl').read_text().splitlines()] if (root/'MEASUREMENTS.jsonl').exists() else []
    old=read(root/'STATUS.json') if (root/'STATUS.json').exists() else {}
    if old.get('pending') is not None or old.get('invalid',0):
        raise ValueError('Preserved unknown/invalid native execution requires explicit reconciliation')
    if len(rows)>len(planned):
        raise ValueError('More rows than the sealed native schedule')
    grouped=defaultdict(list)

    def validate(record,slot,request):
        reference=(warmup_canonicals if slot['phase'] in ('warmup','resume_warmup') else canonicals)[request['request_id']]
        row,errors=measured_return(record,request,checkpoints[slot['method']],reference,slot)
        if not errors:
            for previous in grouped[slot['phase'],slot['method'],request['request_id']]:
                if tuple(previous[k] for k in (*COUNT_FIELDS,'finish_reason'))!=tuple(row[k] for k in (*COUNT_FIELDS,'finish_reason')):
                    errors.append('repeat_count_mismatch')
        row.update(physical_gpu_uuid=plan['devices']['A'],valid_measurement=not errors,
                   errors=sorted(set(errors)),raw_path=str(root/'raw'/(label_for(slot)+'.json')))
        return row,errors

    for row,(slot,request) in zip(rows,planned):
        if any(row[k]!=v for k,v in slot.items()) or not row['valid_measurement']:
            raise ValueError('Retained slot differs from its chronological plan')
        actual,errors=validate(read(root/'raw'/(label_for(slot)+'.json')),slot,request)
        if errors or actual!=row:
            raise ValueError('Retained raw validity or measured evidence changed')
        grouped[slot['phase'],slot['method'],request['request_id']].append(row)
    progress=dict(status='running',planned=planned_count,attempted=len(rows),returned=len(rows),completed_valid=len(rows),
        invalid=0,unknown=0,pending=None,automatic_retry=False,unattempted=planned_count-len(rows),
        previous_wall_s=old.get('wall_s',0.),resume_warmup_generations=old.get('resume_warmup_generations',0))
    started=time.perf_counter()
    def persist():
        progress.update(wall_s=progress['previous_wall_s']+time.perf_counter()-started,
            unknown=int(progress['pending'] is not None),unattempted=planned_count-progress['attempted'])
        write_json(root/'STATUS.json',progress)
    def generate(backend,slot,request,kind,filename):
        progress['pending']=slot; persist()
        path=root/'raw'/filename
        if path.exists():
            raise ValueError('Unreconciled existing raw slot will not be overwritten')
        record=ledger.call({kind:1},filename,backend.generate,request['prompt_ids'],max_new_tokens=2048,
            request_id=label_for(slot),session_id=SESSION,request_index=request['request_index'],purpose='evaluation',save_to=path)
        write_json(path,record)
        if kind!='resume_warmup_generation':progress['returned']+=1
        row,errors=validate(record,slot,request)
        row['raw_path']=str(path)
        append_json(root/('RETRY_MEASUREMENTS.jsonl' if kind=='resume_warmup_generation' else 'MEASUREMENTS.jsonl'),row)
        progress['pending']=None
        if errors:
            progress['invalid']+=1; persist()
            raise ValueError('Native output/termination/count failure: '+repr(errors))
        return row
    persist()
    try:
        completed=len(rows);checked=set(); offset=0
        for entry in entries:
            begin=offset; end=begin+len(entry['request_ids'])+len(warmups)
            offset=end
            if completed>=end:continue
            append_json(root/'BOUNDARIES.jsonl',boundary(entry))
            resumed=completed>begin
            backend=_activation(activate,checkpoints[entry['method']],entry['method'],dict(entry,resumed=resumed),root,check_weights=entry['method'] not in checked)
            checked.add(entry['method'])
            if resumed:
                retry_number=len((root/'ACTIVATIONS.jsonl').read_text().splitlines())
                for request in warmups:
                    slot=dict(activation=entry['activation'],repeat=entry['repeat'],group=entry['group'],
                        method=entry['method'],phase='resume_warmup',request_ordinal=request['request_index'])
                    generate(backend,slot,request,'resume_warmup_generation',f'retry{retry_number:03d}_{label_for(slot)}.json')
                    progress['resume_warmup_generations']+=1; persist()
            for slot,request in planned[max(completed,begin):end]:
                progress['attempted']+=1; persist()
                row=generate(backend,slot,request,slot['phase']+'_generation',label_for(slot)+'.json')
                rows.append(row); grouped[slot['phase'],slot['method'],request['request_id']].append(row)
                progress['completed_valid']+=1; completed+=1; persist()
        append_json(root/'BOUNDARIES.jsonl',boundary({'activation':'finished'}))
        progress['status']='completed'
    except BaseException as error:
        progress.update(status='failed',error=repr(error)); raise
    finally:persist()
    return progress



def run(plan):
    from experiments.repair_conditional_kl_pilot.campaign import create_backend
    from experiments.repair_conditional_kl_pilot.production import quiet_evaluation
    from .runtime import WorkLedger, boundary as resource_boundary
    from .analysis import summarize_serving

    root = Path(plan['root'])
    inputs = read(plan['evaluation_inputs'])
    methods = tuple(plan['serving_methods'])
    checkpoints = {name: plan['endpoints'][name]['checkpoint'] for name in methods}
    for arm in PRIMARY:
        endpoint = read(root / 'arms' / arm / 'STATUS.json')
        if (endpoint['status'], endpoint['events_completed'], endpoint['global_step'], endpoint['presentations']) != (
                'completed', 58, 7424, 14848):
            raise ValueError('Final serving requires both complete warm trajectories: ' + arm)
        if endpoint['checkpoint'] != checkpoints[arm]:
            raise ValueError('Final endpoint differs from the sealed destination: ' + arm)
    if checkpoints['F'] != plan['draft']:
        raise ValueError('Scored F and canonical F must use the same released weights')
    before = {name: identity(Path(path) / 'model.safetensors') for name, path in checkpoints.items()}
    ledger = WorkLedger(root / 'SERVING_WORK.jsonl')
    backend = None

    def guarded(slot):
        return dict(slot=slot, resources=resource_boundary(plan), quiet=quiet_evaluation(plan, backend))

    def activate(method, checkpoint, slot):
        nonlocal backend
        loading = 0.
        if backend is None:
            backend = create_backend(plan, root / 'final_native')
            loading = backend.loading_s
        # F is also a timed endpoint; only the separate reference phase is canonical work.
        kind = 'canonical_activation' if slot.get('phase') == 'canonical' else 'activation'
        publication = ledger.call({kind: 1}, 'publish_' + method, backend.publish, checkpoint)
        return backend, dict(publication=publication, loading_s=loading)

    def terminate(signum, frame):
        # The worker owns a separate session. Preserve pending work, unwind the
        # native executor, and avoid an RPC to a worker interrupted mid-request.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if backend is not None:
            backend.failed = True
        raise KeyboardInterrupt('Serving phase terminated by SIGTERM')

    previous_handler = signal.signal(signal.SIGTERM, terminate)
    try:
        try:
            references = execute_canonicals(plan, root / 'canonicals', inputs['evaluation_requests'], checkpoints['F'],
                activate=activate, boundary=guarded, ledger=ledger, resume=(root / 'canonicals').exists())
            warmups = read(plan['warmup_canonicals'])
            warmups = {key: (value['F'] if set(value) == {'AR', 'F'} else value) for key, value in warmups.items()}
            execute(plan, root / 'evaluation', inputs['evaluation_requests'], inputs['warmup_requests'],
                references, warmups, checkpoints, activate=activate, boundary=guarded, ledger=ledger,
                resume=(root / 'evaluation').exists())
        finally:
            if backend is not None:
                try:
                    if not backend.failed:
                        write_json(root / 'SERVING_PHYSICAL_WORK.json', backend._call('work_receipt'))
                finally:
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    backend.close()
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    after = {name: identity(Path(path) / 'model.safetensors') for name, path in checkpoints.items()}
    if before != after:
        raise ValueError('Final serving changed checkpoint weights')
    write_json(root / 'evaluation/EXPORTS_UNCHANGED.json', before)
    rows = [json.loads(line) for line in (root / 'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    result = summarize_serving(rows, methods, expected_requests=REQUESTS, schedule=read(plan['serving_schedule']))
    write_json(root / 'evaluation/SUMMARY.json', result)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    run(read(parser.parse_args().plan))
