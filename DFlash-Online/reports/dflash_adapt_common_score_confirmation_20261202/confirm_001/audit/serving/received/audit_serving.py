"""Independent, CPU-only audit of retained PR75 native serving evidence.

No experiment modules, model packages or production validators are imported.
This audits saved evidence; it neither reruns serving nor creates a target oracle.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time


METHODS = ('CURRENT', 'COMMON_SCORE', 'F', 'OSD', 'AREPO')
COUNTS = ('output_tokens', 'verification_calls', 'accepted_draft_tokens',
          'native_accepted_draft_tokens', 'committed_progress')
TIMES = ('request_latency_s', 'native_generate_s', 'cache_maintenance_s', 'residual_s')
INPUT_IDENTITIES = {}


def read_bytes(path):
    """Bind every consumed file to its actual bytes, including remote raw traces."""
    path = Path(path).resolve()
    payload = path.read_bytes()
    identity = dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    previous = INPUT_IDENTITIES.setdefault(str(path), identity)
    if previous != identity:
        raise ValueError('Consumed input changed during audit: ' + str(path))
    return payload


def read(path):
    return json.loads(read_bytes(path))


def lines(path):
    return [json.loads(row) for row in read_bytes(path).splitlines() if row]


def table(path):
    return list(csv.DictReader(io.StringIO(read_bytes(path).decode())))


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


class Checks:
    def __init__(self):
        self.passed = Counter()
        self.failed = Counter()
        self.examples = []

    def check(self, condition, category, detail=''):
        (self.passed if condition else self.failed)[category] += 1
        if not condition and len(self.examples) < 100:
            self.examples.append({'category': category, 'detail': detail})


def close(left, right):
    # Only report reductions may differ through Python/NumPy sum ordering.
    # Raw token/count/time-to-measurement comparisons below remain exact.
    return math.isclose(float(left), float(right), rel_tol=1e-12, abs_tol=1e-10)


def raw_metrics(raw, request, reference, checkpoint, label, checks):
    metadata = raw['metadata']
    capture = metadata['capture']
    response = raw['response_ids']
    blocks = metadata['trace']
    expected = dict(prompt_ids=request['prompt_ids'], response_ids=reference['response_ids'],
        finish_reason=reference['finish_reason'], stop_token_ids=request['stop_token_ids'],
        max_new_tokens=2048, checkpoint_id=checkpoint, record_id=label,
        request_index=request['request_index'], purpose='evaluation', session_id='opencode_final58')
    for field, value in expected.items():
        checks.check(raw[field] == value, 'raw_identity_and_canonical', label + ':' + field)
    checks.check(bool(response) and len(response) <= 2048
                 and all(type(token) is int and token >= 0 for token in response),
                 'response_geometry', label)
    stops = set(request['stop_token_ids'])
    checks.check(not any(token in stops for token in response[:-1]), 'no_tokens_after_eos', label)
    finish = 'eos' if response[-1] in stops else 'length'
    checks.check(raw['finish_reason'] == finish and (finish == 'eos' or len(response) == 2048),
                 'termination', label)
    required = dict(block_size=16, context_limit=4096, runtime='pinned_SGLang_FA3',
        cache_policy='idle_full_flush_before_every_request_and_publication',
        feedback_capture_in_timed_request=False)
    for field, value in required.items():
        checks.check(metadata[field] == value, 'native_runtime_contract', label + ':' + field)
    checks.check(capture['prompt_ids'] == raw['prompt_ids'] and capture['response_ids'] == response
                 and capture['blocks'] == blocks and capture['collect_features'] is False
                 and capture['feature_bytes'] == 0 and capture['native_capture_validated'] is True,
                 'capture_binding_and_disabled_features', label)
    offset = 0
    accepted = native_accepted = 0
    for index, block in enumerate(blocks):
        proposed, target = block['draft_tokens'], block['target_argmax']
        width, progress = block['verify_size'], block['committed_progress']
        prefix = next((position for position, (a, b) in enumerate(zip(proposed, target))
                       if a != b), len(proposed))
        geometry = (type(width) is int and width == len(proposed) + 1 == len(target)
            and 1 <= width <= 16 and type(progress) is int and 1 <= progress <= prefix + 1
            and all(type(token) is int and token >= 0 for token in proposed + target))
        checks.check(geometry, 'block_geometry', f'{label}:{index}')
        checks.check(block['output_start'] == offset and block['anchor_token'] == response[offset]
            and block['positions'] == list(range(len(raw['prompt_ids']) + offset,
                                                len(raw['prompt_ids']) + offset + width))
            and block['committed_tokens'] == response[offset + 1:offset + progress + 1]
            and block['committed_tokens'] == target[:progress]
            and block['committed_tokens'] == (proposed[:prefix] + [target[prefix]])[:progress],
            'block_reconstructs_output', f'{label}:{index}')
        checks.check(block['accepted_draft_tokens'] == min(prefix, progress)
            and block['native_accepted_draft_tokens'] == progress - 1
            and block['raw_accepted_draft_tokens_before_stop'] == prefix
            and block['stop_clipped'] == (progress < prefix + 1),
            'block_acceptance_conventions', f'{label}:{index}')
        offset += progress
        accepted += block['accepted_draft_tokens']
        native_accepted += block['native_accepted_draft_tokens']
    checks.check(offset == len(response) - 1, 'trace_complete_output', label)
    calculated = dict(output_tokens=len(response), verification_calls=len(blocks),
        accepted_draft_tokens=accepted, native_accepted_draft_tokens=native_accepted,
        committed_progress=offset, finish_reason=finish,
        request_latency_s=metadata['request_latency_s'], native_generate_s=metadata['native_generate_s'],
        cache_maintenance_s=capture['cache_maintenance_s'])
    calculated['residual_s'] = calculated['request_latency_s'] - calculated['native_generate_s'] - calculated['cache_maintenance_s']
    for field in ('verification_calls', 'accepted_draft_tokens', 'committed_progress'):
        checks.check(metadata[field] == calculated[field], 'raw_aggregate_trace_consistency', label + ':' + field)
    checks.check(native_accepted == offset - len(blocks), 'native_acceptance_identity', label)
    checks.check(all(math.isfinite(calculated[field]) and calculated[field] >= 0 for field in TIMES[:3])
                 and calculated['native_generate_s'] <= calculated['request_latency_s'],
                 'finite_timing', label)
    return calculated


def expected_schedule(panel):
    result = []
    for repeat in range(3):
        baselines = ['F', 'OSD', 'AREPO']
        baselines = baselines[repeat:] + baselines[:repeat]
        for group in range(4):
            pair = ['CURRENT', 'COMMON_SCORE'] if (repeat + group) % 2 == 0 else ['COMMON_SCORE', 'CURRENT']
            units = [pair] + [[name] for name in baselines]
            offset = (4 * repeat + group) % 4
            order = [name for unit in units[offset:] + units[:offset] for name in unit]
            for position, method in enumerate(order):
                result.append(dict(activation=len(result), repeat=repeat, group=group,
                    position=position, method=method, warmups=2,
                    request_ids=[row['request_id'] for row in panel[group*256:(group+1)*256]]))
    return result


def audit(root, output):
    start = time.perf_counter()
    checks = Checks()
    plan = read(root / 'sealed/PLAN.json')
    checks.check(plan['serving'] == dict(precision='bfloat16', attention='fa3', greedy=True,
        draft_layers=5, block_size=16, max_new_tokens=2048, context_limit=4096,
        physical_context_length=4112, concurrency=1, feedback_capture=False, cuda_graphs=True),
        'sealed_serving_settings')
    evaluation = root / 'evaluation'
    report = root / 'report'
    inputs = read(evaluation / 'INPUTS.json')
    panel, warmups = inputs['panel'], inputs['warmup']
    references = read(evaluation / 'REFERENCES.json')
    protocol = read(evaluation / 'PROTOCOL.json')
    sealed_inputs = read(root / 'sealed' / Path(plan['evaluation_inputs']).name)
    checks.check(panel == sealed_inputs['evaluation_requests'] and warmups == sealed_inputs['warmup_requests'],
                 'sealed_input_identity')
    checks.check(len(panel) == 1024 and len(warmups) == 2
        and len({row['request_id'] for row in panel + warmups}) == 1026
        and len({tuple(row['prompt_ids']) for row in panel + warmups}) == 1026,
        'unique_panel_and_warmups')
    schedule = expected_schedule(panel)
    sealed_schedule = read(root / 'sealed' / Path(plan['serving_schedule']).name)
    checks.check(schedule == sealed_schedule == protocol['schedule'], 'balanced_sealed_schedule')
    checkpoints = {method: plan['endpoints'][method]['checkpoint'] for method in METHODS}
    checks.check(protocol['checkpoints'] == checkpoints and protocol['gpu'] == plan['devices']['A']
                 and protocol['execution_commit'] == plan['execution_commit'], 'protocol_identity')
    for role, requests in inputs.items():
        checks.check(set(references[role]) == {row['request_id'] for row in requests}, 'reference_coverage', role)
        for request in requests:
            ref = references[role][request['request_id']]
            checks.check(ref['binding_digest'] == digest({key:value for key,value in ref.items() if key != 'binding_digest'})
                and ref['reference_kind'] == 'frozen_DFlash' and ref['verified'] is True
                and ref['provenance'] == plan['canonical_provenance'], 'reference_seal', request['request_id'])
            checks.check(all(ref[key] == request[key] for key in ('request_id','prompt_ids','stop_token_ids','max_new_tokens')),
                         'reference_input_binding', request['request_id'])
    canonicals = read(root / 'canonicals/CANONICALS.json')
    checks.check(canonicals == references['panel'], 'raw_canonical_reference_identity')
    canonical_calls = 0
    for request in panel:
        label = f"a000_canonical_{request['request_index']:04d}_F"
        record = read(root / 'canonicals/raw' / (label + '.json'))
        reference = references['panel'][request['request_id']]
        checks.check(reference['source_record_id'] == label and reference['source_checkpoint'] == checkpoints['F']
            and reference['execution_commit'] == plan['execution_commit'], 'canonical_source_identity', label)
        computed = raw_metrics(record, request, reference, checkpoints['F'], label, checks)
        canonical_calls += computed['verification_calls']
    checks.check(len(list((root/'canonicals/raw').glob('*.json'))) == 1024, 'canonical_raw_file_count')
    canonical_status = read(root / 'canonicals/STATUS.json')
    checks.check(all(canonical_status[key] == value for key,value in dict(status='completed',planned=1024,
        attempted=1024,returned=1024,completed=1024,pending=None,invalid=0,unknown=0,unattempted=0).items()), 'canonical_completion')
    rows = lines(evaluation / 'MEASUREMENTS.jsonl')
    by_id = {row['request_id']:row for row in panel}
    expected = []
    for entry in schedule:
        for phase, request in [('warmup',row) for row in warmups] + [('scored',by_id[key]) for key in entry['request_ids']]:
            slot = {key:entry[key] for key in ('activation','repeat','group','method')}
            slot.update(phase=phase, request_ordinal=request['request_index'])
            expected.append((slot, request))
    checks.check(len(rows) == len(expected) == 15480, 'serving_row_count')
    checks.check(len(list((evaluation/'raw').glob('*.json'))) == 15480, 'serving_raw_file_count')
    all_repeats = table(report / 'ALL_REPEATS.csv')
    warmup_table = table(report / 'WARMUPS.csv')
    tables = {'scored': all_repeats, 'warmup': warmup_table}
    lookups = {phase:{(int(row['activation']),int(row['request_ordinal'])):row for row in data}
               for phase,data in tables.items()}
    checks.check(len(all_repeats) == len(lookups['scored']) == 15360
                 and len(warmup_table) == len(lookups['warmup']) == 120, 'report_occurrence_counts')
    grouped = defaultdict(list)
    phases = Counter()
    block_totals = Counter()
    for row, (slot,request) in zip(rows, expected):
        label = f"a{slot['activation']:03d}_{slot['phase']}_{slot['request_ordinal']:04d}_{slot['method']}"
        checks.check(all(row[key] == value for key,value in slot.items()) and row['request_id'] == request['request_id']
            and row['source_id'] == request['source_id'] and row['valid_measurement'] is True and row['errors'] == []
            and row['physical_gpu_uuid'] == plan['devices']['A'] and row['checkpoint_id'] == checkpoints[slot['method']]
            and row['prompt_tokens'] == len(request['prompt_ids']) and Path(row['raw_path']).name == label+'.json',
            'measurement_schedule_validity', label)
        record = read(evaluation/'raw'/(label+'.json'))
        reference = references['warmup' if slot['phase'] == 'warmup' else 'panel'][request['request_id']]
        computed = raw_metrics(record, request, reference, checkpoints[slot['method']], label, checks)
        for key in (*COUNTS, *TIMES[:3], 'finish_reason'):
            checks.check(row[key] == computed[key], 'raw_to_measurement_exact', label + ':' + key)
        csv_row = lookups[slot['phase']][slot['activation'],slot['request_ordinal']]
        for key in (*COUNTS, *TIMES, 'finish_reason', 'method', 'repeat', 'group', 'activation', 'valid_measurement'):
            actual = computed.get(key, row.get(key))
            equal = close(csv_row[key], actual) if key in TIMES else str(actual) == csv_row[key]
            checks.check(equal, 'measurement_to_report_occurrence', label + ':' + key)
        phases[slot['phase']] += 1
        block_totals[slot['phase']] += computed['verification_calls']
        grouped[slot['phase'],slot['method'],request['request_id']].append((slot,computed))
    for key,values in grouped.items():
        expected_count = 3 if key[0] == 'scored' else 12
        checks.check(len(values) == expected_count and len({tuple(v[field] for field in (*COUNTS,'finish_reason'))
            for _,v in values}) == 1, 'repeat_consistent_counts_and_termination', str(key))
    status = read(evaluation/'STATUS.json')
    checks.check(all(status[key] == value for key,value in dict(status='completed',planned=15480,attempted=15480,
        returned=15480,completed_valid=15480,invalid=0,unknown=0,pending=None,unattempted=0,
        automatic_retry=False,resume_warmup_generations=0).items()), 'serving_completed_without_retry')
    summary = read(report/'SERVING_SUMMARY.json')
    per_request = {int(row['request_ordinal']):row for row in table(report/'PER_REQUEST.csv')}
    checks.check(len(per_request) == 1024, 'per_request_table_count')
    totals = {}
    for method in METHODS:
        reduced = []
        for request in panel:
            values = sorted(grouped['scored',method,request['request_id']], key=lambda pair:pair[0]['repeat'])
            one = {key:values[0][1][key] for key in (*COUNTS,'finish_reason')}
            one.update({key:sum(value[key] for _,value in values)/3 for key in TIMES})
            for key,value in one.items():
                reported = per_request[request['request_index']][method+'_'+key]
                checks.check(close(value,reported) if key != 'finish_reason' else value == reported,
                             'report_per_request_means_and_counts', f'{method}:{request["request_index"]}:{key}')
            reduced.append(one)
        result = {key:sum(row[key] for row in reduced) for key in (*COUNTS,*TIMES)}
        calls = result['verification_calls']
        result.update(native_accepted_per_call=result['native_accepted_draft_tokens']/calls,
            committed_per_call=result['committed_progress']/calls,
            stop_clipped_accepted_per_call=result['accepted_draft_tokens']/calls,
            adaflash_request_mean=sum(row['output_tokens']/row['verification_calls'] for row in reduced)/1024,
            zero_call_requests=sum(row['verification_calls']==0 for row in reduced))
        for key,value in result.items():
            checks.check(close(value,summary['totals'][method][key]), 'report_endpoint_totals', method+':'+key)
        result['termination_counts'] = dict(Counter(row['finish_reason'] for row in reduced))
        result['repeat_totals'] = {key:[sum(values[repeat][1][key] for (phase,arm,_),values in grouped.items()
            if phase == 'scored' and arm == method) for repeat in range(3)] for key in TIMES}
        for key,values in result['repeat_totals'].items():
            checks.check(all(close(a,b) for a,b in zip(values,summary['totals'][method]['repeat_totals'][key])),
                         'report_repeat_totals',method+':'+key)
        checks.check(result['termination_counts']==summary['totals'][method]['termination_counts'],'report_terminations',method)
        totals[method] = result
    activations = lines(evaluation/'ACTIVATIONS.jsonl')
    checks.check(len(activations)==60,'activation_count')
    for recorded,entry in zip(activations,schedule):
        publication=recorded['publication']; native=publication['native_status']; pub=native['publication']
        checks.check(all(recorded[key]==value for key,value in entry.items()) and recorded['resumed'] is False
            and recorded['weight_errors']==[], 'activation_schedule', str(entry['activation']))
        checks.check(publication['checkpoint_id']==checkpoints[entry['method']]
            and publication['checkpoint_structure_valid'] is True and native['status']=='passed'
            and native['poisoned'] is None and native['capture_pending'] is False
            and native['cache_tokens']==pub['cache_after_tokens']==0 and native['attention_backend']=='fa3'
            and native['block_size']==16 and pub['status']=='passed' and pub['checkpoint_path']==checkpoints[entry['method']]
            and all(pub[key] is True for key in ('helper_matches_current_layers','helper_norm_matches_current_layers','fused_enabled')),
            'publication_and_cache_refresh',str(entry['activation']))
    boundaries=lines(evaluation/'BOUNDARIES.jsonl')
    checks.check(len(boundaries)==61,'boundary_snapshot_count')
    for index,record in enumerate(boundaries):
        quiet=record['quiet']; resource=record['resources']; label=str(index)
        checks.check(quiet['status']=='passed' and quiet['transfers']==[] and quiet['training']==[]
            and quiet['foreign_gpu_processes']==[] and quiet['physical_gpu_uuid']==plan['devices']['A']
            and all(row['physical_gpu_uuid']==plan['devices']['A'] and row['pid'] in quiet['allowed_worker_pids']
                    for row in quiet['active']), 'quiet_two_card_snapshot', label)
        checks.check(resource['free_bytes'] >= plan['limits']['reserve_bytes']+resource['remaining_reserved_bytes']
            and resource['charged_bytes'] <= plan['limits']['new_allocated_bytes']
            and resource['elapsed_s'] < plan['limits']['elapsed_s']
            and resource['occupied_card_s'] < plan['limits']['occupied_card_s'], 'resource_boundary_limits', label)
    for method in METHODS:
        weight=read(evaluation/f'WEIGHTS_{method}.json'); receipt=weight['receipt']
        checks.check(weight['errors']==[] and receipt['status']=='passed' and receipt['all_equal'] is True
            and receipt['tensors']==receipt['source_tensor_count']==58 and receipt['native_tensor_count']==43
            and receipt['checkpoint_path']==checkpoints[method]
            and all(receipt[key] is True for key in ('helper_matches_current_layers','helper_norm_matches_current_layers','fused_enabled')),
            'loaded_weight_receipt',method)
    identity=read(evaluation/'EXPORTS_UNCHANGED.json')
    checks.check(set(identity)==set(METHODS) and all(row['bytes']>0 and len(row['sha256'])==64 for row in identity.values()),
                 'retained_export_unchanged_receipt')
    result=dict(status='passed' if not checks.failed else 'failed',verification_status='ANALYZED',
        scope='Independent retained-record CPU audit; no experiment rerun, model load, native work or network.',
        root=str(root),audit_script_sha256=hashlib.sha256(read_bytes(__file__)).hexdigest(),
        passed_checks=sum(checks.passed.values()),failed_checks=sum(checks.failed.values()),
        checks_passed_by_category=dict(checks.passed),checks_failed_by_category=dict(checks.failed),failure_examples=checks.examples,
        work=dict(canonical_generations=1024,canonical_verification_forwards=canonical_calls,
            scored_generations=phases['scored'],warmup_generations=phases['warmup'],activations=len(activations),
            scored_verification_forwards=block_totals['scored'],warmup_verification_forwards=block_totals['warmup']),
        endpoint_totals=totals,quiet_boundaries=dict(count=len(boundaries),
            min_free_bytes=min(row['resources']['free_bytes'] for row in boundaries),
            max_charged_bytes=max(row['resources']['charged_bytes'] for row in boundaries)),
        limits=['Frozen-F outputs are native speculative canonical references, not an independent target-only oracle.',
            'Quiet GPU/process/transfer checks are 61 boundary snapshots, not continuous hardware monitoring.',
            'Loaded-weight/export equality is supported by retained receipts; this audit does not load or reread remote checkpoints.',
            'Warmup canonical records are inherited declared references; no new warmup oracle was generated.',
            'Float tolerance 1e-12 relative/1e-10 absolute applies only to independent report reductions; raw mapping is exact.'],
        seconds=time.perf_counter()-start)
    output.mkdir(parents=True,exist_ok=True)
    (output/'RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    arguments=parser.parse_args()
    arguments.output.mkdir(parents=True,exist_ok=True)
    try:
        result=audit(arguments.root,arguments.output)
    finally:
        identities=dict(schema='pr75_serving_audit_consumed_inputs_v1',
            scope='SHA256 and byte lengths of every file consumed by this audit; raw traces remain at their recorded paths.',
            files=INPUT_IDENTITIES, file_count=len(INPUT_IDENTITIES),
            total_bytes=sum(row['bytes'] for row in INPUT_IDENTITIES.values()))
        (arguments.output/'INPUT_IDENTITIES.json').write_text(json.dumps(identities,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('status','passed_checks','failed_checks','work','seconds')}))
    raise SystemExit(0 if result['status']=='passed' else 1)
