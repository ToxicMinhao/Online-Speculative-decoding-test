"""CPU-only admission of exact E6 parents, unchanged training and fresh serving."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import sys
import time

import yaml

from experiments.continuation_repair_pilot.configuration import digest, validate_config
from experiments.frontier_preservation_pilot.point1_prepare import gpu_inventory, host_memory
from experiments.kplus_full_gsm8k.storage import compiler_snapshot
from experiments.ok_coding.storage import identity
from experiments.opencode_native_comparison.evaluation import check_reference
from .data import original_inputs, projected_rows, build_evaluation
from .history import ContinuationHistory
from .readout import choose_inputs
from .runtime import LIMITS, boundary, read, write_json
from .serving import PRIMARY, BASELINES, schedule, schedule_summary
from .storage import capacity

BASE_COMMIT = '7e607c6b232ea729bdf46f544de4760ae3c70579'
PILOT_EXECUTION_COMMIT = 'c6f86a65f59f103a7dfa948de6b6c59cbcca24af'


def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def inspect_parent(root, arm):
    """Authenticate own published E6 files; native tensor restoration is later."""
    root = Path(root).resolve()
    plan_path = root / 'sealed/PLAN.json'
    plan = read(plan_path)
    if Path(plan['root']).resolve() != root:
        raise ValueError('Parent plan names another run root: ' + arm)
    base = root / 'arms' / arm
    status = read(base / 'STATUS.json')
    if (status['status'], status['events_completed'], status['global_step'], status['presentations']) != (
            'completed', 6, 768, 1536):
        raise ValueError('Require each own complete E6 parent: ' + arm)
    recovery = base / 'trainer/events/event_006/training_state.pt'
    export = base / 'trainer/events/event_006/export'
    publication_path = base / 'events/event_006/PREDICTOR_PUBLICATION.json'
    if (Path(status['checkpoint']).resolve() != export
            or Path(status['recovery']).resolve() != recovery
            or Path(status['history_publication']).resolve() != publication_path):
        raise ValueError('E6 status does not identify its complete own artifacts: ' + arm)
    final = status['final_state_check']
    if (final['status'] != 'passed' or not final['export_exact'] or not final['live_scientific_state_exact']
            or (final['completed_event'], final['global_step'], final['presentations']) != (6, 768, 1536)
            or final['experiment_arm'] != arm):
        raise ValueError('Retained E6 exact-state publication did not pass: ' + arm)
    publication = read(publication_path)
    history = ContinuationHistory.from_publication(publication, arm, event=6)
    expected_version = 'P7' if arm == 'CURRENT' else 'J7'
    if history.version != expected_version:
        raise ValueError('Require the recorded next-event E6 publication: ' + arm)
    files = {name: identity(path) for name, path in dict(
        recovery=recovery, export=export / 'model.safetensors',
        predictor_publication=publication_path, plan=plan_path).items()}
    if status.get('checkpoint_identity', files['export']) != files['export']:
        raise ValueError('Parent export differs from its historical identity: ' + arm)
    result = dict(root=str(root), plan=str(plan_path), recovery=str(recovery), export=str(export),
        predictor_publication=str(publication_path), recovery_bytes=files['recovery']['bytes'],
        weight_bytes=files['export']['bytes'], checkpoint_identity=files['export'], files=files,
        parent_counters=[768, 1536, 6], next_predictor_version=history.version,
        checkpoint_predictor_version=publication['deployed_version'],
        history_transitions=[bucket['transition'] for bucket in history.buckets],
        history_rows=sum(len(bucket['rows']) for bucket in history.buckets),
        historical_final_state_check=final,
        verification_scope='Published metadata, file identities and complete own predictor history; native tensors checked during restoration')
    return result, plan, history


def checkpoint_layout(path):
    """Inspect frozen export tensor headers without materializing model tensors."""
    from safetensors import safe_open
    path = Path(path)
    config = read(path / 'config.json')
    names = ('hidden_size', 'intermediate_size', 'num_hidden_layers', 'num_attention_heads',
             'num_key_value_heads', 'vocab_size', 'head_dim', 'mask_token_id')
    with safe_open(path / 'model.safetensors', framework='pt', device='cpu') as stream:
        tensors = {key: dict(shape=stream.get_slice(key).get_shape(), dtype=stream.get_slice(key).get_dtype())
                   for key in stream.keys()}
    return dict(config={key: config.get(key) for key in names}, tensors=tensors)


def baseline_endpoints(inventory, draft):
    """Missing/incompatible optional baselines are disclosed, never retrained."""
    frozen_layout = checkpoint_layout(draft)
    endpoints = {'F': dict(checkpoint=str(draft), source='released DFlash',
                          identity=identity(Path(draft) / 'model.safetensors'))}
    availability = {'F': dict(status='available', **endpoints['F'])}
    for name in ('OSD', 'AREPO'):
        row = inventory[name]
        record = dict(row)
        if row.get('status') == 'unavailable':
            if not row.get('reason') or not row.get('source_report'):
                raise ValueError('Unavailable baseline requires its source and reason: ' + name)
            availability[name] = record
            continue
        path = Path(row['checkpoint'])
        if not row.get('source_report') or 'expected_identity' not in row:
            raise ValueError('Retained baseline requires its published weight identity and provenance: ' + name)
        if not (path / 'model.safetensors').is_file() or not (path / 'config.json').is_file():
            record.update(status='unavailable', reason='Recorded export/config is not retained at the resolved path')
        else:
            actual = identity(path / 'model.safetensors')
            record['actual_identity'] = actual
            if actual != row['expected_identity']:
                record.update(status='incompatible', reason='Retained weights differ from the published endpoint identity')
            elif checkpoint_layout(path) != frozen_layout:
                record.update(status='incompatible', reason='Export architecture or tensor header differs from the qualified draft')
            else:
                record.update(status='available', compatibility='Same qualified config fields and tensor key/shape/dtype headers')
                endpoints[name] = dict(checkpoint=str(path), source_report=row['source_report'], identity=actual)
        availability[name] = record
    return endpoints, availability


def validate_forecast(forecast):
    limits = dict(planning_elapsed_hours=LIMITS['elapsed_s'] / 3600,
                  planning_occupied_card_hours=LIMITS['occupied_card_s'] / 3600)
    for key, cap in limits.items():
        if not 0 < forecast[key] <= cap:
            raise RuntimeError('Forecast including contingency exceeds operational ceiling: ' + key)
    if (forecast['raw_elapsed_hours'] > forecast['planning_elapsed_hours']
            or forecast['raw_occupied_card_hours'] > forecast['planning_occupied_card_hours']):
        raise ValueError('Planning forecast cannot omit raw work')


def prepare(args):
    root = Path(args.output_root).resolve()
    if (root / 'sealed/PLAN.json').exists() or (root / 'CLOCK.json').exists():
        raise FileExistsError('Preserve the existing sealed confirmation and original clock')
    sealed = root / 'sealed'
    sealed.mkdir(parents=True, exist_ok=True)
    source_root = Path(args.source_root).resolve()
    source = read(args.source_manifest)
    if source['commit'] != args.commit or source.get('clean') is not True:
        raise ValueError('Require the clean published execution checkout')
    parents, parent_plans, histories = {}, {}, {}
    for arm, path in [('CURRENT', args.current_root), ('COMMON_SCORE', args.common_root)]:
        parents[arm], parent_plans[arm], histories[arm] = inspect_parent(path, arm)
    current, common = parent_plans['CURRENT'], parent_plans['COMMON_SCORE']
    if Path(common['reference_root']).resolve() != Path(args.current_root).resolve():
        raise ValueError('COMMON_SCORE must name the retained CURRENT parent as its pilot comparator')
    if current['shared_root'] != common['shared_root'] or histories['CURRENT'].p0_model != histories['COMMON_SCORE'].p0_model:
        raise ValueError('The two parents lost their shared E4/P0 ancestry')
    shared = ('target', 'draft', 'worker_python', 'training_python', 'serving', 'devices', 'canonical_provenance')
    if any(current[key] != common[key] for key in shared):
        raise ValueError('Parent model/runtime configurations differ')
    original = original_inputs(common['manifest'])
    if original_inputs(current['manifest']) != original:
        raise ValueError('Parents do not retain the same original 7424-input stream')
    if len(original['train_requests']) != 7424:
        raise ValueError('Require the complete original training horizon')
    old_config = Path(common['configs']['ADAPT']).read_text()
    validate_config(old_config, Path(current['configs']['ADAPT']).read_text())
    config = yaml.safe_load(old_config)
    config.update(run_id='adapt-common-score-confirmation', output_dir=str(root / 'trainer'))
    config_text = yaml.safe_dump(config, sort_keys=False)
    validate_config(config_text, old_config)
    (sealed / 'ADAPT.yaml').write_text(config_text)
    for key, name in [('discount_model', 'DISCOUNT_MODEL.json'), ('warmup_canonicals', 'WARMUP_CANONICALS.json')]:
        shutil.copyfile(common[key], sealed / name)
    if read(sealed / 'DISCOUNT_MODEL.json') != histories['CURRENT'].p0_model:
        raise ValueError('The historical P0 snapshot differs from retained own histories')
    source_data, exposure = read(args.source_receipt), read(args.exposure)
    recorded_paths = list(dict.fromkeys([*args.recorded_inputs,
        current['evaluation_inputs'], common['evaluation_inputs']]))
    recorded = [read(path) for path in recorded_paths]
    panel, selection = build_evaluation(
        projected_rows(args.projection, source_data['input_projection_identity']),
        load_tokenizer(common['target']), exposure['fingerprints'], original, recorded_inputs=recorded)
    warmup_refs = read(sealed / 'WARMUP_CANONICALS.json')
    for request in panel['warmup_requests']:
        reference = warmup_refs[request['request_id']]
        if set(reference) == {'AR', 'F'}:
            reference = reference['F']
        check_reference(request, reference, common['canonical_provenance'], method='F')
    write_json(sealed / 'EVALUATION_INPUTS.json', panel)
    write_json(sealed / 'SELECTION.json', dict(selection, historical_inventory=args.exposure,
        recorded_input_manifests=recorded_paths, inherited_coverage=exposure.get('coverage'),
        current_inventory=args.inventory, input_projection_identity=source_data['input_projection_identity']))
    write_json(sealed / 'DIAGNOSTIC_INPUTS.json', choose_inputs())
    endpoints, availability = baseline_endpoints(read(args.baseline_inventory), common['draft'])
    for arm in PRIMARY:
        final = root / 'arms' / arm / 'trainer/events/event_058'
        endpoints[arm] = dict(event=58, checkpoint=str(final / 'export'),
                             recovery=str(final / 'training_state.pt'))
    methods = [*PRIMARY, *(name for name in BASELINES if name in endpoints)]
    entries = schedule(panel['evaluation_requests'], methods)
    balance = schedule_summary(entries, methods)
    write_json(sealed / 'SERVING_SCHEDULE.json', entries)
    write_json(sealed / 'BASELINE_AVAILABILITY.json', availability)
    storage = capacity(original['train_requests'], max(row['recovery_bytes'] for row in parents.values()),
                       max(row['weight_bytes'] for row in parents.values()))
    if storage['peak_bytes'] > LIMITS['new_allocated_bytes']:
        raise RuntimeError('Peak artifact budget exceeds the 90 GB operational ceiling')
    forecast = read(args.forecast)
    validate_forecast(forecast)
    inventory = dict(gpus=gpu_inventory(), host=host_memory())
    if inventory['gpus']['processes']:
        raise RuntimeError('Existing GPU jobs prevent confirmation admission')
    inherited = (*shared, 'manifest', 'original_config', 'historical_records')
    plan = {key: deepcopy(common[key]) for key in inherited}
    plan.update(schema='adapt_common_score_confirmation_v1', root=str(root), arms=list(PRIMARY),
        base_commit=BASE_COMMIT, pilot_execution_commit=PILOT_EXECUTION_COMMIT,
        execution_commit=args.commit, source_root=str(source_root), source_manifest=args.source_manifest,
        parents=parents, parent_plans={arm: row['plan'] for arm, row in parents.items()},
        configs={'ADAPT': str(sealed / 'ADAPT.yaml')},
        discount_model=str(sealed / 'DISCOUNT_MODEL.json'),
        warmup_canonicals=str(sealed / 'WARMUP_CANONICALS.json'),
        diagnostic_inputs=str(sealed / 'DIAGNOSTIC_INPUTS.json'),
        evaluation_inputs=str(sealed / 'EVALUATION_INPUTS.json'),
        serving_schedule=str(sealed / 'SERVING_SCHEDULE.json'), serving_methods=methods,
        endpoints=endpoints, baseline_availability=availability,
        limits=deepcopy(LIMITS), storage=storage, compiler_baseline=compiler_snapshot(),
        initial_capacity=inventory, forecast=forecast, bootstrap_seed=20261202,
        events=list(range(7, 59)), inherited_counters_per_arm=[768, 1536, 6],
        final_counters_per_arm=[7424, 14848, 58],
        budgets=dict(physical_events=104, new_feedback=13312, teacher_preparation=13312,
            new_adam=13312, new_presentations=26624, readout_response_forwards_max=13312,
            startup_response_forwards=4, startup_response_backwards=4, qualification_adam=0,
            canonical_generations=1024, scored_generations=balance['scored_generations'],
            warmup_generations=balance['warmup_generations'], serving_activations=balance['activations']),
        practical_rule='unrounded observed request-time degradation<=+0.1% retains COMMON_SCORE',
        created_epoch=time.time())
    plan['binding'] = digest(plan)
    resource = boundary(plan)
    write_json(sealed / 'PLAN.json', plan)
    receipt = dict(status='passed', scope='CPU own-E6 metadata/history validation, input/configuration sealing and resource admission',
        parents=parents, historical_tensor_restoration='required in actual native startup; not executed by preparation',
        imports_without_fitting=True, draft_forwards=0, teacher_forwards=0, backwards=0, optimizer_steps=0,
        settings_unchanged=True, resources=resource, storage=storage, inventory=inventory,
        serving_schedule=balance, baseline_availability=availability)
    write_json(root / 'PREPARATION.json', receipt)
    # Existing launcher admission consumes this receipt. Its scope remains CPU
    # preparation; native own-state restoration is an execution-time requirement.
    write_json(root / 'QUALIFICATION.json', receipt)
    write_json(root / 'RUN.json', dict(status='prepared', execution_commit=args.commit,
        base_commit=BASE_COMMIT, binding=plan['binding'], parents=parents, resources=resource,
        forecast=forecast, history='Shared E4; own E5/E6; continue own feedback E7–E58 unchanged'))
    write_json(root / 'COMMANDS.json', dict(prepare=dict(command=[sys.executable, *sys.argv],
        cwd=str(Path.cwd()), status='completed')))
    return plan


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--output-root', '--root', dest='output_root', required=True)
    for name in ('current-root', 'common-root', 'source-root', 'source-manifest', 'commit',
                 'source-receipt', 'projection', 'exposure', 'inventory', 'baseline-inventory', 'forecast'):
        result.add_argument('--' + name, required=True)
    result.add_argument('--recorded-inputs', nargs='+', required=True)
    return result


if __name__ == '__main__':
    value = prepare(parser().parse_args())
    print(dict(status='prepared', binding=value['binding'], storage=value['storage'], forecast=value['forecast']), flush=True)
