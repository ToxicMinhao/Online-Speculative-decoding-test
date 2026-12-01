"""Seal the inherited stream, predictor and small pilot without new generation."""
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
from .predictor import load_historical_bucket
from .readout import choose_inputs
from .runtime import LIMITS, boundary, read, write_json

BASE_COMMIT = '45ea401b7ebe65c0e80b0de1634be4cdb280ba5b'


def prepare(args):
    root = Path(args.root)
    if (root / 'sealed/PLAN.json').exists() or (root / 'CLOCK.json').exists():
        raise FileExistsError('Preserve the existing pilot plan and clock')
    sealed = root / 'sealed'
    sealed.mkdir(parents=True, exist_ok=True)
    parent = read(args.parent_plan)
    parent_base = Path(parent['root']) / 'arms/ADAPT'
    status = read(parent_base / 'STATUS.json')
    if (status['status'], status['global_step'], status['presentations'], status['completed_event']) != ('completed', 384, 768, 3):
        raise ValueError('Require the complete retained ADAPT event-three parent')
    recovery = parent_base / 'trainer/training_state.pt'
    export = Path(status['checkpoint'])
    state_bytes = recovery.stat().st_size
    weight_bytes = (export / 'model.safetensors').stat().st_size
    manifest = read(parent['manifest'])
    if len(manifest['train_requests']) < 896:
        raise ValueError('Original training manifest does not cover event seven')
    panel = read(parent['evaluation_inputs'])
    if (len(panel['evaluation_requests']), len(panel['warmup_requests'])) != (128, 2):
        raise ValueError('Require the unchanged development panel and warmups')
    for key, name in dict(discount_model='DISCOUNT_MODEL.json', evaluation_inputs='EVALUATION_INPUTS.json',
                          canonicals='CANONICALS.json', warmup_canonicals='WARMUP_CANONICALS.json').items():
        destination = sealed / name
        shutil.copyfile(parent[key], destination)
    old_config = Path(parent['configs']['ADAPT']).read_text()
    config = yaml.safe_load(old_config)
    config.update(run_id='adapt-online-refresh', output_dir=str(root / 'trainer'))
    text = yaml.safe_dump(config, sort_keys=False)
    validate_config(text, old_config)
    (sealed / 'ADAPT.yaml').write_text(text)
    write_json(sealed / 'DIAGNOSTIC_INPUTS.json', choose_inputs())
    requests = manifest['train_requests']
    window_tokens = [sum(len(r['prompt_ids']) + 2048 for r in requests[e*128:(e+1)*128]) for e in range(3, 7)]
    feature_peak = (max(window_tokens) + max(len(r['prompt_ids']) + 2049 for r in requests[384:896])) * 49164
    # Shared4 + FROZEN7 + ONLINE-current + ONLINE atomic successor. Old own
    # states retire only after the successor and its predictor labels commit.
    recovery_bound = state_bytes + 200_000_000
    peak = 4 * recovery_bound + 4 * weight_bytes + feature_peak + 5_000_000_000
    storage = dict(peak_bytes=peak, feature_peak_bytes=feature_peak,
        complete_state_bound_bytes=recovery_bound, complete_state_copies=4, export_copies=4,
        source_compact_readout_cache_allowance_bytes=5_000_000_000,
        historical_parents_reused_in_place=True, transient_features_retired_after_labels=True)
    inventory = dict(gpus=gpu_inventory(), host=host_memory())
    if inventory['gpus']['processes']:
        raise RuntimeError('Existing GPU jobs prevent pilot admission')
    source = read(args.source_manifest)
    if source['commit'] != args.commit or not source['clean']:
        raise ValueError('Execution source must be a clean published checkout')
    copied = ('manifest', 'target', 'draft', 'worker_python', 'training_python', 'serving',
              'devices', 'canonical_provenance', 'original_config', 'historical_records')
    plan = {key: deepcopy(parent[key]) for key in copied}
    plan.update(schema='adapt_online_refresh_pilot_v1', root=str(root),
        base_commit=BASE_COMMIT, execution_commit=args.commit, source_manifest=args.source_manifest,
        source_root=str(Path(__file__).resolve().parents[2]), parent_plan=args.parent_plan,
        configs={'ADAPT': str(sealed / 'ADAPT.yaml')},
        parents={'ADAPT': dict(recovery=str(recovery), export=str(export), recovery_bytes=state_bytes, weight_bytes=weight_bytes)},
        discount_model=str(sealed / 'DISCOUNT_MODEL.json'),
        diagnostic_inputs=str(sealed / 'DIAGNOSTIC_INPUTS.json'),
        evaluation_inputs=str(sealed / 'EVALUATION_INPUTS.json'),
        canonicals=str(sealed / 'CANONICALS.json'), warmup_canonicals=str(sealed / 'WARMUP_CANONICALS.json'),
        limits=LIMITS, storage=storage, compiler_baseline=compiler_snapshot(), initial_capacity=inventory,
        budgets=dict(physical_events=7, new_feedback=896, new_adam=896, new_presentations=1792,
            readout_response_forwards_max=512, scored_generations=768, warmup_generations=24,
            serving_activations=12, qualification_adam=0),
        forecast=dict(raw_elapsed_hours=3., planning_elapsed_hours=4.5, basis='PR69 observed own-feedback event durations plus expanded readouts and128-request evaluation'),
        created_epoch=time.time())
    plan['binding'] = digest(plan)
    write_json(sealed / 'PLAN.json', plan)
    resource = boundary(plan)
    # Real historical-cohort compatibility uses the inherited fixed scaler.
    bucket = load_historical_bucket(parent['historical_records'])
    write_json(sealed / 'D0.json', bucket)
    # Dedicated CPU qualification CLI handles fit comparison before model work.
    write_json(root / 'PREPARATION.json', dict(status='passed', resources=resource,
        parent_counters=[384, 768, 3], storage=storage, inventory=inventory,
        historical_cohort=bucket['cohort'],
        historical_rows=len(bucket['rows']), settings_unchanged=True))
    write_json(root / 'COMMANDS.json', dict(prepare=dict(command=[sys.executable, *sys.argv], cwd=str(Path.cwd()), status='completed')))
    print(dict(status='prepared', storage=storage, resources=resource), flush=True)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'parent-plan', 'source-manifest', 'commit'):
        parser.add_argument('--' + name, required=True)
    prepare(parser.parse_args())
