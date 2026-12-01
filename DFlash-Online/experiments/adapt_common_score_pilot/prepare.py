"""Seal one common-score continuation and its retained CURRENT serving reference."""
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
from experiments.adapt_cumulative_pilot.predictor import CumulativePredictorHistory, cohort
from experiments.adapt_low_continuation_pilot.history import JointPredictorHistory
from .training import ARMS
from .runtime import LIMITS, boundary, read, write_json

BASE_COMMIT = 'c1bfede1ad749388c3da082ad052bc156e585be3'


def storage_budget(requests, state_bytes, weight_bytes):
    windows = [requests[(event-1)*128:event*128] for event in (5,6)]
    feature_peak = (max(sum(len(r['prompt_ids'])+2048 for r in rows) for rows in windows)
                    + max(len(r['prompt_ids'])+2049 for rows in windows for r in rows))*49164
    recovery_bound = state_bytes+200_000_000
    return dict(peak_bytes=2*recovery_bound+2*weight_bytes+feature_peak+5_000_000_000,
        feature_peak_bytes=feature_peak, complete_state_bound_bytes=recovery_bound,
        complete_state_copies=2, export_copies=2,
        source_compact_readout_cache_allowance_bytes=5_000_000_000,
        historical_parents_reused_in_place=True, transient_features_retired_after_labels=True)


def prepare(args):
    root = Path(args.root)
    if (root/'sealed/PLAN.json').exists() or (root/'CLOCK.json').exists():
        raise FileExistsError('Preserve the existing pilot plan and clock')
    sealed = root/'sealed'
    sealed.mkdir(parents=True, exist_ok=True)
    parent = read(args.parent_plan)
    shared = Path(parent['root'])/'arms/BOOTSTRAP'
    status = read(shared/'STATUS.json')
    if (status['status'], status['global_step'], status['presentations'], status['events_completed']) != ('completed',512,1024,4):
        raise ValueError('Require the complete retained PR70 shared E4 boundary')
    recovery = shared/'trainer/events/event_004/training_state.pt'
    export = shared/'trainer/events/event_004/export'
    publication_path = shared/'events/event_004/PREDICTOR_PUBLICATION.json'
    publication = read(publication_path)
    history = CumulativePredictorHistory.import_event4(publication)
    if history.p0_model != read(parent['discount_model']):
        raise ValueError('Inherited predictor scaler and P0 source disagree')
    reference = Path(args.reference_root)
    reference_plan = read(reference/'sealed/PLAN.json')
    if Path(reference_plan['shared_root']).resolve() != Path(parent['root']).resolve():
        raise ValueError('The serving reference must originate at the same shared E4 state')
    current = read(reference/'arms/CURRENT/STATUS.json')
    if (current['status'], current['events_completed'], current['global_step'], current['presentations']) != ('completed',6,768,1536):
        raise ValueError('Retained CURRENT must be a completed E6 endpoint')
    for path in (Path(current['checkpoint'])/'model.safetensors', Path(current['recovery'])):
        if not path.is_file():
            raise FileNotFoundError('Required retained CURRENT endpoint missing: ' + str(path))
    joint = JointPredictorHistory.from_dict(read(reference/'sealed/JOINT_INITIAL_HISTORY.json'))
    if joint.version != 'J5' or joint.model != read(reference/'sealed/J5.json') or joint.p0_model != history.p0_model:
        raise ValueError('COMMON_SCORE must import the exact causal PR73 J5 and original scaler')
    if [bucket['transition'] for bucket in joint.buckets] != ['D0', 'D4']:
        raise ValueError('Future historical labels cannot enter the candidate seed')
    shutil.copyfile(reference/'sealed/JOINT_INITIAL_HISTORY.json', sealed/'JOINT_INITIAL_HISTORY.json')
    shutil.copyfile(reference/'sealed/J5.json', sealed/'J5.json')
    # Importing preserves the existing P5/rows exactly and never calls the fitter.
    if history.model != publication['history']['model'] or history.buckets != publication['history']['buckets']:
        raise ValueError('The completed E4 publication changed during import')
    manifest = read(parent['manifest'])
    if len(manifest['train_requests']) < 768:
        raise ValueError('Original stream does not cover E6')
    panel = read(parent['evaluation_inputs'])
    if (len(panel['evaluation_requests']),len(panel['warmup_requests'])) != (128,2):
        raise ValueError('Require the unchanged 128-request panel and two warmups')
    for key, name in dict(discount_model='DISCOUNT_MODEL.json', evaluation_inputs='EVALUATION_INPUTS.json',
        canonicals='CANONICALS.json', warmup_canonicals='WARMUP_CANONICALS.json',
        diagnostic_inputs='DIAGNOSTIC_INPUTS.json').items():
        shutil.copyfile(parent[key], sealed/name)
    old_config = Path(parent['configs']['ADAPT']).read_text()
    config = yaml.safe_load(old_config)
    config.update(run_id='adapt-common-score', output_dir=str(root/'trainer'))
    config_text = yaml.safe_dump(config, sort_keys=False)
    validate_config(config_text,old_config)
    (sealed/'ADAPT.yaml').write_text(config_text)
    source = read(args.source_manifest)
    if source['commit'] != args.commit or not source['clean']:
        raise ValueError('Execution requires a clean published source checkout')
    inventory = dict(gpus=gpu_inventory(),host=host_memory())
    if inventory['gpus']['processes']:
        raise RuntimeError('Existing GPU jobs prevent admission')
    state_bytes = recovery.stat().st_size
    weight_bytes = (export/'model.safetensors').stat().st_size
    storage = storage_budget(manifest['train_requests'],state_bytes,weight_bytes)
    copied = ('manifest','target','draft','worker_python','training_python','serving',
              'devices','canonical_provenance','original_config','historical_records')
    plan = {key: deepcopy(parent[key]) for key in copied}
    plan.update(schema='adapt_common_score_pilot_v1',root=str(root),base_commit=BASE_COMMIT,
        execution_commit=args.commit,source_manifest=args.source_manifest,
        source_root=str(Path(__file__).resolve().parents[2]),parent_plan=args.parent_plan,
        parent_predictor_publication=str(publication_path),historical_root=parent['root'],shared_root=parent['root'],
        historical_report=str(reference/'report'),reference_root=str(reference),
        endpoints={'CURRENT':dict(event=6,checkpoint=current['checkpoint'],recovery=current['recovery']),
            'COMMON_SCORE':dict(event=6,checkpoint=str(root/'arms/COMMON_SCORE/trainer/events/event_006/export'),
                recovery=str(root/'arms/COMMON_SCORE/trainer/events/event_006/training_state.pt'))},
        parents={arm:dict(recovery=str(recovery),export=str(export),
            recovery_bytes=state_bytes,weight_bytes=weight_bytes) for arm in ARMS},
        joint_seed_history=str(sealed/'JOINT_INITIAL_HISTORY.json'),
        joint_seed_model=str(sealed/'J5.json'),
        configs={'ADAPT':str(sealed/'ADAPT.yaml')},discount_model=str(sealed/'DISCOUNT_MODEL.json'),
        diagnostic_inputs=str(sealed/'DIAGNOSTIC_INPUTS.json'),
        evaluation_inputs=str(sealed/'EVALUATION_INPUTS.json'),canonicals=str(sealed/'CANONICALS.json'),
        warmup_canonicals=str(sealed/'WARMUP_CANONICALS.json'),limits=LIMITS,storage=storage,
        compiler_baseline=compiler_snapshot(),initial_capacity=inventory,
        budgets=dict(physical_events=2,new_feedback=256,teacher_preparation=256,new_adam=256,new_presentations=512,
            readout_response_forwards_max=256,scored_generations=768,warmup_generations=24,
            serving_activations=12,qualification_adam=0,startup_response_forwards=2,startup_response_backwards=2),
        forecast=dict(raw_elapsed_hours=1.0,planning_elapsed_hours=1.5,
            basis='Measured PR73 candidate worker 36.3min plus approximately 15min fresh paired serving; allow implementation overhead'),
        created_epoch=time.time())
    plan['binding'] = digest(plan)
    write_json(sealed/'PLAN.json',plan)
    resource = boundary(plan)
    from .replay import run_replay
    replay = run_replay(reference, root/'cpu_replay')
    receipt = dict(cpu_replay=replay, status='passed',scope='CPU E4 import, unchanged inputs/configuration and resource admission',
        parent_counters=[512,1024,4],inherited_predictor='P5',cohort=cohort([r for b in history.buckets for r in b['rows']]),
        full_rows_unchanged=True,predictor_unchanged=True,e4_refits=0,
        joint_seed_cohort=cohort([r for b in joint.buckets for r in b['rows']]),
        joint_seed_exact=True,joint_seed_version='J5',old_snapshot_predictor='P0',
        draft_forwards=0,teacher_forwards=0,backwards=0,optimizer_steps=0,
        settings_unchanged=True,resources=resource,storage=storage,inventory=inventory)
    write_json(root/'PREPARATION.json',receipt)
    write_json(root/'QUALIFICATION.json',receipt)
    write_json(root/'COMMANDS.json',dict(prepare=dict(command=[sys.executable,*sys.argv],cwd=str(Path.cwd()),status='completed')))
    print(dict(status='prepared',storage=storage,resources=resource),flush=True)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','parent-plan','reference-root','source-manifest','commit'):
        parser.add_argument('--'+name,required=True)
    prepare(parser.parse_args())
