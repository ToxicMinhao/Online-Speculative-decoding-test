"""Bind the retained CONTROL parent, freeze historical discounts and select event 3."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time
import yaml

from experiments.ok_coding.storage import identity
from experiments.opencode_native_comparison.contract import validate_manifest
from experiments.continuation_repair_pilot.configuration import digest, validate_config
from experiments.frontier_preservation_pilot.point1_prepare import gpu_inventory, host_memory
from experiments.frontier_preservation_pilot.point3_prepare import CONTROL_RECOVERY, CONTROL_EXPORT
from experiments.frontier_preservation_pilot.prepare import INPUT_IDENTITY
from experiments.frontier_preservation_pilot.qualify import verify_source
from online_feedback.storage import write_json
from .discount import fit_from_records
from .resources import ARMS, RESERVE

BASE_COMMIT='e8bd6a434f25d3e5464891903972fd720f1947c9'


def select_inputs(manifest):
    validate_manifest(manifest)
    feedback = deepcopy(manifest['train_requests'][256:384])
    if [r['request_index'] for r in feedback] != list(range(256,384)):
        raise ValueError('Require original stream entries256..383')
    return feedback, dict(evaluation_requests=manifest['evaluation_requests'][:128],
                         warmup_requests=manifest['warmup_requests'])


def prepare(args):
    root=Path(args.root)
    root.mkdir(parents=True,exist_ok=False)
    sealed=root/'sealed';sealed.mkdir()
    bound={}
    def bind(path, expected=None):
        value=identity(path)
        if expected is not None and value != expected:
            raise ValueError('Retained artifact identity changed: '+str(path))
        bound[str(path)]=value
        return value
    def read(path):
        bind(path)
        return json.loads(Path(path).read_text())
    production=read(args.parent_plan)
    pilot=read(args.pilot_plan)
    status_path=Path(production['root'])/'arms/CONTROL/STATUS.json'
    status=read(status_path)
    if status['status']!='completed' or [status['global_step'],status['presentations'],status['completed_event']] != [256,512,2]:
        raise ValueError('The common parent must be the complete PR60 CONTROL event2')
    bind(status['recovery'],CONTROL_RECOVERY)
    bind(Path(status['checkpoint'])/'model.safetensors',CONTROL_EXPORT)
    bind(production['manifest'],INPUT_IDENTITY)
    manifest=json.loads(Path(production['manifest']).read_text())
    feedback,evaluation=select_inputs(manifest)
    write_json(sealed/'FEEDBACK_INPUTS.json',feedback)
    write_json(sealed/'EVALUATION_INPUTS.json',evaluation)
    for name in ('FEEDBACK_INPUTS.json','EVALUATION_INPUTS.json'):bind(sealed/name)
    parent_config=Path(production['configs']['CONTROL'])
    parent_text=parent_config.read_text();bind(parent_config)
    original=Path(production['original_config']);bind(original)
    configs={}
    for arm in ARMS:
        config=yaml.safe_load(parent_text)
        config.update(run_id='adaptive-continuation-'+arm.lower(),output_dir=str(root/'arms'/arm/'trainer'))
        text=yaml.safe_dump(config,sort_keys=False)
        validate_config(text,parent_text)
        path=sealed/(arm+'.yaml');path.write_text(text);bind(path);configs[arm]=str(path)
    for field in ('canonicals','warmup_canonicals'):
        expected=pilot['sealed_files'].get(pilot[field])
        bind(pilot[field],expected)
    # The full-data fit precedes collection, readouts and any new transition labels.
    model=fit_from_records(args.historical_records)
    model['source_revision']=BASE_COMMIT
    write_json(sealed/'DISCOUNT_MODEL.json',model);bind(sealed/'DISCOUNT_MODEL.json')
    feature_bound=sum(len(r['prompt_ids'])+2048 for r in feedback)*49164
    overlap=max(len(r['prompt_ids'])+2049 for r in feedback)*49164
    collection_bound=feature_bound+overlap+2_000_000_000
    free=shutil.disk_usage(root).free
    resources=dict(free_bytes=free,reserve_bytes=RESERVE,collection_peak_additional_bytes=collection_bound,
        host=host_memory(),gpus=gpu_inventory(),
        full_worst_case_additional_bytes=feature_bound+3*(CONTROL_RECOVERY['bytes']+CONTROL_EXPORT['bytes'])+4_000_000_000,
        staged_admission='Collect once, then admit all remaining work using actual immutable pool allocation; stop if reserve cannot be preserved')
    if free-collection_bound<RESERVE or resources['gpus']['processes']:
        raise RuntimeError('Collection storage or GPU admission failed')
    source=json.loads(Path(args.source_manifest).read_text())
    if source['commit']!=args.commit or source.get('clean') is not True:
        raise ValueError('Require clean published execution source')
    inherited=('manifest','target','draft','worker_python','training_python','serving','devices','model_identities')
    plan={key:deepcopy(production[key]) for key in inherited}
    plan.update(schema='adaptive_continuation_pilot_v1',arms=list(ARMS),root=str(root),
        base_commit=BASE_COMMIT,execution_commit=args.commit,source_root=str(Path(__file__).resolve().parents[2]),
        source_manifest=args.source_manifest,source_identity=identity(args.source_manifest),
        parent_plan=args.parent_plan,parent_status=str(status_path),parent_status_identity=bound[str(status_path)],
        parent_recovery=status['recovery'],parent_recovery_identity=CONTROL_RECOVERY,
        parent_export=status['checkpoint'],parent_export_identity=CONTROL_EXPORT,
        parent_config=str(parent_config),original_config=str(original),configs=configs,
        feedback_inputs=str(sealed/'FEEDBACK_INPUTS.json'),evaluation_inputs=str(sealed/'EVALUATION_INPUTS.json'),
        feature_manifest=str(root/'shared/FEATURE_IDENTITIES.json'),
        diagnostic_bindings=str(root/'mechanism/BINDINGS.json'),
        discount_model=str(sealed/'DISCOUNT_MODEL.json'),historical_records=args.historical_records,
        canonicals=pilot['canonicals'],warmup_canonicals=pilot['warmup_canonicals'],
        canonical_provenance=pilot['canonical_provenance'],
        qualification_result=str(root/'qualification/RESULT.json'),sealed_files=bound,
        production_admitted=True,resource_admission=resources,reserve_bytes=RESERVE,
        training_gpu=production['devices']['B'],serving_gpu=production['devices']['A'],
        budgets=dict(feedback_generations=128,teacher_preparations=128,training_presentations=768,
            training_adam=384,qualification_adam=3,qualification_presentations=6,
            readout_response_forwards_max=512,scored_generations=1152,warmup_generations=36,activations=18),
        bootstrap_seed=20261128,created_epoch=time.time(),
        forecast=dict(gpu_wall_s=[3600,7200],scope='Execution after implementation and CPU checks',
                      source='PR65 one-event and serving measurements; update once actual shared feedback is prepared'),
        operational_timeout_s=12*3600)
    plan['binding']=digest(plan)
    verify_source(plan)
    write_json(sealed/'PLAN.json',plan)
    write_json(root/'RUN.json',dict(status='prepared',execution_commit=args.commit,base_commit=BASE_COMMIT,
        parent=plan['parent_export'],plan=str(sealed/'PLAN.json'),binding=plan['binding'],resources=resources,
        command='python -m experiments.adaptive_continuation_pilot.launch --plan '+str(sealed/'PLAN.json'),
        new_data_scope='New to parent and historical fitting transition; not globally unused project data'))
    print(json.dumps(dict(status='prepared',binding=plan['binding'],constant=model['constant'],resources=resources)))
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','parent-plan','pilot-plan','historical-records','source-manifest','commit'):
        parser.add_argument('--'+name,required=True)
    prepare(parser.parse_args())
