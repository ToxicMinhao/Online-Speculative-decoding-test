"""CPU-only sealing of own parents, untouched training order and a fresh panel."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import time

import yaml
from transformers import AutoTokenizer

from experiments.ok_coding.storage import identity
from experiments.kplus_full_gsm8k.storage import compiler_snapshot
from experiments.continuation_repair_pilot.configuration import digest, validate_config
from experiments.frontier_preservation_pilot.point1_prepare import gpu_inventory, host_memory
from .data import original_inputs, projected_rows, build_evaluation
from .readout import choose_inputs
from .runtime import ARMS, LIMITS, boundary, read, write_json
from .storage import capacity

BASE_COMMIT = 'c70620a438a52c86a539022b4bbc54eec4ea7eac'


def prepare(args):
    root = Path(args.root)
    if (root/'sealed/PLAN.json').exists() or (root/'CLOCK.json').exists():
        raise FileExistsError('Preserve the existing sealed confirmation')
    root.mkdir(parents=True, exist_ok=True)
    sealed = root/'sealed'
    sealed.mkdir(exist_ok=True)
    parent = read(args.parent_plan)
    parent_root = Path(parent['root'])
    original = original_inputs(parent['manifest'])
    source = read(args.source_manifest)
    if source['commit'] != args.commit or source.get('clean') is not True:
        raise ValueError('Require the clean published execution checkout')
    parents, configs = {}, {}
    for arm in ARMS:
        status = read(parent_root/'arms'/arm/'STATUS.json')
        if (status['status'],status['global_step'],status['presentations'],status['completed_event']) != (
                'completed',384,768,3):
            raise ValueError('Both original PR68 parents must be complete')
        recovery = parent_root/'arms'/arm/'trainer/training_state.pt'
        export = Path(status['checkpoint'])
        parents[arm] = dict(recovery=str(recovery), export=str(export),
            recovery_bytes=recovery.stat().st_size,
            weight_bytes=(export/'model.safetensors').stat().st_size,
            historical_export_identity=status['checkpoint_identity'])
        old = Path(parent['configs'][arm]).read_text()
        config = yaml.safe_load(old)
        config.update(run_id='tail-adapt-confirmation-'+arm.lower(),
                      output_dir=str(root/'arms'/arm/'trainer'))
        text = yaml.safe_dump(config,sort_keys=False)
        validate_config(text, old)
        path = sealed/(arm+'.yaml')
        path.write_text(text)
        configs[arm] = str(path)
    model = read(parent['discount_model'])
    if identity(parent['discount_model']) != parent['sealed_files'][parent['discount_model']]:
        raise ValueError('The retained PR68 fitted predictor changed')
    shutil.copyfile(parent['discount_model'], sealed/'DISCOUNT_MODEL.json')
    # Input projection contains only source requests; reference solutions and
    # generated lengths are never read by selection.
    source_data = read(args.source_receipt)
    exposure = read(args.exposure)
    recorded = [read(path) for path in args.recorded_inputs]
    tokenizer = AutoTokenizer.from_pretrained(parent['target'], local_files_only=True)
    panel, selection = build_evaluation(
        projected_rows(args.projection, source_data['input_projection_identity']),
        tokenizer, exposure['fingerprints'], original, recorded_inputs=recorded)
    write_json(sealed/'EVALUATION_INPUTS.json', panel)
    write_json(sealed/'SELECTION.json', dict(selection,
        historical_inventory=args.exposure, recorded_input_manifests=args.recorded_inputs,
        inherited_coverage=exposure.get('coverage'), current_inventory=args.inventory))
    write_json(sealed/'DIAGNOSTIC_INPUTS.json', choose_inputs())
    storage = capacity(original['train_requests'], max(v['recovery_bytes'] for v in parents.values()),
                       max(v['weight_bytes'] for v in parents.values()))
    if storage['peak_bytes'] > LIMITS['new_allocated_bytes']:
        raise RuntimeError('Peak planned artifacts exceed90GB: '+repr(storage))
    forecast = read(args.forecast)
    if (1.5*forecast['forecast_s']['raw_elapsed'] > LIMITS['elapsed_s']
            or 1.5*forecast['forecast_s']['raw_occupied_card'] > LIMITS['occupied_card_s']):
        raise RuntimeError('Unchanged forecast and contingency exceed confirmation time limits')
    inventory = dict(gpus=gpu_inventory(), host=host_memory())
    if inventory['gpus']['processes']:
        raise RuntimeError('Other GPU jobs prevent confirmation admission')
    inherited = ('manifest','target','draft','worker_python','training_python','serving',
                 'devices','model_identities','canonical_provenance','warmup_canonicals','original_config')
    plan = {key:deepcopy(parent[key]) for key in inherited}
    plan.update(schema='tail_adapt_long_confirmation_v1', root=str(root), arms=list(ARMS),
        base_commit=BASE_COMMIT, execution_commit=args.commit,
        source_root=str(Path(__file__).resolve().parents[2]), source_manifest=args.source_manifest,
        parent_plan=args.parent_plan, parents=parents, configs=configs,
        discount_model=str(sealed/'DISCOUNT_MODEL.json'),
        discount_model_identity=identity(sealed/'DISCOUNT_MODEL.json'),
        evaluation_inputs=str(sealed/'EVALUATION_INPUTS.json'),
        diagnostic_inputs=str(sealed/'DIAGNOSTIC_INPUTS.json'),
        storage=storage, compiler_baseline=compiler_snapshot(), limits=LIMITS,
        forecast=forecast, initial_capacity=inventory, bootstrap_seed=20261128,
        budgets=dict(new_feedback=14080,new_adam=14080,new_presentations=28160,
            loader_adam=2,loader_presentations=4,diagnostic_response_forwards_max=256,
            canonical_generations=1024,scored_generations=6144,warmup_generations=48,activations=24),
        final_counters_per_arm=[7424,14848,58], inherited_counters_per_arm=[384,768,3],
        practical_rule='unrounded observed request-time degradation<=+0.1% selects ADAPT',
        created_epoch=time.time())
    plan['binding'] = digest(plan)
    resource = boundary(plan)
    write_json(sealed/'PLAN.json', plan)
    write_json(root/'RUN.json', dict(status='prepared', execution_commit=args.commit,
        base_commit=BASE_COMMIT, binding=plan['binding'], parents=parents, resources=resource,
        forecast=plan['forecast'], continuation_history='two common events, PR68 method-specific event3 on shared feedback,55own-feedback newevents',
        commands=dict(run=f'python -m experiments.tail_adapt_confirmation.launch --plan {sealed}/PLAN.json',
            resume=f'python -m experiments.tail_adapt_confirmation.launch --plan {sealed}/PLAN.json --resume',
            report=f'python -m experiments.tail_adapt_confirmation.report --plan {sealed}/PLAN.json')))
    print(dict(status='prepared',binding=plan['binding'],resources=resource),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','parent-plan','source-manifest','commit','source-receipt','projection',
                 'exposure','inventory','forecast'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--recorded-inputs', nargs='+', required=True)
    prepare(parser.parse_args())
