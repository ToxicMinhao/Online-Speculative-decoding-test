"""One shared-feedback event from the complete PR60 CONTROL event-two state.

The inherited sampler, response loss reduction and Adam update remain native.
Only the explicitly installed continuation scorer differs between the three arms.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
import time
import traceback

import torch

from experiments.continuation_repair_pilot.configuration import validate_config
from experiments.continuation_repair_pilot.native import WarmContinuationTrainer, compare_schedule
from experiments.frontier_preservation_pilot import allocation_training as parent_native
from experiments.frontier_preservation_pilot.fork import (
    FORK_CONTRACT_KEY, OLD_CONTRACT_KEY, PARENT_BINDING, scientific_state,
)
from experiments.full_k_gsm8k import training as native
from experiments.ok_coding.storage import identity
from experiments.ok_coding.training import _export_equal
from experiments.opencode_native_comparison.configuration import historical_view
from experiments.repair_conditional_kl_pilot import training as pair_training
from online_feedback.kplus import install_kplus
from online_feedback.prefix_allocation import install_prefix_allocation
from online_feedback.repair_conditional_kl import install_repair_conditional_kl
from online_feedback.rng import preserve_rng
from online_feedback.storage import write_json
from online_feedback.training import SpecForgeEventTrainer

ARMS = ('TAIL', 'CONST', 'ADAPT')
SCHEMA = 'adaptive_continuation_event3_v1'


def read(path):
    return json.loads(Path(path).read_text())


def experiment_contract(arm, plan):
    if arm not in ARMS:
        raise ValueError('Require a declared TAIL, CONST or ADAPT arm')
    return dict(name=SCHEMA, arm=arm, binding=plan['binding'],
        parent_binding=read(plan['parent_plan'])['binding'],
        parent_identity=plan['parent_recovery_identity'],
        parent_counters=[256, 512, 2], final_counters=[384, 768, 3],
        event_id='event_003', additional_presentations=256, additional_adam_steps=128,
        inherited_horizon=7424, objective='native_C_Kplus_PAIR',
        continuation_score=arm, discount_model_identity=identity(plan['discount_model']),
        shared_feedback='original_training_stream_256_383',
        reset_optimizer=False, reset_seed=False, rewrite_parent_history=False,
        schedule='native_shuffle_and_anchor_draws_checked_against_TAIL')


def parent_context(trainer, state):
    """Validate CONTROL2 under its original contract before declaring event three."""
    return SimpleNamespace(config_text=trainer.parent_config_text,
        contract=trainer.parent_algorithm_contract,
        parent_validation=dict(parent_history_digest=parent_native.history_digest(state['events'][:1])),
        fork_arm='CONTROL', fork_binding=trainer.parent_plan['binding'],
        original_config_text=trainer.original_config_text,
        backend=trainer.backend, expected_cuda_rng_states=1)


def validate_event(event, trainer, *, completed=False):
    if (event.get('method') != trainer.arm or event.get('dataset') != 'OpenCodeInstruct'
            or event.get(SCHEMA) != trainer.contract[SCHEMA]):
        raise ValueError('Adaptive event lost its own arm or continuation identity')
    result = native.validate_event_receipt(event, arm='K', event_number=3,
        require_completed=completed)
    if trainer.retained_event is not None:
        compare_schedule(event['records'], trainer.retained_event['records'])
    for row in event['records']:
        observation = row['response_observation']
        if (observation['record_id'] != row['record_id']
                or observation['sampled_anchors'] != row['sampled_anchors']
                or 'repair_pair_auxiliary' not in observation['ratio_metrics']
                or 'continuation_repair' not in observation):
            raise ValueError('Missing original-forward PAIR, continuation or anchor evidence')
        pair_training.validate_allocation_observation(observation)
        values = [observation['loss'], *observation['sum_metrics'].values(),
                  *observation['continuation_repair'].values()]
        values.extend(x for pair in observation['ratio_metrics'].values() for x in pair)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError('Nonfinite event-three observation')
    return dict(result, method=trainer.arm, same_shared_pool=True,
                schedule_checked=trainer.retained_event is not None)


def validate_boundary(state, trainer):
    if (state['config_text'] != trainer.config_text or state['algorithm_contract'] != trainer.contract
            or (state['global_step'], state['presentations'], len(state['events'])) != (384, 768, 3)
            or parent_native.history_digest(state['events'][:2]) != trainer.parent_history_digest):
        raise ValueError('Event-three endpoint or immutable CONTROL parent history changed')
    validate_event(state['events'][2], trainer)
    # Reuse the unchanged tensor/Adam/RNG validator on a temporary validation view.
    # Saved parent events and the actual arm/checkpoint metadata are never relabelled.
    contract = deepcopy(trainer.parent_algorithm_contract)
    del contract[FORK_CONTRACT_KEY]
    del contract[OLD_CONTRACT_KEY]
    contract[native.CONTRACT_KEY] = native.experiment_contract('K', trainer.binding)
    config = historical_view(trainer.config_text)
    checked = native.validate_snapshot(dict(state, algorithm_contract=contract, config_text=config),
        arm='K', binding=trainer.binding, config_text=config,
        original_config_text=historical_view(trainer.original_config_text), completed_event=3,
        expected_contract=contract, expected_recipe=trainer.backend.optimizer.recipe,
        expected_cuda_rng_states=1)
    return dict(checked, method=trainer.arm, immutable_parent_history=True)


class AdaptiveTrainer(WarmContinuationTrainer):
    def __init__(self, plan, arm, output, *, qualification_only=False, adam_ledger=None):
        from .resources import verify_sealed_inputs
        verify_sealed_inputs(plan)
        self.plan, self.arm, self.binding = plan, arm, plan['binding']
        self.parent_plan = read(plan['parent_plan'])
        self.parent_config_text = Path(plan['parent_config']).read_text()
        self.original_config_text = Path(plan['original_config']).read_text()
        self.parent_recovery = Path(plan['parent_recovery'])
        self.qualification_only, self.adam_ledger = qualification_only, adam_ledger
        self.completed_event, self.expected_cuda_rng_states = 2, 1
        self.retained_event = None
        if not qualification_only and arm != 'TAIL':
            self.retained_event = read(Path(plan['root'])/'arms/TAIL/trainer/events/event_003/RESULT.json')
            if self.retained_event['status'] != 'completed':
                raise ValueError('Candidate training requires the completed TAIL schedule')
        self.response_records, self.window_records, self.work, self._work_handles = [], [], {}, []
        SpecForgeEventTrainer.__init__(self, plan['configs'][arm], output,
            resume_state=self.parent_recovery, objective='osd_first_error',
            reduction='response_mean', ranking_lambda=0.)
        # Construction/restoration above authenticates original CONTROL2 first.
        self.contract[SCHEMA] = experiment_contract(arm, plan)
        from online_feedback.adaptive_continuation import install_adaptive_continuation
        install_adaptive_continuation(self.bundle.model, arm, read(plan['discount_model']))
        self._install_counted_step()
        self._install_counted_backward()
        write_json(self.output_root/'CONTINUATION_BINDING.json', self.contract[SCHEMA])

    def _validate_config(self):
        SpecForgeEventTrainer._validate_config(self)
        validate_config(self.config_text, self.parent_config_text)

    def _build_runtime(self):
        import rich.style  # Same qualified pre-seed initialization as the parent.
        SpecForgeEventTrainer._build_runtime(self)
        install_kplus(self.bundle.model)
        install_prefix_allocation(self.bundle.model, relative_cap=.25)
        install_repair_conditional_kl(self.bundle.model, enabled=True)
        self.contract[OLD_CONTRACT_KEY] = pair_training.experiment_contract('PAIR', PARENT_BINDING, 1)
        self.contract[FORK_CONTRACT_KEY] = parent_native.production_contract('CONTROL', self.parent_plan['binding'])
        self.parent_algorithm_contract = deepcopy(self.contract)
        self._install_observations()

    def _restore(self, path, receipt_name='PARENT_RESTORATION.json'):
        if identity(path) != self.plan['parent_recovery_identity']:
            raise ValueError('The complete CONTROL2 recovery differs from its sealed identity')
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        checked = parent_native.validate_boundary(state, trainer=parent_context(self, state))
        if (state['global_step'], state['presentations'], len(state['events'])) != (256, 512, 2):
            raise ValueError('Require CONTROL2 warm Adam, counters and two-event history')
        _export_equal(state, self.plan['parent_export'])
        pair_training.PilotTrainer._load_state(self, state)
        mismatch = native.differences(scientific_state(native.live_state(self)), scientific_state(state))
        if mismatch or self.core.accumulation_remainder:
            raise ValueError('Exact CONTROL2 restoration failed: ' + repr(mismatch[:8]))
        if any(p.grad is not None for p in self.bundle.draft_model.parameters()):
            raise ValueError('Restored parent has nonempty gradients')
        self.parent_history_digest = parent_native.history_digest(state['events'])
        self.parent_validation = dict(checked, parent_history_digest=self.parent_history_digest)
        write_json(self.output_root/receipt_name, dict(status='passed',
            exact_weights_optimizer_rng_counters_history=True, export_exact=True,
            parent_identity=self.plan['parent_recovery_identity'], counters=[256, 512, 2]))

    def _prepare_event(self, event_id, feature_paths, passes):
        if (self.qualification_only or event_id != 'event_003' or passes != 2
                or len(feature_paths) != 128
                or (self.global_step, self.presentations, len(self.events)) != (256, 512, 2)):
            raise ValueError('Only one complete event-three continuation is authorized')
        self._active_event = event_id
        self.response_records.clear(); self.window_records.clear(); self.work.clear()
        features = SpecForgeEventTrainer._prepare_event(self, event_id, feature_paths, passes)
        previous = {r['record_id'] for event in self.events for r in event['features']}
        if previous.intersection(r['record_id'] for r in features):
            raise ValueError('Event-three feedback overlaps the parent history')
        return features

    def _checkpoint_state(self, event):
        event.update(method=self.arm, dataset='OpenCodeInstruct', **{SCHEMA: self.contract[SCHEMA]})
        validate_event(event, self)
        state = SpecForgeEventTrainer._checkpoint_state(self, event)
        validate_boundary(state, self)
        return state

    def train_event(self, event_id, feature_paths, passes=2):
        result = SpecForgeEventTrainer.train_event(self, event_id, feature_paths, passes,
            presentation_schedule=self.retained_event)
        validate_event(result, self, completed=True)
        self.completed_event = 3
        return result

    def verify_boundary(self, export_path):
        with preserve_rng():
            state = torch.load(self.latest, map_location='cpu', weights_only=False, mmap=True)
            checked = validate_boundary(state, self)
            _export_equal(state, export_path)
            return dict(checked, live=native.verify_live(self, state), export_exact=True)


def shared_features(plan):
    if read(Path(plan['root'])/'shared/STATUS.json')['status'] != 'completed':
        raise ValueError('Require the completed common-parent feedback buffer')
    rows = read(plan['feature_manifest'])
    if len(rows) != 128 or [row['source_index'] for row in rows] != list(range(256, 384)):
        raise ValueError('Shared feedback is not the sealed next128 source requests')
    for row in rows:
        if identity(row['path']) != row['identity']:
            raise ValueError('Shared prepared feedback bytes changed')
    return rows


def collect_feedback(plan):
    from experiments.full_k_gsm8k.campaign import online_record_check
    from experiments.kplus_full_gsm8k.storage import retire_redundant_features
    from experiments.repair_conditional_kl_pilot.campaign import create_backend, check_publication
    from experiments.repair_conditional_kl_pilot.resources import Ledger
    from online_feedback.controller import OnlineController
    from .resources import boundary

    root = Path(plan['root']); output = root/'shared'; output.mkdir(parents=True, exist_ok=False)
    requests = read(plan['feedback_inputs'])
    if isinstance(requests, dict):
        requests = requests['requests']
    if len(requests) != 128 or [r['request_index'] for r in requests] != list(range(256, 384)):
        raise ValueError('Only original training-stream entries256:384 are authorized')
    ledger = Ledger(output/'WORK.json'); backend = None; features = []
    status = dict(status='running', completed=0, source_indices=list(range(256, 384)))
    started = time.perf_counter()
    write_json(output/'STATUS.json', status)
    try:
        boundary(plan)
        backend = create_backend(plan, output/'native', card='A')
        status['loading_s'] = backend.loading_s
        status['publication'] = check_publication(backend, plan['parent_export'], output/'PARENT_PUBLICATION.json')
        controller = OnlineController(backend, None, output/'loop', buffer_capacity=128)
        generate = backend.generate
        backend.generate = lambda *a, **k: ledger.call({'feedback_generation': 1}, 'shared_feedback', generate, *a, **k)
        for ordinal, request in enumerate(requests):
            boundary(plan)
            record = controller.serve(request['prompt_ids'], request_id=request['request_id'],
                session_id='adaptive_shared_event_003', request_index=request['request_index'], max_new_tokens=2048)
            online_record_check(record, request, plan['parent_export'], capture=True)
            path = output/'loop/features'/f"{record['record_id']}.pt"
            prepared = ledger.call({'teacher_preparation': 1}, 'shared_teacher', backend.prepare_feedback, record, path)
            if prepared.get('status') != 'prepared' or prepared.get('eligible') is False:
                raise ValueError('Shared response is ineligible; retain it without replacement')
            retire_redundant_features(record, prepared, root, output)
            features.append(dict(path=str(path), identity=identity(path), record_id=record['record_id'],
                source_request_id=request['request_id'], source_index=request['request_index'], local_ordinal=ordinal,
                preparation=prepared))
            write_json(plan['feature_manifest'], features)
            status['completed'] = len(features); write_json(output/'STATUS.json', status)
        status['sealed_event'] = controller.buffer.seal_event('event_003', 128)
        work = read(output/'WORK.json')
        expected = dict(feedback_generation=128, teacher_preparation=128)
        if work['pending'] or work['attempted'] != expected or work['completed'] != expected:
            raise ValueError('Shared generation/preparation accounting differs')
        status['status'] = 'completed'
    except BaseException as error:
        status.update(status='failed', error=repr(error), traceback=traceback.format_exc()); raise
    finally:
        try:
            if backend is not None:
                try:
                    if not backend.failed:
                        write_json(output/'PHYSICAL_WORK.json', backend._call('work_receipt'))
                finally:
                    backend.close()
        except BaseException as error:
            already_failed = status['status'] == 'failed'
            status.update(status='failed', close_error=repr(error))
            if not already_failed:
                raise
        finally:
            status['wall_s'] = time.perf_counter()-started
            write_json(output/'STATUS.json', status)
    return status


def train(plan, arm):
    from experiments.prefix_guard.qualify import pin_retained_graph_runtime
    from .resources import AdamLedger, boundary
    qualification = read(plan['qualification_result'])
    if qualification['status'] != 'passed' or qualification['binding'] != plan['binding']:
        raise ValueError('Bounded native qualification must pass before the event')
    rows = shared_features(plan)
    output = Path(plan['root'])/'arms'/arm; output.mkdir(parents=True, exist_ok=False)
    trainer = None; started = time.perf_counter()
    status = dict(status='running', arm=arm, execution_commit=plan['execution_commit'])
    write_json(output/'STATUS.json', status)
    try:
        boundary(plan); pin_retained_graph_runtime(output)
        loading = time.perf_counter()
        trainer = AdaptiveTrainer(plan, arm, output/'trainer',
            adam_ledger=AdamLedger(Path(plan['root'])/'ADAM_LEDGER.json', phase='training', arm=arm))
        status['loading_s'] = time.perf_counter()-loading
        status['startup'] = pair_training.discarded_startup(trainer, [r['path'] for r in rows], output/'startup')
        result = trainer.train_event('event_003', [r['path'] for r in rows])
        status['boundary'] = trainer.verify_boundary(result['export_path'])
        status.update(status='completed', training=result, checkpoint=result['export_path'],
            recovery=str(trainer.latest), global_step=trainer.global_step, presentations=trainer.presentations,
            completed_event=3, checkpoint_identity=identity(Path(result['export_path'])/'model.safetensors'),
            recovery_identity=identity(trainer.latest), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as error:
        status.update(status='failed', error=repr(error), traceback=traceback.format_exc()); raise
    finally:
        try:
            if trainer is not None:
                status['actual_work'] = dict(trainer.work)
                trainer.failed = status['status'] != 'completed'
                try:
                    trainer.close()
                except BaseException as error:
                    already_failed = status['status'] == 'failed'
                    status.update(status='failed', close_error=repr(error))
                    if not already_failed:
                        raise
        finally:
            status['wall_s'] = time.perf_counter()-started
            write_json(output/'STATUS.json', status)
    return status


def qualify_case(plan, arm, output, ledger, reference=None):
    from experiments.continuation_repair_pilot.qualification import coefficient_check, install_preservation_capture
    from experiments.frontier_preservation_pilot.allocation_integration import _endpoint_identity
    from experiments.frontier_preservation_pilot.allocation_qualify import vector_identity
    from experiments.functional_step_geometry.qualify import runtime_state, restore_runtime
    from specforge.training.strategies.base import StepContext
    from .readout import seal_diagnostic_bindings

    features = shared_features(plan); trainer = None; runtime = None
    output.mkdir(parents=True, exist_ok=False)
    case = dict(status='running', arm=arm, rows=[], coefficient_checks=[])
    started = time.perf_counter(); write_json(output/'RESULT.json', case)
    try:
        loading = time.perf_counter()
        trainer = AdaptiveTrainer(plan, arm, output/'trainer', qualification_only=True, adam_ledger=ledger)
        case['loading_s'] = time.perf_counter()-loading
        case['startup'] = pair_training.discarded_startup(trainer, [r['path'] for r in features], output/'startup')
        if arm == 'TAIL':
            seal_diagnostic_bindings(trainer, features, plan['diagnostic_bindings'])
        runtime = runtime_state(trainer.bundle.model)
        case['initial_state'] = _endpoint_identity(trainer)
        trainer._active_event = 'qualification_window'; (trainer.events_root/trainer._active_event).mkdir()
        trainer.response_records.clear(); trainer.window_records.clear(); trainer.work.clear()
        trainer.bundle.model.begin_event()
        install_preservation_capture(trainer, case)
        extension = trainer.bundle.model.continuation_repair
        def probe(payload):
            checked = coefficient_check(payload); case['coefficient_checks'].append(checked)
            write_json(output/'RESULT.json', case)
            if checked['status'] != 'passed':
                raise ValueError('Native coefficient conservation/bounds check failed')
        extension.coefficient_probe = probe
        ordinary_step = trainer.backend.optimizer.step
        def observed_step():
            named = list(trainer.bundle.draft_model.named_parameters())
            case['gradient'] = vector_identity([n for n, _ in named], [p.grad for _, p in named])
            write_json(output/'RESULT.json', case)
            return ordinary_step()
        trainer.backend.optimizer.step = observed_step
        # Qualification means source ordinals0/1, not the first shuffled main window.
        for feature in features[:2]:
            raw = torch.load(feature['path'], map_location='cpu', weights_only=True)
            trainer._anchor_observations.clear()
            result = trainer.core.train_step(trainer._batch(raw), StepContext(
                global_step=trainer.global_step, total_steps=trainer.horizon, collect_detailed_metrics=True))
            metrics = result.materialize_metrics()
            if not all(math.isfinite(float(x)) for x in metrics.values()):
                raise ValueError('Nonfinite disposable native metrics')
            trainer.presentations += 1; trainer.global_step += int(result.optimizer_stepped)
            case['rows'].append(dict(record_id=feature['record_id'], sampled_anchors=deepcopy(trainer._anchor_observations),
                optimizer_stepped=bool(result.optimizer_stepped), optimizer_step_after=trainer.global_step,
                metrics=metrics, response_observation=deepcopy(trainer.response_records[-1])))
            write_json(output/'RESULT.json', case)
        for parameter in trainer.bundle.draft_model.parameters():
            tensors = [parameter, *trainer.backend.optimizer.optimizer.state[parameter].values()]
            if not all(bool(torch.isfinite(value).all()) for value in tensors):
                raise ValueError('Nonfinite disposable native parameter or Adam state')
        case.update(endpoint=_endpoint_identity(trainer), actual_work=dict(trainer.work),
            objective_costs=trainer.bundle.model.end_event(), counters=[trainer.global_step, trainer.presentations],
            native_parameters_and_adam_finite=True)
        if case['counters'] != [257, 514] or len(case['coefficient_checks']) != 2:
            raise ValueError('Qualification must contain exactly two presentations and one Adam step')
        if reference is not None:
            same_inputs = [(r['record_id'], r['sampled_anchors']) for r in case['rows']] == [
                (r['record_id'], r['sampled_anchors']) for r in reference['rows']]
            if case['initial_state'] != reference['initial_state'] or not same_inputs:
                raise ValueError('Disposable arms differ in parent state or natural anchors')
            if case['preservation_coefficients'] != reference['preservation_coefficients']:
                raise ValueError('Native C preservation allocation changed at the same state')
            case['versus_TAIL'] = dict(gradient_changed=case['gradient'] != reference['gradient'],
                BF16_weights_changed=case['endpoint']['parameters'] != reference['endpoint']['parameters'])
        case['status'] = 'completed'
    except BaseException as error:
        case.update(status='failed', error=repr(error), traceback=traceback.format_exc()); raise
    finally:
        try:
            if trainer is not None:
                case['actual_work'] = dict(trainer.work)
                try:
                    if runtime is not None:
                        trainer.backend.optimizer.zero_grad()
                        trainer.core._ratio_totals.clear(); trainer.core._sum_totals.clear()
                        trainer._restore(trainer.parent_recovery, 'PARENT_RESTORATION_AFTER_QUALIFICATION.json')
                        restore_runtime(trainer.bundle.model, runtime)
                        case['restoration_exact'] = _endpoint_identity(trainer) == case['initial_state']
                        if not case['restoration_exact']:
                            raise ValueError('Qualification did not restore the complete CONTROL parent')
                except BaseException as error:
                    already_failed = case['status'] == 'failed'
                    case.update(status='failed', restoration_error=repr(error))
                    if not already_failed:
                        raise
                finally:
                    trainer.failed = case['status'] != 'completed'
                    try:
                        trainer.close()
                    except BaseException as error:
                        already_failed = case['status'] == 'failed'
                        case.update(status='failed', close_error=repr(error))
                        if not already_failed:
                            raise
        finally:
            case['wall_s'] = time.perf_counter()-started; write_json(output/'RESULT.json', case)
    return case


def qualify(plan):
    from experiments.prefix_guard.qualify import pin_retained_graph_runtime
    from .resources import AdamLedger, boundary
    output = Path(plan['root'])/'qualification'; output.mkdir(parents=True, exist_ok=False)
    status = dict(status='running', binding=plan['binding'], cases=[])
    boundary(plan); pin_retained_graph_runtime(output)
    ledger = AdamLedger(Path(plan['root'])/'ADAM_LEDGER.json', phase='qualification')
    reference = None
    try:
        for arm in ARMS:
            case = qualify_case(plan, arm, output/arm, ledger, reference)
            status['cases'].append(dict(arm=arm, path=str(output/arm/'RESULT.json'),
                counters=case['counters'], restoration_exact=case['restoration_exact']))
            if arm == 'TAIL':
                reference = case
            write_json(plan['qualification_result'], status)
        status.update(status='passed', temporary_adam_steps=3, temporary_presentations=6,
            all_parent_restorations_exact=True, qualification_uses_stream_indices=[256, 257])
    except BaseException as error:
        status.update(status='failed', error=repr(error)); raise
    finally:
        write_json(plan['qualification_result'], status)
    return status


def compare_export_pair(reference_path, candidate_path):
    """Compare native BF16 tensors on CPU, holding one tensor pair at a time."""
    from safetensors import safe_open

    tensors, layers = [], {}
    with safe_open(reference_path, framework='pt', device='cpu') as reference, \
            safe_open(candidate_path, framework='pt', device='cpu') as candidate:
        names = sorted(reference.keys())
        if names != sorted(candidate.keys()):
            raise ValueError('Final exports have different draft tensor names')
        for name in names:
            first, second = reference.get_tensor(name), candidate.get_tensor(name)
            if first.shape != second.shape or first.dtype != torch.bfloat16 or second.dtype != first.dtype:
                raise ValueError('Final export shape or BF16 dtype differs: ' + name)
            row = dict(name=name, shape=list(first.shape), coordinates=first.numel(),
                       changed_coordinates=0, squared_difference=0., squared_reference=0.,
                       squared_candidate=0., maximum_absolute_difference=0.)
            # FP64 reductions are descriptive only; they never feed training.
            left, right = first.reshape(-1), second.reshape(-1)
            for start in range(0, first.numel(), 1 << 20):
                a = left[start:start+(1 << 20)].double()
                b = right[start:start+(1 << 20)].double()
                if not bool(torch.isfinite(a).all() & torch.isfinite(b).all()):
                    raise ValueError('Nonfinite final export: ' + name)
                difference = b-a
                row['changed_coordinates'] += int(torch.count_nonzero(difference))
                row['squared_difference'] += float(difference.square().sum())
                row['squared_reference'] += float(a.square().sum())
                row['squared_candidate'] += float(b.square().sum())
                row['maximum_absolute_difference'] = max(row['maximum_absolute_difference'],
                                                         float(difference.abs().max()))
            match = re.search(r'(?:^|\.)layers\.(\d+)\.', name)
            layer = 'layer_' + match.group(1) if match else name.split('.')[0]
            row['layer'] = layer
            tensors.append(row)
            totals = layers.setdefault(layer, dict(tensors=0, changed_tensors=0,
                coordinates=0, changed_coordinates=0, squared_difference=0., squared_reference=0.,
                squared_candidate=0., maximum_absolute_difference=0.))
            totals['tensors'] += 1
            totals['changed_tensors'] += int(row['changed_coordinates'] > 0)
            for key in ('coordinates', 'changed_coordinates', 'squared_difference',
                        'squared_reference', 'squared_candidate'):
                totals[key] += row[key]
            totals['maximum_absolute_difference'] = max(totals['maximum_absolute_difference'],
                                                        row['maximum_absolute_difference'])
            del first, second, left, right
    totals = {key: sum(row[key] for row in tensors)
              for key in ('coordinates', 'changed_coordinates', 'squared_difference',
                          'squared_reference', 'squared_candidate')}
    totals.update(tensors=len(tensors), changed_tensors=sum(row['changed_coordinates'] > 0 for row in tensors),
                  maximum_absolute_difference=max(row['maximum_absolute_difference'] for row in tensors))
    for row in [totals, *layers.values(), *tensors]:
        row['difference_l2'] = math.sqrt(row['squared_difference'])
        row['reference_l2'] = math.sqrt(row['squared_reference'])
        row['candidate_l2'] = math.sqrt(row['squared_candidate'])
        row['relative_l2'] = (row['difference_l2']/row['reference_l2']
                              if row['reference_l2'] else None)
    return dict(totals=totals, layers=layers, tensors=tensors)


def compare_exports(plan):
    """Post-run CPU report; no model construction, sampling, or optimizer work."""
    output = Path(plan['root'])/'analysis/EXPORT_COMPARISON.json'
    started = time.perf_counter()
    sources = {}
    result = dict(status='running', execution_commit=plan['execution_commit'], sources=sources,
                  comparisons={}, extra_model_forwards=0, extra_optimizer_steps=0)
    try:
        for arm in ARMS:
            status = read(Path(plan['root'])/'arms'/arm/'STATUS.json')
            if (status['status'] != 'completed' or status['global_step'] != 384
                    or status['presentations'] != 768 or status['completed_event'] != 3):
                raise ValueError('Require the complete event-three export for ' + arm)
            path = Path(status['checkpoint'])/'model.safetensors'
            actual = identity(path)
            if actual != status['checkpoint_identity']:
                raise ValueError('Final export changed after its training receipt: ' + arm)
            sources[arm] = dict(path=str(path), identity=actual)
        for reference, candidate in (('TAIL', 'CONST'), ('TAIL', 'ADAPT'), ('CONST', 'ADAPT')):
            result['comparisons'][candidate+'_versus_'+reference] = compare_export_pair(
                sources[reference]['path'], sources[candidate]['path'])
        result['status'] = 'completed'
    except BaseException as error:
        result.update(status='failed', error=repr(error)); raise
    finally:
        result['wall_s'] = time.perf_counter()-started
        write_json(output, result)
    return result


def main():
    from .resources import verify_sealed_inputs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--phase', choices=['collection', 'qualification', 'training', 'compare-exports'], required=True)
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args(); plan = read(args.plan)
    verify_sealed_inputs(plan)
    if args.phase == 'collection': collect_feedback(plan)
    elif args.phase == 'qualification': qualify(plan)
    elif args.phase == 'compare-exports': compare_exports(plan)
    else: train(plan, args.arm)


if __name__ == '__main__':
    main()
