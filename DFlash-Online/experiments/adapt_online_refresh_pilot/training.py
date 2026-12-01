"""Warm ADAPT training for one shared event and two three-event continuations."""
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.adaptive_continuation_pilot import native as pilot
from experiments.continuation_repair_pilot.configuration import validate_config
from experiments.continuation_repair_pilot.native import WarmContinuationTrainer
from experiments.frontier_preservation_pilot import allocation_training as parent_native
from experiments.frontier_preservation_pilot.fork import (
    FORK_CONTRACT_KEY, OLD_CONTRACT_KEY, PARENT_BINDING, scientific_state,
)
from experiments.full_k_gsm8k import training as native
from experiments.ok_coding.training import _export_equal
from experiments.persistent_prefix_withholding.qualification import isolated_backend_for_load
from experiments.repair_conditional_kl_pilot import training as pair_training
from online_feedback.adaptive_continuation import install_adaptive_continuation
from online_feedback.kplus import install_kplus
from online_feedback.prefix_allocation import install_prefix_allocation
from online_feedback.repair_conditional_kl import install_repair_conditional_kl
from online_feedback.rng import preserve_rng, restore_rng
from online_feedback.training import SpecForgeEventTrainer
from experiments.tail_adapt_confirmation.runtime import read, write_json

ARMS = ('BOOTSTRAP', 'FROZEN', 'ONLINE')
SCHEMA = 'adapt_online_refresh_pilot_v1'


def event_input_slice(event):
    if type(event) is not int or not 4 <= event <= 7:
        raise ValueError('The short pilot admits only events four through seven')
    return slice((event - 1) * 128, event * 128)


def arm_events(arm):
    if arm not in ARMS:
        raise ValueError('Unknown refresh-pilot experiment arm')
    return (4,) if arm == 'BOOTSTRAP' else (5, 6, 7)


def experiment_contract(plan):
    """Shared scientific contract; experimental arm is separate metadata."""
    return dict(name=SCHEMA, binding=plan['binding'],
        parent_binding=read(plan['parent_plan'])['binding'], method='ADAPT',
        parent_counters=[384, 768, 3], final_counters=[896, 1792, 7],
        shared_event=4, comparison_events=[5, 6, 7], inherited_horizon=7424,
        physical_new_adam_steps=896, physical_new_presentations=1792,
        rolling_completed_transitions=3, fixed_historical_scaler=True,
        objective='native_C_Kplus_PAIR', continuation_score='ADAPT',
        schedule='native_shuffle_and_anchor_draws', feedback='own_original_stream',
        reset_optimizer=False, reset_seed=False, rewrite_parent_history=False)


def validate_event(event, trainer, *, completed=False):
    number = int(event['event_id'].removeprefix('event_'))
    event_input_slice(number)
    expected_arm = 'BOOTSTRAP' if number == 4 else trainer.experiment_arm
    if (event.get('method') != 'ADAPT' or event.get('experiment_arm') != expected_arm
            or event.get('dataset') != 'OpenCodeInstruct'
            or event.get(SCHEMA) != trainer.contract[SCHEMA]
            or not isinstance(event.get('predictor_version'), str)):
        raise ValueError('Warm ADAPT event lost its scientific or experiment identity')
    checked = native.validate_event_receipt(event, arm='K', event_number=number,
        require_completed=completed)
    for row in event['records']:
        observation = row['response_observation']
        if (observation['record_id'] != row['record_id']
                or observation['sampled_anchors'] != row['sampled_anchors']
                or 'repair_pair_auxiliary' not in observation['ratio_metrics']
                or 'continuation_repair' not in observation):
            raise ValueError('Missing PAIR, continuation or anchor observation')
        pair_training.validate_allocation_observation(observation)
        values = [observation['loss'], *observation['sum_metrics'].values(),
                  *observation['continuation_repair'].values()]
        values.extend(value for pair in observation['ratio_metrics'].values() for value in pair)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError('Nonfinite native training observation')
    return dict(checked, method='ADAPT', experiment_arm=expected_arm, forced_anchors=False)


def validate_boundary_metadata(state, trainer, completed_event):
    if (type(completed_event) is not int or not 4 <= completed_event <= 7
            or state['config_text'] != trainer.config_text
            or state['algorithm_contract'] != trainer.contract
            or (state['global_step'], state['presentations'], len(state['events']))
                != (128 * completed_event, 256 * completed_event, completed_event)
            or (state['reduction'], state['accumulation_steps'], state['horizon'])
                != ('response_mean', 2, 7424)
            or state['events'][:3] != trainer.parent_events):
        raise ValueError('Complete warm boundary or original ADAPT history changed')
    allowed_source = ('BOOTSTRAP',) if completed_event == 4 else (trainer.experiment_arm,)
    if state.get('experiment_arm') not in allowed_source:
        raise ValueError('A continuation must restore its own state or shared bootstrap')
    for number, event in enumerate(state['events'][3:], 4):
        if event['event_id'] != f'event_{number:03d}':
            raise ValueError('Refresh-pilot history has a gap or duplicate')
        validate_event(event, trainer)
    return dict(status='passed', method='ADAPT', experiment_arm=trainer.experiment_arm,
        completed_event=completed_event, global_step=state['global_step'],
        presentations=state['presentations'], parent_history_unchanged=True)


def validate_finite_state(state, trainer):
    """Ordinary loaded-weight and warm-Adam compatibility/finite checks."""
    saved = state['backend']['optimizer']
    if native.differences(saved['recipe'], trainer.backend.optimizer.recipe):
        raise ValueError('Inherited optimizer recipe changed')
    optimizer = saved['optimizer_state_dict']
    named = list(trainer.bundle.draft_model.named_parameters())
    groups = optimizer['param_groups']
    if len(groups) != 1 or len(groups[0]['params']) != len(named) or len(optimizer['state']) != len(named):
        raise ValueError('Incomplete warm Adam parameter binding')
    for (name, parameter), identifier in zip(named, groups[0]['params']):
        weight, moments = state['draft_state_dict'][name], optimizer['state'][identifier]
        if (weight.shape != parameter.shape or weight.dtype != parameter.dtype
                or set(moments) != {'step', 'exp_avg', 'exp_avg_sq'}
                or float(moments['step']) != state['global_step']):
            raise ValueError('Warm parameter or optimizer counter changed: ' + name)
        for value in (weight, *moments.values()):
            if not bool(torch.isfinite(value).all()):
                raise ValueError('Nonfinite loaded parameter or Adam state: ' + name)
        for key in ('exp_avg', 'exp_avg_sq'):
            if moments[key].shape != parameter.shape or moments[key].dtype != parameter.dtype:
                raise ValueError('Warm Adam moment shape/dtype changed: ' + name)


class WarmRefreshTrainer(WarmContinuationTrainer):
    """Keep the actual historical method ADAPT; label experimental forks separately."""
    def __init__(self, plan, arm, output, *, resume_state=None, completed_event=3,
                 predictor_model=None, predictor_version='P0', adam_ledger=None):
        arm_events(arm)
        if (completed_event not in range(3, 8) or (arm == 'BOOTSTRAP' and completed_event > 4)
                or (arm != 'BOOTSTRAP' and completed_event < 4)):
            raise ValueError('Restore the complete boundary belonging to this experiment arm')
        if completed_event > 3 and resume_state is None:
            raise ValueError('A later boundary needs its full warm recovery')
        self.plan, self.arm, self.experiment_arm = plan, 'ADAPT', arm
        self.binding = plan['binding']
        self.pilot_plan = read(plan['parent_plan'])
        original_predictor = read(plan['discount_model'])
        if original_predictor != read(self.pilot_plan['discount_model']):
            raise ValueError('The original frozen PR68 predictor changed')
        self.parent_plan = read(self.pilot_plan['parent_plan'])
        self.parent_config_text = Path(self.pilot_plan['configs']['ADAPT']).read_text()
        self.original_config_text = Path(self.pilot_plan['original_config']).read_text()
        self.parent_recovery = Path(plan['parents']['ADAPT']['recovery'])
        self.completed_event, self.expected_cuda_rng_states = completed_event, 1
        self.qualification_only, self.adam_ledger = False, adam_ledger
        self.predictor_model = deepcopy(predictor_model if predictor_model is not None else original_predictor)
        self.predictor_version = predictor_version
        if arm in ('BOOTSTRAP', 'FROZEN') and (predictor_version != 'P0' or self.predictor_model != original_predictor):
            raise ValueError('The bootstrap and frozen arm must keep the original P0')
        self.response_records, self.window_records, self.work, self._work_handles = [], [], {}, []
        SpecForgeEventTrainer.__init__(self, plan['configs']['ADAPT'], output,
            resume_state=resume_state or self.parent_recovery, objective='osd_first_error',
            reduction='response_mean', ranking_lambda=0.)
        self._install_counted_step()
        self._install_counted_backward()
        write_json(self.output_root / 'CONTINUATION_BINDING.json',
            dict(contract=self.contract[SCHEMA], method='ADAPT', experiment_arm=arm))

    def _validate_config(self):
        SpecForgeEventTrainer._validate_config(self)
        validate_config(self.config_text, self.parent_config_text)

    def _build_runtime(self):
        import rich.style
        SpecForgeEventTrainer._build_runtime(self)
        model = self.bundle.model
        install_kplus(model)
        install_prefix_allocation(model, relative_cap=.25)
        install_repair_conditional_kl(model, enabled=True)
        install_adaptive_continuation(model, 'ADAPT', self.predictor_model)
        self.contract[OLD_CONTRACT_KEY] = pair_training.experiment_contract('PAIR', PARENT_BINDING, 1)
        self.contract[FORK_CONTRACT_KEY] = parent_native.production_contract('CONTROL', self.parent_plan['binding'])
        self.parent_algorithm_contract = deepcopy(self.contract)
        self.contract[pilot.SCHEMA] = pilot.experiment_contract('ADAPT', self.pilot_plan)
        self.pilot_contract = deepcopy(self.contract)
        self.contract[SCHEMA] = experiment_contract(self.plan)
        self._install_observations()

    def _load_scientific(self, state):
        self.backend.optimizer.zero_grad()
        self.core._ratio_totals.clear()
        self.core._sum_totals.clear()
        self.bundle.draft_model.load_state_dict(state['draft_state_dict'], strict=True)
        device = next(self.bundle.draft_model.parameters()).device
        self.backend.load_state_dict(isolated_backend_for_load(state['backend'], device))
        self.global_step, self.presentations = state['global_step'], state['presentations']
        self.events = deepcopy(state['events'])
        self.core._micro = self.presentations
        self._presentation_schedule = None
        restore_rng(state['rng'])

    def _restore(self, path):
        parent = torch.load(self.parent_recovery, map_location='cpu', weights_only=False, mmap=True)
        context = SimpleNamespace(arm='ADAPT', config_text=self.parent_config_text,
            contract=self.pilot_contract, parent_algorithm_contract=self.parent_algorithm_contract,
            binding=self.pilot_plan['binding'], original_config_text=self.original_config_text,
            parent_history_digest=parent_native.history_digest(parent['events'][:2]),
            retained_event=None, backend=self.backend)
        checked_parent = pilot.validate_boundary(parent, context)
        self.parent_events = deepcopy(parent['events'])
        if Path(path).resolve() == self.parent_recovery.resolve():
            if self.completed_event != 3 or self.experiment_arm != 'BOOTSTRAP':
                raise ValueError('Only bootstrap event four begins at the PR68 event-three parent')
            _export_equal(parent, self.plan['parents']['ADAPT']['export'])
            state = parent
        else:
            state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            validate_boundary_metadata(state, self, self.completed_event)
            validate_finite_state(state, self)
        self._load_scientific(state)
        mismatch = native.differences(scientific_state(native.live_state(self)), scientific_state(state))
        if mismatch:
            raise ValueError('Warm scientific restoration differs: ' + repr(mismatch[:8]))
        if self.core.accumulation_remainder or any(p.grad is not None for p in self.bundle.draft_model.parameters()):
            raise ValueError('A complete warm boundary has no pending accumulation or gradients')
        write_json(self.output_root / 'RESUME_CHECK.json', dict(status='passed',
            method='ADAPT', experiment_arm=self.experiment_arm, restored_from=str(path),
            original_parent=checked_parent, global_step=self.global_step,
            presentations=self.presentations, completed_event=len(self.events),
            optimizer_reset=False, training_rng_restored=True, parent_history_unchanged=True,
            exact_weights_optimizer_rng_counters_history=True,
            predictor_version=self.predictor_version))

    def replace_predictor(self, model, version):
        from .predictor import install_predictor
        install_predictor(self.bundle.model, model)
        self.predictor_model, self.predictor_version = deepcopy(model), version

    def event_numbers(self):
        return arm_events(self.experiment_arm)

    def _validate_boundary_metadata(self, state, completed_event):
        return validate_boundary_metadata(state, self, completed_event)

    def _prepare_event(self, event_id, feature_paths, passes):
        number = len(self.events) + 1
        if (number not in self.event_numbers() or event_id != f'event_{number:03d}'
                or passes != 2 or len(feature_paths) != 128
                or (self.global_step, self.presentations) != ((number-1)*128, (number-1)*256)):
            raise ValueError('Require the next authorized 128-response/two-pass event')
        self._active_event = event_id
        self.response_records.clear()
        self.window_records.clear()
        self.work.clear()
        features = SpecForgeEventTrainer._prepare_event(self, event_id, feature_paths, passes)
        previous = {row['record_id'] for event in self.events for row in event['features']}
        if previous.intersection(row['record_id'] for row in features):
            raise ValueError('New event feedback repeats an earlier response')
        return features

    def _checkpoint_state(self, event):
        event.update(method='ADAPT', experiment_arm=self.experiment_arm, dataset='OpenCodeInstruct',
            predictor_version=self.predictor_version, **{SCHEMA: self.contract[SCHEMA]})
        validate_event(event, self)
        state = SpecForgeEventTrainer._checkpoint_state(self, event)
        state.update(experiment_arm=self.experiment_arm, predictor_version=self.predictor_version,
            predictor_model=deepcopy(self.predictor_model))
        self._validate_boundary_metadata(state, len(self.events) + 1)
        return state

    def train_event(self, event_id, feature_paths, passes=2):
        result = SpecForgeEventTrainer.train_event(self, event_id, feature_paths, passes)
        validate_event(result, self, completed=True)
        self.completed_event = len(self.events)
        return result

    def verify_boundary(self, export_path=None):
        with preserve_rng():
            state = torch.load(self.latest, map_location='cpu', weights_only=False, mmap=True)
            result = self._validate_boundary_metadata(state, len(self.events))
            validate_finite_state(state, self)
            mismatch = native.differences(scientific_state(native.live_state(self)), scientific_state(state))
            if mismatch:
                raise ValueError('Live endpoint differs from its complete saved boundary: ' + repr(mismatch[:8]))
            if export_path is not None:
                _export_equal(state, export_path)
            return dict(result, export_exact=export_path is not None, live_scientific_state_exact=True)
