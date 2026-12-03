"""Own-state E6–E58 adapter around the unchanged native training operations."""
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.adapt_online_refresh_pilot import training as original
from experiments.adapt_low_continuation_pilot import training as current_pilot
from experiments.adapt_common_score_pilot import training as common_pilot
from online_feedback.training import SpecForgeEventTrainer
from .history import ContinuationHistory

ARMS = ('CURRENT', 'COMMON_SCORE')
SCHEMA = 'adapt_common_score_confirmation_v1'
read, write_json = original.read, original.write_json


def event_input_slice(event):
    if type(event) is not int or not 1 <= event <= 58:
        raise ValueError('Original stream admits only events one through 58')
    return slice((event - 1) * 128, event * 128)


def experiment_contract(plan, arm):
    if arm not in ARMS:
        raise ValueError('Only CURRENT and COMMON_SCORE may continue')
    parent = read(plan['parents'][arm]['plan'])
    return dict(name=SCHEMA, binding=plan['binding'], method='ADAPT', experiment_arm=arm,
        parent_binding=parent['binding'], parent_counters=[768,1536,6],
        final_counters=[7424,14848,58], events=[7,58], physical_new_adam_steps=6656,
        physical_new_presentations=13312, inherited_horizon=7424,
        inherited_publication=plan['parents'][arm]['predictor_publication'],
        predictor_retention='all_completed_transitions', fixed_historical_scaler=True,
        predictor_cohort='HIGH+LOW' if arm == 'COMMON_SCORE' else 'HIGH',
        continuation_allocation='COMMON_SCORE_beta_times_one_plus_u' if arm == 'COMMON_SCORE' else 'existing_HIGH_only',
        reset_optimizer=False, reset_seed=False, rewrite_parent_history=False,
        feedback='own_original_stream_768_7423', schedule='native_shuffle_and_anchor_draws')


def validate_event(event, trainer, *, completed=False):
    number = int(event['event_id'].removeprefix('event_'))
    if not 7 <= number <= 58:
        raise ValueError('New continuation event must be E7–E58')
    if (event.get('method') != 'ADAPT' or event.get('experiment_arm') != trainer.experiment_arm
            or event.get('dataset') != 'OpenCodeInstruct'
            or event.get(SCHEMA) != trainer.contract[SCHEMA]
            or not isinstance(event.get('predictor_version'), str)):
        raise ValueError('Continuation event lost its method, predictor or experiment identity')
    checked = original.native.validate_event_receipt(event, arm='K', event_number=number,
        require_completed=completed)
    for row in event['records']:
        observation = row['response_observation']
        if (observation['record_id'] != row['record_id']
                or observation['sampled_anchors'] != row['sampled_anchors']
                or 'repair_pair_auxiliary' not in observation['ratio_metrics']
                or 'continuation_repair' not in observation):
            raise ValueError('Missing original-forward PAIR, continuation or anchor observation')
        original.pair_training.validate_allocation_observation(observation)
        values = [observation['loss'], *observation['sum_metrics'].values(),
                  *observation['continuation_repair'].values()]
        values.extend(value for pair in observation['ratio_metrics'].values() for value in pair)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError('Nonfinite native continuation observation')
    return dict(checked, method='ADAPT', experiment_arm=trainer.experiment_arm, forced_anchors=False)


def validate_boundary_metadata(state, trainer, completed_event):
    if (type(completed_event) is not int or not 7 <= completed_event <= 58
            or state['config_text'] != trainer.config_text
            or state['algorithm_contract'] != trainer.contract
            or state.get('experiment_arm') != trainer.experiment_arm
            or (state['global_step'], state['presentations'], len(state['events']))
                != (128*completed_event, 256*completed_event, completed_event)
            or (state['reduction'], state['accumulation_steps'], state['horizon'])
                != ('response_mean', 2, 7424)
            or state['events'][:6] != trainer.inherited_events):
        raise ValueError('Own continuation boundary or inherited six-event history changed')
    for number, event in enumerate(state['events'][6:], 7):
        if (event['event_id'] != f'event_{number:03d}' or event.get(SCHEMA) != trainer.contract[SCHEMA]
                or event.get('experiment_arm') != trainer.experiment_arm):
            raise ValueError('Continuation event history has a gap or foreign arm')
    validate_event(state['events'][-1], trainer)
    if (state['predictor_version'] != state['events'][-1]['predictor_version']
            or not isinstance(state.get('predictor_model'), dict)):
        raise ValueError('Recovery must record the predictor actually used in its last event')
    return dict(status='passed', completed_event=completed_event, global_step=state['global_step'],
        presentations=state['presentations'], inherited_events=6, parent_history_unchanged=True)


class ContinuationTrainer(original.WarmRefreshTrainer):
    """Change lifecycle admission only; native loss, sampling and Adam stay shared."""
    def __init__(self, plan, arm, output, *, resume_state=None, completed_event=6,
                 predictor_model, predictor_version, adam_ledger=None):
        if arm not in ARMS or type(completed_event) is not int or not 6 <= completed_event <= 58:
            raise ValueError('Restore the own E6–E58 complete state')
        if completed_event > 6 and resume_state is None:
            raise ValueError('Later continuation needs its complete recovery')
        self.plan, self.arm, self.experiment_arm = plan, 'ADAPT', arm
        self.binding = plan['binding']
        self.source_plan = read(plan['parents'][arm]['plan'])
        self.parent_config_text = Path(self.source_plan['configs']['ADAPT']).read_text()
        self.parent_recovery = Path(plan['parents'][arm]['recovery'])
        self.completed_event, self.expected_cuda_rng_states = completed_event, 1
        self.qualification_only, self.adam_ledger = False, adam_ledger
        self.predictor_model, self.predictor_version = deepcopy(predictor_model), predictor_version
        self.response_records, self.window_records, self.work, self._work_handles = [], [], {}, []
        self._last_allocation = None
        SpecForgeEventTrainer.__init__(self, plan['configs']['ADAPT'], output,
            resume_state=resume_state or self.parent_recovery, objective='osd_first_error',
            reduction='response_mean', ranking_lambda=0.)
        self._install_counted_step()
        self._install_counted_backward()
        write_json(self.output_root/'CONTINUATION_BINDING.json', dict(contract=self.contract[SCHEMA],
            inherited_contract=self.inherited_contract, method='ADAPT', experiment_arm=arm))

    def _build_runtime(self):
        import rich.style  # Preserve qualified initialization before native seeding.
        SpecForgeEventTrainer._build_runtime(self)
        self.native_contract = deepcopy(self.contract)
        original.install_kplus(self.bundle.model)
        original.install_prefix_allocation(self.bundle.model, relative_cap=.25)
        original.install_repair_conditional_kl(self.bundle.model, enabled=True)
        self.replace_predictor(self.predictor_model, self.predictor_version)
        self._install_observations()

    def _restore(self, path):
        parent = torch.load(self.parent_recovery, map_location='cpu', weights_only=False, mmap=True)
        module = common_pilot if self.experiment_arm == 'COMMON_SCORE' else current_pilot
        context = SimpleNamespace(experiment_arm=self.experiment_arm, config_text=self.parent_config_text,
            contract=parent['algorithm_contract'], parent_events=parent['events'][:3],
            inherited_events=parent['events'][:4])
        if (any(parent['algorithm_contract'].get(key) != value for key, value in self.native_contract.items())
                or parent['algorithm_contract'].get(module.SCHEMA)
                    != module.experiment_contract(self.source_plan, self.experiment_arm)):
            raise ValueError('E6 native or pilot contract differs from the retained own plan')
        checked = module.PilotTrainer._validate_boundary_metadata(context, parent, 6)
        original.validate_finite_state(parent, self)
        original._export_equal(parent, self.plan['parents'][self.experiment_arm]['export'])
        publication = read(self.plan['parents'][self.experiment_arm]['predictor_publication'])
        history = ContinuationHistory.from_publication(publication, self.experiment_arm, event=6)
        if history.p0_model != read(self.plan['discount_model']):
            raise ValueError('Continuation changed the original P0 scaler or reference predictor')
        if (parent.get('predictor_version') != publication['deployed_version']
                or parent.get('predictor_model') != history.versions[publication['deployed_version']]):
            raise ValueError('E6 checkpoint predictor differs from its completed publication')
        if self.completed_event == 6 and (self.predictor_model != history.model or self.predictor_version != history.version):
            raise ValueError('E7 must use the next P7/J7 publication, not the E6 deployed predictor')
        self.inherited_events = deepcopy(parent['events'])
        self.inherited_contract = deepcopy(parent['algorithm_contract'])
        self.contract = dict(self.inherited_contract, **{SCHEMA: experiment_contract(self.plan, self.experiment_arm)})
        if Path(path).resolve() == self.parent_recovery.resolve():
            if self.completed_event != 6:
                raise ValueError('The original parent is exactly event six')
            state = parent
        else:
            state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            self._validate_boundary_metadata(state, self.completed_event)
            original.validate_finite_state(state, self)
        self._load_scientific(state)
        mismatch = original.native.differences(original.scientific_state(original.native.live_state(self)),
                                               original.scientific_state(state))
        if mismatch or self.core.accumulation_remainder or any(p.grad is not None for p in self.bundle.draft_model.parameters()):
            raise ValueError('Own-state warm restoration differs: '+repr(mismatch[:8]))
        write_json(self.output_root/'RESUME_CHECK.json', dict(status='passed', method='ADAPT',
            experiment_arm=self.experiment_arm, restored_from=str(path), original_parent=checked,
            parent_history_unchanged=True, inherited_events=6, optimizer_reset=False,
            exact_weights_optimizer_rng_counters_history=True, global_step=self.global_step,
            presentations=self.presentations, completed_event=len(self.events),
            checkpoint_predictor_version=state['predictor_version'],
            active_predictor_version=self.predictor_version,
            e6_next_publication_version=history.version, extra_optimizer_steps=0))

    def replace_predictor(self, model, version):
        if self.experiment_arm == 'COMMON_SCORE':
            from online_feedback.common_continuation import install_common_continuation
            install_common_continuation(self.bundle.model, model)
        else:
            original.install_adaptive_continuation(self.bundle.model, 'ADAPT', model)
        self.predictor_model, self.predictor_version = deepcopy(model), version
        self._last_allocation = None
        # Tap detached coefficients already computed by the native reducer.
        def observe(payload):
            self._last_allocation = {key: payload[key].detach().cpu().tolist()
                for key in ('beta', 'high', 'scores', 'native', 'candidate')}
        if self.experiment_arm == 'CURRENT':
            self.bundle.model.continuation_repair.coefficient_probe = observe

    def event_numbers(self):
        return tuple(range(7,59))

    def _validate_boundary_metadata(self, state, completed_event):
        return validate_boundary_metadata(state, self, completed_event)

    def _checkpoint_state(self, event):
        event.update(method='ADAPT', experiment_arm=self.experiment_arm, dataset='OpenCodeInstruct',
            predictor_version=self.predictor_version, **{SCHEMA:self.contract[SCHEMA]})
        validate_event(event, self)
        state = SpecForgeEventTrainer._checkpoint_state(self, event)
        state.update(experiment_arm=self.experiment_arm, predictor_version=self.predictor_version,
                     predictor_model=deepcopy(self.predictor_model))
        self._validate_boundary_metadata(state, len(self.events)+1)
        return state

    def train_event(self, event_id, feature_paths, passes=2):
        result = SpecForgeEventTrainer.train_event(self, event_id, feature_paths, passes)
        validate_event(result, self, completed=True)
        self.completed_event = len(self.events)
        return result

    def _append_observation(self, name, value):
        if name == 'RESPONSE_OBSERVATIONS.jsonl':
            if self.experiment_arm == 'CURRENT':
                value['allocation'] = self._last_allocation
            extension = self.bundle.model.continuation_repair
            if self.experiment_arm == 'COMMON_SCORE':
                value['common_allocation'] = {key: values.detach().cpu().tolist()
                    for key, values in extension.last_allocation.items()}
            metrics = value['sum_metrics']
            extension.last_summary['continuation_repair_budget'] = torch.tensor(metrics['kplus_W1']+metrics['kplus_W2'])
        return super()._append_observation(name, value)
