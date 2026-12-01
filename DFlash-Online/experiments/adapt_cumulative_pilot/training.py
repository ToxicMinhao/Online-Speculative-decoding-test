"""Continue the authentic PR70 shared E4 state under cumulative metadata."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.adapt_online_refresh_pilot import training as original
from online_feedback.training import SpecForgeEventTrainer

SCHEMA = 'adapt_cumulative_pilot_v1'
ARMS = ('CUMULATIVE',)
read, write_json = original.read, original.write_json


def experiment_contract(plan):
    return dict(name=SCHEMA, binding=plan['binding'], method='ADAPT', experiment_arm='CUMULATIVE',
        parent_binding=read(plan['parent_plan'])['binding'], parent_counters=[512,1024,4],
        final_counters=[896,1792,7], events=[5,6,7], physical_new_adam_steps=384,
        physical_new_presentations=768, inherited_horizon=7424,
        predictor_retention='all_completed_transitions', inherited_predictor='P5',
        fixed_historical_scaler=True, original_bucket_internal_id='D0',
        original_bucket_report_name='D_init', reset_optimizer=False, reset_seed=False,
        rewrite_parent_history=False, feedback='own_original_stream_512_895',
        schedule='native_shuffle_and_anchor_draws')


def validate_shared_boundary(state, trainer):
    """Check original PR70 bytes under original config/contract, never relabel."""
    context = SimpleNamespace(experiment_arm='BOOTSTRAP',
        config_text=Path(trainer.source_plan['configs']['ADAPT']).read_text(),
        contract=trainer.pr70_contract, parent_events=trainer.parent_events)
    checked = original.validate_boundary_metadata(state, context, 4)
    original.validate_finite_state(state, trainer)
    if state.get('predictor_version') != 'P0' or state.get('predictor_model') != read(trainer.source_plan['discount_model']):
        raise ValueError('Shared E4 recovery must retain the P0 actually used in PR70')
    return checked


class CumulativeTrainer(original.WarmRefreshTrainer):
    """Reuse native restoration/training; only the inherited origin is different."""
    def __init__(self, plan, arm, output, *, resume_state=None, completed_event=4,
                 predictor_model=None, predictor_version='P5', adam_ledger=None):
        from .predictor import CumulativePredictorHistory
        if arm != 'CUMULATIVE' or type(completed_event) is not int or not 4 <= completed_event <= 7:
            raise ValueError('Only the CUMULATIVE event-four-to-seven continuation is authorized')
        self.plan, self.arm, self.experiment_arm = plan, 'ADAPT', arm
        self.binding = plan['binding']
        self.source_plan = read(plan['parent_plan'])
        self.pilot_plan = read(self.source_plan['parent_plan'])
        self.parent_plan = read(self.pilot_plan['parent_plan'])
        self.parent_config_text = Path(self.source_plan['configs']['ADAPT']).read_text()
        self.original_config_text = Path(self.pilot_plan['original_config']).read_text()
        self.parent_recovery = Path(self.source_plan['parents']['ADAPT']['recovery'])
        self.shared_recovery = Path(plan['parents']['CUMULATIVE']['recovery'])
        inherited = CumulativePredictorHistory.import_event4(read(plan['parent_predictor_publication']))
        if read(plan['discount_model']) != inherited.p0_model or inherited.p0_model != read(self.source_plan['discount_model']):
            raise ValueError('Cumulative continuation changed the inherited P0')
        self.predictor_model = deepcopy(inherited.model if predictor_model is None else predictor_model)
        self.predictor_version = predictor_version
        if completed_event == 4 and (self.predictor_version != inherited.version or self.predictor_model != inherited.model):
            raise ValueError('E5 must start with the published P5, not the E4 snapshot P0')
        self.completed_event, self.expected_cuda_rng_states = completed_event, 1
        self.qualification_only, self.adam_ledger = False, adam_ledger
        self.response_records, self.window_records, self.work, self._work_handles = [], [], {}, []
        if completed_event > 4 and resume_state is None:
            raise ValueError('A completed candidate event requires its own full recovery')
        SpecForgeEventTrainer.__init__(self, plan['configs']['ADAPT'], output,
            resume_state=resume_state or self.shared_recovery, objective='osd_first_error',
            reduction='response_mean', ranking_lambda=0.)
        self._install_counted_step()
        self._install_counted_backward()
        write_json(self.output_root/'CONTINUATION_BINDING.json',
            dict(contract=self.contract[SCHEMA], method='ADAPT', experiment_arm=arm,
                 historical_PR70_contract=self.contract[original.SCHEMA]))

    def _build_runtime(self):
        # Assemble the historical contract using its own plan. P5 was selected
        # before construction, so even disposable startup uses the right scorer.
        current_plan = self.plan
        self.plan = self.source_plan
        try:
            super()._build_runtime()
        finally:
            self.plan = current_plan
        self.pr70_contract = deepcopy(self.contract)
        # New experiment metadata is added only after E4 validation in _restore.

    def _restore(self, path):
        ancestor = torch.load(self.parent_recovery, map_location='cpu', weights_only=False, mmap=True)
        context = SimpleNamespace(arm='ADAPT', config_text=Path(self.pilot_plan['configs']['ADAPT']).read_text(),
            contract=self.pilot_contract, parent_algorithm_contract=self.parent_algorithm_contract,
            binding=self.pilot_plan['binding'], original_config_text=self.original_config_text,
            parent_history_digest=original.parent_native.history_digest(ancestor['events'][:2]),
            retained_event=None, backend=self.backend)
        original.pilot.validate_boundary(ancestor, context)
        self.parent_events = deepcopy(ancestor['events'])
        del ancestor
        shared = torch.load(self.shared_recovery, map_location='cpu', weights_only=False, mmap=True)
        checked = validate_shared_boundary(shared, self)
        original._export_equal(shared, self.plan['parents']['CUMULATIVE']['export'])
        self.inherited_events = deepcopy(shared['events'])
        self.contract[SCHEMA] = experiment_contract(self.plan)
        if Path(path).resolve() == self.shared_recovery.resolve():
            if self.completed_event != 4:
                raise ValueError('Shared PR70 recovery is exactly event four')
            state = shared
        else:
            state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            self._validate_boundary_metadata(state, self.completed_event)
            original.validate_finite_state(state, self)
        self._load_scientific(state)
        mismatch = original.native.differences(original.scientific_state(original.native.live_state(self)),
                                               original.scientific_state(state))
        if mismatch or self.core.accumulation_remainder or any(p.grad is not None for p in self.bundle.draft_model.parameters()):
            raise ValueError('Cumulative warm restoration differs: '+repr(mismatch[:8]))
        write_json(self.output_root/'RESUME_CHECK.json', dict(status='passed', method='ADAPT',
            experiment_arm=self.experiment_arm, restored_from=str(path), original_parent=checked,
            parent_plan=self.plan['parent_plan'], parent_history_unchanged=True, inherited_events=4,
            exact_weights_optimizer_rng_counters_history=True, optimizer_reset=False,
            training_rng_restored=True, global_step=self.global_step, presentations=self.presentations,
            completed_event=len(self.events), predictor_version=self.predictor_version,
            inherited_event4_snapshot_predictor='P0', inherited_publication_predictor='P5',
            extra_optimizer_steps=0))

    def event_numbers(self):
        return (5,6,7)

    def _validate_boundary_metadata(self, state, completed_event):
        if (not 5 <= completed_event <= 7 or state['events'][:4] != self.inherited_events
                or state['algorithm_contract'].get(SCHEMA) != self.contract[SCHEMA]):
            raise ValueError('Cumulative boundary rewrote its four inherited events or experiment contract')
        checked = original.validate_boundary_metadata(state, self, completed_event)
        for event in state['events'][4:]:
            if event.get(SCHEMA) != self.contract[SCHEMA]:
                raise ValueError('New cumulative event lost its explicit experiment metadata')
        return dict(checked, inherited_events=4, cumulative_history=True)

    def _checkpoint_state(self, event):
        event[SCHEMA] = self.contract[SCHEMA]
        return super()._checkpoint_state(event)
