"""Continue the authentic PR70 shared E4 state under explicit matched-pilot metadata."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.adapt_online_refresh_pilot import training as original
from online_feedback.training import SpecForgeEventTrainer

SCHEMA = 'adapt_low_continuation_pilot_v1'
ARMS = ('CURRENT', 'JOINT_SOFT')
read, write_json = original.read, original.write_json


def experiment_contract(plan, arm):
    return dict(name=SCHEMA, binding=plan['binding'], method='ADAPT', experiment_arm=arm,
        parent_binding=read(plan['parent_plan'])['binding'], parent_counters=[512,1024,4],
        final_counters=[768,1536,6], events=[5,6], physical_new_adam_steps=256,
        physical_new_presentations=512, inherited_horizon=7424,
        predictor_retention='all_completed_transitions', inherited_predictor='J5' if arm == 'JOINT_SOFT' else 'P5',
        fixed_historical_scaler=True, original_bucket_internal_id='D0',
        original_bucket_report_name='D_init', reset_optimizer=False, reset_seed=False,
        rewrite_parent_history=False, feedback='own_original_stream_512_767',
        schedule='native_shuffle_and_anchor_draws',
        continuation_allocation='PR72_JOINT_SOFT' if arm == 'JOINT_SOFT' else 'existing_HIGH_only',
        predictor_cohort='HIGH+LOW' if arm == 'JOINT_SOFT' else 'HIGH')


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


class PilotTrainer(original.WarmRefreshTrainer):
    """Reuse native restoration/training; only the inherited origin is different."""
    def __init__(self, plan, arm, output, *, resume_state=None, completed_event=4,
                 predictor_model=None, predictor_version='P5', adam_ledger=None):
        from .campaign import initial_history
        if arm not in ARMS or type(completed_event) is not int or not 4 <= completed_event <= 6:
            raise ValueError('Only the matched CURRENT/JOINT event-four-to-six continuation is authorized')
        self.plan, self.arm, self.experiment_arm = plan, 'ADAPT', arm
        self.binding = plan['binding']
        self.source_plan = read(plan['parent_plan'])
        self.pilot_plan = read(self.source_plan['parent_plan'])
        self.parent_plan = read(self.pilot_plan['parent_plan'])
        self.parent_config_text = Path(self.source_plan['configs']['ADAPT']).read_text()
        self.original_config_text = Path(self.pilot_plan['original_config']).read_text()
        self.parent_recovery = Path(self.source_plan['parents']['ADAPT']['recovery'])
        self.shared_recovery = Path(plan['parents'][self.experiment_arm]['recovery'])
        inherited = initial_history(plan, arm)
        if read(plan['discount_model']) != inherited.p0_model or inherited.p0_model != read(self.source_plan['discount_model']):
            raise ValueError('Cumulative continuation changed the inherited P0')
        self.predictor_model = deepcopy(inherited.model if predictor_model is None else predictor_model)
        self.predictor_version = predictor_version
        if completed_event == 4 and (self.predictor_version != inherited.version or self.predictor_model != inherited.model):
            raise ValueError('E5 must start with its declared P5/J5 seed, not the E4 snapshot P0')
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
        self._install_first_update_probe()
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
        if self.experiment_arm == 'JOINT_SOFT':
            from online_feedback.graded_continuation import install_graded_continuation
            install_graded_continuation(self.bundle.model, self.predictor_model)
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
        original._export_equal(shared, self.plan['parents'][self.experiment_arm]['export'])
        self.inherited_events = deepcopy(shared['events'])
        self.contract[SCHEMA] = experiment_contract(self.plan, self.experiment_arm)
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
        return (5,6)

    def _validate_boundary_metadata(self, state, completed_event):
        if (not 5 <= completed_event <= 6 or state['events'][:4] != self.inherited_events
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

    def replace_predictor(self, model, version):
        if self.experiment_arm == 'CURRENT':
            return super().replace_predictor(model, version)
        from online_feedback.graded_continuation import install_graded_continuation
        install_graded_continuation(self.bundle.model, model)
        self.predictor_model, self.predictor_version = deepcopy(model), version

    def _prepare_event(self, event_id, feature_paths, passes):
        features = super()._prepare_event(event_id, feature_paths, passes)
        self._probe_inputs = []
        return features

    def _batch(self, raw):
        batch = super()._batch(raw)
        if getattr(self, '_active_event', None) == 'event_005' and self.global_step == 512:
            import hashlib
            ids = raw['input_ids'].detach().cpu().contiguous()
            mask = raw['loss_mask'].detach().cpu().contiguous()
            self._probe_inputs.append(dict(record_id=str(raw['record_id']),
                input_ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                loss_mask_sha256=hashlib.sha256(mask.numpy().tobytes()).hexdigest(),
                input_shape=list(ids.shape)))
        return batch

    def _install_first_update_probe(self):
        # Selected before either arm runs; both snapshots are taken after response
        # averaging and immediately before the unchanged native clipping operation.
        from online_feedback.rng import capture_rng
        matrix_name = 'layers.0.self_attn.k_proj.weight'
        matrix = dict(self.bundle.draft_model.named_parameters())[matrix_name]
        ordinary_step = self.backend.optimizer.step

        def step():
            observe = self.global_step == 512 and self._active_event == 'event_005'
            if observe:
                evidence = dict(parameter=matrix_name, observation='response_mean_pre_clip',
                    gradient=matrix.grad.detach().cpu().clone(),
                    before=matrix.detach().cpu().clone(), rng=capture_rng(),
                    inputs=deepcopy(self._probe_inputs),
                    responses=deepcopy(self.response_records[-2:]))
            result = ordinary_step()
            if observe:
                evidence['after'] = matrix.detach().cpu().clone()
                evidence['arm'] = self.experiment_arm
                torch.save(evidence, self.output_root/'FIRST_UPDATE_PROBE.pt')
                write_json(self.output_root/'FIRST_UPDATE_PROBE.json', dict(
                    arm=self.experiment_arm, parameter=matrix_name, shape=list(matrix.shape),
                    dtype=str(matrix.dtype), observation='response_mean_pre_clip',
                    cumulative_step=513, inputs=evidence['inputs'],
                    responses=evidence['responses'], extra_optimizer_steps=0,
                    gradient_norm=float(evidence['gradient'].float().norm()),
                    parameter_elements_changed_from_parent=int((evidence['after'] != evidence['before']).sum()),
                    tensor_record=str(self.output_root/'FIRST_UPDATE_PROBE.pt')))
                if self.experiment_arm == 'JOINT_SOFT':
                    from .report import first_update_probe
                    first_update_probe(Path(self.plan['root']))
            return result
        self.backend.optimizer.step = step

    def _append_observation(self, name, value):
        if name == 'RESPONSE_OBSERVATIONS.jsonl':
            summary = self.bundle.model.continuation_repair.last_summary
            metrics = value['sum_metrics']
            summary['continuation_repair_budget'] = torch.tensor(
                metrics['kplus_W1'] + metrics['kplus_W2'])
        return super()._append_observation(name, value)
