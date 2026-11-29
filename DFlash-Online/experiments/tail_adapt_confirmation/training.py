"""Continue each retained PR68 trajectory without resetting its scientific state.

The native trainer still owns shuffling, block sampling, backward, Adam and
export. This wrapper binds the original three events and admits events 4–58.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time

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
from experiments.ok_coding.storage import identity
from experiments.opencode_native_comparison.configuration import historical_view
from experiments.persistent_prefix_withholding.qualification import isolated_backend_for_load
from experiments.repair_conditional_kl_pilot import training as pair_training
from online_feedback.adaptive_continuation import install_adaptive_continuation
from online_feedback.kplus import install_kplus
from online_feedback.prefix_allocation import install_prefix_allocation
from online_feedback.repair_conditional_kl import install_repair_conditional_kl
from online_feedback.rng import preserve_rng, restore_rng
from online_feedback.storage import write_json
from online_feedback.training import SpecForgeEventTrainer


ARMS = ('TAIL', 'ADAPT')
SCHEMA = 'tail_adapt_warm_confirmation_v1'


def read(path):
    return json.loads(Path(path).read_text())


def experiment_contract(arm, plan):
    if arm not in ARMS:
        raise ValueError('Only the retained TAIL and ADAPT trajectories may continue')
    parent = read(plan['parent_plan'])
    return dict(name=SCHEMA, arm=arm, binding=plan['binding'],
        parent_binding=parent['binding'], parent_counters=[384, 768, 3],
        final_counters=[7424, 14848, 58], new_events=[4, 58],
        additional_adam_steps=7040, additional_presentations=14080,
        inherited_horizon=7424, objective='native_C_Kplus_PAIR',
        continuation_score=arm, predictor='unchanged_PR68_frozen_discount',
        feedback='own_native_responses_from_original_stream_384_7423',
        schedule='native_shuffle_and_anchor_draws', reset_optimizer=False,
        reset_seed=False, rewrite_parent_history=False)


def event_input_slice(event_number):
    """Use the original chronological input stream, not either arm's outcomes."""
    if type(event_number) is not int or not 4 <= event_number <= 58:
        raise ValueError('Continuation admits only events 4 through 58')
    return slice((event_number - 1) * 128, event_number * 128)


def validate_event(event, trainer, *, completed=False):
    number = int(event['event_id'].removeprefix('event_'))
    event_input_slice(number)
    if (event.get('method') != trainer.arm or event.get('dataset') != 'OpenCodeInstruct'
            or event.get(SCHEMA) != trainer.contract[SCHEMA]):
        raise ValueError('Continuation event lost its own method or identity')
    checked = native.validate_event_receipt(event, arm='K', event_number=number,
        require_completed=completed)
    for row in event['records']:
        observation = row['response_observation']
        if (observation['record_id'] != row['record_id']
                or observation['sampled_anchors'] != row['sampled_anchors']
                or 'repair_pair_auxiliary' not in observation['ratio_metrics']
                or 'continuation_repair' not in observation):
            raise ValueError('Missing original-forward PAIR, continuation or anchor observation')
        pair_training.validate_allocation_observation(observation)
        values = [observation['loss'], *observation['sum_metrics'].values(),
                  *observation['continuation_repair'].values()]
        values.extend(value for pair in observation['ratio_metrics'].values() for value in pair)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError('Nonfinite continuation training observation')
    return dict(checked, method=trainer.arm, own_feedback=True, forced_anchors=False)


def validate_boundary_metadata(state, trainer, completed_event):
    """Check metadata/history once per boundary without scanning model tensors."""
    if (not 3 <= completed_event <= 58
            or state['config_text'] != trainer.config_text
            or state['algorithm_contract'] != trainer.contract
            or (state['global_step'], state['presentations'], len(state['events']))
                != (128 * completed_event, 256 * completed_event, completed_event)
            or (state['reduction'], state['accumulation_steps'], state['horizon'])
                != ('response_mean', 2, 7424)
            or state['events'][:3] != trainer.parent_events):
        raise ValueError('Complete continuation boundary or original three-event history changed')
    for number, event in enumerate(state['events'][3:], 4):
        if (event['event_id'] != f'event_{number:03d}' or event.get('method') != trainer.arm
                or event.get(SCHEMA) != trainer.contract[SCHEMA]):
            raise ValueError('Continuation event history has a gap or duplicate')
    if completed_event > 3:
        validate_event(state['events'][-1], trainer)
    return dict(status='passed', method=trainer.arm, completed_event=completed_event,
        global_step=state['global_step'], presentations=state['presentations'],
        inherited_events=3, new_events=completed_event - 3, parent_history_unchanged=True)


class WarmConfirmationTrainer(WarmContinuationTrainer):
    def __init__(self, plan, arm, output, *, resume_state=None, completed_event=3,
                 adam_ledger=None):
        experiment_contract(arm, plan)
        if type(completed_event) is not int or not 3 <= completed_event <= 58:
            raise ValueError('Restore a complete event-three-or-later state')
        if completed_event > 3 and resume_state is None:
            raise ValueError('Later continuation requires its own complete recovery')
        self.plan, self.arm, self.binding = plan, arm, plan['binding']
        self.pilot_plan = read(plan['parent_plan'])
        if (identity(plan['discount_model']) != plan['discount_model_identity']
                or read(plan['discount_model']) != read(self.pilot_plan['discount_model'])):
            raise ValueError('The copied frozen PR68 predictor changed')
        self.parent_plan = read(self.pilot_plan['parent_plan'])
        self.parent_config_text = Path(self.pilot_plan['configs'][arm]).read_text()
        self.original_config_text = Path(self.pilot_plan['original_config']).read_text()
        self.parent_recovery = Path(plan['parents'][arm]['recovery'])
        self.completed_event = completed_event
        self.expected_cuda_rng_states = 1
        self.qualification_only, self.adam_ledger = False, adam_ledger
        self.response_records, self.window_records, self.work, self._work_handles = [], [], {}, []
        SpecForgeEventTrainer.__init__(self, plan['configs'][arm], output,
            resume_state=resume_state or self.parent_recovery, objective='osd_first_error',
            reduction='response_mean', ranking_lambda=0.)
        self._install_counted_step()
        self._install_counted_backward()
        write_json(self.output_root / 'CONTINUATION_BINDING.json', self.contract[SCHEMA])

    def _validate_config(self):
        SpecForgeEventTrainer._validate_config(self)
        validate_config(self.config_text, self.parent_config_text)

    def _build_runtime(self):
        import rich.style  # Retain qualified initialization before native seeding.
        SpecForgeEventTrainer._build_runtime(self)
        self.native_contract = deepcopy(self.contract)
        model = self.bundle.model
        install_kplus(model)
        install_prefix_allocation(model, relative_cap=.25)
        install_repair_conditional_kl(model, enabled=True)
        install_adaptive_continuation(model, self.arm, read(self.plan['discount_model']))
        self.contract[OLD_CONTRACT_KEY] = pair_training.experiment_contract('PAIR', PARENT_BINDING, 1)
        self.contract[FORK_CONTRACT_KEY] = parent_native.production_contract('CONTROL', self.parent_plan['binding'])
        self.parent_algorithm_contract = deepcopy(self.contract)
        self.contract[pilot.SCHEMA] = pilot.experiment_contract(self.arm, self.pilot_plan)
        self.pilot_contract = deepcopy(self.contract)
        self.contract[SCHEMA] = experiment_contract(self.arm, self.plan)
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
        # Authenticate each actual PR68 parent using its original metadata.
        # Reused historical files are read in place, never rewritten or re-exported.
        parent = torch.load(self.parent_recovery, map_location='cpu', weights_only=False, mmap=True)
        context = SimpleNamespace(arm=self.arm, config_text=self.parent_config_text,
            contract=self.pilot_contract, parent_algorithm_contract=self.parent_algorithm_contract,
            binding=self.pilot_plan['binding'], original_config_text=self.original_config_text,
            parent_history_digest=parent_native.history_digest(parent['events'][:2]),
            retained_event=None, backend=self.backend)
        checked_parent = pilot.validate_boundary(parent, context)
        self.parent_events = deepcopy(parent['events'])
        if Path(path).resolve() == self.parent_recovery.resolve():
            if self.completed_event != 3:
                raise ValueError('Original PR68 parent is exactly event three')
            _export_equal(parent, self.plan['parents'][self.arm]['export'])
            state = parent
        else:
            state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            validate_boundary_metadata(state, self, self.completed_event)
            # Reuse the native tensor/Adam/RNG gate on a read-only validation view.
            # Actual checkpoint metadata and all historical events remain unchanged.
            contract = deepcopy(self.native_contract)
            contract[native.CONTRACT_KEY] = native.experiment_contract('K', self.binding)
            config = historical_view(self.config_text)
            native.validate_snapshot(dict(state, algorithm_contract=contract, config_text=config),
                arm='K', binding=self.binding, config_text=config,
                original_config_text=historical_view(self.original_config_text),
                completed_event=self.completed_event, expected_contract=contract,
                expected_recipe=self.backend.optimizer.recipe, expected_cuda_rng_states=1)
        self._load_scientific(state)
        mismatch = native.differences(scientific_state(native.live_state(self)), scientific_state(state))
        if mismatch or self.core.accumulation_remainder:
            raise ValueError('Warm scientific restoration differs: ' + repr(mismatch[:8]))
        if any(parameter.grad is not None for parameter in self.bundle.draft_model.parameters()):
            raise ValueError('Restored complete boundary has pending gradients')
        write_json(self.output_root / 'RESUME_CHECK.json', dict(status='passed', arm=self.arm,
            restored_from=str(path), original_parent=checked_parent,
            exact_weights_optimizer_rng_counters_history=True,
            global_step=self.global_step, presentations=self.presentations,
            completed_event=len(self.events), optimizer_reset=False, reseeded=False))

    def _prepare_event(self, event_id, feature_paths, passes):
        number = len(self.events) + 1
        event_input_slice(number)
        if (event_id != f'event_{number:03d}' or passes != 2 or len(feature_paths) != 128
                or (self.global_step, self.presentations) != ((number - 1) * 128, (number - 1) * 256)):
            raise ValueError('Require the next own 128-response/two-pass continuation event')
        self._active_event = event_id
        self.response_records.clear()
        self.window_records.clear()
        self.work.clear()
        features = SpecForgeEventTrainer._prepare_event(self, event_id, feature_paths, passes)
        previous = {row['record_id'] for event in self.events for row in event['features']}
        if previous.intersection(row['record_id'] for row in features):
            raise ValueError('Continuation feedback repeats an earlier own response')
        return features

    def _checkpoint_state(self, event):
        event.update(method=self.arm, dataset='OpenCodeInstruct', **{SCHEMA: self.contract[SCHEMA]})
        validate_event(event, self)
        state = SpecForgeEventTrainer._checkpoint_state(self, event)
        validate_boundary_metadata(state, self, len(self.events) + 1)
        return state

    def train_event(self, event_id, feature_paths, passes=2):
        # No retained schedule is passed: each trajectory advances its own RNG.
        result = SpecForgeEventTrainer.train_event(self, event_id, feature_paths, passes)
        validate_event(result, self, completed=True)
        self.completed_event = len(self.events)
        return result

    def verify_boundary(self, export_path=None):
        with preserve_rng():
            state = torch.load(self.latest, map_location='cpu', weights_only=False, mmap=True)
            result = validate_boundary_metadata(state, self, len(self.events))
            if export_path is not None:
                _export_equal(state, export_path)
            return dict(result, export_exact=export_path is not None,
                live=native.verify_live(self, state))

    def run_loader_check(self, feature_paths, output, *, adam_ledger=None):
        """One disposable warm update; restore all scientific state before production."""
        from experiments.functional_step_geometry.qualify import runtime_state, restore_runtime
        from experiments.prefix_ranking.qualify import cpu_copy
        from specforge.training.strategies.base import StepContext

        if (self.global_step, self.presentations, len(self.events)) != (384, 768, 3):
            raise ValueError('Loader qualification starts only at the own PR68 event-three state')
        if len(feature_paths) != 2:
            raise ValueError('Loader qualification uses exactly the first two event-four responses')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        receipt = dict(status='running', arm=self.arm, rows=[], production_updates=0)
        started = time.perf_counter()
        write_json(output / 'RESULT.json', receipt)
        try:
            receipt['startup'] = pair_training.discarded_startup(self, feature_paths, output / 'startup')
        except BaseException as error:
            receipt.update(status='failed', phase='disposable_startup', error=repr(error),
                wall_s=time.perf_counter() - started)
            write_json(output / 'RESULT.json', receipt)
            raise
        before = cpu_copy(native.live_state(self))
        runtime = runtime_state(self.bundle.model)
        costs = deepcopy(self.bundle.model.costs)
        previous_active = getattr(self, '_active_event', None)
        production_ledger, self.adam_ledger = self.adam_ledger, adam_ledger
        self._active_event = 'disposable_loader'
        observations = self.events_root / self._active_event
        observations.mkdir()
        self.response_records.clear()
        self.window_records.clear()
        self.work.clear()
        self.bundle.model.begin_event()
        write_json(output / 'RESULT.json', receipt)
        try:
            for path in feature_paths:
                raw = torch.load(path, map_location='cpu', weights_only=True)
                self._anchor_observations.clear()
                result = self.core.train_step(self._batch(raw), StepContext(
                    global_step=self.global_step, total_steps=self.horizon, collect_detailed_metrics=True))
                metrics = result.materialize_metrics()
                self.presentations += 1
                self.global_step += int(result.optimizer_stepped)
                nonfinite = [name for name, value in metrics.items() if not math.isfinite(float(value))]
                receipt['rows'].append(dict(record_id=raw['record_id'],
                    sampled_anchors=deepcopy(self._anchor_observations),
                    metrics={key: repr(value) if key in nonfinite else value for key, value in metrics.items()},
                    nonfinite_metrics=nonfinite,
                    optimizer_stepped=bool(result.optimizer_stepped),
                    optimizer_step_after=self.global_step))
                write_json(output / 'RESULT.json', receipt)
                if nonfinite:
                    raise ValueError('Nonfinite disposable loader-check metric')
            if (self.global_step, self.presentations, len(self.events)) != (385, 770, 3):
                raise ValueError('Loader check did not perform exactly one warm update')
            for parameter, state in self.backend.optimizer.optimizer.state.items():
                if not all(bool(torch.isfinite(value).all()) for value in (parameter, *state.values())):
                    raise ValueError('Nonfinite loader-check parameter or Adam state')
            receipt.update(status='passed', temporary_updates=1, temporary_presentations=2,
                temporary_counters=[385, 770, 3])
        except BaseException as error:
            receipt.update(status='failed', error=repr(error))
            raise
        finally:
            receipt['temporary_updates'] = self.global_step - before['global_step']
            receipt['temporary_presentations'] = self.presentations - before['presentations']
            receipt['objective_work'] = self.bundle.model.end_event()
            receipt['work'] = dict(self.work)
            try:
                self._load_scientific(before)
                restore_runtime(self.bundle.model, runtime)
                self.bundle.model.costs = costs
                self.response_records.clear()
                self.window_records.clear()
                self._anchor_observations.clear()
                self.work.clear()
                self.bundle.model.continuation_repair._rows.clear()
                self.bundle.model.continuation_repair._prefix_rows.clear()
                self.bundle.model.continuation_repair.last_summary = None
                provider = self.bundle.model.continuation_repair.score_provider
                if provider is not None:
                    provider.reset()
                receipt['restoration'] = native.verify_live(self, before)
            except BaseException as error:
                receipt.update(status='failed', restoration_error=repr(error))
                raise
            finally:
                self._active_event, self.adam_ledger = previous_active, production_ledger
                observations.rename(output / 'response_observations')
                receipt['wall_s'] = time.perf_counter() - started
                write_json(output / 'RESULT.json', receipt)
        return receipt
