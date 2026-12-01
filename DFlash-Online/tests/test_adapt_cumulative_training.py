"""Focused CPU checks for the exact E4 origin and three-event continuation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import pytest
import torch

from experiments.adapt_cumulative_pilot import campaign as C, training as T, predictor as P
from experiments.adapt_online_refresh_pilot import campaign as original, training as old_training
from experiments.adapt_online_refresh_pilot import predictor as old_predictor
from experiments.ok_continuation.test_resume import runtime
from online_feedback.rng import capture_rng, restore_rng
from test_adapt_online_refresh_predictor import fixture, next_bucket
from test_adapt_online_refresh_training import boundary_fixture, mock_campaign, FakeTrainer
from test_full_k_training import own_state


def small_publication(monkeypatch):
    """Real fitter/history with small CPU rows; production counts stay strict."""
    model, initial = fixture()
    history = old_predictor.PredictorHistory(model, initial)
    receipt = history.complete_event(4, next_bucket(initial, 4))
    monkeypatch.setattr(P, 'EXPECTED_COHORT', initial['cohort'])
    monkeypatch.setattr(P, 'INITIAL_COHORT', old_predictor.cohort(
        [row for bucket in history.buckets for row in bucket['rows']]))
    return dict(event=4, deployed_version='P0', next_version='P5',
                refresh=receipt, history=history.to_dict())


def cumulative_campaign(tmp_path, monkeypatch):
    plan = mock_campaign(tmp_path, monkeypatch)
    publication = small_publication(monkeypatch)
    source = dict(plan, binding='original PR70')
    original.write_json(tmp_path/'PR70_PLAN.json', source)
    original.write_json(tmp_path/'E4_PUBLICATION.json', publication)
    plan.update(parent_plan=str(tmp_path/'PR70_PLAN.json'),
        parents={'CUMULATIVE':{'recovery':'original-E4-state','export':'original-E4-export'}},
        parent_predictor_publication=str(tmp_path/'E4_PUBLICATION.json'))
    monkeypatch.setitem(sys.modules, 'experiments.adapt_cumulative_pilot.runtime',
                        SimpleNamespace(boundary=lambda plan: {'status':'passed'}))
    class CountedTrainer(FakeTrainer):
        def __init__(self, *args, adam_ledger, **kwargs):
            super().__init__(*args, **kwargs)
            self.ledger = adam_ledger
            # P5 must be present when the trainer is loaded, before startup.
            if len(self.events) == 4:
                assert self.predictor_version == 'P5'
                assert self.predictor_model == publication['history']['versions']['P5']
        def train_event(self, *args, **kwargs):
            for _ in range(128):
                operation = self.ledger.reserve('ADAPT')
                self.ledger.complete(operation)
            return super().train_event(*args, **kwargs)
    monkeypatch.setattr(C, 'CumulativeTrainer', CountedTrainer)
    return plan, publication


def test_only_three_candidate_events_start_from_publication_p5(tmp_path, monkeypatch):
    plan, publication = cumulative_campaign(tmp_path, monkeypatch)
    result = C.run_arm(plan)
    assert result['status'] == 'completed'
    assert (result['global_step'], result['presentations'], result['events_completed']) == (896,1792,7)
    assert FakeTrainer.trained == [('CUMULATIVE',5,'P5'),('CUMULATIVE',6,'P6'),('CUMULATIVE',7,'P7')]
    assert FakeTrainer.starts == [('CUMULATIVE',4,2)]
    work = result['work']['completed']
    assert work['production.adam'] == 384
    assert work['production.presentation'] == 768
    assert work['production.feedback_generation'] == 384
    assert work['production.diagnostic_response_forward'] == 384
    assert work['startup.response_forward'] == work['startup.response_backward'] == 2
    assert work['startup.adam'] == 0
    final = original.read(tmp_path/'arms/CUMULATIVE/events/event_007/PREDICTOR_PUBLICATION.json')
    assert final['next_version'] == 'P8' and final['deployed_version'] == 'P7'
    assert [b['transition'] for b in final['history']['buckets']] == ['D0','D4','D5','D6','D7']
    assert final['history']['versions']['P5'] == publication['history']['versions']['P5']
    assert [r['completed_event'] for r in final['history']['refreshes']] == [4,5,6,7]
    assert original.read(plan['parent_predictor_publication']) == publication
    assert list((tmp_path/'arms').iterdir()) == [tmp_path/'arms/CUMULATIVE']
    assert not list(tmp_path.glob('arms/*/events/*/loop/features/*.pt'))
    for event in (5,6):
        assert not (tmp_path/f'arms/CUMULATIVE/trainer/events/event_{event:03d}/training_state.pt').exists()
    assert (tmp_path/'arms/CUMULATIVE/trainer/events/event_007/training_state.pt').exists()


@pytest.mark.parametrize('phase', ['trained','labels_ready','predictor_published','completed'])
def test_candidate_resume_preserves_phase_predictor_and_work(tmp_path, monkeypatch, phase):
    plan, _ = cumulative_campaign(tmp_path, monkeypatch)
    ordinary = original.save_phase
    failed = False
    def interrupted(path, record, current, **fields):
        nonlocal failed
        ordinary(path, record, current, **fields)
        if current == phase and not failed:
            failed = True
            raise RuntimeError('simulated completed-boundary interruption')
    monkeypatch.setattr(original, 'save_phase', interrupted)
    with pytest.raises(RuntimeError, match='simulated'):
        C.run_arm(plan)
    monkeypatch.setattr(original, 'save_phase', ordinary)
    result = C.run_arm(plan, resume=True)
    assert FakeTrainer.trained == [('CUMULATIVE',5,'P5'),('CUMULATIVE',6,'P6'),('CUMULATIVE',7,'P7')]
    work = result['work']['completed']
    assert work['production.adam'] == 384 and work['production.presentation'] == 768
    assert work['production.feedback_generation'] == work['production.diagnostic_response_forward'] == 384
    assert work['startup.adam'] == 0
    history = C.load_history(plan, 'CUMULATIVE', result)
    assert history.version == 'P8'
    assert [b['transition'] for b in history.buckets] == ['D0','D4','D5','D6','D7']
    assert len(history.refreshes) == 4
    assert C.run_arm(plan, resume=True) == result


def test_changed_original_diagnostic_selection_fails_before_loading(tmp_path, monkeypatch):
    plan, _ = cumulative_campaign(tmp_path, monkeypatch)
    original.write_json(tmp_path/'shifted.json', {'5':list(range(64))})
    plan['diagnostic_inputs'] = str(tmp_path/'shifted.json')
    with pytest.raises(ValueError, match='exact original PR70'):
        C.run_arm(plan)
    assert not FakeTrainer.trained and not (tmp_path/'arms').exists()


def test_original_e4_metadata_checked_before_new_contract_and_exact_restore(tmp_path):
    from safetensors.torch import save_file
    rng = capture_rng()
    try:
        shared, context = boundary_fixture(event=4)
        shared.update(predictor_version='P0', predictor_model={'original':'P0'})
        ancestor, _ = own_state('K', 3)
        assert ancestor['events'] == shared['events'][:3]
        trainer = runtime(shared)
        trainer.__class__ = T.CumulativeTrainer
        trainer.arm, trainer.experiment_arm = 'ADAPT', 'CUMULATIVE'
        trainer.cfg = SimpleNamespace(run_id='fixture')
        trainer.strategy = SimpleNamespace(checkpoint_state_filter=lambda state: dict(state))
        trainer.backend.state_dict = lambda: dict(model=trainer.bundle.draft_model.state_dict(),
            optimizer=trainer.backend.optimizer.state_dict())
        trainer.output_root = tmp_path
        trainer.parent_recovery, trainer.shared_recovery = tmp_path/'E3.pt', tmp_path/'E4.pt'
        torch.save(ancestor, trainer.parent_recovery)
        torch.save(shared, trainer.shared_recovery)
        export = tmp_path/'export'
        export.mkdir()
        save_file(shared['draft_state_dict'], export/'model.safetensors')
        config = tmp_path/'original.yaml'
        config.write_text(shared['config_text'])
        original.write_json(tmp_path/'P0.json', shared['predictor_model'])
        trainer.source_plan = dict(configs={'ADAPT':str(config)}, discount_model=str(tmp_path/'P0.json'),
                                   binding='authentic PR70')
        original.write_json(tmp_path/'PR70_PLAN.json', trainer.source_plan)
        trainer.plan = dict(parent_plan=str(tmp_path/'PR70_PLAN.json'), binding='new cumulative',
                           parents={'CUMULATIVE':{'export':str(export)}})
        trainer.original_config_text = ancestor['config_text']
        trainer.pilot_contract = ancestor['algorithm_contract']
        trainer.parent_algorithm_contract = {'historical':True}
        trainer.pilot_plan = dict(configs={'ADAPT':str(config)}, binding='historical E3')
        trainer.pr70_contract = deepcopy(context.contract)
        trainer.completed_event, trainer.predictor_version = 4, 'P5'
        def original_e3_gate(state, original_context):
            assert original_context.arm == 'ADAPT'
            assert not old_training.native.differences(ancestor, state)
            assert T.SCHEMA not in trainer.contract
        with patch.object(old_training.pilot, 'validate_boundary', original_e3_gate):
            trainer._restore(trainer.shared_recovery)
        assert trainer.global_step == 512 and trainer.presentations == 1024
        assert trainer.events == shared['events'] == trainer.inherited_events
        assert trainer.events[3]['experiment_arm'] == 'BOOTSTRAP'
        assert trainer.event_numbers() == (5,6,7)
        assert T.SCHEMA in trainer.contract and T.SCHEMA not in shared['algorithm_contract']
        assert not old_training.native.differences(shared['rng'], capture_rng())
        receipt = original.read(tmp_path/'RESUME_CHECK.json')
        assert receipt['exact_weights_optimizer_rng_counters_history']
        assert receipt['extra_optimizer_steps'] == 0 and receipt['predictor_version'] == 'P5'
        # A new label or modified original config cannot be attached to E4.
        trainer.parent_events = ancestor['events']
        for changed in ('experiment_arm', 'config_text', 'predictor_version'):
            bad = deepcopy(shared)
            bad[changed] = 'CUMULATIVE'
            with pytest.raises(ValueError):
                T.validate_shared_boundary(bad, trainer)
    finally:
        restore_rng(rng)


def test_own_boundary_preserves_four_original_events_and_explicit_metadata():
    state, context = boundary_fixture(arm='CUMULATIVE', event=7)
    trainer = object.__new__(T.CumulativeTrainer)
    trainer.__dict__.update(vars(context))
    trainer.inherited_events = deepcopy(state['events'][:4])
    trainer.contract[T.SCHEMA] = {'binding':'new cumulative'}
    for event in state['events'][4:]:
        event[T.SCHEMA] = trainer.contract[T.SCHEMA]
    assert trainer._validate_boundary_metadata(state, 7)['inherited_events'] == 4
    state['events'][3]['predictor_version'] = 'P5'
    with pytest.raises(ValueError, match='four inherited events'):
        trainer._validate_boundary_metadata(state, 7)
