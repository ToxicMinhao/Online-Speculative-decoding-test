"""Own-boundary restoration, unaltered optimizer state, and extended accounting."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from experiments.adapt_common_score_confirmation import training as T
from experiments.adapt_common_score_pilot.test_training import boundary
from experiments.adapt_online_refresh_pilot import training as original
from experiments.ok_continuation.test_resume import runtime
from online_feedback.rng import capture_rng,restore_rng


def continuation_boundary(arm,event):
    state,_=boundary(arm,event)
    trainer=object.__new__(T.ContinuationTrainer)
    trainer.__dict__.update(vars(runtime(state)))
    trainer.experiment_arm=arm
    trainer.inherited_events=deepcopy(state['events'][:6])
    trainer.contract[T.SCHEMA]={'binding':'full','experiment_arm':arm}
    state['algorithm_contract']=deepcopy(trainer.contract)
    for row in state['events'][6:]: row[T.SCHEMA]=deepcopy(trainer.contract[T.SCHEMA])
    state['predictor_version']=('J' if arm=='COMMON_SCORE' else 'P')+str(event)
    state['predictor_model']={'fixture':True}
    return state,trainer


def test_original_stream_endpoints_and_no_extended_pilot_admission():
    assert T.event_input_slice(7)==slice(768,896)
    assert T.event_input_slice(58)==slice(7296,7424)
    for event in (0,59,True,7.):
        with pytest.raises(ValueError): T.event_input_slice(event)
    with pytest.raises(ValueError): original.event_input_slice(8)


@pytest.mark.parametrize('arm',T.ARMS)
@pytest.mark.parametrize('event',(7,58))
def test_boundary_requires_own_arm_counters_and_all_six_parent_events(arm,event):
    state,trainer=continuation_boundary(arm,event)
    assert trainer._validate_boundary_metadata(state,event)['presentations']==event*256
    assert trainer.event_numbers()==tuple(range(7,59))
    for field,value in (('experiment_arm','OTHER'),('global_step',event*128+1),('horizon',6656)):
        changed=deepcopy(state); changed[field]=value
        with pytest.raises(ValueError): trainer._validate_boundary_metadata(changed,event)
    changed=deepcopy(state); changed['events'][5]['predictor_version']='other'
    with pytest.raises(ValueError): trainer._validate_boundary_metadata(changed,event)
    changed=deepcopy(state); changed['predictor_version']='P0'
    with pytest.raises(ValueError): trainer._validate_boundary_metadata(changed,event)


@pytest.mark.parametrize('arm',T.ARMS)
def test_actual_scientific_loader_preserves_warm_adam_rng_and_counters(arm):
    before=capture_rng()
    try:
        state,trainer=continuation_boundary(arm,7)
        saved=deepcopy(state)
        trainer._load_scientific(state)
        original.validate_finite_state(state,trainer)
        assert not original.native.differences(dict(trainer.bundle.draft_model.state_dict()),state['draft_state_dict'])
        assert not original.native.differences(trainer.backend.optimizer.state_dict(),state['backend']['optimizer'])
        assert not original.native.differences(capture_rng(),state['rng'])
        assert (trainer.global_step,trainer.presentations,trainer.core._micro)==(896,1792,1792)
        assert trainer.core.accumulation_remainder==0
        # The loader must not alias mutable Adam counters from the retained parent.
        for moments in trainer.backend.optimizer.optimizer.state.values(): moments['step'].add_(1)
        assert not original.native.differences(state,saved)
    finally:
        restore_rng(before)


def test_predictor_replace_installs_fresh_object_and_observation_tap_only():
    trainer=object.__new__(T.ContinuationTrainer)
    trainer.experiment_arm='CURRENT'
    trainer.bundle=SimpleNamespace(model=SimpleNamespace())
    calls=[]
    def install(model,method,predictor):
        calls.append((method,deepcopy(predictor)))
        model.continuation_repair=SimpleNamespace()
    with patch.object(original,'install_adaptive_continuation',side_effect=install):
        trainer.replace_predictor({'coefficients':[1.]},'P7')
        first=trainer.bundle.model.continuation_repair
        trainer.replace_predictor({'coefficients':[2.]},'P8')
    assert first is not trainer.bundle.model.continuation_repair
    payload={name:torch.tensor([1.]) for name in ('beta','high','scores','native','candidate')}
    trainer.bundle.model.continuation_repair.coefficient_probe(payload)
    assert trainer._last_allocation=={name:[1.] for name in payload}
    assert calls==[('ADAPT',{'coefficients':[1.]}),('ADAPT',{'coefficients':[2.]})]


@pytest.mark.parametrize('arm',T.ARMS)
def test_full_restore_authenticates_e6_then_activates_next_publication(arm,monkeypatch,tmp_path):
    import json
    from safetensors.torch import save_file
    from experiments.adapt_common_score_confirmation.test_history import publication
    from experiments.adapt_common_score_confirmation.history import ContinuationHistory
    saved_rng=capture_rng()
    try:
        published=publication(arm,monkeypatch)
        history=ContinuationHistory.from_publication(published,arm,event=6)
        module=T.common_pilot if arm=='COMMON_SCORE' else T.current_pilot
        state,_=boundary(arm,6)
        original_config=tmp_path/'ADAPT.yaml'; original_config.write_text(state['config_text'])
        ancestor=tmp_path/'ancestor.json'; ancestor.write_text(json.dumps({'binding':'older'}))
        source=dict(binding='six',parent_plan=str(ancestor),configs={'ADAPT':str(original_config)})
        source_path=tmp_path/'PLAN.json'; source_path.write_text(json.dumps(source))
        prior_contract=module.experiment_contract(source,arm)
        state['algorithm_contract'][module.SCHEMA]=prior_contract
        state['algorithm_contract']['native_contract']={'unchanged':True}
        for event in state['events'][4:]: event[module.SCHEMA]=prior_contract
        state['predictor_version']=published['deployed_version']
        state['predictor_model']=deepcopy(history.versions[published['deployed_version']])
        recovery=tmp_path/'training_state.pt'; torch.save(state,recovery)
        export=tmp_path/'export'; export.mkdir()
        save_file(state['draft_state_dict'],export/'model.safetensors')
        pub_path=tmp_path/'PREDICTOR_PUBLICATION.json'; pub_path.write_text(json.dumps(published))
        trainer=object.__new__(T.ContinuationTrainer)
        trainer.__dict__.update(vars(runtime(state)))
        trainer.experiment_arm=arm
        trainer.source_plan=source
        trainer.parent_config_text=state['config_text']
        trainer.parent_recovery=recovery
        trainer.completed_event=6
        trainer.predictor_model,trainer.predictor_version=deepcopy(history.model),history.version
        p0_path=tmp_path/'P0.json'; p0_path.write_text(json.dumps(history.p0_model))
        trainer.plan=dict(binding='full',discount_model=str(p0_path),parents={arm:dict(plan=str(source_path),recovery=str(recovery),
            export=str(export),predictor_publication=str(pub_path))})
        trainer.native_contract={'native_contract':{'unchanged':True}}
        trainer.output_root=tmp_path/'trainer'; trainer.output_root.mkdir()
        trainer.strategy=SimpleNamespace(checkpoint_state_filter=lambda state:state)
        trainer.cfg=SimpleNamespace(run_id=state['run_id'])
        trainer.backend.state_dict=lambda:dict(model=dict(trainer.bundle.draft_model.state_dict()),
                                               optimizer=trainer.backend.optimizer.state_dict())
        trainer._restore(recovery)
        assert trainer.events==state['events'] and trainer.contract[T.SCHEMA]['parent_counters']==[768,1536,6]
        receipt=json.loads((trainer.output_root/'RESUME_CHECK.json').read_text())
        assert receipt['checkpoint_predictor_version']==published['deployed_version']
        assert receipt['active_predictor_version']==history.version
        assert receipt['exact_weights_optimizer_rng_counters_history']
        assert (trainer.global_step,trainer.presentations)==(768,1536)
        trainer.predictor_version=published['deployed_version']
        trainer.predictor_model=state['predictor_model']
        with pytest.raises(ValueError,match='next P7/J7'):
            trainer._restore(recovery)
    finally:
        restore_rng(saved_rng)
