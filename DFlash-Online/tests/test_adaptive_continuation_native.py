"""Event-three identity, warm-parent sequencing and bounded native orchestration."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from experiments.adaptive_continuation_pilot import native as module


def event_fixture(arm='TAIL'):
    rows = []
    features = [dict(record_id=f'r{i}') for i in range(128)]
    allocation = dict.fromkeys(('changed_positions','changed_blocks','weight_moved',
        'prefix_weight_before','prefix_weight_after','mass_error_abs_sum','delta_numerator',
        'mass_violations','bounds_violations','support_violations','nonfinite_values'), 0)
    for ordinal in range(256):
        rid = features[ordinal % 128]['record_id']
        anchors = [dict(positions=[[4, 8]], keep_mask=[[True, True]])]
        observation = dict(record_id=rid, sampled_anchors=anchors, loss=1.,
            ratio_metrics={'repair_pair_auxiliary':[.2, 1.], 'objective_loss':[1.,1.]},
            sum_metrics={}, prefix_allocation=allocation, continuation_repair={'continuation_active_response':0.})
        rows.append(dict(record_id=rid, **{'pass':ordinal//128}, sampled_anchors=anchors,
            optimizer_stepped=bool(ordinal % 2), optimizer_step_after=256+(ordinal+1)//2,
            learning_rate=3e-4 if ordinal % 2 else None, metrics={'loss':1.},
            response_observation=observation))
    contract = {'arm':arm}
    event = dict(status='completed',method=arm,dataset='OpenCodeInstruct',event_id='event_003',
        objective='osd_first_error',passes=2,response_presentations=256,optimizer_steps=128,
        start_step=256,end_step=384,reduction='response_mean',features=features,records=rows,
        **{module.SCHEMA:contract})
    trainer = SimpleNamespace(arm=arm,contract={module.SCHEMA:contract},retained_event=None)
    return event, trainer


def test_complete_event3_keeps_native_counters_and_schedule():
    event, trainer = event_fixture()
    assert module.validate_event(event,trainer,completed=True)['end_step']==384
    trainer.retained_event=deepcopy(event)
    assert module.validate_event(event,trainer)['schedule_checked']
    changed=deepcopy(event);changed['records'][5]['sampled_anchors'][0]['positions'][0][0]=5
    with pytest.raises(ValueError,match='schedule differs'):
        module.validate_event(changed,trainer)


@pytest.mark.parametrize('field,value',[('event_id','event_002'),('start_step',128),
    ('end_step',256),('optimizer_steps',127),('method','CONTROL')])
def test_old_pilot_or_incomplete_event_is_not_relabelled(field,value):
    event, trainer=event_fixture();event[field]=value
    with pytest.raises(ValueError):module.validate_event(event,trainer)


def test_observation_flags_and_nonfinite_values_are_rejected():
    for change in ('missing_pair','nonfinite','failed_allocation'):
        event,trainer=event_fixture();obs=event['records'][0]['response_observation']
        if change=='missing_pair':del obs['ratio_metrics']['repair_pair_auxiliary']
        elif change=='nonfinite':obs['continuation_repair']['continuation_active_response']=float('nan')
        else:obs['prefix_allocation']['mass_violations']=1
        with pytest.raises(ValueError):module.validate_event(event,trainer)


def test_constructor_restores_control_before_installing_new_score(tmp_path):
    parent=tmp_path/'parent.json';parent.write_text(json.dumps({'binding':'p'*64}))
    config=tmp_path/'parent.yaml';config.write_text('run_id: parent\n')
    discount=tmp_path/'discount.json';discount.write_text('{}')
    plan=dict(root=str(tmp_path),binding='a'*64,parent_plan=str(parent),parent_config=str(config),
        original_config=str(config),parent_recovery=str(tmp_path/'state.pt'),
        parent_recovery_identity={'bytes':1,'sha256':'fixed'},discount_model=str(discount),
        configs={a:str(config) for a in module.ARMS})
    order=[]
    def construct(trainer,path,output,**kwargs):
        assert kwargs['resume_state']==Path(plan['parent_recovery'])
        trainer.output_root=Path(output);trainer.output_root.mkdir()
        trainer.bundle=SimpleNamespace(model=SimpleNamespace())
        trainer.contract={'old_CONTROL_contract':True}
        order.append('restore_complete_parent')
    def install(model,arm,model_data):
        assert order==['restore_complete_parent'];order.append('install_'+arm)
    with patch.object(module.SpecForgeEventTrainer,'__init__',construct), \
         patch('experiments.adaptive_continuation_pilot.resources.verify_sealed_inputs'), \
         patch.object(module.AdaptiveTrainer,'_install_counted_step'), \
         patch.object(module.AdaptiveTrainer,'_install_counted_backward'), \
         patch('online_feedback.adaptive_continuation.install_adaptive_continuation',install):
        trainer=module.AdaptiveTrainer(plan,'ADAPT',tmp_path/'trainer',qualification_only=True)
    assert order==['restore_complete_parent','install_ADAPT']
    assert trainer.contract['old_CONTROL_contract'] is True
    assert trainer.contract[module.SCHEMA]['parent_counters']==[256,512,2]
    assert trainer.contract[module.SCHEMA]['final_counters']==[384,768,3]


def test_parent_context_preserves_original_control_contract():
    trainer=SimpleNamespace(parent_config_text='original-control',parent_algorithm_contract={'old':1},
        parent_plan={'binding':'original-binding'},original_config_text='original-native',backend=object())
    state={'events':[{'event_id':'event_001'}, {'event_id':'event_002'}]}
    before=deepcopy(state);context=module.parent_context(trainer,state)
    assert context.fork_arm=='CONTROL' and context.fork_binding=='original-binding'
    assert context.config_text=='original-control'
    assert context.parent_validation['parent_history_digest']==module.parent_native.history_digest(state['events'][:1])
    assert state==before


def test_parent_history_change_stops_before_native_tensor_validation():
    event,trainer=event_fixture()
    history=[{'event_id':'event_001'}, {'event_id':'event_002'}]
    trainer.config_text='config';trainer.parent_history_digest=module.parent_native.history_digest(history)
    state=dict(config_text='config',algorithm_contract=trainer.contract,
        global_step=384,presentations=768,events=[*history,event])
    state['events'][0]={'event_id':'rewritten'}
    with patch.object(module.native,'validate_snapshot') as validate:
        with pytest.raises(ValueError,match='immutable CONTROL parent history'):
            module.validate_boundary(state,trainer)
        validate.assert_not_called()


def test_event3_boundary_reuses_real_native_tensor_optimizer_rng_checks():
    from test_full_k_training import own_state
    state, arguments = own_state('K',3)
    event, trainer = event_fixture()
    # Native fixture has 58 small BF16 tensors and all Adam moments, with no GPU.
    event['features'] = state['events'][2]['features']
    for row, source in zip(event['records'],state['events'][2]['records']):
        row['record_id'] = source['record_id']
        row['response_observation']['record_id'] = source['record_id']
    state['events'][2] = event
    parent_contract = deepcopy(state['algorithm_contract'])
    parent_contract.pop(module.native.CONTRACT_KEY)
    parent_contract[module.FORK_CONTRACT_KEY] = {'original_CONTROL':True}
    parent_contract[module.OLD_CONTRACT_KEY] = {'original_PAIR':True}
    trainer.parent_algorithm_contract = parent_contract
    trainer.contract = {**parent_contract,module.SCHEMA:event[module.SCHEMA]}
    trainer.config_text = state['config_text']
    trainer.original_config_text = arguments['original_config_text']
    trainer.binding = arguments['binding']
    trainer.backend = SimpleNamespace(optimizer=SimpleNamespace(recipe=arguments['expected_recipe']))
    trainer.parent_history_digest = module.parent_native.history_digest(state['events'][:2])
    state['algorithm_contract'] = trainer.contract
    # Validator checks one retained CUDA RNG byte-vector structurally, without initializing CUDA.
    state['rng']['cuda'] = [torch.tensor([1,2,3],dtype=torch.uint8)]
    before = deepcopy(state)
    checked = module.validate_boundary(state,trainer)
    assert checked['global_step'] == 384 and checked['adam_state_entries'] == 58
    assert not module.native.differences(state,before)
    next(iter(state['backend']['optimizer']['optimizer_state_dict']['state'].values()))['step'] -= 1
    with pytest.raises(ValueError,match='Adam counter differs'):
        module.validate_boundary(state,trainer)


def test_qualification_is_always_three_cases_even_with_no_activity(tmp_path):
    plan=dict(root=str(tmp_path),binding='a'*64,qualification_result=str(tmp_path/'qualification/RESULT.json'))
    arms=[]
    def case(plan,arm,output,ledger,reference=None):
        arms.append(arm);ledger.complete(ledger.reserve(arm))
        return dict(status='completed',counters=[257,514],restoration_exact=True,
                    gradient_changed=False,BF16_weights_changed=False)
    with patch('experiments.adaptive_continuation_pilot.resources.boundary'), \
         patch('experiments.prefix_guard.qualify.pin_retained_graph_runtime'), \
         patch.object(module,'qualify_case',case):
        result=module.qualify(plan)
    assert arms==['TAIL','CONST','ADAPT']
    assert result['temporary_adam_steps']==3 and result['temporary_presentations']==6
    assert result['qualification_uses_stream_indices']==[256,257]
    calls=json.loads((tmp_path/'ADAM_LEDGER.json').read_text())['calls']
    assert len(calls)==3 and all(r['status']=='completed' for r in calls)


def test_changed_or_missing_shared_packets_stop_without_replacement(tmp_path):
    shared=tmp_path/'shared';shared.mkdir();(shared/'STATUS.json').write_text('{"status":"completed"}')
    rows=[]
    for i in range(128):
        path=shared/f'{i}.pt';path.write_text(str(i))
        rows.append(dict(path=str(path),identity=module.identity(path),source_index=256+i))
    manifest=shared/'FEATURE_IDENTITIES.json';manifest.write_text(json.dumps(rows))
    plan=dict(root=str(tmp_path),feature_manifest=str(manifest))
    assert len(module.shared_features(plan))==128
    Path(rows[0]['path']).write_text('changed')
    with pytest.raises(ValueError,match='bytes changed'):module.shared_features(plan)
    assert len(json.loads(manifest.read_text()))==128


def test_failed_training_and_close_preserve_original_error(tmp_path):
    qualification=tmp_path/'qualification.json';qualification.write_text('{"status":"passed","binding":"b"}')
    plan=dict(root=str(tmp_path),qualification_result=str(qualification),binding='b',execution_commit='c')
    trainer=SimpleNamespace(work={'response_forwards':1},
        train_event=lambda *a:(_ for _ in ()).throw(ValueError('original failure')),
        close=lambda:(_ for _ in ()).throw(RuntimeError('close failure')))
    with patch.object(module,'shared_features',return_value=[{'path':'fixture'}]), \
         patch.object(module,'AdaptiveTrainer',return_value=trainer), \
         patch.object(module.pair_training,'discarded_startup',return_value={}), \
         patch('experiments.prefix_guard.qualify.pin_retained_graph_runtime'), \
         patch('experiments.adaptive_continuation_pilot.resources.boundary'):
        with pytest.raises(ValueError,match='original failure'):module.train(plan,'TAIL')
    result=json.loads((tmp_path/'arms/TAIL/STATUS.json').read_text())
    assert result['status']=='failed' and 'close failure' in result['close_error']
    assert result['actual_work']['response_forwards']==1


def test_checks_do_not_initialize_cuda():
    assert not torch.cuda.is_initialized()


def test_export_comparison_reports_exact_bf16_changes_and_layers(tmp_path):
    from safetensors.torch import save_file
    a = {'layers.0.weight':torch.tensor([1.,2.,3.],dtype=torch.bfloat16),
         'layers.1.weight':torch.tensor([4.,5.],dtype=torch.bfloat16),
         'norm.weight':torch.tensor([1.],dtype=torch.bfloat16)}
    b = {key:value.clone() for key,value in a.items()}
    b['layers.0.weight'][1] = 2.5
    b['layers.1.weight'][0] = 3.
    first, second = tmp_path/'first.safetensors',tmp_path/'second.safetensors'
    save_file(a,first); save_file(b,second)
    before = (module.identity(first),module.identity(second))
    result = module.compare_export_pair(first,second)
    assert result['totals']['coordinates'] == 6
    assert result['totals']['changed_coordinates'] == 2
    assert result['totals']['changed_tensors'] == 2
    assert result['totals']['squared_difference'] == 1.25
    assert result['totals']['squared_reference'] == 56
    assert result['layers']['layer_0']['squared_difference'] == .25
    assert result['layers']['layer_1']['squared_difference'] == 1
    assert result['layers']['norm']['changed_coordinates'] == 0
    assert before == (module.identity(first),module.identity(second))
    assert not torch.cuda.is_initialized()


def test_export_comparison_authenticates_all_three_final_endpoints(tmp_path):
    from safetensors.torch import save_file
    plan = dict(root=str(tmp_path),execution_commit='cpu-fixture')
    for ordinal,arm in enumerate(module.ARMS):
        root = tmp_path/'arms'/arm; export = root/'export'; export.mkdir(parents=True)
        save_file({'layers.0.weight':torch.tensor([ordinal],dtype=torch.bfloat16)},export/'model.safetensors')
        (root/'STATUS.json').write_text(json.dumps(dict(status='completed',global_step=384,
            presentations=768,completed_event=3,checkpoint=str(export),
            checkpoint_identity=module.identity(export/'model.safetensors'))))
    result=module.compare_exports(plan)
    assert result['status']=='completed' and set(result['sources'])==set(module.ARMS)
    assert set(result['comparisons'])=={'CONST_versus_TAIL','ADAPT_versus_TAIL','ADAPT_versus_CONST'}
    assert result['extra_model_forwards']==result['extra_optimizer_steps']==0
    # Authentication failure remains a failed receipt and never changes an export.
    altered=tmp_path/'arms/ADAPT/export/model.safetensors'
    save_file({'layers.0.weight':torch.tensor([9],dtype=torch.bfloat16)},altered)
    with pytest.raises(ValueError,match='changed after its training receipt'):
        module.compare_exports(plan)
    assert json.loads((tmp_path/'analysis/EXPORT_COMPARISON.json').read_text())['status']=='failed'


def test_export_comparison_rejects_incompatible_or_nonfinite_tensors(tmp_path):
    from safetensors.torch import save_file
    first,second=tmp_path/'first.safetensors',tmp_path/'second.safetensors'
    save_file({'weight':torch.ones(2,dtype=torch.bfloat16)},first)
    for bad in (torch.ones(3,dtype=torch.bfloat16),torch.ones(2,dtype=torch.float32),
                torch.tensor([1.,float('nan')],dtype=torch.bfloat16)):
        save_file({'weight':bad},second)
        with pytest.raises(ValueError):module.compare_export_pair(first,second)
