"""Single-candidate report counts inherited P5 separately from its three fits."""
import json
from experiments.adapt_cumulative_pilot.report import write_report
from experiments.tail_adapt_confirmation.runtime import write_json, WorkLedger
from test_adapt_cumulative_serving import execute, historical_fixture


def test_single_candidate_report_cost_history_and_output_schema(tmp_path):
    plan,inputs=historical_fixture(tmp_path)
    execute(tmp_path)
    plan['evaluation_inputs']=str(tmp_path/'inputs.json')
    write_json(tmp_path/'inputs.json',inputs)
    write_json(tmp_path/'COMMANDS.json',dict(prepare={'command':['fixture-prepare']}))
    ledger=WorkLedger(tmp_path/'SERVING_WORK.jsonl')
    op=ledger.reserve_counts(dict(scored_generation=384,warmup_generation=12,activation=6),'fixture');ledger.complete(op)
    base=tmp_path/'arms/CUMULATIVE';ledger=WorkLedger(base/'WORK.jsonl')
    startup=WorkLedger(base/'WORK.jsonl','startup')
    op=startup.reserve_counts(dict(response_forward=2,response_backward=2,adam=0),'startup');startup.complete(op)
    costs=[];versions={'P0':{'fixture':0},'P5':{'fixture':5}}
    for event in (5,6,7):
        features=[dict(record_id=f'r{i}') for i in range(128)]
        records=[dict(record_id=f'r{i}',**{'pass':p},optimizer_step_after=(event-1)*128+(p*128+i)//2,
            response_observation=dict(record_id=f'r{i}',loss=.5,continuation_repair=dict(
                continuation_high_count=1,continuation_low_count=2,continuation_active_response=1)))
            for p in range(2) for i in range(128)]
        training=dict(training_s=10.,checkpoint_save_s=.1,export_s=.1)
        write_json(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json',dict(status='completed',
            optimizer_steps=128,response_presentations=256,start_step=(event-1)*128,end_step=event*128,
            features=features,records=records,costs=training))
        op=ledger.reserve_counts(dict(adam=128,presentation=256,response_forward=256,response_backward=256,
            feedback_generation=128,teacher_preparation=128),'fixture');ledger.complete(op)
        names=['D0','D4']+[f'D{i}' for i in range(5,event+1)]
        refresh=dict(completed_event=event,for_event=event+1,status='fitted',version=f'P{event+1}',
            previous_version=f'P{event}',fit_wall_s=.01,fit_history=names)
        costs.append(dict(event=event,predictor_version=f'P{event}',training=training,collection_s=1.,
            teacher_preparation_s=2.,feature_persistence_s=.1,readout_before=.2,readout_after=.2,refresh=refresh))
        versions[f'P{event+1}']={'fixture':event+1}
        readouts=[dict(record_id=f'd{i}',response_ordinal=i,source_index=(event-1)*128+i,anchors=[],
            forecast=dict(blocks=[],allocations={},followers=[])) for i in range(64)]
        readcost={p:dict(wall_s=.2,work=dict(response_reads_completed=64,draft_forwards_completed=0)) for p in ('before','after')}
        eventroot=base/'events'/f'event_{event:03d}'
        write_json(eventroot/'TRANSITION.json',dict(status='completed',event=event,predictor_version=f'P{event}',
            rows=[],paired_blocks=[],response_readouts=readouts,selected_responses=64,costs=readcost))
        write_json(eventroot/'PREDICTOR_PUBLICATION.json',dict(event=event,deployed_version=f'P{event}',
            next_version=f'P{event+1}',refresh=refresh,history=dict(window=None,retention='cumulative',versions=versions,
            buckets=[dict(transition=name,cohort=dict(rows=0,blocks=0,responses=0)) for name in names])))
    write_json(base/'STATUS.json',dict(status='completed',events_completed=7,global_step=896,presentations=1792,
        event_costs=costs,worker_wall_s=40.,backend_loading_s=.1,trainer_loading_s=.1,
        final_state_check={'status':'passed'},checkpoint=str(base/'export'),recovery=str(base/'state.pt')))
    write_json(tmp_path/'CLOCK.json',dict(first_model_load_epoch=1.,processes=[dict(
        started_epoch=1.,ended_epoch=81.,physical_gpus=['A','B'],phase='fixture')]))
    result=write_report(plan)
    assert result['status']=='completed' and result['assessment']['automatic_adoption_rule'] is None
    output=tmp_path/'report'
    work=json.loads((output/'WORK_ACCOUNTING.json').read_text())
    assert work['committed_new']==dict(adam=384,presentations=768,feedback=384)
    assert work['new_readout_responses']==384 and work['new_serving']['completed']==396
    diagnostics=json.loads((output/'DIAGNOSTICS.json').read_text())
    assert diagnostics['refreshes']['successful']==3 and diagnostics['refreshes']['inherited_fit_count']==1
    assert diagnostics['refreshes']['newly_fitted_deployed']==2 and diagnostics['refreshes']['saved_only_fitted']==1
    c=json.loads((output/'COST_TOTALS.json').read_text())
    assert c['fit_s']==.03 and c['inherited_P5_fit_new_seconds']==0 and c['startup_forward']==2 and c['startup_adam']==0
    history=json.loads((output/'PREDICTOR_HISTORY_AFTER_006.json').read_text())['history']
    assert [b['label'] for b in history]==['D_init','D4','D5','D6']
    assert len(json.loads((output/'PREDICTOR_HISTORY_AFTER_007.json').read_text())['history'])==5
    assert len((output/'ALL_REPEATS.csv').read_text().splitlines())==385
    assert len((output/'HISTORICAL_REPEATS.csv').read_text().splitlines())==769
    assert (output/'P5.json').is_file() and (output/'P8.json').is_file()
