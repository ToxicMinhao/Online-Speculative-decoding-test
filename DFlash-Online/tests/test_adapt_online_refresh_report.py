"""End-to-end CPU reduction of the seven-event receipt schema (no model work)."""
import json
from pathlib import Path

from experiments.adapt_online_refresh_pilot.report import write_report
from experiments.tail_adapt_confirmation.runtime import write_json, WorkLedger
from test_adapt_online_refresh_serving import execute
from experiments.repair_conditional_kl_pilot.test_evaluation import Backend, inputs


def test_full_report_uses_shared_once_and_saved_only_refresh_separately(tmp_path):
    execute(tmp_path,Backend())
    panel,warmups,*_=inputs()
    write_json(tmp_path/'inputs.json',dict(evaluation_requests=panel,warmup_requests=warmups))
    write_json(tmp_path/'COMMANDS.json',dict(prepare={'command':['fixture-prepare']},report={'call':'fixture-report'}))
    ledger=WorkLedger(tmp_path/'SERVING_WORK.jsonl')
    op=ledger.reserve_counts(dict(scored_generation=768,warmup_generation=24,activation=12),'fixture')
    ledger.complete(op)
    refreshes=[];versions={'P0':{'fixture':0}}
    for arm,event_numbers in [('BOOTSTRAP',[4]),('FROZEN',[5,6,7]),('ONLINE',[5,6,7])]:
        base=tmp_path/'arms'/arm;cost_rows=[]
        ledger=WorkLedger(base/'WORK.jsonl')
        for event in event_numbers:
            version='P0' if arm!='ONLINE' else f'P{event}'
            training_cost=dict(training_s=10.,checkpoint_save_s=.1,export_s=.1)
            features=[dict(record_id=f'r{i}') for i in range(128)]
            records=[dict(record_id=f'r{i}',pass_index=p,**{'pass':p},optimizer_step_after=(event-1)*128+(p*128+i)//2,
                response_observation=dict(record_id=f'r{i}',loss=.5,continuation_repair=dict(
                    continuation_high_count=1,continuation_low_count=2,continuation_active_response=1)))
                for p in range(2) for i in range(128)]
            write_json(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json',dict(
                status='completed',optimizer_steps=128,response_presentations=256,start_step=(event-1)*128,end_step=event*128,
                records=records,features=features,costs=training_cost))
            cost=dict(event=event,predictor_version=version,training=training_cost,collection_s=1.,
                      teacher_preparation_s=2.,feature_persistence_s=.1)
            op=ledger.reserve_counts(dict(adam=128,presentation=256,response_forward=256,response_backward=256,
                                          feedback_generation=128,teacher_preparation=128),'fixture')
            ledger.complete(op)
            if arm!='FROZEN':
                history_names={4:['D0','D4'],5:['D0','D4','D5'],6:['D4','D5','D6'],7:['D5','D6','D7']}[event]
                refresh=dict(completed_event=event,for_event=event+1,status='fitted',version=f'P{event+1}',
                             previous_version=version,fit_wall_s=.01,fit_history=history_names)
                refreshes.append(refresh);versions[f'P{event+1}']={'fixture':event+1}
                readouts=[dict(record_id=f'd{i}',response_ordinal=i,source_index=(event-1)*128+i,anchors=[],
                              forecast=dict(blocks=[],allocations={},followers=[])) for i in range(64)]
                readcost={phase:dict(wall_s=.2,work=dict(response_reads_completed=64,draft_forwards_completed=0))
                          for phase in ('before','after')}
                event_root=base/'events'/f'event_{event:03d}'
                write_json(event_root/'TRANSITION.json',dict(status='completed',event=event,predictor_version=version,
                    rows=[],paired_blocks=[],response_readouts=readouts,selected_responses=64,costs=readcost))
                write_json(event_root/'PREDICTOR_PUBLICATION.json',dict(event=event,deployed_version=version,
                    next_version=f'P{event+1}',refresh=refresh,history=dict(window=3,versions=versions,
                    buckets=[dict(transition=name,cohort=dict(rows=0,blocks=0,responses=0)) for name in history_names])))
                cost.update(readout_before=.2,readout_after=.2,refresh=refresh)
            cost_rows.append(cost)
        end=event_numbers[-1]
        write_json(base/'STATUS.json',dict(status='completed',events_completed=end,global_step=end*128,
            presentations=end*256,event_costs=cost_rows,worker_wall_s=20.,backend_loading_s=.1,
            trainer_loading_s=.1,final_state_check={'status':'passed'},checkpoint=str(base/'export'),
            recovery=str(base/'state.pt')))
    write_json(tmp_path/'CLOCK.json',dict(first_model_load_epoch=1.,processes=[dict(
        started_epoch=1.,ended_epoch=81.,physical_gpus=['A','B'],phase='fixture')]))
    result=write_report(dict(root=str(tmp_path),execution_commit='fixture',evaluation_inputs=str(tmp_path/'inputs.json')))
    assert result['status']=='completed' and result['decision']['selected']=='FROZEN'
    output=tmp_path/'report'
    work=json.loads((output/'WORK_ACCOUNTING.json').read_text())
    assert work['committed_physical']==dict(adam=896,presentations=1792,feedback=896)
    assert work['diagnostic_response_reads']==512 and work['diagnostic_forwards']==0
    diagnostics=json.loads((output/'DIAGNOSTICS.json').read_text())
    assert diagnostics['refreshes']['successful']==4 and diagnostics['refreshes']['successful_deployed']==3
    assert diagnostics['refreshes']['successful_saved_only']==1
    assert json.loads((output/'COST_TOTALS.json').read_text())['added']['fitting_s']==.04
    assert (output/'P8.json').is_file()
    assert len((output/'ALL_REPEATS.csv').read_text().splitlines())==769
    assert len((output/'ALLOCATION_ACTIVITY.csv').read_text().splitlines())==1793
    assert 'No eligible prospective observations' in (output/'REPORT.md').read_text()
