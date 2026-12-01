"""Prespecified pairing, multiplicity-safe response bootstrap and decision gates."""
from copy import deepcopy
import json

import numpy as np
import pytest

from experiments.adapt_online_refresh_pilot.analysis import (
    decision, mechanism_summary, prediction_summary, serving_accounting, summarize_serving,
)
from experiments.adapt_online_refresh_pilot.report import write_report


def serving_rows():
    rows=[]
    for ordinal in range(2):
        for repeat in range(3):
            for arm,calls,factor in [('FROZEN',10,1.),('ONLINE',9,.9)]:
                duration=(ordinal+1)*(repeat+1)*factor
                rows.append(dict(request_id=f'r{ordinal}',source_id=f'r{ordinal}',method=arm,phase='scored',
                    repeat=repeat,valid_measurement=True,errors=[],checkpoint_id=arm,physical_gpu_uuid='one-card',
                    output_tokens=101,committed_progress=100,verification_calls=calls,
                    native_accepted_draft_tokens=100-calls,accepted_draft_tokens=100-calls,finish_reason='eos',
                    request_latency_s=duration,native_generate_s=duration*.8,cache_maintenance_s=duration*.1))
    return rows


def follower(event, record, anchor=1, position=1, *, p=.75, target=1):
    return dict(event=event,record_id=record,response_ordinal=int(record[-1]),anchor=anchor,position=position,
                rho_P0=.5,rho_ONLINE=p,target=target)


def diagnostic_summary():
    return dict(pooled_prediction=prediction_summary([follower(5,'r0'),follower(6,'r1'),follower(7,'r2')],stratified=True),
        refreshes={'successful_deployed':3},prospective_allocation_l1=.1)


def test_serving_sums_repeated_request_means_and_preserves_common_draws():
    result=summarize_serving(serving_rows(),expected_requests=2)
    assert result['totals']['FROZEN']['request_latency_s']==6
    assert result['totals']['FROZEN']['residual_s']==pytest.approx(.6)
    assert result['totals']['FROZEN']['repeat_totals']['request_latency_s']==[3,6,9]
    c=result['contrasts']['ONLINE_vs_FROZEN']
    assert c['request_latency_s_degradation_pct']['value']==pytest.approx(-10.)
    assert c['verification_call_reduction_pct']['value']==pytest.approx(10.)
    assert c['native_accepted_per_call_difference']['value']==pytest.approx(91/9-90/10)
    assert c['wins']==2 and c['time_request_outcomes']['request_latency_s']['wins']==2
    assert result['bootstrap']['seed']==20261130 and result['bootstrap']['shared_across_metrics']


def test_exact_two_arm_schedule_accounting_rejects_changed_order_or_missing_warmup():
    rows=[]
    for repeat in range(3):
        for group in range(2):
            for position in range(2):
                common=dict(activation=4*repeat+2*group+position,repeat=repeat,group=group,
                    method=('FROZEN','ONLINE')[((repeat+group)%2+position)%2])
                rows.extend(dict(common,phase='warmup',request_id=f'w{i}') for i in range(2))
                rows.extend(dict(common,phase='scored',request_id=f'r{i}') for i in range(64*group,64*(group+1)))
    assert serving_accounting(rows)['scored']==768
    invalid=deepcopy(rows);invalid[0]['method']='ONLINE'
    with pytest.raises(ValueError,match='order'):serving_accounting(invalid)
    with pytest.raises(ValueError):serving_accounting(rows[1:])


@pytest.mark.parametrize('mutation',['invalid','missing','count','other_card'])
def test_bad_serving_evidence_cannot_enter_gains(mutation):
    rows=serving_rows()
    if mutation=='invalid':rows[0]['valid_measurement']=False
    elif mutation=='missing':rows.pop()
    elif mutation=='count':rows[0]['verification_calls']+=1
    else:rows[0]['physical_gpu_uuid']='another-card'
    with pytest.raises(ValueError):summarize_serving(rows,expected_requests=2)


def test_zero_calls_and_zero_other_time_serialize_without_nan():
    rows=serving_rows()
    for row in rows:
        row.update(output_tokens=1,committed_progress=0,verification_calls=0,
                   native_accepted_draft_tokens=0,accepted_draft_tokens=0)
        row['native_generate_s']=row['request_latency_s']-row['cache_maintenance_s']
    result=summarize_serving(rows,expected_requests=2)
    assert result['contrasts']['ONLINE_vs_FROZEN']['verification_call_reduction_pct']['value'] is None
    json.dumps(result,allow_nan=False)


def test_equal_response_block_follower_weighting_not_equal_event():
    rows=[follower(5,'r0',1,1,p=.9),follower(5,'r0',1,2,p=.9),follower(5,'r0',2,1,p=.1),
          follower(6,'r1',p=.8),follower(6,'r2',p=.8)]
    result=prediction_summary(rows,stratified=True)
    assert result['mean_probabilities']['ONLINE']==pytest.approx((.5+.8+.8)/3)
    assert result['eligible_rows']==5 and result['eligible_blocks']==4 and result['eligible_responses']==3
    assert result['predictions'][0]['sample_weight']==pytest.approx(1/12)
    assert result['response_losses'][0]['ONLINE_mean_probability']==pytest.approx(.5)


def test_response_bootstrap_preserves_multiplicity_and_strata():
    rows=[follower(5,'r0',p=.1),follower(5,'r1',p=.9),follower(6,'r2',p=.6),
          follower(6,'r3',p=.8),follower(6,'r4',p=.95),follower(7,'r5',p=.7)]
    result=prediction_summary(rows,stratified=True)
    losses=result['response_losses']
    rng=np.random.Generator(np.random.PCG64(20261130))
    draws=np.concatenate([indices[rng.integers(0,len(indices),(2000,len(indices)))]
        for indices in (np.array([0,1]),np.array([2,3,4]),np.array([5]))],axis=1)
    delta=np.array([r['P0_log_loss']-r['ONLINE_log_loss'] for r in losses])
    expected=np.quantile(delta[draws].mean(1),[.025,.975]).tolist()
    assert result['ONLINE_over_P0']['log_loss']['ci95']==expected
    # Collapsing duplicate response IDs produces a different, invalid interval.
    wrong=np.quantile([delta[np.unique(draw)].mean() for draw in draws],[.025,.975]).tolist()
    assert not np.allclose(expected,wrong)
    same_id=[follower(5,'r0'),follower(6,'r0'),follower(7,'r0')]
    assert prediction_summary(same_id,stratified=True)['eligible_responses']==3


def test_decision_uses_unrounded_point_and_three_required_conditions():
    serving=summarize_serving(serving_rows(),expected_requests=2)
    diagnostics=diagnostic_summary()
    assert decision(serving,diagnostics)['selected']=='ONLINE'
    metric=serving['contrasts']['ONLINE_vs_FROZEN']['request_latency_s_degradation_pct']
    metric.update(value=.1,ci95=[-.2,.3])
    assert decision(serving,diagnostics)['selected']=='ONLINE'
    assert not decision(serving,diagnostics)['degradation_bound_supported']
    metric['value']=.100000001
    assert decision(serving,diagnostics)['selected']=='FROZEN'
    metric['value']=0.
    diagnostics['prospective_allocation_l1']=0.
    assert decision(serving,diagnostics)['selected']=='FROZEN'
    diagnostics=diagnostic_summary();diagnostics['refreshes']['successful_deployed']=0
    assert not decision(serving,diagnostics)['eligible_observations_and_deployed_refresh_available']
    diagnostics=diagnostic_summary();diagnostics['pooled_prediction']['ONLINE_over_P0']['log_loss']['value']=0.
    assert decision(serving,diagnostics)['selected']=='FROZEN'
    diagnostics['pooled_prediction']=prediction_summary([])
    assert decision(serving,diagnostics)['selected']=='FROZEN'


def test_mechanism_empty_responses_and_signed_prefix_counts():
    allocations={a:{'coefficients':v,'effective_coefficients':[x/2 for x in v]}
                 for a,v in [('P0',[1.,1.]),('ONLINE',[.5,1.5])]}
    bucket=dict(event=5,selected_responses=2,response_readouts=[
        dict(record_id='r0',response_ordinal=0,anchors=[1,2],forecast=dict(
            blocks=[dict(scores={'P0':1.,'ONLINE':2.}),dict(scores={'P0':3.,'ONLINE':2.})],
            allocations=allocations,native_high_mass=2.)),
        dict(record_id='r1',response_ordinal=1,anchors=[],forecast=dict(blocks=[],allocations={}))],
        paired_blocks=[dict(high=True,has_error=True,Y_full=-2,useful_repair=False,lost_prefix=2,beyond_K=0,crossed_next=False)])
    result=mechanism_summary(bucket)
    assert result['zero_anchor_responses']==1 and result['totals']['score_signed_sum']==0
    assert result['totals']['coefficients_l1']==1 and result['totals']['coefficients_moved_mass']==.5
    assert result['prefix_by_origin_role']['HIGH']['lost_prefix_blocks']==1
    assert result['prefix_by_origin_role']['HIGH']['lost_prefix']==2


def test_incomplete_report_never_invents_results(tmp_path):
    result=write_report(dict(root=str(tmp_path),execution_commit='cpu-fixture'))
    assert result['status']=='incomplete' and result['decision'] is None
    receipt=json.loads((tmp_path/'report/INCOMPLETE.json').read_text())
    assert receipt['efficacy'] is None
    assert 'not completed' in (tmp_path/'report/REPORT.md').read_text()
