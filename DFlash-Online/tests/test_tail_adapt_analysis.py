"""Prespecified latency decision and correct-horizon descriptive diagnostics."""

from copy import deepcopy
import math

import numpy as np
import pytest

from experiments.tail_adapt_confirmation.analysis import (
    ARMS, STAGES, analyze_stage, serving_accounting, summarize_diagnostics, summarize_serving,
)
from experiments.continuation_credit_cpu.records import block_roles


def serving_rows():
    rows = []
    for ordinal in range(2):
        for repeat in range(3):
            for arm, calls, factor in [('TAIL', 10, 1.), ('ADAPT', 9, .9)]:
                duration = (ordinal+1)*(repeat+1)*factor
                rows.append(dict(request_id=f'r{ordinal}', source_id=f'r{ordinal}', method=arm, phase='scored',
                    repeat=repeat, valid_measurement=True, errors=[], checkpoint_id=arm, physical_gpu_uuid='one-card',
                    output_tokens=101, committed_progress=100, verification_calls=calls,
                    native_accepted_draft_tokens=100-calls, accepted_draft_tokens=100-calls,
                    finish_reason='eos', request_latency_s=duration, native_generate_s=duration*.8,
                    cache_maintenance_s=duration*.1))
    return rows


def test_serving_uses_summed_request_means_and_shared_draws():
    result = summarize_serving(serving_rows(), expected_requests=2)
    assert result['totals']['TAIL']['request_latency_s'] == 6
    assert result['totals']['TAIL']['residual_s'] == pytest.approx(.6)
    assert result['totals']['TAIL']['repeat_totals']['request_latency_s'] == [3, 6, 9]
    contrast = result['contrasts']['ADAPT_vs_TAIL']
    assert contrast['verification_call_reduction_pct']['value'] == pytest.approx(10.)
    assert contrast['request_latency_s_degradation_pct']['value'] == pytest.approx(-10.)
    assert contrast['wins'] == 2 and result['decision']['selected'] == 'ADAPT'
    assert result['totals']['ADAPT']['native_accepted_per_call'] == pytest.approx(91/9)
    assert result['bootstrap']['draws'] == 10000
    assert result['bootstrap']['shared_across_metrics']


def test_selection_uses_unrounded_point_not_confidence_or_drafting_veto():
    rows = serving_rows()
    # ADAPT is faster on one request and slower on the other; its observed
    # average passes while its paired interval does not establish the bound.
    for row in rows:
        if row['method'] == 'ADAPT':
            base = (int(row['request_id'][1:])+1)*(row['repeat']+1)
            row['request_latency_s'] = base*(.8 if row['request_id']=='r0' else 1.1)
            row['native_generate_s'] = row['request_latency_s']*.8
    result = summarize_serving(rows, expected_requests=2)
    assert result['decision']['selected'] == 'ADAPT'
    assert not result['decision']['degradation_bound_supported']
    for row in rows:
        if row['method'] == 'ADAPT':
            row['request_latency_s'] = (int(row['request_id'][1:])+1)*(row['repeat']+1)*1.00100001
    assert summarize_serving(rows, expected_requests=2)['decision']['selected'] == 'TAIL'


def test_final_schedule_is_exactly_two_arms_four_groups_three_repeats():
    rows = []
    for repeat in range(3):
        for group in range(4):
            for position in range(2):
                arm = ARMS[((repeat+group)%2+position)%2]
                common = dict(activation=repeat*8+group*2+position, repeat=repeat, group=group, method=arm)
                rows.extend(dict(common, phase='warmup', request_id=f'w{i}') for i in range(2))
                rows.extend(dict(common, phase='scored', request_id=f'r{i}') for i in range(group*256,(group+1)*256))
    assert serving_accounting(rows) == dict(scored=6144, warmups=48, activations=24, completed=6192, valid=6192)
    rows[0]['method'] = 'ADAPT'
    with pytest.raises(ValueError, match='order'):
        serving_accounting(rows)


@pytest.mark.parametrize('mutation', ['invalid', 'missing', 'count'])
def test_serving_incomplete_or_invalid_measurements_are_not_gains(mutation):
    rows = serving_rows()
    if mutation == 'invalid':
        rows[0]['valid_measurement'] = False
    elif mutation == 'missing':
        rows.pop()
    else:
        rows[0]['verification_calls'] += 1
    with pytest.raises(ValueError):
        summarize_serving(rows, expected_requests=2)


def block(pattern):
    labels = list(range(16))
    proposals = [token+100 if 0<i<=len(pattern) and pattern[i-1]=='E' else token for i,token in enumerate(labels)]
    valid = [False]+[True]*len(pattern)+[False]*(15-len(pattern))
    positions = [dict(position=i, canonical=labels[i], prediction=proposals[i], rival=labels[i]+100,
        correct=labels[i]==proposals[i], margin=2*math.atanh(.8) if labels[i]==proposals[i] else -1.,
        support_fp32=.8 if labels[i]==proposals[i] else 0., margin_tie=False) for i in range(1,len(pattern)+1)]
    data = dict(labels=labels,proposals=proposals,valid=valid,positions=positions,m=len(pattern))
    role = block_roles(data)
    data['roles'] = dict(labels=labels,valid=valid,prefix=[0<i<=role['L'] for i in range(16)],
        repair=[i==role['e'] for i in range(16)],H=role['K']-role['L'] if role['has_error'] else 0,
        **{key:role[key] for key in ('L','e','K','m')})
    return data


def stage(arm, event, *, empty=False):
    bindings, before, after, forecasts = [], {}, {}, {}
    for ordinal in range(16):
        record_id = f'{arm}-{event}-{ordinal}'
        # Include fifteen zero-anchor responses; they must stay in the
        # within-trajectory denominator but not the eligible forecast cohort.
        anchors = [10,20,30] if ordinal == 0 and not empty else []
        bindings.append(dict(record_id=record_id,ordinal=ordinal,anchors=anchors))
        common = dict(status='passed',record_id=record_id,anchors=anchors)
        before[record_id] = dict(common,blocks=[block(p) for p in ('ECECC','EECCC','CCC')] if anchors else [])
        patterns = ('CCCCC','CECCC','CEC') if arm=='TAIL' else ('CCECC','EECCC','CCC')
        after[record_id] = dict(common,blocks=[block(p) for p in patterns] if anchors else [])
        forecasts[record_id] = dict(record_id=record_id,followers=[dict(anchor=10,position=j,rho_CONST=.5,rho_ADAPT=.75)
                                                               for j in (4,5)] if anchors else [])
    return dict(arm=arm,event=event,bindings=bindings,before=before,after=after,forecasts=forecasts)


def model():
    return dict(mean=[0.]*12,scale=[1.]*12,coefficients=[0.]*12,intercept=0.,constant=.5)


def test_own_trajectory_roles_and_one_event_tail_forecasts_remain_distinct():
    tail, _, _ = analyze_stage(stage('TAIL',4), model())
    adapt, _, _ = analyze_stage(stage('ADAPT',4), model())
    assert tail['mechanism']['responses'] == 16
    high = tail['mechanism']['groups']['HIGH']['totals']
    assert high['Y_full'] == 5 and high['useful_repair'] == 1 and high['beyond_K'] == 3
    no_error = tail['mechanism']['groups']['NO_ERROR']['totals']
    assert no_error['lost_prefix'] == 2 and no_error['origin_errors'] == 0
    assert no_error['useful_repair_rate'] is None
    assert 'prediction' not in adapt
    assert tail['prediction']['eligible_responses'] == 1
    assert tail['prediction']['metrics']['ADAPT']['brier'] == .0625
    assert not any('contrast' in key for key in tail['mechanism'])


def test_pooled_forecasts_retain_stage_boundaries_and_no_refitting(monkeypatch):
    import experiments.continuation_credit_cpu.prediction as fitting
    monkeypatch.setattr(fitting, '_fit_logistic', lambda *a,**k: (_ for _ in ()).throw(AssertionError('refit')))
    stages = [stage(arm,event) for arm in ARMS for event in STAGES]
    result = summarize_diagnostics(stages,model())
    assert result['pooled_prediction']['eligible_rows'] == 8
    assert result['pooled_prediction']['eligible_responses'] == 4
    assert result['pooled_mechanism']['TAIL']['responses'] == 64
    assert {row['response_ordinal'] for row in result['pooled_prediction']['predictions']} == {0,16,32,48}
    changed = deepcopy(stages)
    changed[4]['after'] = changed[4]['before']
    assert summarize_diagnostics(changed,model())['pooled_prediction'] == result['pooled_prediction']
    empty,_,_ = analyze_stage(stage('TAIL',4,empty=True),model())
    assert empty['prediction']['status'] == 'unavailable'


def test_changed_anchor_geometry_is_rejected():
    data=stage('TAIL',4)
    data['after']['TAIL-4-0']['anchors'] = [10,20,31]
    with pytest.raises(ValueError,match='geometry'):
        analyze_stage(data,model())
