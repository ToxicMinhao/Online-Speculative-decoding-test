"""Causal continuation of the exact published histories; CPU only."""
from copy import deepcopy
import json

import pytest

from experiments.adapt_common_score_confirmation import history as H
from experiments.adapt_cumulative_pilot import predictor as C
from experiments.adapt_online_refresh_pilot import predictor as R
from experiments.adapt_low_continuation_pilot import history as J
from experiments.adapt_low_continuation_pilot.test_history import model, seed_bucket


def publication(arm, monkeypatch):
    initial, fourth = seed_bucket('D0'), seed_bucket('D4')
    if arm == 'CURRENT':
        monkeypatch.setattr(C, 'EXPECTED_COHORT', initial['cohort'])
        monkeypatch.setattr(C, 'INITIAL_COHORT', H.cohort(initial['rows']+fourth['rows']))
        rolling = R.PredictorHistory(model(), initial)
        fourth['predictor_version'] = 'P0'
        refresh = rolling.complete_event(4, fourth)
        history = C.CumulativePredictorHistory.import_event4(dict(event=4, deployed_version='P0',
            next_version='P5', refresh=refresh, history=rolling.to_dict()))
    else:
        monkeypatch.setattr(J, 'SEED_COHORT', H.cohort(initial['rows']+fourth['rows']))
        monkeypatch.setattr(J, 'SEED_ROLES', {'HIGH':4,'LOW':4})
        monkeypatch.setattr(J, 'load_seed_buckets', lambda *_: deepcopy([initial,fourth]))
        document = dict(stages=[dict(evaluation_transition='D5', fitting_transitions=['D0','D4'],
            fitting_rows=8, status='available', fit={'status':'fitted'}, joint_model=model(), low_constant=0.)])
        history = J.JointPredictorHistory.import_seed(model(), document, '', '')
    for event in (5,6):
        bucket = H.make_bucket(f'D{event}', [], predictor_version=history.version)
        deployed = history.version
        refresh = history.complete_event(event,bucket)
    return dict(event=6,deployed_version=deployed,next_version=history.version,refresh=refresh,
                history=history.to_dict())


@pytest.mark.parametrize('arm',H.PILOT_TYPES)
def test_import_exact_e6_next_predictor_without_refit(arm,monkeypatch):
    parent=publication(arm,monkeypatch)
    saved=deepcopy(parent)
    monkeypatch.setattr(H,'fixed_scaler_fit',lambda *_: pytest.fail('No refit during restoration'))
    restored=H.ContinuationHistory.from_publication(parent,arm,event=6)
    assert restored.version==('P7' if arm=='CURRENT' else 'J7')
    assert restored.to_dict()==parent['history'] and parent==saved
    with pytest.raises(ValueError): H.ContinuationHistory.from_publication(parent,arm,event=7)
    with pytest.raises(ValueError): H.ContinuationHistory.from_publication(parent,'FOREIGN',event=6)
    summary=dict(parent,summary_only=True)
    with pytest.raises(ValueError,match='full private'):
        H.ContinuationHistory.from_publication(summary,arm,event=6)


@pytest.mark.parametrize('arm',H.PILOT_TYPES)
def test_every_event_to58_keeps_rows_fixed_scaler_and_publishes59(arm,monkeypatch):
    parent=publication(arm,monkeypatch)
    history=H.ContinuationHistory.from_publication(parent,arm,event=6)
    seed=deepcopy(history.buckets)
    seen=[]
    def fit(rows,p0):
        seen.append([r['transition'] for r in rows])
        candidate=deepcopy(p0); candidate.update(source={},intercept=float(len(rows)))
        return candidate,dict(status='fitted',wall_s=.01)
    monkeypatch.setattr(H,'fixed_scaler_fit',fit)
    for event in range(7,59):
        bucket=H.make_bucket(f'D{event}',[dict(record_id='reused-text-id',anchor=2,position=3,
            features=[0.]*12,target=event%2,role='LOW')],predictor_version=history.version)
        receipt=history.complete_event(event,bucket)
        assert history.complete_event(event,bucket)==receipt
        assert len(seen)==event-6
        assert history.buckets[:4]==seed
        assert receipt['fit_history']==['D0']+[f'D{i}' for i in range(4,event+1)]
        history=H.ContinuationHistory.from_dict(json.loads(json.dumps(history.to_dict())))
    assert history.version==('P59' if arm=='CURRENT' else 'J59')
    assert len(history.buckets)==56
    assert len({r['record_id'] for b in history.buckets[4:] for r in b['rows']})==52
    assert history.model['mean']==parent['history']['p0_model']['mean']
    with pytest.raises(ValueError): history.complete_event(59,dict(transition='D59',status='completed'))


@pytest.mark.parametrize('arm',H.PILOT_TYPES)
def test_fallback_retains_deployed_model_and_new_labels(arm,monkeypatch):
    history=H.ContinuationHistory.from_publication(publication(arm,monkeypatch),arm,event=6)
    before=deepcopy(history.model)
    monkeypatch.setattr(H,'fixed_scaler_fit',lambda *_:(None,dict(status='skipped',wall_s=0.)))
    bucket=H.make_bucket('D7',[],predictor_version=history.version)
    receipt=history.complete_event(7,bucket)
    assert history.model==before and history.version==receipt['previous_version']
    assert history.buckets[-1]==bucket
    H.ContinuationHistory.from_dict(history.to_dict())
    changed=deepcopy(bucket); changed['extra']='changed'
    with pytest.raises(ValueError): history.complete_event(7,changed)
    with pytest.raises(ValueError): history.complete_event(9,H.make_bucket('D9',[],predictor_version=history.version))


@pytest.mark.parametrize('arm',H.PILOT_TYPES)
def test_restore_rejects_missing_rows_scaler_or_future_publication(arm,monkeypatch):
    history=H.ContinuationHistory.from_publication(publication(arm,monkeypatch),arm,event=6)
    for mutation in ('summary','scaler','future','drop'):
        state=history.to_dict()
        if mutation=='summary': state['buckets'][0]['rows'].pop()
        elif mutation=='scaler': state['versions'][state['version']]['scale'][0]=2.
        elif mutation=='future': state['versions']['P59']=model()
        else: state['buckets'].pop()
        with pytest.raises((ValueError,KeyError)): H.ContinuationHistory.from_dict(state)
