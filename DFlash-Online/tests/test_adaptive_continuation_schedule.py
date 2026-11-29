from collections import Counter
import json
from pathlib import Path
import pytest
from experiments.adaptive_continuation_pilot.serving import schedule
from experiments.adaptive_continuation_pilot.resources import AdamLedger, verify_sealed_inputs
from experiments.adaptive_continuation_pilot.launch import phase_specs
from experiments.continuation_repair_pilot.configuration import digest
from experiments.ok_coding.storage import identity


def requests():
    return [dict(request_id=str(i),prompt_ids=[i],request_index=i,panel_ordinal=i,
                 max_new_tokens=2048,stop_token_ids=[151645,151643]) for i in range(128)]


def test_prescribed_three_arm_order_and_coverage():
    rows=schedule(requests())
    expected=[('TAIL','CONST','ADAPT'),('ADAPT','CONST','TAIL'),
              ('CONST','ADAPT','TAIL'),('TAIL','ADAPT','CONST'),
              ('ADAPT','TAIL','CONST'),('CONST','TAIL','ADAPT')]
    assert [tuple(r['method'] for r in rows[i:i+3]) for i in range(0,18,3)]==expected
    coverage=Counter((r['repeat'],r['method'],q) for r in rows for q in r['request_ids'])
    assert len(coverage)==1152 and set(coverage.values())=={1}
    assert sum(r['warmups'] for r in rows)==36
    assert all(sum(r['method']==arm and r['position']==pos for r in rows)==2
               for arm in ('TAIL','CONST','ADAPT') for pos in range(3))


def test_adam_attempts_are_not_erased_and_caps_are_per_arm(tmp_path):
    path=tmp_path/'adam.json'
    for arm in ('TAIL','CONST','ADAPT'):
        ledger=AdamLedger(path,phase='qualification',arm=arm)
        token=ledger.reserve(arm)
        if arm!='ADAPT':ledger.complete(token)
        with pytest.raises(ValueError):ledger.reserve(arm)
    state=json.loads(path.read_text())
    assert len(state['calls'])==3 and state['calls'][-1]['status']=='attempted'
    ledger=AdamLedger(path,phase='training',arm='TAIL')
    for _ in range(128):ledger.complete(ledger.reserve('TAIL'))
    with pytest.raises(ValueError):ledger.reserve('TAIL')
    AdamLedger(path,phase='training',arm='CONST').reserve('CONST')


def test_parent_readout_precedes_training_and_evaluation_is_last():
    phases=phase_specs()
    names=[r[0] for r in phases]
    assert names[:3]==['collection','qualification','parent_readout']
    assert names[3:6]==['training_TAIL','training_CONST','training_ADAPT']
    assert phases[-1]==('evaluation','serving',[],'A')


def test_frozen_discount_and_plan_mutations_are_rejected(tmp_path):
    fields = ('feedback_inputs','evaluation_inputs','discount_model','parent_config',
              'original_config','canonicals','warmup_canonicals')
    plan = {}
    for name in (*fields,'TAIL','CONST','ADAPT'):
        path=tmp_path/(name+'.json')
        path.write_text(json.dumps({'kind':name,'value':0.5}))
        plan[name]=str(path)
    plan['configs']={arm:plan.pop(arm) for arm in ('TAIL','CONST','ADAPT')}
    plan['sealed_files']={path:identity(path) for path in
        [*(plan[name] for name in fields),*plan['configs'].values()]}
    plan['binding']=digest(plan)
    assert verify_sealed_inputs(plan)['status']=='passed'
    model=Path(plan['discount_model']);original=model.read_bytes()
    model.write_text(json.dumps({'kind':'discount_model','value':0.6}))
    with pytest.raises(ValueError,match='sealed predictor'):
        verify_sealed_inputs(plan)
    model.write_bytes(original)
    plan['new_setting']=True
    with pytest.raises(ValueError,match='sealed pilot plan'):
        verify_sealed_inputs(plan)
