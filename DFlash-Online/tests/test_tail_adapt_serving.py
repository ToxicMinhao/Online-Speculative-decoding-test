"""Real final-serving executor: retained slots, unknown work and raw failures."""

from collections import Counter
import json
from pathlib import Path

import pytest

from experiments.tail_adapt_confirmation import serving


def requests(count=1024, offset=0):
    return [dict(request_id=f'r{i+offset:04}',source_id=f's{i+offset}',request_index=i,panel_ordinal=i,
        prompt_ids=[i+offset+1],stop_token_ids=[151645,151643],max_new_tokens=2048) for i in range(count)]


class Ledger:
    def __init__(self):
        self.calls = Counter()

    def call(self, counts, label, function, *args, **kwargs):
        self.calls.update(counts)
        return function(*args, **kwargs)


class Backend:
    def generate(self, *args, **kwargs):
        return {'fixture': 'returned'}


def measured(record, request, checkpoint, canonical, slot):
    return dict(slot,request_id=request['request_id'],checkpoint_id=checkpoint,source_id=request['source_id'],
        output_tokens=10,verification_calls=3,accepted_draft_tokens=6,native_accepted_draft_tokens=6,
        committed_progress=9,finish_reason='eos',request_latency_s=1.,native_generate_s=.9,cache_maintenance_s=.01), []


def fixture(tmp_path, monkeypatch):
    root = tmp_path/'evaluation'
    panel, warmups = requests(), requests(2, 2000)
    plan = dict(execution_commit='fixture',devices={'A':'fixed-card'},canonical_provenance={})
    checkpoints = {arm:'/'+arm for arm in serving.METHODS}
    monkeypatch.setattr(serving, 'check_reference', lambda *a,**k: None)
    def execute(**kwargs):
        defaults=dict(activate=None,boundary=lambda slot:None,ledger=Ledger())
        defaults.update(kwargs)
        return serving.execute(plan,root,panel,warmups,{r['request_id']:{} for r in panel},
            {r['request_id']:{} for r in warmups},checkpoints,**defaults)
    return root, panel, warmups, checkpoints, execute


def test_resume_executes_only_two_missing_slots_and_charges_retry_warmups(tmp_path, monkeypatch):
    root,panel,warmups,checkpoints,execute = fixture(tmp_path,monkeypatch)
    def interrupted(slot):
        raise RuntimeError('before activation')
    with pytest.raises(RuntimeError,match='before activation'):
        execute(boundary=interrupted)
    planned=[(slot,r) for entry in serving.schedule(panel) for slot,r in serving.slots_for(entry,panel,warmups)]
    retained=[]
    for slot,request in planned[:-2]:
        row,_=measured({},request,checkpoints[slot['method']],{},slot)
        row.update(physical_gpu_uuid='fixed-card',valid_measurement=True,errors=[],
            raw_path=str(root/'raw'/(serving.label_for(slot)+'.json')))
        retained.append(row)
    (root/'MEASUREMENTS.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in retained))
    status=serving.read(root/'STATUS.json')
    status.update(attempted=6190,returned=6190,completed_valid=6190)
    serving.write_json(root/'STATUS.json',status)
    original_read=serving.read
    monkeypatch.setattr(serving,'read',lambda path: {} if Path(path).parent.name=='raw' else original_read(path))
    monkeypatch.setattr(serving,'measure',measured)
    def activate(*args,**kwargs):
        serving.append_json(root/'ACTIVATIONS.jsonl',{'fixture':'resume'})
        return Backend()
    monkeypatch.setattr(serving,'_activation',activate)
    ledger=Ledger()
    result=execute(resume=True,ledger=ledger)
    assert result['status']=='completed' and result['completed_valid']==6192
    assert ledger.calls==Counter(scored_generation=2,resume_warmup_generation=2)
    assert len((root/'MEASUREMENTS.jsonl').read_text().splitlines())==6192
    assert len((root/'RETRY_MEASUREMENTS.jsonl').read_text().splitlines())==2


def test_returned_invalid_record_is_saved_and_cannot_be_replayed(tmp_path, monkeypatch):
    root,_,_,_,execute=fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(serving,'_activation',lambda *a,**k:Backend())
    def malformed(*args):
        raise KeyError('metadata')
    monkeypatch.setattr(serving,'measure',malformed)
    ledger=Ledger()
    with pytest.raises(ValueError,match='malformed_returned_record'):
        execute(ledger=ledger)
    status=serving.read(root/'STATUS.json')
    assert [status[k] for k in ('attempted','returned','invalid','unknown')]==[1,1,1,0]
    row=json.loads((root/'MEASUREMENTS.jsonl').read_text())
    assert not row['valid_measurement'] and Path(row['raw_path']).exists()
    with pytest.raises(ValueError,match='reconciliation'):
        execute(resume=True,ledger=ledger)
    assert ledger.calls==Counter(warmup_generation=1)


def test_unknown_native_call_stops_without_automatic_reexecution(tmp_path, monkeypatch):
    root,_,_,_,execute=fixture(tmp_path,monkeypatch)
    class InterruptedBackend:
        def generate(self,*args,**kwargs):
            raise RuntimeError('native interruption')
    monkeypatch.setattr(serving,'_activation',lambda *a,**k:InterruptedBackend())
    ledger=Ledger()
    with pytest.raises(RuntimeError,match='native interruption'):
        execute(ledger=ledger)
    status=serving.read(root/'STATUS.json')
    assert status['unknown']==1 and status['attempted']==1
    with pytest.raises(ValueError,match='reconciliation'):
        execute(resume=True,ledger=ledger)
    assert ledger.calls==Counter(warmup_generation=1)
