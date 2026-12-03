"""Extended deterministic selection and unchanged causal prefix labels."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.adapt_common_score_confirmation import readout as R
from experiments.adapt_online_refresh_pilot import readout as original
from experiments.adapt_low_continuation_pilot.test_history import compact, forecasts, model
from online_feedback.rng import capture_rng, restore_rng
from experiments.ok_continuation.resume import differences


def test_original_selections_retained_and_extended_without_training_rng():
    before=capture_rng()
    choices=R.choose_inputs()
    assert {key:choices[key] for key in original.choose_inputs()}==original.choose_inputs()
    assert choices.keys()=={str(event) for event in range(4,59)}
    for event in range(4,59):
        assert len(set(choices[str(event)]))==64
        assert min(choices[str(event)]) >=(event-1)*128
        assert max(choices[str(event)]) <event*128
    assert not differences(before,capture_rng())


def test_seal_event58_anchors_preserves_rng_and_64_response_budget(tmp_path):
    event=58; features=[]
    for index in range((event-1)*128,event*128):
        path=tmp_path/f'{index}.pt'
        raw=dict(record_id=str(index),input_ids=torch.arange(80).reshape(1,-1),loss_mask=torch.ones(1,80))
        torch.save(raw,path)
        features.append(dict(source_index=index,record_id=str(index),path=str(path)))
    def sample(length,mask,device,*,max_valid_anchors):
        selected=torch.randperm(length-1)[:max_valid_anchors].sort().values.reshape(1,-1)
        return selected,torch.ones_like(selected,dtype=torch.bool)
    trainer=SimpleNamespace(bundle=SimpleNamespace(draft_model=torch.nn.Linear(1,1)),
        _batch=lambda raw:SimpleNamespace(tensors=raw),_original_sampler=sample)
    before=capture_rng()
    receipt=R.seal_bindings(trainer,features,R.choose_inputs()['58'],tmp_path/'BINDINGS.json',event=58)
    assert not differences(before,capture_rng())
    assert receipt['responses']==64 and receipt['blocks']==4096
    assert receipt['maximum_response_forwards']==128
    assert receipt['draft_forwards']==receipt['backwards']==receipt['optimizer_steps']==0


def test_common_join_at58_preserves_saved_features_and_full_prefix_labels():
    before,binding=compact(['XXCXC','CXCXC'])
    after,_=compact(['CCCXC','XCCCC'])
    saved=forecasts(before,binding); saved['predictor_version']='J58'
    data=dict(bindings=[binding],before={'response':before},after={'response':after},
        forecasts={'response':saved},predictor_version='J58',costs={})
    with patch.object(R,'load_stage',return_value=data):
        bucket=R.complete_transition('unused',event=58,arm='COMMON_SCORE')
    assert [row['target'] for row in bucket['rows']]==[1,0,0]
    assert bucket['rows'][0]['features']==saved['followers'][0]['features']
    assert bucket['rows'][0]['record_id']=='["D58","response"]'
    assert set(bucket['prospective_metrics'])=={'HIGH','LOW'}


def test_same_native_reader_uses_declared_current_or_common_scorer():
    with patch.object(R,'_read_boundary',return_value={}) as call:
        R.read_boundary(None,{},'unused',phase='before',event=58,arm='CURRENT')
        assert call.call_args.kwargs['score_fn'] is None
        R.read_boundary(None,{},'unused',phase='before',event=58,arm='COMMON_SCORE',
            shadow_model=model(),shadow_version='P57',low_constant=.2)
        assert call.call_args.kwargs['score_fn'].keywords['shadow_version']=='P57'
    with pytest.raises(ValueError):
        R.read_boundary(None,{},'unused',phase='before',event=58,arm='COMMON_SCORE')
