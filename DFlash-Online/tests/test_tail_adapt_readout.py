"""Input-only selection, native anchor reuse and bounded live-model readouts."""

from collections import Counter
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.tail_adapt_confirmation import readout
from experiments.tail_adapt_confirmation.training import WarmConfirmationTrainer
from online_feedback.recipe import OnlineRecipe
from online_feedback.rng import capture_rng
from online_feedback.storage import write_json
from online_feedback.adaptive_continuation import FEATURE_NAMES
from online_feedback.training import SpecForgeEventTrainer


def discount_model():
    return dict(feature_names=list(FEATURE_NAMES), mean=[0.] * 12, scale=[1.] * 12,
                coefficients=[0.] * 12, intercept=0., constant=.5)


def fake_receipt(binding, endpoint):
    n = len(binding['anchors'])
    work = dict(response_reads_attempted=1, response_reads_completed=1,
        draft_forwards_attempted=int(n > 0), draft_forwards_completed=int(n > 0),
        head_calls_attempted=(n+7)//8, head_calls_completed=(n+7)//8, blocks_completed=n,
        backwards=0, optimizer_steps=0, teacher_forwards=0, feedback_generations=0, serving_generations=0)
    return dict(status='passed', endpoint=endpoint, record_id=binding['record_id'],
        anchors=binding['anchors'], feature_identity=binding['feature_identity'], blocks=[None]*n,
        work=work, rng_before='fixed', rng_after='fixed', parameters_unchanged=True,
        gradients_unchanged=True, runtime_restored=True, rng_preserved=True)


def test_stage_input_selection_is_fixed_and_does_not_consume_global_rng():
    before = np.random.get_state()
    first = readout.choose_inputs()
    assert first == readout.choose_inputs()
    assert np.array_equal(before[1], np.random.get_state()[1])
    for event in readout.STAGES:
        indices = first[str(event)]
        assert len(indices) == len(set(indices)) == 16
        assert indices == sorted(indices)
        assert min(indices) >= (event - 1) * 128 and max(indices) < event * 128


def test_anchor_sealing_uses_native_sampler_and_preserves_rng(tmp_path):
    indices = readout.choose_inputs()['4']
    features = []
    for index in range(384, 512):
        path = tmp_path / f'{index}.pt'
        if index in indices:
            torch.save(dict(record_id=str(index), input_ids=torch.arange(45).reshape(1, -1),
                loss_mask=torch.zeros(1, 45) if index == indices[0] else torch.ones(1, 45)), path)
        features.append(dict(path=str(path), record_id=str(index), source_index=index, identity={'retained': index}))
    def sampler(length, loss_mask, device, max_valid_anchors):
        random.random(); np.random.random()
        selected = torch.randperm(length - 1)[:max_valid_anchors].sort().values[None]
        return selected, torch.ones_like(selected, dtype=torch.bool)
    trainer = SimpleNamespace(bundle=SimpleNamespace(draft_model=torch.nn.Linear(1, 1)),
        _batch=lambda raw: SimpleNamespace(tensors=raw), _original_sampler=sampler)
    before = capture_rng()
    first = readout.seal_bindings(trainer, features, indices, tmp_path/'first.json', arm='TAIL', event=4)
    after = capture_rng()
    second = readout.seal_bindings(trainer, features, indices, tmp_path/'second.json', arm='TAIL', event=4)
    assert before['python'] == after['python']
    assert np.array_equal(before['numpy'][1], after['numpy'][1]) and torch.equal(before['torch'], after['torch'])
    assert first['features'] == second['features']
    assert first['features'][0]['anchors'] == []
    assert all(len(row['anchors']) == 32 for row in first['features'][1:])
    assert first['maximum_response_forwards'] == 30 and first['draft_forwards'] == 0
    with pytest.raises(FileExistsError):
        readout.seal_bindings(trainer, features, indices, tmp_path/'first.json', arm='TAIL', event=4)


class Endpoint:
    fail_at = None
    instances = []

    def __init__(self, model, *, endpoint, maximum_length, allowed_endpoints):
        self.model, self.endpoint = model, endpoint
        self.maximum_length = maximum_length
        self.work, self.count = Counter(), 0
        self.instances.append(self)

    def read_response(self, binding, path):
        self.count += 1
        receipt = fake_receipt(binding, self.endpoint)
        if self.count == self.fail_at:
            receipt['status'] = 'failed'
            receipt['work']['response_reads_completed'] = 0
            receipt['work']['draft_forwards_completed'] = 0
        self.work.update(receipt['work'])
        write_json(path, receipt)
        if receipt['status'] == 'failed':
            raise ValueError('fixture interrupted forward')
        return receipt

    def close(self):
        return dict(status='passed', parameters_unchanged=True, modes_unchanged=True, optimizer_created=False)


def native_trainer(model):
    """Use the real trainer's config validation without constructing a runtime."""
    trainer = object.__new__(WarmConfirmationTrainer)
    trainer.bundle = SimpleNamespace(model=model)
    trainer.recipe = OnlineRecipe(optimizer='bf16_adamw', kl_precision='bfloat16', weight_decay=.01)
    trainer.objective = 'osd_first_error'
    trainer.cfg = SimpleNamespace(model=SimpleNamespace(torch_dtype='bfloat16'),
        data=SimpleNamespace(max_length=4096), training=SimpleNamespace(
            lr_scheduler='constant', warmup_ratio=0., optimizer_cpu_offload=False,
            strategy='dflash', batch_size=1, fsdp_sharding='NO_SHARD',
            tp_size=1, sp_ulysses_size=1, sp_ring_size=1, loss_type='dflash',
            lk_loss_type=None, total_steps=7424, max_steps=7424, accumulation_steps=2))
    SpecForgeEventTrainer._validate_config(trainer)
    assert not hasattr(trainer, 'config')
    return trainer


def boundary_fixture(tmp_path):
    trainer = native_trainer(object())
    path = tmp_path/'feature.pt'
    path.write_bytes(b'fixture')
    stat = path.stat()
    bindings = dict(arm='TAIL', event=4, features=[dict(ordinal=i, record_id=str(i), anchors=[] if i == 0 else [1],
        feature_path=str(path), feature_identity=dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)) for i in range(16)])
    return trainer, bindings


def test_live_readouts_share_model_and_only_tail_before_records_forecasts(tmp_path, monkeypatch):
    Endpoint.fail_at = None; Endpoint.instances.clear()
    monkeypatch.setattr(readout, 'ReadOnlyEndpoint', Endpoint)
    calls = []
    def score(receipt, binding, discounts):
        calls.append(binding['ordinal'])
        return dict(wall_s=.1, followers=[])
    monkeypatch.setattr(readout, 'score_parent_receipt', score)
    trainer, bindings = boundary_fixture(tmp_path)
    before = readout.read_boundary(trainer, bindings, tmp_path/'before.json', phase='before',
        arm='TAIL', event=4, discounts=discount_model())
    after = readout.read_boundary(trainer, bindings, tmp_path/'after.json', phase='after', arm='TAIL', event=4)
    assert calls == list(range(16))
    assert all(endpoint.model is trainer.bundle.model for endpoint in Endpoint.instances)
    assert all(endpoint.maximum_length == trainer.cfg.data.max_length == 4096
               for endpoint in Endpoint.instances)
    assert before['work']['draft_forwards_completed'] == after['work']['draft_forwards_completed'] == 15
    assert before['work']['backwards'] == after['work']['optimizer_steps'] == 0
    assert len(list((tmp_path/'before').glob('SCORING_*.json'))) == 16
    assert not list((tmp_path/'after').glob('SCORING_*.json'))


def test_readout_failure_keeps_partial_accounting_and_original_record(tmp_path, monkeypatch):
    Endpoint.fail_at = 3
    monkeypatch.setattr(readout, 'ReadOnlyEndpoint', Endpoint)
    trainer, bindings = boundary_fixture(tmp_path)
    with pytest.raises(ValueError, match='interrupted'):
        readout.read_boundary(trainer, bindings, tmp_path/'after.json', phase='after', arm='TAIL', event=4)
    saved = json.loads((tmp_path/'after.json').read_text())
    assert saved['status'] == 'failed' and len(saved['receipts']) == 2
    assert saved['work']['response_reads_attempted'] == 3
    assert saved['work']['response_reads_completed'] == 2
    assert saved['unattempted_response_reads'] == 13
    assert json.loads((tmp_path/'after/002.json').read_text())['status'] == 'failed'
    Endpoint.fail_at = None


def test_readout_setup_failure_is_saved_before_any_forward(tmp_path, monkeypatch):
    def fail_before_forward(*args, **kwargs):
        raise RuntimeError('readout setup failed')
    monkeypatch.setattr(readout, 'ReadOnlyEndpoint', fail_before_forward)
    trainer, bindings = boundary_fixture(tmp_path)
    with pytest.raises(RuntimeError, match='readout setup failed'):
        readout.read_boundary(trainer, bindings, tmp_path/'before.json', phase='before',
            arm='TAIL', event=4, discounts=discount_model())
    saved = json.loads((tmp_path/'before.json').read_text())
    assert saved['status'] == 'failed' and saved['receipts'] == [] and saved['work'] == {}
    assert saved['unattempted_response_reads'] == 16
    assert saved['unattempted_response_forwards'] == 15
    assert not list((tmp_path/'before').glob('*.json'))


def test_native_trainer_and_real_readout_adapter_complete_without_config_alias(tmp_path):
    from test_continuation_value_native import fixture

    adapter, template, _, _, _ = fixture(tmp_path, blocks=1)
    trainer = native_trainer(adapter.model)
    raw = torch.load(template['feature_path'], map_location='cpu', weights_only=True)
    features = []
    for ordinal in range(16):
        path = tmp_path/f'packet_{ordinal}.pt'
        record_id = f'response_{ordinal}'
        torch.save(dict(raw, record_id=record_id), path)
        stat = path.stat()
        features.append(dict(ordinal=ordinal, record_id=record_id, feature_path=str(path),
            anchors=[] if ordinal == 0 else [0],
            feature_identity=dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)))
    before_rng = capture_rng()
    result = readout.read_boundary(trainer, dict(arm='TAIL', event=4, features=features),
        tmp_path/'native_after.json', phase='after', arm='TAIL', event=4)
    assert result['status'] == 'completed'
    assert result['work']['response_reads_completed'] == 16
    assert result['work']['draft_forwards_completed'] == 15
    assert result['work']['backwards'] == result['work']['optimizer_steps'] == 0
    assert result['closure']['modes_unchanged'] and result['closure']['parameters_unchanged']
    assert trainer.bundle.model.training and trainer.bundle.model.costs == {'existing': 7}
    assert torch.equal(before_rng['torch'], capture_rng()['torch'])
