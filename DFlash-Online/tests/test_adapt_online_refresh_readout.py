"""Input-only diagnostic sampling, live boundary plumbing and matched targets."""

from collections import Counter
from copy import deepcopy
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.adapt_online_refresh_pilot import readout
from online_feedback.adaptive_continuation import FrozenDiscount
from online_feedback.rng import capture_rng
from online_feedback.storage import write_json
from test_adaptive_continuation_readout import compact_fixture, discount_model, fake_receipt


def test_input_selection_is_fixed64_per_event_and_consumes_no_training_rng():
    before = capture_rng()
    selected = readout.choose_inputs()
    assert selected == readout.choose_inputs()
    after = capture_rng()
    assert before['python'] == after['python']
    assert np.array_equal(before['numpy'][1], after['numpy'][1])
    assert torch.equal(before['torch'], after['torch'])
    assert list(selected) == ['4', '5', '6', '7']
    for event, indices in selected.items():
        assert len(indices) == len(set(indices)) == 64 and indices == sorted(indices)
        assert (int(event) - 1) * 128 <= min(indices) < max(indices) < int(event) * 128


def test_native_anchor_sampling_keeps_empty_responses_and_all_rng(tmp_path):
    indices = readout.choose_inputs()['4']
    features, calls = [], []
    for index in range(384, 512):
        path = tmp_path / f'{index}.pt'
        if index in indices:
            torch.save(dict(record_id=str(index), input_ids=torch.arange(85).reshape(1, -1),
                loss_mask=torch.zeros(1, 85) if index == indices[0] else torch.ones(1, 85)), path)
        features.append(dict(path=str(path), record_id=str(index), source_index=index))
    def sample(length, mask, device, max_valid_anchors):
        calls.append(max_valid_anchors)
        random.random(); np.random.random()
        anchors = torch.randperm(length - 1)[:max_valid_anchors].sort().values[None]
        return anchors, torch.ones_like(anchors, dtype=torch.bool)
    trainer = SimpleNamespace(bundle=SimpleNamespace(draft_model=torch.nn.Linear(1, 1)),
        _batch=lambda raw: SimpleNamespace(tensors=raw), _original_sampler=sample)
    before = capture_rng()
    first = readout.seal_bindings(trainer, features, indices, tmp_path / 'BINDINGS.json', event=4)
    after = capture_rng()
    second = readout.seal_bindings(trainer, features, indices, tmp_path / 'second.json', event=4)
    assert before['python'] == after['python']
    assert np.array_equal(before['numpy'][1], after['numpy'][1]) and torch.equal(before['torch'], after['torch'])
    assert first['features'] == second['features']
    assert first['features'][0]['anchors'] == []
    assert calls == [64] * 126 and first['maximum_response_forwards'] == 126
    with pytest.raises(FileExistsError):
        readout.seal_bindings(trainer, features, indices, tmp_path / 'BINDINGS.json', event=4)


def test_two_contextual_forecasts_use_pretransformed_features_and_preserve_allocator():
    receipt, binding = compact_fixture()
    p0 = discount_model()
    current = dict(p0, coefficients=[.1] + [0.] * 11, intercept=1.)
    discounts = {'CONST': FrozenDiscount('ADAPT', p0), 'ADAPT': FrozenDiscount('ADAPT', current)}
    result = readout.score_predictions(receipt, binding, discounts, 'P5')
    for follower in result['followers']:
        features = torch.tensor([follower['features']])
        assert follower['rho_P0'] == float(discounts['CONST'](features)[0])
        assert follower['rho_ONLINE'] == float(discounts['ADAPT'](features)[0])
        assert follower['rho_ONLINE'] > follower['rho_P0']
    allocation = result['allocations']
    assert allocation['P0']['coefficients'][-1] == allocation['ONLINE']['coefficients'][-1]
    assert sum(allocation['P0']['coefficients']) == pytest.approx(sum(allocation['ONLINE']['coefficients']))
    assert all(value >= 0 for value in allocation['ONLINE']['coefficients'])
    assert set(allocation) == {'P0', 'ONLINE', 'TAIL'}


def test_matched_labels_use_complete_prefix_and_keep_correct_zero_margin_ties(monkeypatch):
    receipt, binding = compact_fixture()
    receipt = deepcopy(receipt)
    # The correctly predicted follower at position4 is a zero-margin tie.
    block = receipt['blocks'][0]
    position = block['positions'][3]
    assert position['position'] == 4 and position['correct']
    position.update(margin=0., support_fp32=0., margin_tie=True)
    binding.update(record_id='r0', source_index=384)
    model = discount_model()
    forecasts = readout.score_predictions(receipt, binding,
        {key: FrozenDiscount('ADAPT', model) for key in ('CONST', 'ADAPT')}, 'P0')
    data = dict(bindings=[binding], before={'r0': receipt}, after={'r0': deepcopy(receipt)},
        forecasts={'r0': forecasts}, predictor_version='P0', costs={})
    monkeypatch.setattr(readout, 'load_stage', lambda *args, **kwargs: data)
    bucket = readout.complete_transition('fixture', event=4)
    assert len(bucket['rows']) == 3
    assert all(row['target'] == 0 for row in bucket['rows'])
    metrics = bucket['prospective_metrics']
    assert metrics['status'] == 'scored_before_refresh'
    assert metrics['P0']['log_loss'] == pytest.approx(np.log(2))
    assert metrics['P0']['brier'] == .25 and metrics['improvement']['log_loss'] == 0.
    tie = next(row for row in bucket['rows'] if row['anchor'] == 0 and row['position'] == 4)
    assert tie['features'][6] == 0. and tie['rho_P0'] == .5
    assert all(row['record_id'] == '["D4","r0"]' for row in bucket['rows'])
    assert all(row['Y_full'] == row['lost_prefix'] == 0 for row in bucket['paired_blocks'])
    data['after']['r0']['blocks'][0]['labels'][1] += 1
    with pytest.raises(ValueError):
        readout.complete_transition('fixture', event=4)


class Endpoint:
    instances = []
    fail_at = None

    def __init__(self, model, *, endpoint, maximum_length, allowed_endpoints):
        self.model, self.endpoint, self.maximum_length = model, endpoint, maximum_length
        self.count, self.work = 0, Counter()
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
            raise ValueError('fixture failed forward')
        return receipt

    def close(self):
        return dict(status='passed', modes_unchanged=True, parameters_unchanged=True)


def boundary_fixture(tmp_path):
    path = tmp_path / 'feature.pt'
    path.write_bytes(b'fixture')
    stat = path.stat()
    trainer = SimpleNamespace(bundle=SimpleNamespace(model=object()), max_length=4096)
    selected = readout.choose_inputs()['4']
    bindings = dict(status='sealed', event=4, input_indices=selected, features=[dict(
        ordinal=i, source_index=index, record_id=str(index), anchors=[] if i == 0 else [1],
        feature_path=str(path), feature_identity=dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
        for i, index in enumerate(selected)])
    return trainer, bindings


def test_live_readout_uses_trainer_max_length_and_no_second_model(tmp_path, monkeypatch):
    Endpoint.instances.clear(); Endpoint.fail_at = None
    monkeypatch.setattr(readout, 'ReadOnlyEndpoint', Endpoint)
    calls = []
    def score(receipt, binding, discounts, version):
        calls.append((binding['ordinal'], discounts['CONST'].mode, discounts['ADAPT'].mode, version))
        return dict(wall_s=.1, followers=[])
    monkeypatch.setattr(readout, 'score_predictions', score)
    trainer, bindings = boundary_fixture(tmp_path)
    model = discount_model()
    before = readout.read_boundary(trainer, bindings, tmp_path / 'before.json', phase='before',
        event=4, p0_model=model, deployed_model=model, predictor_version='P0')
    after = readout.read_boundary(trainer, bindings, tmp_path / 'after.json', phase='after', event=4)
    assert calls == [(i, 'ADAPT', 'ADAPT', 'P0') for i in range(64)]
    assert all(e.model is trainer.bundle.model and e.maximum_length == 4096 for e in Endpoint.instances)
    assert before['work']['draft_forwards_completed'] == after['work']['draft_forwards_completed'] == 63
    assert before['work']['backwards'] == after['work']['optimizer_steps'] == 0
    assert len(list((tmp_path / 'before').glob('SCORING_*.json'))) == 64
    assert not list((tmp_path / 'after').glob('SCORING_*.json'))


def test_readout_failure_is_durable_and_not_retried(tmp_path, monkeypatch):
    Endpoint.fail_at = 3
    monkeypatch.setattr(readout, 'ReadOnlyEndpoint', Endpoint)
    trainer, bindings = boundary_fixture(tmp_path)
    with pytest.raises(ValueError, match='failed forward'):
        readout.read_boundary(trainer, bindings, tmp_path / 'after.json', phase='after', event=4)
    status = json.loads((tmp_path / 'after.json').read_text())
    assert status['status'] == 'failed' and status['unattempted_response_reads'] == 61
    assert status['work']['response_reads_attempted'] == 3
    assert len(status['receipts']) == 2
    with pytest.raises(FileExistsError):
        readout.read_boundary(trainer, bindings, tmp_path / 'after.json', phase='after', event=4)
    Endpoint.fail_at = None
