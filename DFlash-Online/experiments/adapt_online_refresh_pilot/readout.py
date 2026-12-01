"""Matched pre/post event readouts for the shared bootstrap and ONLINE arm."""

import json
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch

from experiments.adaptive_continuation_pilot.readout import score_parent_receipt, validate_receipt
from experiments.continuation_credit_cpu.records import paired_block
from experiments.continuation_credit_cpu.prediction import _losses, _sample_weights
from .predictor import make_bucket
from experiments.continuation_value_diagnostic.native import ReadOnlyEndpoint
from online_feedback.adaptive_continuation import FrozenDiscount
from online_feedback.rng import preserve_rng
from online_feedback.storage import write_json


STAGES = (4, 5, 6, 7)
SEED = 20261130
ANCHOR_SEED = 20261130


def score_predictions(receipt, binding, discounts, predictor_version):
    """Reuse production FP32 features and existing response allocation replay.

    The inherited replay's CONST slot receives contextual P0, never a constant
    predictor. Relabel all output slots immediately to preserve that distinction.
    """
    score = score_parent_receipt(receipt, binding, discounts)
    names = {'CONST': 'P0', 'ADAPT': 'ONLINE', 'TAIL': 'TAIL'}
    for block in score['blocks']:
        block['scores'] = {names[key]: value for key, value in block['scores'].items()}
    score['allocations'] = {names[key]: value for key, value in score['allocations'].items()}
    for row in score['followers']:
        row['rho_P0'] = row.pop('rho_CONST')
        row['rho_ONLINE'] = row.pop('rho_ADAPT')
    score.update(predictor_version=predictor_version,
        scope='At most64 diagnostic anchors; fixed pre-event predictions with128-Adam horizon')
    return score


def choose_inputs():
    """Seal input-only choices before collection, independently of training RNG."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    return {str(event): sorted(((event - 1) * 128 + rng.choice(128, 64, replace=False)).tolist())
            for event in STAGES}


def seal_bindings(trainer, features, indices, path, *, event):
    """Sample at most64 native anchors with a separate, preserved diagnostic RNG."""
    path = Path(path)
    if path.exists():
        raise FileExistsError('Keep the existing diagnostic bindings: ' + str(path))
    if (event not in STAGES or len(set(indices)) != 64
            or list(indices) != choose_inputs()[str(event)]):
        raise ValueError('Require the declared event and its64 sealed input indices')
    by_index = {row['source_index']: row for row in features}
    if len(by_index) != 128 or set(by_index) != set(range((event - 1) * 128, event * 128)):
        raise ValueError('Diagnostic features must belong to this complete event window')
    if len(features) != 128 or len({row['record_id'] for row in features}) != 128:
        raise ValueError('Diagnostic pool requires128 unique response identities')
    started = time.perf_counter()
    device = next(trainer.bundle.draft_model.parameters()).device
    bindings = []
    with preserve_rng(), torch.no_grad():
        random.seed(ANCHOR_SEED + event)
        np.random.seed(ANCHOR_SEED + event)
        torch.manual_seed(ANCHOR_SEED + event)
        for ordinal, index in enumerate(indices):
            feature = by_index[index]
            raw = torch.load(feature['path'], map_location='cpu', weights_only=True)
            if str(raw['record_id']) != str(feature['record_id']):
                raise ValueError('Diagnostic packet and saved response identity differ')
            tensors = trainer._batch(raw).tensors
            mask, length = tensors['loss_mask'], tensors['input_ids'].shape[-1]
            available = int(((mask[:, :-1] > .5) & (mask[:, 1:] > .5)).sum())
            chosen = []
            if available:
                anchors, keep = trainer._original_sampler(length, mask.to(device), device,
                    max_valid_anchors=min(64, available))
                chosen = anchors[keep].cpu().tolist()
            if chosen != sorted(set(chosen)) or len(chosen) != min(64, available):
                raise ValueError('Native sampler changed the declared anchor count')
            stat = Path(feature['path']).stat()
            bindings.append(dict(ordinal=ordinal, source_index=index, record_id=str(feature['record_id']),
                feature_path=str(feature['path']), feature_identity=dict(record_id=str(feature['record_id']),
                    bytes=stat.st_size, mtime_ns=stat.st_mtime_ns),
                anchors=chosen, available_valid_anchors=available))
    receipt = dict(status='sealed', event=event, seed=SEED, anchor_seed=ANCHOR_SEED + event, input_indices=indices,
        features=bindings, responses=64, blocks=sum(len(row['anchors']) for row in bindings),
        maximum_response_forwards=2 * sum(bool(row['anchors']) for row in bindings),
        training_rng_preserved=True, draft_forwards=0, backwards=0, optimizer_steps=0,
        wall_s=time.perf_counter() - started)
    write_json(path, receipt)
    return receipt


def read_boundary(trainer, bindings, output, *, phase, event, p0_model=None,
                  deployed_model=None, predictor_version=None, score_fn=None):
    """Reuse the current model; the wrapper creates neither model nor optimizer.

    Each response uses the native eval/no_grad path, preserving RNG, mode,
    caches, gradients and model costs. Call with empty ordinary gradients.
    """
    if phase not in ('before', 'after') or event not in STAGES:
        raise ValueError('Unknown one-event diagnostic boundary')
    if bindings['event'] != event or len(bindings['features']) != 64:
        raise ValueError('Readout and sealed bindings name different trajectories')
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve an existing diagnostic boundary: ' + str(output))
    directory = output.with_suffix('')
    endpoint = f'event{event:03d}_{phase}'
    adapter = None
    status = dict(status='running', event=event, phase=phase, predictor_version=predictor_version, receipts=[],
        planned_response_reads=64, planned_response_forwards=sum(bool(row['anchors']) for row in bindings['features']),
        parent_scoring_s=0., model_constructions=0, optimizer_constructions=0, work={})
    started = time.perf_counter()
    write_json(output, status)
    try:
        directory.mkdir(parents=True, exist_ok=False)
        adapter = ReadOnlyEndpoint(trainer.bundle.model, endpoint=endpoint,
            maximum_length=trainer.max_length, allowed_endpoints=(endpoint,))
        forecasts = None
        if phase == 'before':
            if p0_model is None or deployed_model is None or predictor_version is None:
                raise ValueError('Pre-event readout requires both predictors and deployed version')
            forecasts = {'CONST': FrozenDiscount('ADAPT', p0_model),
                         'ADAPT': FrozenDiscount('ADAPT', deployed_model)}
        for binding in bindings['features']:
            stat = Path(binding['feature_path']).stat()
            expected = binding['feature_identity']
            if (stat.st_size, stat.st_mtime_ns) != (expected['bytes'], expected['mtime_ns']):
                raise ValueError('Diagnostic feature changed after binding')
            name = f"{binding['ordinal']:03d}.json"
            receipt = adapter.read_response(binding, directory / name)
            validate_receipt(receipt, binding, endpoint)
            if forecasts is not None:
                scorer = score_predictions if score_fn is None else score_fn
                score = scorer(receipt, binding, forecasts, predictor_version)
                write_json(directory / ('SCORING_' + name), score)
                status['parent_scoring_s'] += score['wall_s']
            status['receipts'].append(name)
            status['work'] = dict(adapter.work)
            write_json(output, status)
        status['status'] = 'completed'
    except BaseException as error:
        status.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        failed = status['status'] == 'failed'
        try:
            if adapter is not None:
                status['work'] = dict(adapter.work)
                status['closure'] = adapter.close()
        except BaseException as error:
            status.update(status='failed', closure_error=repr(error))
            if not failed:
                raise
        finally:
            status.update(wall_s=time.perf_counter() - started,
                unattempted_response_reads=64 - status['work'].get('response_reads_attempted', 0),
                unattempted_response_forwards=status['planned_response_forwards']
                    - status['work'].get('draft_forwards_attempted', 0))
            write_json(output, status)
    return status


def load_stage(directory, *, event):
    """Load compact observations after teacher features have been retired."""
    directory = Path(directory)
    bindings = json.loads((directory / 'BINDINGS.json').read_text())
    if (bindings['status'] != 'sealed' or bindings['event'] != event
            or bindings['input_indices'] != choose_inputs()[str(event)]
            or len(bindings['features']) != 64):
        raise ValueError('Transition bindings differ from the sealed event selection')
    features = bindings['features']
    if (len({b['record_id'] for b in features}) != 64
            or [b['source_index'] for b in features] != bindings['input_indices']
            or [b['ordinal'] for b in features] != list(range(64))
            or any(b['anchors'] != sorted(set(b['anchors'])) or len(b['anchors']) > 64 for b in features)):
        raise ValueError('Transition response/anchor identities are not unique and ordered')
    data = dict(event=event, bindings=features, costs={})
    for phase in ('before', 'after'):
        summary = json.loads((directory / (phase + '.json')).read_text())
        if (summary['status'] != 'completed' or summary['event'] != event
                or summary['phase'] != phase or summary['receipts'] != [f'{i:03d}.json' for i in range(64)]):
            raise ValueError('Matched event readout is incomplete')
        data[phase] = {}
        for binding in features:
            receipt = json.loads((directory / phase / f"{binding['ordinal']:03d}.json").read_text())
            validate_receipt(receipt, binding, f'event{event:03d}_{phase}')
            data[phase][binding['record_id']] = receipt
        data['costs'][phase] = summary
    data['forecasts'] = {
        row['record_id']: json.loads((directory / 'before' / f"SCORING_{row['ordinal']:03d}.json").read_text())
        for row in features}
    data['predictor_version'] = data['costs']['before']['predictor_version']
    return data


def complete_transition(directory, *, event):
    """Attach complete-prefix outcomes to saved pre-event follower forecasts."""
    data = load_stage(directory, event=event)
    rows, blocks, responses = [], [], []
    for binding in data['bindings']:
        record = binding['record_id']
        before, after = data['before'][record], data['after'][record]
        forecast = data['forecasts'][record]
        if (forecast['record_id'] != record or forecast['response_ordinal'] != binding['ordinal']
                or forecast['predictor_version'] != data['predictor_version']):
            raise ValueError('Saved forecasts do not match the pre-event response/version')
        predictions = {(row['anchor'], row['position']): row for row in forecast['followers']}
        if len(predictions) != len(forecast['followers']):
            raise ValueError('Duplicate saved follower predictions')
        expected_keys = set()
        for anchor, parent, child in zip(binding['anchors'], before['blocks'], after['blocks'], strict=True):
            block, followers = paired_block(parent, child, response_ordinal=binding['ordinal'],
                                            record_id=record, anchor=anchor)
            blocks.append(dict(block, event=event, source_index=binding['source_index']))
            for follower in followers:
                key = (anchor, follower['position'])
                expected_keys.add(key)
                saved = predictions[key]
                if not all(np.isfinite(saved[key]) and 0 <= saved[key] <= 1 for key in ('rho_P0', 'rho_ONLINE')):
                    raise ValueError('Saved pre-event probabilities are invalid')
                rows.append(dict(saved, record_id=record, response_ordinal=binding['ordinal'],
                    source_index=binding['source_index'], event=event, target=follower['target'],
                    predictor_version=data['predictor_version']))
        if set(predictions) != expected_keys:
            raise ValueError('Saved forecasts and pre-event eligible follower cohort differ')
        responses.append(dict(record_id=record, source_index=binding['source_index'],
            response_ordinal=binding['ordinal'], anchors=binding['anchors'], forecast=forecast))
    bucket = make_bucket(f'D{event}', rows, event=event, predictor_version=data['predictor_version'],
        selected_responses=64, selected_blocks=len(blocks), paired_blocks=blocks,
        response_readouts=responses, costs=data['costs'])
    # Persist assessment of saved forecasts before the caller can add this
    # bucket to history or fit the next event's predictor.
    metrics = dict(status='unavailable', reason='no eligible followers', cohort=bucket['cohort'])
    if rows:
        weights = _sample_weights(bucket['rows'])
        weights /= weights.sum()
        target = np.asarray([row['target'] for row in bucket['rows']], dtype=np.float64)
        metrics = dict(status='scored_before_refresh', cohort=bucket['cohort'],
                       label_prevalence=float(weights @ target))
        for name in ('P0', 'ONLINE'):
            probability = np.asarray([row['rho_' + name] for row in bucket['rows']], dtype=np.float64)
            metrics[name] = {key: float(weights @ values)
                            for key, values in _losses(probability, target).items()}
            metrics[name]['mean_probability'] = float(weights @ probability)
        metrics['improvement'] = {key: metrics['P0'][key] - metrics['ONLINE'][key]
                                  for key in ('log_loss', 'brier')}
    bucket['prospective_metrics'] = metrics
    return bucket

