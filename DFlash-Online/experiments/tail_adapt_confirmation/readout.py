"""Small one-event readouts on each arm's own feedback and live trainer."""

import json
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch

from experiments.adaptive_continuation_pilot.readout import score_parent_receipt, validate_receipt
from experiments.continuation_value_diagnostic.native import ReadOnlyEndpoint
from online_feedback.adaptive_continuation import FrozenDiscount
from online_feedback.rng import preserve_rng
from online_feedback.storage import write_json


STAGES = (4, 16, 32, 58)
SEED = 20261128


def choose_inputs():
    """Seal input-only choices before collection, independently of training RNG."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    return {str(event): sorted(((event - 1) * 128 + rng.choice(128, 16, replace=False)).tolist())
            for event in STAGES}


def seal_bindings(trainer, features, indices, path, *, arm, event):
    """Sample at most32 anchors once, retaining zero-supervision responses."""
    path = Path(path)
    if path.exists():
        raise FileExistsError('Keep the existing diagnostic bindings: ' + str(path))
    if event not in STAGES or arm not in ('TAIL', 'ADAPT') or len(set(indices)) != 16:
        raise ValueError('Require a declared stage and sixteen sealed input indices')
    by_index = {row['source_index']: row for row in features}
    if len(by_index) != 128 or set(by_index) != set(range((event - 1) * 128, event * 128)):
        raise ValueError('Diagnostic features must belong to this complete event window')
    started = time.perf_counter()
    device = next(trainer.bundle.draft_model.parameters()).device
    bindings = []
    with preserve_rng(), torch.no_grad():
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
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
                    max_valid_anchors=min(32, available))
                chosen = anchors[keep].cpu().tolist()
            if chosen != sorted(set(chosen)) or len(chosen) != min(32, available):
                raise ValueError('Native sampler changed the declared anchor count')
            stat = Path(feature['path']).stat()
            bindings.append(dict(ordinal=ordinal, source_index=index, record_id=str(feature['record_id']),
                feature_path=str(feature['path']), feature_identity=dict(record_id=str(feature['record_id']),
                    bytes=stat.st_size, mtime_ns=stat.st_mtime_ns),
                anchors=chosen, available_valid_anchors=available))
    receipt = dict(status='sealed', event=event, arm=arm, seed=SEED, input_indices=indices,
        features=bindings, responses=16, blocks=sum(len(row['anchors']) for row in bindings),
        maximum_response_forwards=2 * sum(bool(row['anchors']) for row in bindings),
        training_rng_preserved=True, draft_forwards=0, backwards=0, optimizer_steps=0,
        wall_s=time.perf_counter() - started)
    write_json(path, receipt)
    return receipt


def read_boundary(trainer, bindings, output, *, phase, arm, event, discounts=None):
    """Reuse the current model; the wrapper creates neither model nor optimizer.

    Each response uses the native eval/no_grad path, preserving RNG, mode,
    caches, gradients and model costs. Call with empty ordinary gradients.
    """
    if phase not in ('before', 'after') or event not in STAGES or arm not in ('TAIL', 'ADAPT'):
        raise ValueError('Unknown one-event diagnostic boundary')
    if bindings['arm'] != arm or bindings['event'] != event or len(bindings['features']) != 16:
        raise ValueError('Readout and sealed bindings name different trajectories')
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve an existing diagnostic boundary: ' + str(output))
    directory = output.with_suffix('')
    endpoint = f'{arm}_{phase}'
    adapter = None
    status = dict(status='running', arm=arm, event=event, phase=phase, receipts=[],
        planned_response_reads=16, planned_response_forwards=sum(bool(row['anchors']) for row in bindings['features']),
        parent_scoring_s=0., model_constructions=0, optimizer_constructions=0, work={})
    started = time.perf_counter()
    write_json(output, status)
    try:
        directory.mkdir(parents=True, exist_ok=False)
        adapter = ReadOnlyEndpoint(trainer.bundle.model, endpoint=endpoint,
            maximum_length=trainer.max_length, allowed_endpoints=(endpoint,))
        forecasts = None
        if arm == 'TAIL' and phase == 'before':
            forecasts = {mode: FrozenDiscount(mode, discounts) for mode in ('CONST', 'ADAPT')}
        for binding in bindings['features']:
            stat = Path(binding['feature_path']).stat()
            expected = binding['feature_identity']
            if (stat.st_size, stat.st_mtime_ns) != (expected['bytes'], expected['mtime_ns']):
                raise ValueError('Diagnostic feature changed after binding')
            name = f"{binding['ordinal']:03d}.json"
            receipt = adapter.read_response(binding, directory / name)
            validate_receipt(receipt, binding, endpoint)
            if forecasts is not None:
                score = score_parent_receipt(receipt, binding, forecasts)
                score['scope'] = 'At most32 diagnostic anchors; frozen one-event forecast, no predictor update'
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
                unattempted_response_reads=16 - status['work'].get('response_reads_attempted', 0),
                unattempted_response_forwards=status['planned_response_forwards']
                    - status['work'].get('draft_forwards_attempted', 0))
            write_json(output, status)
    return status


def load_stage(root, arm, event):
    """Compact records remain usable after this event's features are retired."""
    root = Path(root) / 'diagnostics' / arm / f'event{event:03d}'
    bindings = json.loads((root / 'BINDINGS.json').read_text())
    data = dict(arm=arm, event=event, bindings=bindings['features'], costs={})
    for phase in ('before', 'after'):
        summary = json.loads((root / (phase + '.json')).read_text())
        if summary['status'] != 'completed' or len(summary['receipts']) != 16:
            raise ValueError('One-event readout is incomplete')
        data[phase] = {row['record_id']: json.loads((root / phase / f"{row['ordinal']:03d}.json").read_text())
                       for row in bindings['features']}
        data['costs'][phase] = summary
    if arm == 'TAIL':
        data['forecasts'] = {row['record_id']: json.loads((root / 'before' / f"SCORING_{row['ordinal']:03d}.json").read_text())
                             for row in bindings['features']}
    return data
