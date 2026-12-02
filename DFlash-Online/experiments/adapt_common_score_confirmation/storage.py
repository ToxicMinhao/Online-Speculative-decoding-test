"""Rolling local recovery and cumulative-history retention; preserve E6 parents."""
from pathlib import Path
import time

from experiments.tail_adapt_confirmation.storage import retire_files
from .runtime import read, write_json


def capacity(requests, state_bytes, weight_bytes):
    windows = [sum(len(row['prompt_ids']) + 2048 for row in requests[start:start+128])
               for start in range(768, 7424, 128)]
    features = (max(windows) + max(len(row['prompt_ids']) + 2049 for row in requests)) * 49164
    # Finished CURRENT plus active COMMON predecessor/atomic successor.
    # The largest history replaces its preceding file atomically as well.
    state_bound = state_bytes + 1_500_000_000
    tensors = (3 * state_bound + 3 * weight_bytes + features) * 105 // 100
    return dict(peak_bytes=tensors + 40_000_000_000,
        tensor_bound_bytes=tensors, feature_peak_bytes=features,
        complete_state_bound_bytes=state_bound, complete_state_copies=3, export_copies=3,
        compact_and_evaluation_bytes=36_000_000_000, compiler_bytes=2_000_000_000,
        source_workspace_external_bytes=2_000_000_000, external_bytes=1_000_000_000,
        original_parents_reused_in_place=True, full_history_publications_per_arm=2)


def compact_history(base, event):
    """A later cumulative publication contains every retired duplicate row."""
    if event < 9:
        return
    old_path = base/'events'/f'event_{event-2:03d}'/'PREDICTOR_PUBLICATION.json'
    old = read(old_path)
    if old.get('summary_only'):
        return
    current_path = base/'events'/f'event_{event:03d}'/'PREDICTOR_PUBLICATION.json'
    current = read(current_path)
    old_buckets, current_buckets = old['history']['buckets'], current['history']['buckets']
    if old_buckets != current_buckets[:len(old_buckets)]:
        raise ValueError('Cumulative publication must preserve all prior observations before compaction')
    started = time.perf_counter()
    old_bytes = old_path.stat().st_size
    for bucket in old['history']['buckets']:
        for name in ('rows', 'paired_blocks', 'response_readouts'):
            if name in bucket:
                bucket[name + '_count'] = len(bucket.pop(name))
    old.update(summary_only=True, full_history_retained_in=str(current_path),
               compaction='Duplicate fitting rows retained verbatim in later cumulative history')
    write_json(old_path, old)
    write_json(base/'retirement'/f'history_{event-2:03d}.json', dict(
        status='completed', path=str(old_path), retained=str(current_path),
        old_bytes=old_bytes, new_bytes=old_path.stat().st_size,
        identical_bucket_prefix=True, wall_s=time.perf_counter()-started))


def retire_predecessor(plan, base, record):
    """Commit successor evidence before removing a local superseded endpoint."""
    base = Path(base)
    event = record['event']
    if event > 7:
        receipt = base/'retirement'/f'event_{event-1:03d}.json'
        if not receipt.exists() or read(receipt)['status'] != 'completed':
            current = record['boundary']
            if not Path(current['state']).is_file() or not (Path(current['export'])/'model.safetensors').is_file():
                raise ValueError('Current complete recovery/export is missing before retirement')
            previous = read(base/'boundaries'/f'event_{event-1:03d}.json')
            retire_files(plan['root'], [previous['state'], Path(previous['export'])/'model.safetensors'],
                receipt, 'Superseded local endpoint; successor recovery/export, original E6 parent and '
                'compact event evidence retained. Previous local endpoint is no longer resumable/servable.')
    compact_history(base, event)
