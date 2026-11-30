"""Bounded rolling retention; historical parents are never retirement candidates."""
import gzip
import os
from pathlib import Path
import shutil
import time

from .runtime import read, write_json


def capacity(requests, state_bytes, weight_bytes):
    windows = [sum(len(r['prompt_ids'])+2048 for r in requests[start:start+128])
               for start in range(384,7424,128)]
    feature_bytes = (max(windows)+max(len(r['prompt_ids'])+2049 for r in requests))*49164
    # Five recovery inodes include two retained TAIL states and the active
    # ADAPT predecessor/current/atomic successor. Parent states stay in place.
    state_bound = state_bytes+600_000_000
    tensors = (5*state_bound+3*weight_bytes+feature_bytes)*105//100
    return dict(peak_bytes=tensors+15_000_000_000,
        tensor_bound_bytes=tensors, feature_peak_bytes=feature_bytes,
        complete_state_bound_bytes=state_bound, complete_state_copies=5, export_copies=3,
        compact_and_evaluation_bytes=10_000_000_000, compiler_bytes=2_000_000_000,
        source_workspace_external_bytes=3_000_000_000, external_bytes=1_000_000_000,
        original_parents_reused_in_place=True)


def retire_files(root, paths, receipt, reason):
    root = Path(root).resolve()
    entries = []
    for path in dict.fromkeys(map(Path, paths)):
        if not path.exists():
            continue
        if path.resolve() != path.absolute() or not path.is_relative_to(root):
            raise ValueError('Retirement must stay within this run: '+str(path))
        stat = path.stat()
        entries.append(dict(path=str(path), bytes=stat.st_size, allocated_bytes=stat.st_blocks*512,
                            inode=stat.st_ino, links=stat.st_nlink))
    record = dict(status='prepared', reason=reason, entries=entries,
                  free_before_bytes=shutil.disk_usage(root).free)
    write_json(receipt, record)
    for entry in entries:
        Path(entry['path']).unlink()
    write_json(receipt, dict(record, status='completed', free_after_bytes=shutil.disk_usage(root).free))


def save_boundary(base, trainer, export):
    event = len(trainer.events)
    export = Path(export)
    state = export.parent/'training_state.pt'
    if not state.exists():
        os.link(trainer.latest, state)
    row = dict(status='completed', event=event, global_step=trainer.global_step,
        presentations=trainer.presentations, state=str(state), export=str(export),
        state_bytes=state.stat().st_size, weight_bytes=(export/'model.safetensors').stat().st_size)
    write_json(Path(base)/'boundaries'/f'event_{event:03d}.json', row)
    return row


def retire_window(root, base, event, records, preparation, feature_paths):
    """Keep two complete states and the current export, after committed training."""
    base, root = Path(base), Path(root)
    paths = list(map(Path, feature_paths))
    for record, prepared in zip(records, preparation):
        paths.extend((Path(record['metadata']['capture']['feature_path']),
                      Path(prepared['terminal_feature']['tensor_path'])))
    if event >= 6:
        old = read(base/'boundaries'/f'event_{event-2:03d}.json')
        paths.append(Path(old['state']))
    if event >= 5:
        old = read(base/'boundaries'/f'event_{event-1:03d}.json')
        paths.append(Path(old['export'])/'model.safetensors')
    retire_files(root, paths, base/'retirement'/f'event_{event:03d}.json',
        'Completed own event: retire transient tensors, third-oldest recovery and duplicate previous export; '
        'compact observations persist. Retired tensors are not archived.')


def compress_completed_records(base, event, records):
    """Lossless gzip copies are byte-checked once before loose JSON retirement."""
    base = Path(base)
    files = set()
    for folder in (base/'events'/f'event_{event:03d}', base/'trainer/events'/f'event_{event:03d}'):
        for path in folder.rglob('*'):
            if path.suffix in ('.json','.jsonl') and 'export' not in path.parts:
                if path.name != 'RESULT.json':
                    files.add(path)
    files.update(Path(r['metadata']['native_trace_path']) for r in records)
    rows = []
    started = time.perf_counter()
    for path in sorted(files):
        if not path.exists():
            continue
        destination = Path(str(path)+'.gz')
        with path.open('rb') as source, gzip.open(destination, 'wb', compresslevel=1) as compressed:
            shutil.copyfileobj(source, compressed, 1024*1024)
        with path.open('rb') as source, gzip.open(destination, 'rb') as compressed:
            while True:
                a, b = source.read(1024*1024), compressed.read(1024*1024)
                if a != b:
                    raise ValueError('Compressed evidence differs: '+str(path))
                if not a:
                    break
        rows.append(dict(original=str(path), gzip=str(destination), bytes=path.stat().st_size,
                         compressed_bytes=destination.stat().st_size))
        path.unlink()
    write_json(base/'compact'/f'event_{event:03d}.json',
               dict(status='completed', files=rows, original_bytes_preserved=True,
                    wall_s=time.perf_counter()-started))
