#!/usr/bin/env python3
"""Summarize retained module-invocation counters; no model or tensor loading."""
import argparse
import json
from pathlib import Path

from audit_completed_work import Evidence, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--zstd', default='zstd')
    args = parser.parse_args()
    evidence = Evidence(args.root, zstd=args.zstd)
    rows = []
    for arm in ('BASE', 'TAIL'):
        for event in range(1, 59):
            receipt = evidence.event(arm, event)
            counts = receipt['objective_work']['work']
            if receipt['status'] != 'completed' or receipt['method'] != arm:
                raise ValueError('Incomplete or foreign retained event')
            if any(type(value) is not int or value < 0 for value in counts.values()):
                raise ValueError('Physical counters must be nonnegative integers')
            rows.append(dict(arm=arm, event=event, counts=counts))
    counter_names = set(rows[0]['counts'])
    if any(set(row['counts']) != counter_names for row in rows):
        raise ValueError('Event counter schemas differ; preserve and inspect')
    totals = {
        arm: {name: sum(row['counts'][name] for row in rows if row['arm'] == arm)
              for name in sorted(counter_names)}
        for arm in ('BASE', 'TAIL')
    }
    report = dict(
        status='completed', scope='116 committed training events only',
        interpretation=(
            'Instrumented module/function invocation counters retained in event receipts. '
            'Layer, vocabulary-head and objective-chunk calls can include checkpoint '
            'recomputation. These are not independent compiler or GPU-kernel counts; '
            'recomputation is not separately identified. Startup and qualification '
            'remain separate in AUDIT_WORK.json.'),
        model_work_added=0, totals=totals, events=rows,
        extractor_identity=identity(Path(__file__)),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'RECORDED_PHYSICAL_WORK.json').write_text(
        json.dumps(report, indent=2, allow_nan=False)+'\n')
    (args.output/'PRIVATE_PHYSICAL_WORK_INPUTS.json').write_text(
        json.dumps(evidence.inputs, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status='completed', events=len(rows), totals=totals)))


if __name__ == '__main__':
    main()
