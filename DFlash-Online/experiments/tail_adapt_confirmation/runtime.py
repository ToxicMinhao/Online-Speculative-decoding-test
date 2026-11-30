"""Work accounting and the original-clock resource limits for this continuation."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from experiments.bounded_prefix_allocation.runtime import allocated_bytes
from experiments.kplus_full_gsm8k.storage import compiler_snapshot

ARMS = ('TAIL', 'ADAPT')
LIMITS = dict(elapsed_s=72*3600, occupied_card_s=120*3600,
              new_allocated_bytes=90_000_000_000, reserve_bytes=400_000_000_000)


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


class WorkLedger:
    """Append an attempt before work and a completion after it; retain failures."""
    def __init__(self, path, phase='production'):
        self.path, self.phase = Path(path), phase
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sequence = sum(1 for _ in self.path.open()) if self.path.exists() else 0

    def append(self, row):
        with self.path.open('a') as stream:
            stream.write(json.dumps({'epoch':time.time(), 'phase':self.phase, **row}, allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())

    def reserve_counts(self, counts, label):
        operation = f'{os.getpid()}:{self.phase}:{self.sequence}'
        self.sequence += 1
        self.append(dict(operation=operation, state='attempted', phase=self.phase,
                         counts=counts, label=label))
        return operation

    def reserve(self, arm):
        return self.reserve_counts({'adam': 1}, 'native_adam_'+arm)

    def complete(self, operation):
        self.append(dict(operation=operation, state='completed'))

    def call(self, counts, label, function, *args, **kwargs):
        operation = self.reserve_counts(counts, label)
        try:
            result = function(*args, **kwargs)
        except BaseException as error:
            self.append(dict(operation=operation, state='failed', error=repr(error)))
            raise
        self.complete(operation)
        return result


def work_summary(path):
    attempts, finished = {}, set()
    failures, observations, reconciliations = [], [], []
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        row = json.loads(line)
        if row['state'] == 'attempted':
            attempts[row['operation']] = row
        elif row['state'] == 'completed':
            finished.add(row['operation'])
        elif row['state'] == 'failed':
            failures.append(row)
        elif row['state'] == 'observation':
            observations.append(row)
        elif row['state'] == 'reconciled':
            reconciliations.append(row)
    total, completed = {}, {}
    for operation, row in attempts.items():
        for kind, count in row['counts'].items():
            key = row['phase']+'.'+kind
            total[key] = total.get(key, 0)+count
            if operation in finished:
                completed[key] = completed.get(key, 0)+count
    return dict(attempted=total, completed=completed, failures=failures,
                separately_observed_work=observations, reconciled_failures=reconciliations,
                unresolved=[row for key,row in attempts.items() if key not in finished
                            and key not in {item['operation'] for item in reconciliations}])


def clock_status(root):
    path = Path(root)/'CLOCK.json'
    if not path.exists():
        return dict(elapsed_s=0., occupied_card_s=0.)
    clock = read(path)
    now = time.time()
    return dict(elapsed_s=now-clock['first_model_load_epoch'],
        occupied_card_s=sum((row.get('ended_epoch') or now)-row['started_epoch']
                           for row in clock['processes'] for _ in row['physical_gpus']))


def boundary(plan):
    """Admission uses allocated bytes and reserved future overlap, not only df."""
    clock = clock_status(plan['root'])
    if any(clock[key] >= LIMITS[key] for key in ('elapsed_s','occupied_card_s')):
        raise TimeoutError('Original confirmation time budget exhausted')
    actual = allocated_bytes([plan['root'], plan['source_root']])
    growth = max(0, compiler_snapshot()['allocated_bytes']-plan['compiler_baseline']['allocated_bytes'])
    charged = actual+growth+plan['storage']['external_bytes']
    remaining = max(0, plan['storage']['peak_bytes']-charged)
    free = shutil.disk_usage(plan['root']).free
    result = dict(**clock, free_bytes=free, charged_bytes=charged,
                  remaining_reserved_bytes=remaining, peak_bytes=plan['storage']['peak_bytes'])
    if charged > LIMITS['new_allocated_bytes'] or free < LIMITS['reserve_bytes']+remaining:
        raise RuntimeError('Confirmation storage admission failed: '+repr(result))
    return result
