"""Small pilot work receipts and storage admission; preserve the original clock."""
from pathlib import Path
import shutil

from experiments.bounded_prefix_allocation.runtime import allocated_bytes
from experiments.kplus_full_gsm8k.storage import compiler_snapshot
from experiments.tail_adapt_confirmation.runtime import (
    WorkLedger, clock_status, read, write_json, work_summary,
)

ARMS = ('BOOTSTRAP', 'FROZEN', 'ONLINE')
# Operational ceilings, not learning or selection hyperparameters.
LIMITS = dict(elapsed_s=12 * 3600, occupied_card_s=24 * 3600,
              reserve_bytes=400_000_000_000, new_allocated_bytes=60_000_000_000)


def boundary(plan):
    clock = clock_status(plan['root'])
    for key in ('elapsed_s', 'occupied_card_s'):
        if clock[key] >= plan['limits'][key]:
            raise TimeoutError('Online-refresh operational budget exhausted: ' + key)
    used = allocated_bytes([plan['root'], plan['source_root']])
    compiler_growth = max(0, compiler_snapshot()['allocated_bytes']
                          - plan['compiler_baseline']['allocated_bytes'])
    charged = used + compiler_growth
    pending = max(0, plan['storage']['peak_bytes'] - charged)
    free = shutil.disk_usage(plan['root']).free
    result = dict(**clock, charged_bytes=charged, compiler_growth_bytes=compiler_growth,
                  free_bytes=free, remaining_reserved_bytes=pending,
                  peak_bytes=plan['storage']['peak_bytes'])
    if charged > plan['limits']['new_allocated_bytes'] or free < plan['limits']['reserve_bytes'] + pending:
        raise RuntimeError('Pilot peak storage would cross the reserve: ' + repr(result))
    return result
