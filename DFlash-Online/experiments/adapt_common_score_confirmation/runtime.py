"""Resource accounting for the fixed E7–E58 continuation."""
from experiments.adapt_online_refresh_pilot.runtime import boundary
from experiments.tail_adapt_confirmation.runtime import (
    WorkLedger, clock_status, read, write_json, work_summary,
)

# Operational ceilings only: the algorithms and event counts stay fixed.
LIMITS = dict(elapsed_s=72 * 3600, occupied_card_s=120 * 3600,
              reserve_bytes=400_000_000_000, new_allocated_bytes=90_000_000_000)
