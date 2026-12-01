"""Reuse the qualified clock, work ledger and peak-storage guard."""
from experiments.adapt_online_refresh_pilot.runtime import (
    boundary, clock_status, read, write_json, work_summary,
)

# Operational ceilings; learning and evaluation budgets are sealed separately.
LIMITS = dict(elapsed_s=12 * 3600, occupied_card_s=24 * 3600,
              reserve_bytes=400_000_000_000, new_allocated_bytes=40_000_000_000)
