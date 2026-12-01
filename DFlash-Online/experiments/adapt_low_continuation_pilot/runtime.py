"""Reuse native resource accounting for the fixed two-arm pilot."""
from experiments.adapt_online_refresh_pilot.runtime import boundary, clock_status, read, write_json, work_summary
LIMITS = dict(elapsed_s=12*3600, occupied_card_s=24*3600,
              reserve_bytes=400_000_000_000, new_allocated_bytes=50_000_000_000)
