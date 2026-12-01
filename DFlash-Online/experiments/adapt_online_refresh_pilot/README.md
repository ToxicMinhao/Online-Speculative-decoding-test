# ADAPT online predictor refresh

This bounded pilot changes only when ADAPT's existing predictor is fitted. The
scientific source is PR69 publication `45ea401b7ebe65c0e80b0de1634be4cdb280ba5b`.
The exact adopted protocol is in [HANDOFF.md](HANDOFF.md).

One shared event 4 continues the complete PR68 ADAPT event-3 state with P0.
FROZEN and ONLINE then independently collect feedback and train through event 7.
There are seven physical events (896 new Adam updates/1,792 presentations),
512 paired response readouts at most, and 768 scored final generations plus
24 warmups. Both logical endpoints have 896 cumulative Adam updates.

Read in this order:

1. `predictor.py`: fixed-scaler fitting, three-transition history, and replacement
   of the cached production predictor.
2. `readout.py`: input-only cohort selection, native paired anchors, saved
   prospective predictions, and post-event prefix-reachability labels.
3. `training.py` and `campaign.py`: exact warm restoration, unchanged ordinary
   learning, event phases, and delayed next-event predictor publication.
4. `serving.py`, `analysis.py`, and `report.py`: quiet paired serving, request and
   response bootstraps, work accounting, and the prespecified selection rule.

`prepare_remote.sh COMMIT` runs the focused CPU suite, seals actual paths and
resource admission, and checks the new fitter against the original historical
D0 probabilities. It performs no model work or Adam updates. `run_remote.sh`
launches the bounded pilot only after that check passes. Both scripts use the
qualified A800 environments and source the required cache/storage helper.

The new code imports the existing model, loss, optimizer, sampling, serving,
and mathematical scoring implementations. Those implementations are unchanged.
The original scaler is fixed; P8 is saved after event 7 but never used in this
pilot's scored training. Empty buckets advance the rolling window; invalid fits
retain the last valid predictor and their receipts. Histories, event phase and
predictor identity are saved together, so resuming a committed boundary does
not repeat an update or insert labels twice.

All raw feedback and model states stay outside Git. Source staging uses the
published Git archive and verifies its transfer digest. The actual execution
commit is recorded in the sealed plan and every generated report.
