# Cumulative ADAPT pilot

Continue only CUMULATIVE from PR70 shared E4 through E7. Import the completed private D0+D4/P5 publication once, preserve the full warm drafter state, and retain every completed candidate bucket. Predictor fitting, scoring, model training and serving are inherited unchanged. D0 is described as D_init in reports.

`prepare.py` checks the actual E4 publication, unchanged inputs and historical comparison before sealing the plan. `training.py` validates the historical contract before adding new experiment metadata. `campaign.py` reuses the phase-aware PR70 lifecycle. `predictor.py` changes only retention/recovery metadata. `serving.py` executes one real checkpoint for384 scored generations and12 warmups. `analysis.py` joins historical PR70 measurements by retained identities; `report.py` keeps historical costs/timing separate.

Run the supplied `prepare_remote.sh EXECUTION_COMMIT`, then `run_remote.sh` on the approved A800 environment. Startup is two disposable forwards/backwards and zero Adam steps. New work is384 own feedback responses,384 Adam steps,768 presentations, at most384 matched response readouts and396 serving generations.

The full protocol is in HANDOFF.md. No controls, tuning, fresh canonicals, Graduate edits or58-event extension. Cross-run timing intervals do not account for session drift and cannot establish the+0.1% latency bound.
