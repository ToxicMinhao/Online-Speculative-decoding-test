"""Continue each own E6 state, using the qualified event loop unchanged."""
import argparse
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from experiments.adapt_online_refresh_pilot import campaign as native
from . import history, readout
from .runtime import boundary, read
from .storage import retire_predecessor
from .training import ContinuationTrainer, event_input_slice


def initial_boundary(plan, arm):
    parent = plan['parents'][arm]
    return dict(event=6, state=parent['recovery'], export=parent['export'])


def run_arm(plan, arm, *, resume=False):
    hooks = SimpleNamespace(events=range(7, 59), initial_boundary=initial_boundary,
        load_history=history.load_history, trainer=ContinuationTrainer,
        history_type=history.ContinuationHistory, boundary=boundary, refresh=True,
        event_input_slice=event_input_slice, seal_bindings=readout.seal_bindings,
        read_boundary=partial(readout.read_boundary, arm=arm),
        complete_transition=partial(readout.complete_transition, arm=arm),
        retire_predecessor=retire_predecessor)
    if arm == 'COMMON_SCORE':
        def before_kwargs(predictor_history, event):
            # CURRENT runs first. This is a same-outcome forecast comparator,
            # never training feedback or a deployed COMMON_SCORE predictor.
            current = read(Path(plan['root'])/'arms/CURRENT/events'/f'event_{event:03d}'/'STATE.json')
            return dict(shadow_model=current['predictor_model'],
                        shadow_version=current['predictor_version'],
                        low_constant=predictor_history.low_constant())
        hooks.before_kwargs = before_kwargs
    with native.termination_cleanup():
        return native._run_arm(plan, arm, resume=resume, continuation=hooks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--arm', choices=('CURRENT', 'COMMON_SCORE'), required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run_arm(read(args.plan), args.arm, resume=args.resume)
