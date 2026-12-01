"""Two independently collected trajectories from the identical shared E4 state."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from experiments.adapt_online_refresh_pilot import campaign as native
from experiments.adapt_cumulative_pilot.predictor import CumulativePredictorHistory
from .history import JointPredictorHistory
from .training import PilotTrainer, ARMS
from .runtime import read, write_json, boundary


def initial_boundary(plan, arm):
    parent = plan['parents'][arm]
    return dict(event=4, state=parent['recovery'], export=parent['export'])


def initial_history(plan, arm):
    if arm == 'CURRENT':
        return CumulativePredictorHistory.import_event4(read(plan['parent_predictor_publication']))
    if arm == 'JOINT_SOFT':
        return JointPredictorHistory.from_dict(read(plan['joint_seed_history']))
    raise ValueError('Unknown matched-pilot arm')


def load_history(plan, arm, previous):
    history_type = JointPredictorHistory if arm == 'JOINT_SOFT' else CumulativePredictorHistory
    if previous.get('history_publication'):
        return history_type.from_dict(read(previous['history_publication'])['history'])
    return initial_history(plan, arm)


def run_arm(plan, arm, *, resume=False):
    from . import readout
    parent = read(plan['parent_plan'])
    if (read(plan['diagnostic_inputs']) != read(parent['diagnostic_inputs'])
            or read(plan['manifest']) != read(parent['manifest'])):
        raise ValueError('Original stream and all four diagnostic selections must stay unchanged')
    hooks = SimpleNamespace(events=(5,6), initial_boundary=initial_boundary,
        load_history=load_history, trainer=PilotTrainer, boundary=boundary,
        history_type=JointPredictorHistory if arm == 'JOINT_SOFT' else CumulativePredictorHistory,
        refresh=True)
    if arm == 'JOINT_SOFT':
        def before_kwargs(history, event):
            current = read(Path(plan['root'])/'arms/CURRENT/events'/f'event_{event:03d}'/'STATE.json')
            return dict(shadow_model=current['predictor_model'],
                        shadow_version=current['predictor_version'],
                        low_constant=history.low_constant())
        hooks.read_boundary = readout.read_boundary
        hooks.complete_transition = readout.complete_transition
        hooks.before_kwargs = before_kwargs
    with native.termination_cleanup():
        return native._run_arm(plan, arm, resume=resume, continuation=hooks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run_arm(read(args.plan), args.arm, resume=args.resume)
