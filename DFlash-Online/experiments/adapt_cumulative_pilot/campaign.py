"""Three CUMULATIVE events through the qualified PR70 lifecycle."""
import argparse
from types import SimpleNamespace

from experiments.adapt_online_refresh_pilot import campaign as original
from .predictor import CumulativePredictorHistory
from .training import CumulativeTrainer

read, write_json = original.read, original.write_json


def initial_boundary(plan, arm):
    if arm != 'CUMULATIVE':
        raise ValueError('This pilot permits only CUMULATIVE')
    parent = plan['parents'][arm]
    return dict(event=4, state=parent['recovery'], export=parent['export'])


def load_history(plan, arm, previous):
    initial_boundary(plan, arm)
    if previous.get('history_publication'):
        return CumulativePredictorHistory.from_dict(read(previous['history_publication'])['history'])
    return CumulativePredictorHistory.import_event4(read(plan['parent_predictor_publication']))


def run_arm(plan, arm='CUMULATIVE', *, resume=False):
    from .runtime import boundary
    initial_boundary(plan, arm)
    source_plan = read(plan['parent_plan'])
    if read(plan['diagnostic_inputs']) != read(source_plan['diagnostic_inputs']):
        raise ValueError('Reuse the exact original PR70 event selections, including the E4 RNG offset')
    if read(plan['manifest']) != read(source_plan['manifest']):
        raise ValueError('Cumulative continuation must use the original chronological training manifest')
    inherited = CumulativePredictorHistory.import_event4(read(plan['parent_predictor_publication']))
    if read(plan['discount_model']) != inherited.p0_model:
        raise ValueError('P0 shadow predictor differs from the inherited fitting history')
    hooks = SimpleNamespace(events=(5,6,7), initial_boundary=initial_boundary,
        load_history=load_history, trainer=CumulativeTrainer, boundary=boundary,
        history_type=CumulativePredictorHistory, refresh=True)
    with original.termination_cleanup():
        return original._run_arm(plan, arm, resume=resume, continuation=hooks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--arm', choices=['CUMULATIVE'], default='CUMULATIVE')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run_arm(read(args.plan), args.arm, resume=args.resume)


if __name__ == '__main__':
    main()
