"""One cumulative continuation, then a quiet single-checkpoint evaluation."""
import argparse

from experiments.adapt_online_refresh_pilot.launch import execute
from .runtime import read

PHASES = [('training_CUMULATIVE', 'campaign', ['--arm', 'CUMULATIVE']),
          ('evaluation', 'serving', [])]


def run(plan_path, *, resume=False):
    from .report import write_report
    return execute(read(plan_path), plan_path, resume=resume, phases=PHASES,
                   module_prefix='experiments.adapt_cumulative_pilot.',
                   report_function=write_report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.plan, resume=args.resume)
