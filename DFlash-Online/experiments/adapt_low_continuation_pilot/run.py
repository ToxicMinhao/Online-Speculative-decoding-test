"""Prepare, run CURRENT then JOINT_SOFT, and evaluate their E6 exports."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from experiments.adapt_online_refresh_pilot.launch import execute
from .prepare import prepare
from .runtime import read

PHASES = [('training_CURRENT', 'campaign', ['--arm', 'CURRENT']),
          ('training_JOINT_SOFT', 'campaign', ['--arm', 'JOINT_SOFT']),
          ('evaluation', 'serving', [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared-root', required=True)
    parser.add_argument('--cpu-root', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--source-manifest')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    source_path = args.source_manifest or str(Path(__file__).resolve().parents[3]/'SOURCE.json')
    plan_path = Path(args.root)/'sealed/PLAN.json'
    if not plan_path.exists():
        source = read(source_path)
        prepare(SimpleNamespace(root=args.root, parent_plan=str(Path(args.shared_root)/'sealed/PLAN.json'),
            cpu_root=args.cpu_root, source_manifest=source_path, commit=source['commit']))
    plan = read(plan_path)
    if args.prepare_only:
        return
    from .report import write_report
    execute(plan, plan_path, resume=args.resume, phases=PHASES,
        module_prefix='experiments.adapt_low_continuation_pilot.', report_function=write_report)


if __name__ == '__main__':
    main()
