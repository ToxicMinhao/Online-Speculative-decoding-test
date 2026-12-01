"""Run one common-score continuation and freshly compare with retained CURRENT."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from experiments.adapt_online_refresh_pilot.launch import execute
from .prepare import prepare
from .runtime import read

PHASES = [('training_COMMON_SCORE', 'campaign', ['--arm', 'COMMON_SCORE']),
          ('evaluation', 'serving', [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared-root', required=True)
    parser.add_argument('--reference-root', required=True)
    parser.add_argument('--output-root', '--root', dest='root', required=True)
    parser.add_argument('--source-manifest')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    source_path = args.source_manifest or str(Path(__file__).resolve().parents[3]/'SOURCE.json')
    plan_path = Path(args.root)/'sealed/PLAN.json'
    if not plan_path.exists():
        source = read(source_path)
        prepare(SimpleNamespace(root=args.root, parent_plan=str(Path(args.shared_root)/'sealed/PLAN.json'),
            reference_root=args.reference_root, source_manifest=source_path, commit=source['commit']))
    plan = read(plan_path)
    if args.prepare_only:
        return
    from .report import write_report
    execute(plan, plan_path, resume=args.resume, phases=PHASES,
        module_prefix='experiments.adapt_common_score_pilot.', report_function=write_report)


if __name__ == '__main__':
    main()
