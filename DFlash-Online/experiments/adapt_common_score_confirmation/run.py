"""Prepare or resume the fixed own-state E7–E58 continuation and final serving."""
import argparse
from pathlib import Path

from experiments.adapt_online_refresh_pilot.launch import execute
from .prepare import prepare
from .runtime import read

PHASES = [('training_CURRENT', 'campaign', ['--arm', 'CURRENT']),
          ('training_COMMON_SCORE', 'campaign', ['--arm', 'COMMON_SCORE']),
          ('evaluation', 'serving', [])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-root', required=True)
    parser.add_argument('--common-root', required=True)
    parser.add_argument('--output-root', '--root', dest='output_root', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    for name in ('source-root', 'source-manifest', 'commit', 'source-receipt', 'projection',
                 'exposure', 'inventory', 'baseline-inventory', 'forecast'):
        parser.add_argument('--' + name)
    parser.add_argument('--recorded-inputs', nargs='+')
    args = parser.parse_args()
    plan_path = Path(args.output_root)/'sealed/PLAN.json'
    if not plan_path.exists():
        needed = ('source_root', 'source_manifest', 'commit', 'source_receipt', 'projection',
                  'exposure', 'inventory', 'baseline_inventory', 'forecast', 'recorded_inputs')
        missing = [name for name in needed if getattr(args, name) is None]
        if missing:
            parser.error('First prepare requires sealed-source/data inputs: ' + ', '.join(missing))
        prepare(args)
    plan = read(plan_path)
    if any(Path(value).resolve() != Path(plan['parents'][arm]['root']).resolve()
           for arm, value in [('CURRENT', args.current_root), ('COMMON_SCORE', args.common_root)]):
        raise ValueError('Run arguments cannot replace the sealed own E6 parents')
    if args.prepare_only:
        return
    from .report import write_report
    execute(plan, plan_path, resume=args.resume, phases=PHASES,
        module_prefix='experiments.adapt_common_score_confirmation.', report_function=write_report)


if __name__ == '__main__':
    main()
