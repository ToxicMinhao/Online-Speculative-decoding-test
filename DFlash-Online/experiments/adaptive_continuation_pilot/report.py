"""Compact public tables and the fixed pilot's evidence-led report."""

import csv
import json
from pathlib import Path

from .analysis import METHODS, CONTRASTS, TIMES, COUNT_FIELDS


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def _table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _estimate(value):
    if value['value'] is None or value['ci95'] is None:
        return 'unavailable'
    return f"{value['value']:+.5f} [{value['ci95'][0]:+.5f}, {value['ci95'][1]:+.5f}]"


def public_startup(receipt):
    """Keep measured work and durations, without private restoration locations."""
    if receipt is None:
        return None
    work = receipt['work']
    return {**{key: receipt[key] for key in ('status', 'wall_s', 'optimizer_steps')},
            'work': {key: work[key] for key in ('attempts', 'completed', 'unknown')}}


def training_tables(training, *, response_ordinals=None):
    """Use sealed response ordinals when publishing alongside fixed readouts."""
    costs, activity = {}, []
    for arm in METHODS:
        receipt = training[arm]
        costs[arm] = dict(training_costs=receipt['training']['costs'],
            **{key: receipt.get(key) for key in ('wall_s', 'loading_s', 'startup',
                'peak_allocated_bytes', 'peak_reserved_bytes', 'activity',
                'global_step', 'presentations', 'completed_event')})
        costs[arm]['startup'] = public_startup(receipt.get('startup'))
        records = receipt['training']['records']
        record_ids = {row['record_id'] for row in records}
        if response_ordinals is None:
            ids = {record_id: ordinal for ordinal, record_id in enumerate(sorted(record_ids))}
        else:
            ids = response_ordinals
            if (set(ids) != record_ids or len(set(ids.values())) != len(ids)
                    or any(type(value) is not int or value < 0 for value in ids.values())):
                raise ValueError('Sealed response ordinals must cover every training response exactly once')
        for ordinal, row in enumerate(records):
            observation = row['response_observation']
            if observation['record_id'] != row['record_id']:
                raise ValueError('Allocation activity lost its response binding')
            activity.append(dict(arm=arm, presentation_ordinal=ordinal,
                response_ordinal=ids[row['record_id']], pass_index=row['pass'],
                optimizer_step_after=row['optimizer_step_after'],
                **observation['continuation_repair']))
    return costs, activity


def write_report(public, plan, serving, mechanism, prediction, training, discount_model,
                 *, measurement_rows, recommendation=None, parent_scoring=None):
    """Publish anonymous tables; raw responses, locators and bindings stay private.

    The integrated recommendation is reviewable prose, not a newly invented
    statistical gate. Until reviewed, retain the established TAIL configuration.
    """
    public = Path(public)
    public.mkdir(parents=True, exist_ok=True)
    recommendation = recommendation or dict(selected='TAIL',
        reason='Retain the established method pending integrated review of this completed pilot; '
               'the tables expose the practical criterion and evidence for each candidate.',
        status='pending_integrated_review')
    request_order = {row['request_id']: ordinal for ordinal, row in enumerate(serving['paired'])}
    paired = []
    for row in serving['paired']:
        result = dict(request_ordinal=request_order[row['request_id']])
        result.update({arm + '_' + key: row[arm][key] for arm in METHODS
                       for key in (*TIMES, *COUNT_FIELDS, 'finish_reason')})
        paired.append(result)
    _table(public / 'PER_REQUEST.csv', paired)
    warmups = {key: ordinal for ordinal, key in enumerate(sorted({row['request_id'] for row in measurement_rows
                                                                 if row['phase'] == 'warmup'}))}
    for phase, filename in (('scored', 'ALL_REPEATS.csv'), ('warmup', 'WARMUPS.csv')):
        lookup = request_order if phase == 'scored' else warmups
        _table(public / filename, [dict(request_ordinal=lookup[row['request_id']],
            **{key: row[key] for key in ('activation', 'repeat', 'group', 'method', *TIMES,
                                         *COUNT_FIELDS, 'finish_reason', 'valid_measurement')})
            for row in measurement_rows if row['phase'] == phase])
    _json(public / 'SERVING_SUMMARY.json', {key: value for key, value in serving.items() if key not in ('paired', 'bootstrap')})
    _json(public / 'BOOTSTRAP.json', {key: value for key, value in serving['bootstrap'].items() if key != 'input_order'})
    _json(public / 'MECHANISM_SUMMARY.json', {key: value for key, value in mechanism.items() if key != 'per_response'})
    _table(public / 'PER_RESPONSE_MECHANISM.csv', [{key: value for key, value in row.items() if key != 'record_id'}
                                                for row in mechanism['per_response']])
    _json(public / 'PREDICTION_SUMMARY.json', {key: value for key, value in prediction.items()
                                            if key not in ('predictions', 'response_losses')})
    _table(public / 'PREDICTION_FOLLOWERS.csv', prediction['predictions'])
    _table(public / 'PREDICTION_RESPONSES.csv', [{key: value for key, value in row.items() if key != 'record_id'}
                                             for row in prediction['response_losses']])
    # The fitted values are public; private historical paths are recorded in RUN.
    _json(public / 'DISCOUNT_MODEL.json', {key: value for key, value in discount_model.items() if key != 'source'})
    response_ordinals = ({row['record_id']: row['response_ordinal']
                          for row in parent_scoring.values()} if parent_scoring is not None else None)
    costs, activity = training_tables(training, response_ordinals=response_ordinals)
    _json(public / 'TRAINING_COSTS.json', costs)
    _table(public / 'POOL_ACTIVITY.csv', activity)
    _json(public / 'RECOMMENDATION.json', recommendation)
    if parent_scoring is not None:
        scores, allocations, forecasts = [], [], []
        for receipt in parent_scoring.values():
            ordinal = receipt['response_ordinal']
            for row in receipt['blocks']:
                scores.append(dict(response_ordinal=ordinal,
                    **{key: value for key, value in row.items() if key != 'scores'},
                    **{'score_' + arm: value for arm, value in row['scores'].items()}))
            for arm, values in receipt['allocations'].items():
                for i, anchor in enumerate(receipt['repair_anchors']):
                    allocations.append(dict(response_ordinal=ordinal, anchor=anchor, arm=arm,
                        coefficient=values['coefficients'][i], effective_coefficient=values['effective_coefficients'][i],
                        native_coefficient=values['native_coefficients'][i],
                        denominator=receipt['denominator'], native_high_mass=receipt['native_high_mass']))
            for row in receipt['followers']:
                forecasts.append(dict(response_ordinal=ordinal,
                    **{key: value for key, value in row.items() if key != 'features'},
                    **dict(zip(discount_model['feature_names'], row['features'], strict=True))))
        _table(public / 'PARENT_SCORES.csv', scores)
        _table(public / 'PARENT_ALLOCATIONS.csv', allocations)
        _table(public / 'PARENT_FORECASTS.csv', forecasts)

    lines = [
        '# Adaptive continuation credit: one-event pilot', '',
        f"Execution revision: `{plan['execution_commit']}`. Recommendation: **{recommendation['selected']}**. "
        + recommendation['reason'], '',
        'This experiment asks whether correct predictions beyond another draft error deserve partial continuation '
        'credit, and whether a frozen contextual discount improves on a single fitted discount. TAIL retains the '
        'established continuation score. CONST adds shared credit discounted by one historical success rate. ADAPT '
        'uses the same added credit with a twelve-feature logistic probability. Neither candidate directly supervises '
        'suffix positions: each changes only the distribution of the existing HIGH repair budget within a response.', '',
        'All three arms restore the same CONTROL event-two model, warm Adam state, configuration and training RNG. '
        'Each completes one event with the same 128 parent-generated responses and teacher features, two passes, '
        '256 presentations and 128 optimizer updates. The endpoints finish at 384 cumulative updates and 768 '
        'presentations. The qualified K+, C and PAIR losses, normalization, anchors, BF16 arithmetic, optimizer and '
        'serving settings remain fixed. Three disposable qualification updates are accounted separately, and no '
        'qualification state becomes a serving checkpoint.', '',
        f"The historical fit contains {discount_model['cohort']['rows']} eligible followers in "
        f"{discount_model['cohort']['blocks']} HIGH blocks from {discount_model['cohort']['responses']} responses. "
        f"The fitted constant is {discount_model['constant']:.8f}. Each eligible response receives equal fitting mass, "
        'then each eligible block and follower. ADAPT is one full-data weighted FP64 fit with the retained '
        'standardization, L2 penalty and optimizer; it is not an average of old cross-validation models. Parameters '
        'are frozen before new outcomes and evaluated in FP32. The historical target describes native CONTROL, '
        'whereas the prospective forecast below is checked against the new TAIL endpoint.', '',
        '## Serving results', '',
        '| Contrast | Request-time degradation %, 95% CI | Call reduction %, 95% CI | Wins / regressions / ties |',
        '|---|---:|---:|---:|',
    ]
    for candidate, baseline in CONTRASTS:
        values = serving['contrasts'][candidate + '_vs_' + baseline]
        lines.append(f"| {candidate} versus {baseline} | {_estimate(values['request_latency_s_degradation_pct'])} | "
                     f"{_estimate(values['verification_call_reduction_pct'])} | "
                     f"{values['wins']} / {values['regressions']} / {values['ties']} |")
    lines += ['', 'Positive time degradation means slower; positive call reduction means fewer verifications. '
        'ADAPT versus CONST is the primary scientific comparison. ADAPT versus TAIL and CONST versus TAIL '
        'describe practical compatibility and the discounted extension. All 128 reused development requests '
        'are measured with three repeats per checkpoint: 1,152 scored generations, 18 activations and 36 warmups. '
        'Exact native frozen-F tokens and termination, complete schedule coverage and repeat-consistent counts '
        'are required. These references are not a separately regenerated target-only autoregressive run.', '',
        'Timings are averaged within each request before aggregation. Calls use one validated trajectory per '
        'request. All three contrasts and metrics share 10,000 whole-request paired bootstrap draws, PCG64 '
        'seed 20261128. Native-generation and cache-maintenance times, gross saved/added calls, accepted draft '
        'tokens per verification, output progress and every repeat are retained in the accompanying tables. '
        'No repeat or unfavorable request is dropped.', '']
    for arm in ('CONST', 'ADAPT'):
        result = serving['practical'][arm]
        lines.append(f"{arm}: observed degradation ≤+0.1%: **{result['observed_rule_met']}**; "
            f"upper 95% bound ≤+0.1%: **{result['degradation_bound_supported']}**; "
            f"upper bound below zero: **{result['speed_improvement_supported']}**.")
    lines += ['', 'The observed +0.1% rule is the practical criterion. The confidence-bound and faster-serving '
        'statements are separate; an interval crossing zero does not establish equivalence. A positive call '
        'estimate or significant speedup is not an added adoption requirement.', '',
        '## Mechanism and prospective prediction', '',
        'Fixed diagnostic blocks use a separately seeded schedule, up to 64 valid anchors per response. Origin '
        'HIGH, LOW and no-error roles remain those of the common parent. Signed full-prefix progress, lost '
        'prefix occurrences, useful repairs and crossing the next error are retained separately. No-error '
        'origins contribute signed progress and losses but never enter repair-rate denominators. Overlapping '
        'blocks are occurrences within responses, not independent trials. Candidate-minus-TAIL and '
        'ADAPT-minus-CONST intervals use 2,000 paired whole-response draws with the fixed seed.', '',
        '| Parent role | TAIL net prefix gain | CONST net prefix gain | ADAPT net prefix gain |',
        '|---|---:|---:|---:|']
    for role, values in mechanism.get('groups', {}).items():
        lines.append('| ' + role + ' | ' + ' | '.join(str(values['totals'][arm]['Y_full']) for arm in METHODS) + ' |')
    if prediction['status'] == 'complete':
        lines += ['', f"The prospective cohort contains {prediction['eligible_rows']} followers from "
            f"{prediction['eligible_blocks']} blocks and {prediction['eligible_responses']} responses. "
            'Positive forecasting improvement favors ADAPT. Log-loss improvement: '
            + _estimate(prediction['ADAPT_over_CONST']['log_loss']) + '; Brier improvement: '
            + _estimate(prediction['ADAPT_over_CONST']['brier']) + '.',
            'The already frozen predictions use only parent features; labels come only from the TAIL child. '
            'There is no refit on these outcomes. Evaluation retains the same equal response/block/follower '
            'weighting, and response-bootstrap intervals condition on the historical fit. Probability clipping '
            'is confined to log-loss reporting, never training discounts.']
    else:
        lines += ['', 'Prospective prediction is unavailable: ' + prediction['reason'] + '. No replacement cohort was selected.']
    lines += ['', 'POOL_ACTIVITY.csv records each original training forward once. Candidate movement is measured '
        'against old TAIL on that same current forward, with the native HIGH budget as denominator. This '
        'separates score substitution from differences between later model trajectories. Small coefficient '
        'movement, zero movement or a zero scalar correction remains visible; activity itself is not evidence '
        'of useful learning. Final tensor differences and qualification receipts establish whether changes '
        'reach the actual BF16 model.', '',
        '## Cost and limits', '',
        'TRAINING_COSTS.json separates training, startup, loading, peak memory and event wall time for all '
        'three freshly trained arms. Evaluation, checkpoint switching and warmups remain separate from scored '
        'request latency. The fit and diagnostic readouts are additional work, not free computation. Their '
        'actual forward counts and elapsed costs belong to the run accounting; no training-inclusive speedup '
        'is inferred from serving time alone.', '',
        'Measured training sections: ' + '; '.join(
            f"{arm} {costs[arm]['training_costs']['training_s']:.3f} seconds" for arm in METHODS)
        + '. These exclude loading, disposable startup and checkpoint publication.', '',
        'This is one controlled transition on a reused development panel, with common feedback. Timing repeats '
        'do not add training seeds. Forecasting full-transition reachability does not estimate the causal benefit '
        'of allocating more weight, and ADAPT versus CONST compares the full contextual predictor rather '
        'than isolating severity. A promising extension is a candidate for a separately authorized confirmation; '
        'PR66 full-run evidence still applies to old TAIL. This report authorizes no tuning or additional event.', '']
    (public / 'REPORT.md').write_text('\n'.join(lines))
    return recommendation
