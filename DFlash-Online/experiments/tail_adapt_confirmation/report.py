"""CPU reduction of the completed confirmation; no model loads or new work."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from .analysis import ARMS, STAGES, TIMES, COUNT_FIELDS, summarize_diagnostics, summarize_serving
from .runtime import read, write_json, work_summary


def table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compact(value):
    """Public summaries use sealed ordinals; detailed private receipts stay in run/."""
    omitted = {'record_id', 'request_id', 'source_id', 'input_order', 'raw_path',
               'per_response', 'predictions', 'response_losses', 'paired', 'rows'}
    if isinstance(value, dict):
        return {key: compact(item) for key, item in value.items() if key not in omitted}
    if isinstance(value, list):
        return [compact(item) for item in value]
    return value


def activity_summary(rows):
    """Pool original-forward observations once; never reuse accumulation metrics."""
    high = sum(row['continuation_high_count'] for row in rows)
    low = sum(row['continuation_low_count'] for row in rows)
    result = dict(presentations=len(rows), high_occurrences=high, low_occurrences=low,
        high_fraction_of_repairs=high/(high+low) if high+low else None,
        active_presentations=sum(row['continuation_active_response'] for row in rows),
        loss_min=min(row['loss'] for row in rows), loss_max=max(row['loss'] for row in rows),
        loss_mean=sum(row['loss'] for row in rows)/len(rows))
    if 'adaptive_tail_high_mass' in rows[0]:
        mass = sum(row['adaptive_tail_high_mass'] for row in rows)
        moved = sum(row['adaptive_tail_moved_weight'] for row in rows)
        result.update(native_high_mass=mass, same_forward_tail_moved_weight=moved,
            moved_share=moved/mass if mass else None,
            positive_extra_credit_presentations=sum(row['adaptive_score_increase_sum'] > 0 for row in rows))
        count = sum(row['adaptive_discount_count'] for row in rows)
        nonempty = [row for row in rows if row['adaptive_discount_count']]
        result['discount'] = dict(count=count,
            mean=sum(row['adaptive_discount_sum'] for row in rows)/count if count else None,
            second_moment=sum(row['adaptive_discount_square_sum'] for row in rows)/count if count else None,
            minimum=min(row['adaptive_discount_min'] for row in nonempty) if nonempty else None,
            maximum=max(row['adaptive_discount_max'] for row in nonempty) if nonempty else None)
    return result


def training_tables(root):
    activity, events, costs, endpoints, qualification = [], [], {}, {}, {}
    totals = Counter()
    for arm in ARMS:
        base = root/'arms'/arm
        status = read(base/'STATUS.json')
        if (status['status'], status['events_completed'], status['global_step'], status['presentations']) != (
                'completed', 58, 7424, 14848):
            raise ValueError('Final report requires a complete own trajectory: '+arm)
        check = read(base/'qualification/RESULT.json')
        if ((check['status'], check['temporary_updates'], check['temporary_presentations']) != ('passed', 1, 2)
                or check['restoration']['status'] != 'passed' or not check['restoration']['exact_resume']):
            raise ValueError('Warm loader qualification did not pass its exact budget')
        qualification[arm] = compact(check)
        event_costs = {row['event']: row for row in status['event_costs']}
        if len(status['event_costs']) != 55 or set(event_costs) != set(range(4, 59)):
            raise ValueError('Training cost records omit or duplicate a continued event')
        costs[arm] = dict(worker_wall_s=status['worker_wall_s'],
            backend_loading_s=status['backend_loading_s'], parent_activation=status['parent_activation'],
            events=status['event_costs'], qualification=compact(check),
            resume_startups=[compact(read(path)) for path in sorted(base.glob('startup_resume_*/RESULT.json'))],
            final_state_check=status['final_state_check'])
        endpoints[arm] = dict(final_check=status['final_state_check'],
            boundaries=[read(base/'boundaries'/f'event_{event:03d}.json') for event in (57, 58)])
        for event in range(4, 59):
            receipt = read(base/'trainer/events'/f'event_{event:03d}'/'RESULT.json')
            if (receipt['status'], receipt['optimizer_steps'], receipt['response_presentations'],
                    receipt['start_step'], receipt['end_step']) != ('completed', 128, 256, (event-1)*128, event*128):
                raise ValueError('A committed event has incorrect training accounting')
            identifiers = {row['record_id']: ordinal for ordinal, row in enumerate(receipt['features'])}
            if len(identifiers) != 128 or len(receipt['records']) != 256:
                raise ValueError('Committed feedback/presentation coverage changed')
            if Counter((row['record_id'], row['pass']) for row in receipt['records']) != Counter(
                    {(record_id, pass_index): 1 for record_id in identifiers for pass_index in (0, 1)}):
                raise ValueError('Each response must occur exactly once per pass')
            rows = []
            for ordinal, row in enumerate(receipt['records']):
                observation = row['response_observation']
                if observation['record_id'] != row['record_id']:
                    raise ValueError('Original-forward activity lost its response identity')
                entry = dict(arm=arm, event=event, presentation_ordinal=ordinal,
                    response_ordinal=(event-1)*128+identifiers[row['record_id']],
                    pass_index=row['pass'], optimizer_step_after=row['optimizer_step_after'],
                    loss=observation['loss'], **observation['continuation_repair'])
                if not all(math.isfinite(float(value)) for key, value in entry.items() if key != 'arm'):
                    raise ValueError('Nonfinite original-forward training observation')
                rows.append(entry)
            activity.extend(rows)
            costs[arm].setdefault('objective_work', []).append(dict(event=event, **receipt['objective_work']))
            measured = event_costs[event]
            events.append(dict(arm=arm, event=event, **activity_summary(rows),
                **{key: value for key, value in measured['costs'].items() if isinstance(value, (int, float))},
                **{key: value for key, value in measured['resources'].items() if key.endswith('_bytes')}))
            totals.update(adam=128, presentations=256, feedback=len(identifiers))
    if dict(totals) != dict(adam=14080, presentations=28160, feedback=14080):
        raise ValueError('Committed continuation totals differ from the fixed budget')
    return activity, events, costs, endpoints, qualification, dict(totals)


def estimate(value):
    if value['value'] is None or value['ci95'] is None:
        return 'unavailable'
    return f"{value['value']:+.5f} [{value['ci95'][0]:+.5f}, {value['ci95'][1]:+.5f}]"


def write_report(plan, output=None):
    root = Path(plan['root'])
    output = Path(output or root/'report')
    output.mkdir(parents=True, exist_ok=True)
    activity, events, costs, endpoints, qualification, committed = training_tables(root)
    inputs = read(plan['evaluation_inputs'])
    ordinals = {row['request_id']: ordinal for ordinal, row in enumerate(inputs['evaluation_requests'])}
    warmups = {row['request_id']: ordinal for ordinal, row in enumerate(inputs['warmup_requests'])}
    rows = [json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    serving = summarize_serving(rows)
    canonical, evaluated = read(root/'canonicals/STATUS.json'), read(root/'evaluation/STATUS.json')
    if (canonical['status'], canonical['completed'], canonical['invalid'], canonical['unknown']) != ('completed', 1024, 0, 0):
        raise ValueError('Fresh native-F references did not complete correctly')
    if (evaluated['status'], evaluated['completed_valid'], evaluated['invalid'], evaluated['unknown']) != ('completed', 6192, 0, 0):
        raise ValueError('Final serving is incomplete or invalid')
    from .readout import load_stage
    stages = [load_stage(root, arm, event) for arm in ARMS for event in STAGES]
    diagnostics = summarize_diagnostics(stages, read(plan['discount_model']))
    diagnostic_work = [dict(arm=stage['arm'], event=stage['event'], phase=phase,
        wall_s=receipt['wall_s'], work=receipt['work']) for stage in stages
        for phase, receipt in stage['costs'].items()]
    forwards = sum(row['work'].get('draft_forwards_completed', 0) for row in diagnostic_work)
    expected_forwards = 2*sum(bool(row['anchors']) for stage in stages for row in stage['bindings'])
    if forwards != expected_forwards or forwards > 256:
        raise ValueError('Diagnostic forwards exceeded the declared maximum')
    physical = {arm: work_summary(root/'arms'/arm/'WORK.jsonl') for arm in ARMS}
    physical['serving'] = work_summary(root/'SERVING_WORK.jsonl')
    expected = dict(adam=7040, presentation=14080, response_forward=14080,
                    response_backward=14080, feedback_generation=7040, teacher_preparation=7040)
    for arm in ARMS:
        completed = physical[arm]['completed']
        if any(completed.get('production.'+key, 0) < count for key, count in expected.items()):
            raise ValueError('Physical work ledger does not cover committed production: '+arm)
        physical[arm]['completed_excess_over_committed'] = {
            key: completed['production.'+key]-count for key, count in expected.items()}
        if completed.get('qualification.adam', 0) < 1:
            raise ValueError('Disposable qualification Adam work is missing')
    for key, count in dict(canonical_generation=1024, scored_generation=6144, warmup_generation=48).items():
        if physical['serving']['completed'].get('production.'+key, 0) < count:
            raise ValueError('Serving work ledger does not cover the completed schedule')
    clock = read(root/'CLOCK.json')
    if any(row.get('ended_epoch') is None for row in clock['processes']):
        raise ValueError('A model process is still active')
    campaign_cost = dict(elapsed_s=max(row['ended_epoch'] for row in clock['processes'])-clock['first_model_load_epoch'],
        occupied_card_s=sum((row['ended_epoch']-row['started_epoch'])*len(row['physical_gpus']) for row in clock['processes']),
        processes=clock['processes'], scope='Training reserves both cards; occupied-card time includes waits and failures')
    accounting = dict(committed=committed, inherited_per_arm=[384, 768, 3], final_per_arm=[7424, 14848, 58],
        temporary_adam=2, temporary_presentations=4, diagnostic_response_forwards=forwards,
        serving=serving['generation_accounting'], canonical_generations=canonical['completed'],
        resume_warmup_generations=evaluated.get('resume_warmup_generations', 0),
        physical=physical, scope='Committed trajectory versus physical attempts; failed/replayed work is not erased')
    allocation = {arm: activity_summary([row for row in activity if row['arm'] == arm]) for arm in ARMS}
    for name, value in [('SERVING_SUMMARY', compact(serving)), ('DIAGNOSTICS', compact(diagnostics)),
            ('TRAINING_COSTS', costs), ('DIAGNOSTIC_COSTS', diagnostic_work), ('CAMPAIGN_COSTS', campaign_cost),
            ('ENDPOINTS', endpoints), ('QUALIFICATION', qualification), ('WORK_ACCOUNTING', accounting),
            ('ALLOCATION_SUMMARY', allocation),
            ('DECISION', serving['decision'])]:
        write_json(output/(name+'.json'), value)
    table(output/'PER_REQUEST.csv', [dict(request_ordinal=ordinals[row['request_id']],
        **{arm+'_'+key: row[arm][key] for arm in ARMS for key in (*TIMES, *COUNT_FIELDS, 'finish_reason')})
        for row in serving['paired']])
    for phase, name, lookup in [('scored', 'ALL_REPEATS', ordinals), ('warmup', 'WARMUPS', warmups)]:
        table(output/(name+'.csv'), [dict(request_ordinal=lookup[row['request_id']],
            **{key: row[key] for key in ('activation', 'repeat', 'group', 'method', *TIMES[:-1], *COUNT_FIELDS,
                                        'finish_reason', 'valid_measurement')},
            residual_s=row['request_latency_s']-row['native_generate_s']-row['cache_maintenance_s'])
            for row in rows if row['phase'] == phase])
    table(output/'REPEAT_TOTALS.csv', [dict(arm=arm, repeat=repeat,
        **{key: serving['totals'][arm]['repeat_totals'][key][repeat] for key in TIMES})
        for arm in ARMS for repeat in range(3)])
    table(output/'EVENT_SUMMARY.csv', events)
    table(output/'ALLOCATION_ACTIVITY.csv', activity)
    for stage in diagnostics['stages']:
        write_json(output/f"DIAGNOSTIC_{stage['arm']}_{stage['event']:03d}.json", compact(stage))
    table(output/'DIAGNOSTIC_RESPONSES.csv', [dict(arm=stage['arm'], event=stage['event'], **compact(row))
        for stage in diagnostics['stages'] for row in stage['mechanism']['per_response']])
    prediction = diagnostics['pooled_prediction']
    table(output/'FORECAST_FOLLOWERS.csv', prediction['predictions'])
    table(output/'FORECAST_RESPONSES.csv', [compact(row) for row in prediction['response_losses']])
    run = dict(read(root/'RUN.json'), status='completed', final_endpoints=endpoints,
        execution_commit=plan['execution_commit'],
        initial_execution_commit=plan.get('initial_execution_commit',plan['execution_commit']),
        execution_amendments=plan.get('execution_amendments',[]),
        frozen_predictor=plan['discount_model'], frozen_predictor_identity=plan['discount_model_identity'],
        model_identities=plan['model_identities'],
        configuration={arm: Path(path).read_text() for arm, path in plan['configs'].items()},
        serving_configuration=plan['serving'], selection=read(root/'sealed/SELECTION.json'),
        bootstrap=dict(compact(serving['bootstrap']), public_request_order='PER_REQUEST.csv row order'),
        final_export_identities=read(root/'evaluation/EXPORTS_UNCHANGED.json'))
    # Exclusion rows remain in the private sealed selection receipt.
    run['selection'].pop('excluded', None)
    write_json(output/'RUN.json', run)
    lines = report_lines(plan, serving, diagnostics, events, campaign_cost, accounting, allocation)
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return dict(status='completed', report=str(output/'REPORT.md'), decision=serving['decision'])


def report_lines(plan, serving, diagnostics, events, costs, accounting, allocation):
    decision, contrast = serving['decision'], serving['contrasts']['ADAPT_vs_TAIL']
    prediction = diagnostics['pooled_prediction']
    lines = ['# TAIL versus ADAPT: long confirmation', '',
        f"Execution `{plan['execution_commit']}`. **Recommendation: retain {decision['selected']}.** "
        f"Observed complete-request degradation is {decision['observed_degradation_pct']:+.8f}%; "
        'the decision uses its unrounded value and the predeclared +0.1% threshold.', '',
        f"Request-time degradation, paired 95% CI: **{estimate(contrast['request_latency_s_degradation_pct'])}%**. "
        f"The +0.1% bound is supported: {decision['degradation_bound_supported']}; "
        f"faster serving is supported: {decision['speed_improvement_supported']}. "
        'These uncertainty statements do not add another selection gate; an unresolved interval is not equivalence.', '',
        'Both trajectories restored their own complete PR68 event-three weights, Adam state, training RNG and history. '
        'Each then completed 55 own-feedback events, 7,040 new responses and updates, and 14,080 presentations. '
        'Final counters are 7,424 Adam steps and 14,848 presentations per arm. The frozen predictor, C/K+/PAIR '
        'objectives, BF16 recipe and native serving configuration were unchanged. Two disposable loader updates '
        'were restored before production; their startup work is separate.', '',
        'The new input-only OpenCode panel contains 1,024 requests excluded from recorded project exposure and '
        'reservations. Fresh native-F references are output controls, not an independent target-only AR run. '
        'All 6,144 scored and 48 warmup generations passed native-F token/termination and repeat-count checks. '
        'Three repeats are averaged within request; ratios use summed measurements. Calls use one trajectory per request.', '',
        '| Arm | Calls | Request seconds | Native accepted/call | Stop-clipped accepted/call | Progress/call |',
        '|---|---:|---:|---:|---:|---:|']
    for arm, total in serving['totals'].items():
        lines.append(f"| {arm} | {total['verification_calls']:.0f} | {total['request_latency_s']:.3f} | "
            f"{total['native_accepted_per_call']:.5f} | {total['stop_clipped_accepted_per_call']:.5f} | {total['committed_per_call']:.5f} |")
    lines += ['', f"ADAPT call reduction: **{estimate(contrast['verification_call_reduction_pct'])}%**; "
        f"request wins/regressions/ties {contrast['wins']}/{contrast['regressions']}/{contrast['ties']}; "
        f"gross calls saved/added {contrast['gross_calls_saved']}/{contrast['gross_calls_added']}.", '',
        'Serving intervals use 10,000 paired whole-request PCG64 draws, seed 20261128, shared across metrics. '
        'Native-generation, cache-maintenance, residual time, every repeat, token totals and termination counts '
        'remain in the tables and JSON. Timing repeats are not independent training replications.', '',
        'Diagnostics read events 4, 16, 32 and 58 immediately before/after their own 128 updates, with 16 fixed '
        'inputs and at most 32 anchors per response. TAIL supplies forecast outcomes; new labels never refit '
        'the model. HIGH/LOW/no-error origins and zero-anchor responses remain explicit. Mechanism tables '
        'describe each arm’s own feedback and origin, not a common-parent causal contrast.', '']
    if prediction['status'] == 'complete':
        lines.append(f"Pooled forecast cohort: {prediction['eligible_rows']} followers / "
            f"{prediction['eligible_blocks']} blocks / {prediction['eligible_responses']} responses. "
            f"ADAPT over constant log-loss improvement {estimate(prediction['ADAPT_over_CONST']['log_loss'])}; "
            f"Brier improvement {estimate(prediction['ADAPT_over_CONST']['brier'])}. "
            'These descriptive 2,000 whole-response intervals measure prediction, not the causal value of extra weight.')
    else:
        lines.append('Pooled forecast comparison is unavailable: no eligible follower observations; no resampling was performed.')
    for arm, mechanism in diagnostics['pooled_mechanism'].items():
        summed = {key: sum(group['totals'][key] for group in mechanism['groups'].values())
                  for key in ('blocks', 'Y_full', 'useful_repair', 'lost_prefix', 'origin_errors', 'beyond_K')}
        lines.append(f"{arm}: {summed['blocks']} block occurrences; signed prefix change {summed['Y_full']:+d}; "
            f"useful repairs {summed['useful_repair']}/{summed['origin_errors']} original errors; "
            f"lost-prefix occurrences {summed['lost_prefix']}; progress beyond old cutoff {summed['beyond_K']}.")
    activity = allocation['ADAPT']
    lines += ['', f"ADAPT allocated positive extra credit in {activity['positive_extra_credit_presentations']}/"
        f"{activity['presentations']} response presentations. Same-forward movement relative to TAIL is "
        f"{activity['same_forward_tail_moved_weight']:.8g} coefficient mass over "
        f"{activity['native_high_mass']:.8g} native HIGH mass (ratio {activity['moved_share']}). "
        'Discount counts, means, second moments and extrema are retained per event and pooled. '
        'Activity is measured once on original forwards; it is not evidence that the changed allocation helped.']
    lines += ['', '| Arm | Training s | Teacher preparation s | Checkpoint save s | Export s |', '|---|---:|---:|---:|---:|']
    for arm in ARMS:
        values = [row for row in events if row['arm'] == arm]
        lines.append('| '+arm+' | '+' | '.join(f"{sum(row[key] for row in values):.3f}"
            for key in ('training_s', 'teacher_preparation_s', 'checkpoint_save_s', 'export_s'))+' |')
    lines += ['', f"Original-clock campaign {costs['elapsed_s']/3600:.3f} hours; conservative occupied-card "
        f"time {costs['occupied_card_s']/3600:.3f} hours. Training reserves both cards, including waits. "
        f"Diagnostic response forwards: {accounting['diagnostic_response_forwards']} of at most 256. "
        'Event, activation, diagnostic, startup and persistence costs remain separate; nested timers are not additive. '
        'Physical attempts/replays and temporary work are reported separately from committed training.', '',
        'This closes the specified two-arm confirmation without refitting or another mechanism variant. '
        'One inherited training origin and one domain do not establish seed/domain robustness. Better forecasting '
        'or lower local loss does not establish beneficial intervention. A serving-only result does not establish '
        'training-inclusive speedup; selection under the observed rule does not claim equivalence or superiority. '
        'Broader evaluation requires its own authorization. Raw responses, tokens, traces, compact stage observations '
        'and failure evidence remain private; final event-57/58 recoveries and event-58 exports are located in ENDPOINTS.json.', '',
        'Statistical status: ANALYZED. This report reuses execution validity checks and independently reduces retained '
        'receipts once; it is not a new model replication or a separate large audit campaign.']
    return lines


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output')
    args = parser.parse_args()
    print(write_report(read(args.plan), args.output))
