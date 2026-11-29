"""Paired serving, clustered prefix outcomes and frozen prospective forecasts."""

import copy
import math

import numpy as np
import pytest

from experiments.adaptive_continuation_pilot.analysis import (
    METHODS, ORDERS, analyze_readouts, complete_generation_accounting,
    prospective_prediction, summarize_serving,
)
from experiments.continuation_credit_cpu.records import block_roles


def serving_rows(count=2):
    rows = []
    for request in range(count):
        for repeat in range(3):
            for arm, calls, seconds in [('TAIL', 10, 1.), ('CONST', 9, .9), ('ADAPT', 8, .8)]:
                rows.append(dict(request_id=f'r{request:03}', source_id=f'r{request:03}',
                    phase='scored', method=arm, repeat=repeat, checkpoint_id=arm,
                    physical_gpu_uuid='test-card', valid_measurement=True, errors=[],
                    output_tokens=101, committed_progress=100, verification_calls=calls,
                    native_accepted_draft_tokens=100 - calls, accepted_draft_tokens=100 - calls,
                    finish_reason='eos', request_latency_s=seconds * (request + 1) * (repeat + 1),
                    native_generate_s=.8 * seconds * (request + 1) * (repeat + 1),
                    cache_maintenance_s=.01))
    return rows


def test_serving_shared_pairs_signs_and_unrounded_practical_rule():
    report = summarize_serving(serving_rows(), expected_requests=2)
    assert report['totals']['TAIL']['verification_calls'] == 20
    assert report['totals']['TAIL']['request_latency_s'] == 6
    assert report['totals']['TAIL']['repeat_totals']['request_latency_s'] == [3, 6, 9]
    primary = report['contrasts']['ADAPT_vs_CONST']
    assert primary['verification_call_reduction_pct']['value'] == pytest.approx(100 / 9)
    assert primary['request_latency_s_degradation_pct']['value'] == pytest.approx(-100 / 9)
    assert primary['wins'] == 2 and primary['gross_calls_saved'] == 2
    assert report['practical']['ADAPT']['observed_rule_met']
    rows = serving_rows()
    for row in rows:
        if row['method'] == 'ADAPT':
            row['request_latency_s'] = (int(row['request_id'][1:]) + 1) * (row['repeat'] + 1) * 1.00100001
    changed = summarize_serving(rows, expected_requests=2)
    assert not changed['practical']['ADAPT']['observed_rule_met']


def test_invalid_missing_or_inconsistent_repeat_is_rejected():
    rows = serving_rows()
    for mutation in ('invalid', 'missing', 'count'):
        altered = copy.deepcopy(rows)
        if mutation == 'invalid':
            altered[0]['valid_measurement'] = False
        elif mutation == 'missing':
            altered.pop()
        else:
            altered[0]['verification_calls'] += 1
        with pytest.raises(ValueError):
            summarize_serving(altered, expected_requests=2)


def test_exact_balanced_schedule_and_included_warmups():
    rows = []
    for repeat in range(3):
        for group in range(2):
            for position, arm in enumerate(ORDERS[repeat][group]):
                common = dict(activation=repeat * 6 + group * 3 + position,
                              repeat=repeat, group=group, method=arm)
                rows.extend(dict(common, phase='scored', request_id=f'r{i}')
                            for i in range(group * 64, (group + 1) * 64))
                rows.extend(dict(common, phase='warmup', request_id=f'w{i}') for i in range(2))
    assert complete_generation_accounting(rows) == dict(scored=1152, warmups=36, activations=18, returned=1188, valid=1188)
    rows[0]['method'] = 'ADAPT'
    with pytest.raises(ValueError, match='order'):
        complete_generation_accounting(rows)


def block(pattern):
    labels = list(range(100, 116))
    proposals = labels.copy()
    positions = []
    for j, symbol in enumerate(pattern, 1):
        correct = symbol == 'C'
        if not correct:
            proposals[j] += 100
        margin = 2 * math.atanh(.8) if correct else -1.
        positions.append(dict(position=j, canonical=labels[j], prediction=proposals[j],
            rival=labels[j] + 100, correct=correct, margin=margin,
            support_fp32=.8 if correct else 0., margin_tie=False))
    valid = [False] + [True] * len(pattern) + [False] * (15 - len(pattern))
    data = dict(labels=labels, proposals=proposals, valid=valid, positions=positions, m=len(pattern))
    roles = block_roles(data)
    data['roles'] = dict(labels=labels, valid=valid,
        prefix=[0 < j <= roles['L'] for j in range(16)], repair=[j == roles['e'] for j in range(16)],
        H=roles['K'] - roles['L'] if roles['has_error'] else 0,
        **{name: roles[name] for name in ('L', 'e', 'K', 'm')})
    return data


def readouts():
    bindings, parent = [], {}
    children = {arm: {} for arm in METHODS}
    for ordinal in range(2):
        identity = dict(record_id=f'r{ordinal}', anchors=[5, 10, 15])
        bindings.append(dict(identity, ordinal=ordinal))
        parent[f'r{ordinal}'] = dict(identity, status='passed', blocks=[block(p) for p in ('ECECC', 'EECCC', 'CCC')])
        for arm, patterns in [('TAIL', ('CCECC', 'CECCC', 'CEC')),
                              ('CONST', ('CCCCC', 'CCCCC', 'CCC')),
                              ('ADAPT', ('CCCCE', 'CECCC', 'ECC'))]:
            children[arm][f'r{ordinal}'] = dict(identity, status='passed', blocks=[block(p) for p in patterns])
    model = dict(mean=[0.] * 12, scale=[1.] * 12, coefficients=[0.] * 12,
                 intercept=0., constant=.5)
    return bindings, parent, children, model


def test_parent_roles_keep_no_error_losses_and_full_prefix_outcomes():
    report = analyze_readouts(*readouts())
    mechanism = report['mechanism']
    assert mechanism['responses'] == 2 and mechanism['matched_blocks'] == 6
    high = mechanism['groups']['HIGH']
    assert high['totals']['TAIL']['Y_full'] == 4
    assert high['totals']['CONST']['Y_full'] == 10
    assert high['totals']['CONST']['useful_repair_rate'] == 1
    assert high['contrasts']['CONST_vs_TAIL']['Y_full']['total'] == 6
    assert high['contrasts']['CONST_vs_TAIL']['Y_full']['mean_per_response']['ci95'] == [3, 3]
    no_error = mechanism['groups']['NO_ERROR']['totals']['ADAPT']
    assert no_error['Y_full'] == -6 and no_error['lost_prefix'] == 6
    assert no_error['origin_errors'] == 0 and no_error['useful_repair_rate'] is None
    assert report['prediction']['eligible_rows'] == 4
    assert report['prediction']['eligible_responses'] == 2


def test_forecast_uses_tail_labels_and_never_refits_or_clips_probability(monkeypatch):
    import experiments.continuation_credit_cpu.prediction as historical
    monkeypatch.setattr(historical, '_fit_logistic', lambda *a, **k: (_ for _ in ()).throw(AssertionError('refit')))
    bindings, parent, children, model = readouts()
    model['intercept'] = -1000.
    report = analyze_readouts(bindings, parent, children, model)['prediction']
    assert all(row['rho_ADAPT'] == 0 for row in report['predictions'])
    assert all(row['target'] == 0 for row in report['predictions'])
    assert report['ADAPT_over_CONST']['log_loss']['value'] > 0
    assert report['ADAPT_over_CONST']['brier']['value'] == .25
    assert sum(row['sample_weight'] for row in report['predictions']) == pytest.approx(1)
    altered = copy.deepcopy(children)
    altered['ADAPT']['r0']['blocks'][0] = block('CCCCC')
    assert analyze_readouts(bindings, parent, altered, model)['prediction'] == report


def test_bad_anchor_or_missing_child_is_not_a_complete_mechanism_result():
    bindings, parent, children, model = readouts()
    children['CONST']['r0']['anchors'] = [5, 10, 16]
    with pytest.raises(ValueError, match='geometry'):
        analyze_readouts(bindings, parent, children, model)
    assert prospective_prediction([], model)['status'] == 'unavailable'


def test_saved_parent_forecasts_are_used_without_refitting_or_new_label_access():
    bindings, parent, children, model = readouts()
    prediction = analyze_readouts(bindings, parent, children, model)['prediction']
    scoring = {f'r{i}': dict(record_id=f'r{i}', followers=[]) for i in range(2)}
    for row in prediction['predictions']:
        scoring[f"r{row['response_ordinal']}"]['followers'].append(dict(
            anchor=row['anchor'], position=row['position'], rho_CONST=.5, rho_ADAPT=.125))
    actual = analyze_readouts(bindings, parent, children, model, parent_scoring=scoring)['prediction']
    assert all(row['rho_ADAPT'] == .125 for row in actual['predictions'])
    assert actual['forecast_check']['saved_vs_cpu_max_abs_difference'] == .375
    assert actual['metrics']['ADAPT']['brier'] == .125 ** 2
    scoring['r0']['followers'].pop()
    with pytest.raises(ValueError, match='identities'):
        analyze_readouts(bindings, parent, children, model, parent_scoring=scoring)


def test_public_ordinals_and_zero_anchor_responses_stay_in_mechanism_clusters():
    bindings, parent, children, model = readouts()
    bindings[0]['ordinal'], bindings[1]['ordinal'] = 8, 3
    empty = dict(record_id='empty', anchors=[], blocks=[], status='passed')
    bindings.append(dict(record_id='empty', anchors=[], ordinal=11))
    parent['empty'] = empty
    for arm in METHODS:
        children[arm]['empty'] = empty
    result = analyze_readouts(bindings, parent, children, model)
    assert result['mechanism']['responses'] == 3
    assert {row['record_id']: row['response_ordinal'] for row in result['mechanism']['per_response']} == {
        'r0': 8, 'r1': 3, 'empty': 11}
    assert result['prediction']['eligible_responses'] == 2
    assert {row['record_id']: row['response_ordinal'] for row in result['prediction']['response_losses']} == {'r0': 8, 'r1': 3}


def test_public_report_keeps_tables_and_omits_private_identities(tmp_path):
    from experiments.adaptive_continuation_pilot.report import write_report
    rows = serving_rows()
    for row in rows:
        row.update(activation=row['repeat'] * 3 + METHODS.index(row['method']), group=0)
    serving = summarize_serving(rows, expected_requests=2)
    readout = analyze_readouts(*readouts())
    training = {arm: dict(training=dict(costs={'training_s': 1.}, records=[dict(
        record_id='private-response', **{'pass': 0}, optimizer_step_after=257,
        response_observation=dict(record_id='private-response', continuation_repair={'moved': .1}))]))
        for arm in METHODS}
    model = dict(readouts()[-1], cohort=dict(rows=2234, blocks=914, responses=128),
                 source={'private_path': '/not-for-publication'})
    write_report(tmp_path, dict(execution_commit='fixture'), serving, readout['mechanism'],
        readout['prediction'], training, model, measurement_rows=rows,
        recommendation=dict(selected='TAIL', reason='Fixture report only.'),
        parent_scoring={'private-response': dict(record_id='private-response',
            response_ordinal=8, blocks=[], allocations={}, followers=[])})
    assert len((tmp_path / 'ALL_REPEATS.csv').read_text().splitlines()) == 19
    assert 'private-response' not in (tmp_path / 'POOL_ACTIVITY.csv').read_text()
    import csv
    with (tmp_path / 'POOL_ACTIVITY.csv').open() as stream:
        assert {row['response_ordinal'] for row in csv.DictReader(stream)} == {'8'}
    assert '/not-for-publication' not in (tmp_path / 'DISCOUNT_MODEL.json').read_text()
    assert 'record_id' not in (tmp_path / 'PER_RESPONSE_MECHANISM.csv').read_text()
    report = (tmp_path / 'REPORT.md').read_text()
    assert 'ADAPT versus CONST' in report and 'not independent trials' in report
    assert 800 <= len(report.split()) <= 1200


def test_completion_ledgers_reject_unknown_and_excess_model_work():
    from experiments.adaptive_continuation_pilot.finish import check_adam, check_ledger
    expected = dict(scored_generation=1152, warmup_generation=36)
    ledger = dict(pending=[], attempted=expected.copy(), completed=expected.copy())
    check_ledger(ledger, expected)
    ledger['pending'] = ['interrupted']
    with pytest.raises(ValueError, match='Unknown'):
        check_ledger(ledger, expected)
    calls = [dict(phase=phase, arm=arm, status='completed')
             for phase in ('qualification', 'training') for arm in METHODS
             for _ in range(1 if phase == 'qualification' else 128)]
    for index, row in enumerate(calls):
        row['token'] = index
    assert check_adam(calls)['total_adam_applications'] == 387
    calls[-1]['status'] = 'attempted'
    with pytest.raises(ValueError, match='384 production'):
        check_adam(calls)
    calls[-1]['status'] = 'completed'
    with pytest.raises(ValueError, match='384 production'):
        check_adam(calls + [dict(calls[-1], token=387)])


def test_startup_work_and_publication_keep_counts_without_private_paths():
    from experiments.adaptive_continuation_pilot.finish import check_startup
    from experiments.adaptive_continuation_pilot.report import public_startup
    expected = dict(response_forwards=2, response_backwards=2, optimizer_steps=0)
    receipt = dict(status='completed', optimizer_steps=0, wall_s=2.3,
        restoration='/private/recovery.pt',
        work=dict(attempts=expected.copy(), completed=expected.copy(),
                  unknown={key: 0 for key in expected}))
    check_startup(receipt)
    public = public_startup(receipt)
    assert public['work'] == receipt['work'] and public['wall_s'] == 2.3
    assert 'private' not in repr(public)
    receipt['work']['unknown']['response_backwards'] = 1
    with pytest.raises(ValueError, match='zero Adam'):
        check_startup(receipt)


def test_training_activity_uses_sealed_order_and_requires_complete_unique_mapping():
    from experiments.adaptive_continuation_pilot.report import training_tables
    training = {arm: dict(training=dict(costs={'training_s': 1.}, records=[dict(
        record_id=record_id, **{'pass': 0}, optimizer_step_after=257,
        response_observation=dict(record_id=record_id, continuation_repair={'moved': .1}))
        for record_id in ('z-first', 'a-second')])) for arm in METHODS}
    mapping = {'z-first': 0, 'a-second': 1}
    _, activity = training_tables(training, response_ordinals=mapping)
    for arm in METHODS:
        assert [row['response_ordinal'] for row in activity if row['arm'] == arm] == [0, 1]
    for invalid in ({'z-first': 0}, {**mapping, 'extra': 2},
                    {'z-first': 0, 'a-second': 0}, {'z-first': -1, 'a-second': 1}):
        with pytest.raises(ValueError, match='cover every training response'):
            training_tables(training, response_ordinals=invalid)
