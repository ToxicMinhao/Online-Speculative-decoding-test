"""Paired prediction intervals and descriptive allocation movement.

The replay forecasts historical outcomes. None of these summaries estimates the
serving benefit of changing a training coefficient.
"""

from collections import defaultdict

import numpy as np

from experiments.continuation_credit_cpu.prediction import _losses, _sample_weights

SEED = 20261201
BOOTSTRAP_DRAWS = 2000
CONTRASTS = (
    ('JOINT_GATED', 'CURRENT'),
    ('JOINT_SOFT', 'JOINT_GATED'),
    ('JOINT_SOFT', 'CONST_LOW_SOFT'),
    ('JOINT_SOFT', 'CURRENT'),
)


def _source_groups(rows):
    """Join occurrences sharing either retained request ID or source index."""
    parents = {}

    def find(key):
        parents.setdefault(key, key)
        if parents[key] != key:
            parents[key] = find(parents[key])
        return parents[key]

    for row in rows:
        request = ('request', str(row.get('source_record_id', row['record_id'])))
        index = ('index', str(row['source_index'])) if row.get('source_index') is not None else request
        parents[find(index)] = find(request)
    return {row['record_id']: find(('request', str(row.get('source_record_id', row['record_id']))))
            for row in rows}


def _response_losses(rows, role):
    rows = sorted((row for row in rows if row['role'] == role),
                  key=lambda r: (r['transition'], r['record_id'], r['anchor'], r['position']))
    if not rows:
        return []
    weights = _sample_weights(rows)
    targets = np.asarray([row['target'] for row in rows], dtype=np.float64)
    reference_name = 'current_probability' if role == 'HIGH' else 'constant_probability'
    probabilities = {
        'joint': np.asarray([row['joint_probability'] for row in rows], dtype=np.float64),
        'reference': np.asarray([row[reference_name] for row in rows], dtype=np.float64),
    }
    if not np.isin(targets, [0, 1]).all() or any(
            not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()
            for p in probabilities.values()):
        raise ValueError('Prediction summaries require finite probabilities and binary targets')
    losses = {name: _losses(p, targets) for name, p in probabilities.items()}
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row['transition'], row['record_id']].append(index)
    result = []
    for (transition, record_id), indices in sorted(grouped.items()):
        local = weights[indices] / weights[indices].sum()
        source = rows[indices[0]]
        summary = dict(transition=transition, record_id=record_id,
                       source_record_id=source.get('source_record_id', record_id),
                       source_index=source.get('source_index'), followers=len(indices),
                       blocks=len({rows[i]['anchor'] for i in indices}),
                       prevalence=float(local @ targets[indices]))
        summary.update({name + '_' + metric: float(local @ values[indices])
                        for name, metrics in losses.items() for metric, values in metrics.items()})
        result.append(summary)
    return result


def _cluster_draws(response_rows):
    """Sample whole requests, preserving repeats and event-membership strata.

    With disjoint requests, membership strata are exactly the individual events.
    If a request recurs across events, its entire cluster is sampled together
    within its event-membership stratum, rather than independently in each event.
    """
    groups = _source_groups(response_rows)
    members = defaultdict(list)
    for index, row in enumerate(response_rows):
        members[groups[row['record_id']]].append(index)
    strata = defaultdict(list)
    for key, indices in sorted(members.items()):
        events = tuple(sorted({response_rows[i]['transition'] for i in indices}))
        strata[events].append(key)
    rng = np.random.Generator(np.random.PCG64(SEED))
    sampled = []
    for events, keys in sorted(strata.items()):
        draws = rng.integers(0, len(keys), (BOOTSTRAP_DRAWS, len(keys)))
        sampled.append((keys, draws))
    return members, sampled


def _prediction_summary(response_rows, role, transition):
    reference = 'CURRENT' if role == 'HIGH' else 'PAST_LOW_CONSTANT'
    if not response_rows:
        return [dict(transition=transition, role=role, reference=reference, metric=metric,
                     status='unavailable', eligible_responses=0, eligible_blocks=0,
                     eligible_followers=0, improvement=None, ci95_low=None, ci95_high=None)
                for metric in ('log_loss', 'brier')]
    members, sampled = _cluster_draws(response_rows)
    cluster_size = {key: len(indices) for key, indices in members.items()}
    result = []
    for metric in ('log_loss', 'brier'):
        candidate = np.asarray([row['joint_' + metric] for row in response_rows])
        reference_loss = np.asarray([row['reference_' + metric] for row in response_rows])
        delta = reference_loss - candidate
        numerator = np.zeros(BOOTSTRAP_DRAWS)
        denominator = np.zeros(BOOTSTRAP_DRAWS)
        for keys, draws in sampled:
            sums = np.asarray([delta[members[key]].sum() for key in keys])
            sizes = np.asarray([cluster_size[key] for key in keys])
            numerator += sums[draws].sum(axis=1)
            denominator += sizes[draws].sum(axis=1)
        lower, upper = np.quantile(numerator / denominator, [.025, .975])
        result.append(dict(transition=transition, role=role, reference=reference, metric=metric,
            status='complete', eligible_responses=len(response_rows), independent_requests=len(members),
            repeated_response_occurrences=len(response_rows)-len(members),
            eligible_blocks=sum(r['blocks'] for r in response_rows),
            eligible_followers=sum(r['followers'] for r in response_rows),
            target_prevalence=float(np.mean([r['prevalence'] for r in response_rows])),
            reference_loss=float(reference_loss.mean()), joint_loss=float(candidate.mean()),
            improvement=float(delta.mean()), ci95_low=float(lower), ci95_high=float(upper),
            bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=SEED,
            bootstrap_unit='whole source request; event-membership strata',
            weighting='equal eligible response, then block, then follower',
            interval_scope='conditional on retained trajectory and fitted models; no refits'))
    return result


def _reliability(rows, transition):
    rows = [row for row in rows if row['role'] == 'LOW']
    if not rows:
        return []
    weights = _sample_weights(rows)
    targets = np.asarray([row['target'] for row in rows], dtype=np.float64)
    result = []
    for model, field in (('JOINT', 'joint_probability'), ('CONSTANT', 'constant_probability')):
        probability = np.asarray([row[field] for row in rows], dtype=np.float64)
        bins = np.minimum((probability * 5).astype(int), 4)
        for number in range(5):
            mask = bins == number
            mass = float(weights[mask].sum())
            result.append(dict(transition=transition, model=model, bin=number,
                lower=number/5, upper=(number+1)/5, right_inclusive=number == 4,
                followers=int(mask.sum()),
                blocks=len({(r['record_id'], r['anchor']) for r, use in zip(rows, mask) if use}),
                responses=len({r['record_id'] for r, use in zip(rows, mask) if use}),
                role_weight_mass=mass,
                mean_probability=float(weights[mask] @ probability[mask] / mass) if mass else None,
                observed_prevalence=float(weights[mask] @ targets[mask] / mass) if mass else None))
    return result


def predictive_metrics(rows):
    """Return flat metric and reliability tables for D5/D6/D7 and their pool."""
    transitions = sorted({row['transition'] for row in rows})
    metrics, reliability = [], []
    for transition in transitions + ['POOLED']:
        selected = rows if transition == 'POOLED' else [r for r in rows if r['transition'] == transition]
        for role in ('LOW', 'HIGH'):
            metrics.extend(_prediction_summary(_response_losses(selected, role), role, transition))
        reliability.extend(_reliability(selected, transition))
    return metrics, reliability


def _movement(rows, denominator):
    """FP64 descriptive sums of already realized FP32 coefficient differences."""
    coefficient = np.asarray([row['coefficient_change'] for row in rows], dtype=np.float64)
    multiplier = np.asarray([row['multiplier_change'] for row in rows], dtype=np.float64)
    effective = np.asarray([row['effective_change'] for row in rows], dtype=np.float64)
    result = dict(repair_positions=len(rows), changed_repair_positions=int(np.count_nonzero(coefficient)),
        multiplier_change_mean=float(multiplier.mean()) if len(rows) else 0.0,
        multiplier_change_median=float(np.median(multiplier)) if len(rows) else 0.0,
        multiplier_abs_change_p95=float(np.quantile(np.abs(multiplier), .95)) if len(rows) else 0.0,
        multiplier_abs_change_max=float(np.abs(multiplier).max()) if len(rows) else 0.0,
        moved_mass=float(.5 * np.abs(coefficient).sum()), repair_budget=float(denominator),
        moved_share=float(.5 * np.abs(coefficient).sum() / denominator) if denominator else 0.0,
        net_coefficient_change=float(coefficient.sum()),
        effective_change_mean=float(effective.mean()) if len(rows) else 0.0,
        effective_abs_change_p95=float(np.quantile(np.abs(effective), .95)) if len(rows) else 0.0,
        effective_abs_change_max=float(np.abs(effective).max()) if len(rows) else 0.0,
        effective_exactly_unchanged=int(np.count_nonzero(effective == 0)),
        effective_exactly_unchanged_fraction=float(np.mean(effective == 0)) if len(rows) else None)
    for role in ('HIGH', 'LOW'):
        changes = coefficient[[row['role'] == role for row in rows]]
        entered = float(changes[changes > 0].sum())
        removed = float(-changes[changes < 0].sum())
        local_changes = defaultdict(list)
        for row in rows:
            if row['role'] == role:
                local_changes[row['transition'], row['record_id']].append(row['coefficient_change'])
        within = sum(min(sum(x for x in values if x > 0),
                         -sum(x for x in values if x < 0))
                     for values in local_changes.values())
        result.update({role + '_positions': len(changes), role + '_increased': int((changes > 0).sum()),
            role + '_decreased': int((changes < 0).sum()), role + '_unchanged': int((changes == 0).sum()),
            role + '_mass_added': entered, role + '_mass_removed': removed,
            role + '_net_mass': entered-removed,
            role + '_within_group_redistribution': float(within)})
    return result



def _view_summary(block_rows, response_rows):
    """Absolute coefficients for all four views; no new intervention contrast."""
    result = []
    for transition in sorted({r['transition'] for r in response_rows}) + ['POOLED']:
        for view in ('CURRENT', 'JOINT_GATED', 'JOINT_SOFT', 'CONST_LOW_SOFT'):
            blocks = [r for r in block_rows if r['view'] == view
                      and (transition == 'POOLED' or r['transition'] == transition)]
            responses = [r for r in response_rows if r['view'] == view
                         and (transition == 'POOLED' or r['transition'] == transition)]
            multipliers = np.asarray([r['multiplier'] for r in blocks])
            result.append(dict(transition=transition, view=view, responses=len(responses),
                repairs=len(blocks), repair_budget=sum(r['B'] for r in responses),
                allocated_coefficient_sum=sum(r['coefficient'] for r in blocks),
                HIGH_coefficient_sum=sum(r['coefficient'] for r in blocks if r['role'] == 'HIGH'),
                LOW_coefficient_sum=sum(r['coefficient'] for r in blocks if r['role'] == 'LOW'),
                LOW_positive_scores=sum(r['score'] > 0 for r in blocks if r['role'] == 'LOW'),
                multiplier_mean=float(multipliers.mean()) if len(blocks) else None,
                multiplier_min=float(multipliers.min()) if len(blocks) else None,
                multiplier_max=float(multipliers.max()) if len(blocks) else None))
    return result

def summarize_allocations(block_rows, response_rows):
    """Summarize the four declared contrasts without outcome-weighted speed claims."""
    block_index = {(r['transition'], r['record_id'], r['anchor'], r['view']): r for r in block_rows}
    response_index = {(r['transition'], r['record_id'], r['view']): r for r in response_rows}
    if len(block_index) != len(block_rows) or len(response_index) != len(response_rows):
        raise ValueError('Duplicate allocation occurrence')
    identities = sorted({key[:2] for key in response_index})
    block_ids = defaultdict(list)
    for transition, record, anchor, view in block_index:
        if view == 'CURRENT':
            block_ids[transition, record].append(anchor)
    differences, response_contrasts = [], []
    for candidate, reference in CONTRASTS:
        contrast = candidate + '_vs_' + reference
        for transition, record in identities:
            response = response_index[transition, record, candidate]
            other = response_index[transition, record, reference]
            local = []
            for anchor in sorted(block_ids[transition, record]):
                left = block_index[transition, record, anchor, candidate]
                right = block_index[transition, record, anchor, reference]
                if left['beta'] != right['beta'] or left['role'] != right['role']:
                    raise ValueError('Allocation contrast changed its reference support')
                row = dict(transition=transition, record_id=record, anchor=anchor,
                    contrast=contrast, role=left['role'], beta=left['beta'],
                    pattern=left['pattern'], pattern_stratum=left['pattern_stratum'],
                    pool_type=response['pool_type'], repair_count=response['repair_count'],
                    coefficient_change=float(left['coefficient']-right['coefficient']),
                    multiplier_change=float(left['multiplier']-right['multiplier']),
                    effective_change=float(left['effective_coefficient']-right['effective_coefficient']))
                local.append(row)
            summary = dict(transition=transition, record_id=record, contrast=contrast,
                source_record_id=response.get('source_record_id', record),
                source_index=response.get('source_index'), pool_type=response['pool_type'],
                active_pool=any(r['coefficient_change'] != 0 for r in local),
                f_R=response['f_R'], s_R=response['s_R'], reference_s_R=other['s_R'],
                D_R=response['D_R'], patterns=';'.join(r['pattern'] for r in local),
                **_movement(local, response['B']))
            differences.extend(local)
            response_contrasts.append(summary)
    pooled, strata, top = [], [], []
    transitions = sorted({r['transition'] for r in response_rows})
    for candidate, reference in CONTRASTS:
        contrast = candidate + '_vs_' + reference
        for transition in transitions + ['POOLED']:
            responses = [r for r in response_contrasts if r['contrast'] == contrast
                         and (transition == 'POOLED' or r['transition'] == transition)]
            blocks = [r for r in differences if r['contrast'] == contrast
                      and (transition == 'POOLED' or r['transition'] == transition)]
            pooled.append(dict(transition=transition, contrast=contrast, response_pools=len(responses),
                active_response_pools=sum(r['active_pool'] for r in responses),
                **_movement(blocks, sum(r['repair_budget'] for r in responses))))
            for pool in ('MIXED', 'ALL_HIGH', 'ALL_LOW', 'EMPTY', 'SINGLETON'):
                selected = [r for r in responses if
                            (r['repair_positions'] == 1 if pool == 'SINGLETON' else r['pool_type'] == pool)]
                keys = {(r['transition'], r['record_id']) for r in selected}
                chosen = [r for r in blocks if (r['transition'], r['record_id']) in keys]
                strata.append(dict(transition=transition, contrast=contrast, stratum_type='pool', stratum=pool,
                    response_pools=len(selected), active_response_pools=sum(r['active_pool'] for r in selected),
                    **_movement(chosen, sum(r['repair_budget'] for r in selected))))
            for pattern in sorted({r['pattern_stratum'] for r in blocks}):
                chosen = [r for r in blocks if r['pattern_stratum'] == pattern]
                strata.append(dict(transition=transition, contrast=contrast, stratum_type='pattern', stratum=pattern,
                    response_pools=len({(r['transition'], r['record_id']) for r in chosen}),
                    active_response_pools=len({(r['transition'], r['record_id']) for r in chosen
                                               if r['coefficient_change'] != 0}),
                    **_movement(chosen, sum(r['beta'] for r in chosen))))
        ranked = sorted((r for r in response_contrasts if r['contrast'] == contrast),
                        key=lambda r: (-r['moved_share'], r['transition'], r['record_id']))[:10]
        top.extend(dict(row, rank=rank) for rank, row in enumerate(ranked, 1))
    return dict(ALLOCATION_RESPONSES=response_contrasts, ALLOCATION_SUMMARY=pooled,
                ALLOCATION_STRATA=strata, TOP_RESPONSES=top,
                ALLOCATION_VIEWS=_view_summary(block_rows, response_rows))
