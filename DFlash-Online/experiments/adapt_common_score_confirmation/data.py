"""Input-only confirmation panel; the original training stream stays untouched."""
from collections import Counter
from experiments.opencode_native_comparison.contract import digest
from experiments.opencode_native_comparison.data import (
    MATCH_FIELDS, exclude_inputs, history_fingerprints, merge_history,
    prepare_input, source_key,
)

from experiments.tail_adapt_confirmation.data import (
    SOURCE_REVISION, original_inputs, projected_rows,
)

SELECTION_SEED = 20261202
EVALUATION_ROLE = 'adapt_common_score_confirmation_v1'


def rank(row):
    source = row['source_identity']
    return digest(dict(seed=SELECTION_SEED, role=EVALUATION_ROLE,
                       source_identity=source)), source_key(source)


def choose_evaluation(prepared_rows, history, original, *, recorded_inputs=(), count=1024):
    """Exclude recorded exposure/reservations, then rank only by source identity.

    ``history`` contains the four-key retained fingerprint inventory. Additional
    manifests in ``recorded_inputs`` include all recorded panels and reservations.
    The existing selector handles cross-reservoir and within-reservoir duplicates.
    """
    recorded_inputs = list(recorded_inputs)
    exposure = merge_history([history, history_fingerprints(original),
        *(history_fingerprints(manifest) for manifest in recorded_inputs)])
    eligible, excluded = exclude_inputs(prepared_rows, exposure)
    candidates = sorted((row for row in eligible if row['pool'] == 'evaluation'), key=rank)
    if len(candidates) < count:
        raise ValueError(f'Fixed evaluation reservoir has {len(candidates)} eligible requests; requires {count}')
    selected = []
    for ordinal, row in enumerate(candidates[:count]):
        selected.append(dict(row, request_id='opencode:' + row['source_identity_sha256'],
            source_id='opencode:' + row['source_identity_sha256'],
            original_index=row['source_identity']['raw_index'], request_index=ordinal,
            panel_ordinal=ordinal, max_new_tokens=2048, stop_token_ids=[151645, 151643],
            selection_role=EVALUATION_ROLE, selection_rank=rank(row)[0]))
    return dict(evaluation_requests=selected, warmup_requests=original['warmup_requests']), dict(
        selection_seed=SELECTION_SEED, selection_role=EVALUATION_ROLE,
        source_revision=SOURCE_REVISION, evaluation_reservoir=[30000, 50000],
        eligible_evaluation_requests=len(candidates), selected_evaluation_requests=count,
        additional_input_manifests=len(recorded_inputs), excluded=excluded,
        exclusion_reasons=dict(Counter(reason for row in excluded for reason in row['reasons'])),
        fingerprint_counts={key: len(exposure[key]) for key in MATCH_FIELDS},
        original_training_order_digest=digest(original['train_requests']),
        training_reselected=False, answers_used=False, generated_lengths_used=False,
        ranking='SHA256 canonical JSON {seed,role,source_identity}; canonical source identity tie-break',
        freshness='Recorded project exposure and reservations; not unknown history or semantic near-duplicates')


def build_evaluation(projection, tokenizer, history, original, *, recorded_inputs=()):
    prepared = [prepare_input(row, tokenizer) for row in projection]
    return choose_evaluation(prepared, history, original, recorded_inputs=recorded_inputs)
