"""Input-only confirmation panel; the original training stream stays untouched."""
from collections import Counter
import json
from pathlib import Path

from experiments.ok_coding.storage import identity
from experiments.opencode_native_comparison.contract import digest
from experiments.opencode_native_comparison.data import (
    DATASET, MATCH_FIELDS, exclude_inputs, history_fingerprints, merge_history,
    prepare_input, source_key,
)

SELECTION_SEED = 20261128
EVALUATION_ROLE = 'tail_adapt_long_confirmation_v1'
SOURCE_REVISION = '9819cc0464bf7312883763f93751749007b5bbcf'
INPUT_IDENTITY = dict(bytes=32309622,
    sha256='df7194e667126f34f8e2ab2f6e22e2e5480cd7921728ceb4f946bd3a0cce6581')


def rank(row):
    source = row['source_identity']
    return digest(dict(seed=SELECTION_SEED, role=EVALUATION_ROLE,
                       source_identity=source)), source_key(source)


def original_inputs(path):
    """Read the original PR56 manifest once, without rewriting or reselecting it."""
    if identity(path) != INPUT_IDENTITY:
        raise ValueError('Original PR56 input manifest differs from the retained stream')
    return json.loads(Path(path).read_text())


def projected_rows(path, expected_identity):
    """Reuse the complete pinned input-column cache, including cross-pool checks."""
    if identity(path) != expected_identity:
        raise ValueError('Cached input-only source projection changed')
    counts = Counter()
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            source = row['source_identity']
            index = source['raw_index']
            if (set(row) != {'pool', 'input', 'source_identity'}
                    or source['dataset'] != DATASET or source['revision'] != SOURCE_REVISION
                    or source['split'] != 'train' or type(index) is not int
                    or not 0 <= index < 50000
                    or row['pool'] != ('train' if index < 30000 else 'evaluation')):
                raise ValueError('Projection must contain only the pinned input reservoirs')
            counts[index] += 1
            yield row
    if set(counts) != set(range(50000)) or any(count != 1 for count in counts.values()):
        raise ValueError('Input reservoirs are incomplete or contain repeated source rows')


def choose_evaluation(prepared_rows, history, original, *, recorded_inputs=(), count=1024):
    """Exclude recorded exposure/reservations, then rank only by source identity.

    ``history`` contains the four-key retained fingerprint inventory. Additional
    manifests in ``recorded_inputs`` include PR66, PR68 and current reservations.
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
