"""Import PR70's completed E4 once, then retain all completed fitting buckets."""

from experiments.adapt_online_refresh_pilot.predictor import (
    PredictorHistory as RollingPredictorHistory,
    cohort, fixed_scaler_fit, install_predictor, make_bucket,
)
from experiments.adaptive_continuation_pilot.discount import EXPECTED_COHORT


INITIAL_COHORT = dict(rows=3200, blocks=1350, responses=192)


class CumulativePredictorHistory(RollingPredictorHistory):
    """The inherited estimator with cumulative retention; no new fit settings."""

    SCHEMA = 'adapt_cumulative_history_v1'
    WINDOW = None
    FIT_SCOPE = 'Completed cumulative transitions; P0 historical scaler fixed'

    def __init__(self, *args, **kwargs):
        raise ValueError('Initialize this pilot with the full completed E4 publication')

    @classmethod
    def import_event4(cls, publication):
        """Preserve the actual P5 and every D0/D4 row without fitting again.

        The input is the private PREDICTOR_PUBLICATION.json object, not its
        public history summary, the E4 trainer's P0, or a later PR70 state.
        """
        state = publication.get('history')
        if (not isinstance(state, dict) or not isinstance(state.get('buckets'), list)
                or any(not isinstance(bucket, dict) or not isinstance(bucket.get('rows'), list)
                       for bucket in state['buckets'])):
            raise ValueError('Full private E4 publication history with fitting rows is required')
        original = RollingPredictorHistory.from_dict(state)
        if (publication.get('event') != 4 or publication.get('deployed_version') != 'P0'
                or publication.get('next_version') != 'P5' or original.version != 'P5'
                or [bucket['transition'] for bucket in original.buckets] != ['D0', 'D4']
                or len(original.refreshes) != 1
                or publication.get('refresh') != original.refreshes[0]
                or original.refreshes[0]['completed_event'] != 4
                or original.refreshes[0]['status'] != 'fitted'):
            raise ValueError('Import only the completed E4 P0-to-P5 publication with D0+D4')
        imported = original.to_dict()
        imported.update(schema=cls.SCHEMA, window=None, retention='cumulative',
                        imported_event=4, imported_predictor_version='P5')
        return cls.from_dict(imported)

    def to_dict(self):
        return dict(super().to_dict(), retention='cumulative',
                    imported_event=4, imported_predictor_version='P5')

    @classmethod
    def from_dict(cls, state):
        if (state.get('retention') != 'cumulative' or state.get('imported_event') != 4
                or state.get('imported_predictor_version') != 'P5'):
            raise ValueError('Cumulative recovery requires its explicit imported E4/P5 metadata')
        restored = super().from_dict(state)
        if (not restored.refreshes or restored.refreshes[0]['version'] != 'P5'
                or restored.buckets[0]['cohort'] != EXPECTED_COHORT
                or cohort([row for bucket in restored.buckets[:2] for row in bucket['rows']]) != INITIAL_COHORT):
            raise ValueError('Cumulative recovery must retain the full original D0+D4 seed cohort')
        previous = 'P0'
        expected_versions = {'P0'}
        for receipt in restored.refreshes:
            event = receipt['completed_event']
            expected_history = ['D0'] + [f'D{number}' for number in range(4, event + 1)]
            if receipt['status'] not in ('fitted', 'skipped'):
                raise ValueError('Unknown cumulative refresh status')
            expected_version = f'P{event + 1}' if receipt['status'] == 'fitted' else previous
            if (receipt['fit_history'] != expected_history or receipt['previous_version'] != previous
                    or receipt['for_event'] != event + 1 or receipt['requested_version'] != f'P{event + 1}'
                    or receipt['version'] != expected_version or receipt['fit']['status'] != receipt['status']):
                raise ValueError('Cumulative refresh history or predictor version chain changed')
            expected_versions.add(expected_version)
            previous = expected_version
        if set(restored.versions) != expected_versions:
            raise ValueError('Cumulative recovery contains missing or uncompleted predictor versions')
        return restored
