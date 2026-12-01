"""Chronological integration checks; no model or retained outcome run."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .run import ORDER, replay


def transitions():
    result = {}
    for index, name in enumerate(ORDER):
        identity = dict(record_id=name, source_record_id=name, source_index=index,
                        transition=name, response_ordinal=0)
        followers = [dict(identity, role='LOW', anchor=1, position=j, target=j % 2) for j in (3, 4)]
        result[name] = dict(missing=[], responses=[dict(identity, followers=followers, before={})])
    return result


class ReplayTests(unittest.TestCase):
    def test_missing_history_still_records_unavailable_models(self):
        data = transitions()
        data['D0']['missing'] = ['retained pair absent']
        with TemporaryDirectory() as tmp, \
                patch('experiments.adapt_low_continuation_cpu.run.fixed_scaler_fit') as fit:
            replay(data, {}, {}, Path(tmp))
            saved = json.loads((Path(tmp) / 'MODELS.json').read_text())
        fit.assert_not_called()
        self.assertEqual([stage['status'] for stage in saved['stages']], ['unavailable'] * 3)

    def test_three_fits_are_causal_and_d7_is_not_refit(self):
        observed = []
        def fit(rows, model):
            observed.append(sorted({row['transition'] for row in rows}, key=ORDER.index))
            return deepcopy(model), dict(status='fitted')
        with TemporaryDirectory() as tmp, \
                patch('experiments.adapt_low_continuation_cpu.run.fixed_scaler_fit', side_effect=fit), \
                patch('experiments.adapt_low_continuation_cpu.run.predict_rows', return_value=[]), \
                patch('experiments.adapt_low_continuation_cpu.run.score_response', return_value=([], [], {})):
            *_, models, _ = replay(transitions(), {}, {key: {} for key in ORDER[2:]}, Path(tmp))
        self.assertEqual(observed, [['D0', 'D4'], ['D0', 'D4', 'D5'], ['D0', 'D4', 'D5', 'D6']])
        self.assertEqual([model['low_constant'] for model in models], [.5, .5, .5])

    def test_skipped_fit_keeps_last_valid_joint_estimate(self):
        def fit(rows, model):
            if any(row['transition'] == 'D5' for row in rows):
                return None, dict(status='skipped', reason='fixture')
            return dict(model, fixture_version=1), dict(status='fitted')
        with TemporaryDirectory() as tmp, \
                patch('experiments.adapt_low_continuation_cpu.run.fixed_scaler_fit', side_effect=fit), \
                patch('experiments.adapt_low_continuation_cpu.run.predict_rows', return_value=[]), \
                patch('experiments.adapt_low_continuation_cpu.run.score_response', return_value=([], [], {})):
            *_, models, _ = replay(transitions(), {}, {key: {} for key in ORDER[2:]}, Path(tmp))
        self.assertEqual([m['inherited_last_valid'] for m in models], [False, True, True])
        self.assertTrue(all(m['joint_model']['fixture_version'] == 1 for m in models))


if __name__ == '__main__':
    unittest.main()
