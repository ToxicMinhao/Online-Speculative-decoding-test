"""CPU checks for causal joint seeds, expanded forecasts and recovery."""

from copy import deepcopy
import json
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

from experiments.adapt_low_continuation_cpu.test_records import block
from experiments.adapt_low_continuation_pilot import history as H, readout as R
from experiments.adapt_online_refresh_pilot.predictor import make_bucket, cohort
from online_feedback.adaptive_continuation import FEATURE_NAMES, FrozenDiscount
from online_feedback.rng import capture_rng


def model(intercept=0.):
    return dict(feature_names=list(FEATURE_NAMES), mean=[0.] * 12, scale=[1.] * 12,
                coefficients=[.02] + [0.] * 11, intercept=intercept, constant=.5)


def seed_bucket(transition):
    return make_bucket(transition, [dict(record_id=f'r{index // 2}', anchor=index // 2,
        position=index % 2 + 3, target=index % 2, role='HIGH' if index % 2 else 'LOW',
        features=[float(index)] + [0.] * 11) for index in range(4)])


def seed_document():
    return dict(stages=[dict(evaluation_transition='D5', fitting_transitions=['D0', 'D4'],
        fitting_rows=8, status='available', fit=dict(status='fitted'), joint_model=model(.3),
        low_constant=0.), dict(evaluation_transition='D6', joint_model=model(99.))])


class JointHistoryTests(TestCase):
    def setUp(self):
        buckets = [seed_bucket('D0'), seed_bucket('D4')]
        self.buckets = buckets
        all_rows = [row for bucket in buckets for row in bucket['rows']]
        self.patches = [patch.object(H, 'SEED_COHORT', cohort(all_rows)),
                        patch.object(H, 'SEED_ROLES', dict(HIGH=4, LOW=4)),
                        patch.object(H, 'load_seed_buckets', return_value=deepcopy(buckets))]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def create(self):
        return H.JointPredictorHistory.import_seed(model(), seed_document(), 'historical', 'shared')

    def test_seed_uses_saved_J5_without_refit_or_future_model(self):
        document = seed_document()
        original = deepcopy(document)
        with patch.object(H, 'fixed_scaler_fit', side_effect=AssertionError('No seed refit')):
            history = H.JointPredictorHistory.import_seed(model(), document, 'historical', 'shared')
        self.assertEqual(history.model, document['stages'][0]['joint_model'])
        self.assertEqual(history.version, 'J5')
        self.assertEqual(history.versions, {'J5': history.model})
        self.assertEqual(history.refreshes, [])
        self.assertEqual(document, original)
        self.assertFalse(history.seed['deployed_during_E4'])
        self.assertEqual(H.JointPredictorHistory.from_dict(history.to_dict()).to_dict(), history.to_dict())

    def test_namespace_is_applied_once(self):
        history = self.create()
        for bucket in history.buckets:
            for row in bucket['rows']:
                self.assertEqual(json.loads(row['record_id']), [bucket['transition'], row['source_record_id']])
                self.assertFalse(row['source_record_id'].startswith('['))

    def test_two_cumulative_refreshes_have_joint_versions_and_preserve_seed(self):
        history = self.create()
        seed = deepcopy(history.buckets)
        for event in (5, 6):
            bucket = make_bucket(f'D{event}', [dict(record_id=f'new{event}', anchor=7,
                position=3, features=[1.] * 12, role='LOW', target=1)], predictor_version=history.version)
            receipt = history.complete_event(event, bucket)
            self.assertEqual(receipt['requested_version'], f'J{event + 1}')
            self.assertEqual(receipt['version'], f'J{event + 1}')
            self.assertEqual(receipt['fit_history'], ['D0', 'D4'] + [f'D{i}' for i in range(5, event + 1)])
            self.assertEqual(history.complete_event(event, bucket), receipt)
        self.assertEqual(history.buckets[:2], seed)
        self.assertEqual(set(history.versions), {'J5', 'J6', 'J7'})
        self.assertEqual(H.JointPredictorHistory.from_dict(history.to_dict()).to_dict(), history.to_dict())
        with self.assertRaises(ValueError):
            history.complete_event(7, make_bucket('D7', [], predictor_version='J7'))

    def test_failed_fit_keeps_last_valid_joint_but_retains_labels(self):
        history = self.create()
        before = deepcopy(history.model)
        bucket = make_bucket('D5', [], predictor_version='J5')
        with patch.object(H, 'fixed_scaler_fit', return_value=(None, dict(status='skipped', wall_s=0.))):
            receipt = history.complete_event(5, bucket)
        self.assertEqual((receipt['requested_version'], history.version), ('J6', 'J5'))
        self.assertEqual(history.model, before)
        self.assertEqual([b['transition'] for b in history.buckets], ['D0', 'D4', 'D5'])
        H.JointPredictorHistory.from_dict(history.to_dict())

    def test_restore_detects_removed_seed_rows_or_wrong_scaler(self):
        state = self.create().to_dict()
        shortened = deepcopy(state)
        shortened['buckets'][0]['rows'].pop()
        with self.assertRaises(ValueError):
            H.JointPredictorHistory.from_dict(shortened)
        changed = deepcopy(state)
        changed['versions']['J5']['scale'][0] = 2
        with self.assertRaises(ValueError):
            H.JointPredictorHistory.from_dict(changed)

    def test_no_future_event_may_precede_event_five(self):
        history = self.create()
        with self.assertRaises(ValueError):
            history.complete_event(6, make_bucket('D6', [], predictor_version='J5'))


class SeedLoaderTests(TestCase):
    def test_reads_only_D_init_and_D4_and_keeps_source_identity(self):
        calls = []
        def load(directory, transition):
            calls.append((str(directory), transition))
            return dict(missing=[], source_paths=[str(directory)], responses=[
                dict(followers=seed_bucket(transition)['rows'])])
        with patch.object(H, '_load_transition', side_effect=load):
            buckets = H.load_seed_buckets('/historical', '/shared')
        self.assertEqual(calls, [('/historical', 'D0'),
                                ('/shared/arms/BOOTSTRAP/events/event_004/diagnostics', 'D4')])
        self.assertEqual(buckets[0]['rows'], seed_bucket('D0')['rows'])


def compact(patterns):
    blocks = [block(pattern) for pattern in patterns]
    receipt = dict(record_id='response', anchors=list(range(10, 10 + len(blocks))), blocks=blocks)
    binding = dict(record_id='response', ordinal=0, source_index=512, anchors=receipt['anchors'])
    return receipt, binding


def forecasts(receipt, binding):
    discounts = {key: FrozenDiscount('ADAPT', model()) for key in ('CONST', 'ADAPT')}
    return R.score_predictions(receipt, binding, discounts, 'J5', shadow_model=model(-1.),
                               shadow_version='P5', low_constant=.3)


class ExpandedReadoutTests(TestCase):
    def test_saved_joint_rows_expand_low_and_keep_target_out(self):
        receipt, binding = compact(['XXCXC', 'CXCXC', 'CCC'])
        rng_before = capture_rng()
        result = forecasts(receipt, binding)
        rng_after = capture_rng()
        self.assertEqual([(r['anchor'], r['position'], r['role']) for r in result['followers']],
                         [(10, 3, 'LOW'), (10, 5, 'LOW'), (11, 5, 'HIGH')])
        self.assertTrue(all('target' not in row for row in result['followers']))
        self.assertEqual(rng_before['python'], rng_after['python'])
        np.testing.assert_array_equal(rng_before['numpy'][1], rng_after['numpy'][1])
        self.assertTrue(torch.equal(rng_before['torch'], rng_after['torch']))
        high = result['followers'][-1]
        expected = float(FrozenDiscount('ADAPT', model(-1.))(torch.tensor([high['features']]))[0])
        self.assertEqual(high['current_probability'], expected)
        self.assertEqual(high['joint_probability'], high['rho_JOINT'])

    def test_join_uses_child_full_prefix_but_keeps_saved_features(self):
        before, binding = compact(['XXCXC', 'CXCXC'])
        after, _ = compact(['CCCXC', 'XCCCC'])
        saved = forecasts(before, binding)
        data = dict(bindings=[binding], before={'response': before}, after={'response': after},
                    forecasts={'response': saved}, predictor_version='J5', costs={})
        with patch.object(R.original, 'load_stage', return_value=data):
            bucket = R.complete_transition('unused', event=5)
        self.assertEqual([row['target'] for row in bucket['rows']], [1, 0, 0])
        self.assertEqual(bucket['rows'][0]['features'], saved['followers'][0]['features'])
        self.assertEqual(bucket['rows'][0]['record_id'], '["D5","response"]')
        self.assertEqual(bucket['paired_blocks'][1]['lost_prefix'], 1)
        self.assertEqual(set(bucket['prospective_metrics']), {'HIGH', 'LOW'})

    def test_empty_response_and_no_error_keep_coverage(self):
        receipt, binding = compact([])
        empty = forecasts(receipt, binding)
        self.assertEqual(empty['followers'], [])
        self.assertEqual(empty['blocks'], [])
        self.assertAlmostEqual(empty['denominator'], 1e-6)
        receipt, binding = compact(['CCC'])
        clean = forecasts(receipt, binding)
        self.assertEqual(clean['followers'], [])
        self.assertEqual(clean['blocks'][0]['role'], 'NO_ERROR')

    def test_read_boundary_uses_shared_native_loop_with_joint_scorer(self):
        with patch.object(R.original, 'read_boundary', return_value={'status': 'completed'}) as call:
            R.read_boundary(None, {}, 'before.json', phase='before', event=5,
                            p0_model=model(), deployed_model=model(), predictor_version='J5',
                            shadow_model=model(-1.), shadow_version='P5', low_constant=.3)
        self.assertIsNotNone(call.call_args.kwargs['score_fn'])
        self.assertEqual(call.call_args.kwargs['predictor_version'], 'J5')

    def test_shadow_version_is_not_inferred_from_joint_fallback_version(self):
        receipt, binding = compact(['CXCXC'])
        result = R.score_predictions(receipt, binding,
            {key: FrozenDiscount('ADAPT', model()) for key in ('CONST', 'ADAPT')},
            'J5', shadow_model=model(-1.), shadow_version='P6', low_constant=.3)
        self.assertEqual((result['predictor_version'], result['shadow_version']), ('J5', 'P6'))


if __name__ == '__main__':
    main()
