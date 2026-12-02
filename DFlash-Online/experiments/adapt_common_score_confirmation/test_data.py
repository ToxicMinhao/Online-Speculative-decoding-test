"""Input-only selection and exposure exclusions; no model or dataset download."""
from copy import deepcopy
import unittest

from experiments.opencode_native_comparison.contract import digest
from experiments.opencode_native_comparison.data import DATASET, MATCH_FIELDS, prepare_input
from . import data


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return '<user>' + messages[0]['content'] + '</user><assistant>'

    def encode(self, text, **kwargs):
        assert kwargs == dict(add_special_tokens=False)
        return [ord(character) for character in text]


def source(index, text=None):
    return dict(pool='evaluation' if index >= 30000 else 'train',
        input=text if text is not None else f'Implement function {index}',
        source_identity=dict(dataset=DATASET, revision=data.SOURCE_REVISION, split='train',
                             raw_index=index, shard='fixture.parquet', shard_row_index=index))


class PanelTests(unittest.TestCase):
    def test_input_only_ranking_matches_independent_seed_and_preserves_training(self):
        rows = [prepare_input(source(index), Tokenizer()) for index in range(30000, 30010)]
        original = dict(train_requests=[dict(prompt_ids=[1, 2])], warmup_requests=[dict(prompt_ids=[3])])
        untouched = deepcopy(original)
        panel, receipt = data.choose_evaluation(rows, {}, original, count=4)
        independent = sorted(rows, key=lambda row: digest(dict(seed=20261202,
            role='adapt_common_score_confirmation_v1', source_identity=row['source_identity'])))[:4]
        self.assertEqual([row['source_identity'] for row in panel['evaluation_requests']],
                         [row['source_identity'] for row in independent])
        self.assertEqual(original, untouched)
        self.assertFalse(receipt['answers_used'])
        self.assertFalse(receipt['generated_lengths_used'])
        reversed_panel, _ = data.choose_evaluation(rows[::-1], {}, original, count=4)
        self.assertEqual(panel, reversed_panel)
        self.assertEqual(receipt['original_training_order_digest'], digest(original['train_requests']))

    def test_history_source_text_tokens_and_reservoir_duplicates_are_excluded(self):
        raw = [source(index) for index in range(30000, 30012)]
        raw += [source(9, 'cross-reservoir'), source(30012, 'cross-reservoir')]
        raw += [source(30013, 'duplicate'), source(30014, 'duplicate')]
        rows = [prepare_input(row, Tokenizer()) for row in raw]
        history = {name: {rows[number][name]} for number, name in enumerate(MATCH_FIELDS)}
        recorded = dict(evaluation_requests=[rows[4]])
        original = dict(train_requests=[rows[5]], warmup_requests=[])
        panel, receipt = data.choose_evaluation(rows, history, original, recorded_inputs=[recorded], count=6)
        selected = {row['original_index'] for row in panel['evaluation_requests']}
        self.assertTrue(selected.isdisjoint({*range(30000, 30006), 30012, 30014}))
        self.assertTrue(all(30000 <= index < 50000 for index in selected))
        self.assertEqual(receipt['exclusion_reasons']['known_project_exposure_or_reservation'], 6)
        self.assertEqual(receipt['exclusion_reasons']['duplicate_across_source_pools'], 2)
        self.assertEqual(receipt['exclusion_reasons']['duplicate_within_source_pool'], 1)

    def test_preprocessing_reuses_length_filter_without_answers(self):
        original = dict(train_requests=[], warmup_requests=[])
        panel, receipt = data.build_evaluation(
            [source(index) for index in range(30000, 31025)] + [source(31025, 'x' * 2048)],
            Tokenizer(), {}, original)
        self.assertEqual(len(panel['evaluation_requests']), 1024)
        self.assertEqual(receipt['exclusion_reasons']['prompt_exceeds_2048_tokens'], 1)
        self.assertNotIn('answer', panel['evaluation_requests'][0])
        with self.assertRaisesRegex(ValueError, 'eligible requests'):
            data.choose_evaluation([], {}, original)


if __name__ == '__main__':
    unittest.main()
