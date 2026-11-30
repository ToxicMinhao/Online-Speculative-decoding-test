"""Fresh input selection without a model, answer selection or changed training order."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.tail_adapt_confirmation import data
from experiments.opencode_native_comparison.data import prepare_input


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return '<user>' + messages[0]['content'] + '</user><assistant>'

    def encode(self, text, **kwargs):
        assert kwargs == dict(add_special_tokens=False)
        return list(text.encode())


def source(index, text=None):
    return dict(pool='train' if index < 30000 else 'evaluation',
        input=text or f'Write function number {index}',
        source_identity=dict(dataset=data.DATASET, revision=data.SOURCE_REVISION,
            split='train', shard='train/00000.parquet', raw_index=index,
            shard_row_index=index))


def prepared(index, text=None):
    return prepare_input(source(index, text), Tokenizer())


def manifest():
    return dict(train_requests=[prepared(1), prepared(2)],
        warmup_requests=[prepared(3), prepared(4)],
        qualification_requests=[prepared(5)], evaluation_requests=[prepared(30000)])


class ConfirmationSelectionTests(unittest.TestCase):
    def test_fixed_rank_is_order_independent_and_preserves_original(self):
        original = manifest()
        before = deepcopy(original)
        rows = [prepared(i) for i in range(30001, 30031)]
        first, receipt = data.choose_evaluation(rows, {}, original, count=8)
        second, _ = data.choose_evaluation(list(reversed(rows)), {}, original, count=8)
        self.assertEqual(first, second)
        self.assertEqual(original, before)
        self.assertEqual(first['warmup_requests'], before['warmup_requests'])
        self.assertNotIn('train_requests', first)
        self.assertEqual(receipt['selection_seed'], 20261128)
        self.assertEqual(receipt['selection_role'], 'tail_adapt_long_confirmation_v1')
        self.assertEqual(receipt['original_training_order_digest'], data.digest(before['train_requests']))
        expected = sorted(rows, key=lambda row: (data.digest(dict(seed=20261128,
            role='tail_adapt_long_confirmation_v1', source_identity=row['source_identity'])),
            data.source_key(row['source_identity'])))[:8]
        self.assertEqual([r['original_index'] for r in first['evaluation_requests']],
                         [r['source_identity']['raw_index'] for r in expected])
        for i, row in enumerate(first['evaluation_requests']):
            self.assertEqual((row['request_index'], row['panel_ordinal']), (i, i))
            self.assertEqual(row['max_new_tokens'], 2048)
            self.assertEqual(row['stop_token_ids'], [151645, 151643])

    def test_all_recorded_roles_and_four_duplicate_keys_are_excluded(self):
        original = manifest()
        rows = [prepared(i) for i in range(30010, 30024)]
        # Different identities can still duplicate old raw text, rendered text or tokens.
        rows[0]['normalized_raw_sha256'] = original['train_requests'][0]['normalized_raw_sha256']
        rows[1]['rendered_prompt_sha256'] = original['warmup_requests'][0]['rendered_prompt_sha256']
        rows[2]['prompt_ids_sha256'] = original['qualification_requests'][0]['prompt_ids_sha256']
        rows[3]['source_identity'] = original['evaluation_requests'][0]['source_identity']
        rows[3]['source_identity_sha256'] = original['evaluation_requests'][0]['source_identity_sha256']
        pr66 = dict(evaluation_requests=[rows[4]])
        pr68 = dict(evaluation_requests=[rows[5]])
        reservation = dict(reserved_requests=[rows[6]])
        old_history = {data.MATCH_FIELDS[1]: [rows[7][data.MATCH_FIELDS[1]]]}
        panel, receipt = data.choose_evaluation(rows, old_history, original,
            recorded_inputs=[pr66, pr68, reservation], count=6)
        self.assertEqual({r['source_identity_sha256'] for r in panel['evaluation_requests']},
                         {r['source_identity_sha256'] for r in rows[8:]})
        self.assertEqual(receipt['exclusion_reasons']['known_project_exposure_or_reservation'], 8)
        self.assertEqual(receipt['additional_input_manifests'], 3)

    def test_cross_reservoir_duplicates_excluded_even_if_train_row_was_never_selected(self):
        rows = [prepared(20, 'same code request'), prepared(30010, 'same code request'),
                prepared(30011), prepared(30012)]
        panel, receipt = data.choose_evaluation(rows, {}, manifest(), count=2)
        self.assertEqual({r['original_index'] for r in panel['evaluation_requests']}, {30011, 30012})
        self.assertEqual(receipt['exclusion_reasons']['duplicate_across_source_pools'], 2)

    def test_within_pool_dedup_is_deterministic(self):
        rows = [prepared(30010, 'same'), prepared(30011, 'same'), prepared(30012)]
        panel, receipt = data.choose_evaluation(rows[::-1], {}, manifest(), count=2)
        self.assertEqual({r['original_index'] for r in panel['evaluation_requests']}, {30010, 30012})
        self.assertEqual(receipt['exclusion_reasons']['duplicate_within_source_pool'], 1)

    def test_answer_payload_is_not_exposure_or_selection_information(self):
        row = prepared(30010)
        history = dict(answer=row['raw_input'], response_ids=row['prompt_ids'])
        panel, _ = data.choose_evaluation([row], {}, manifest(), recorded_inputs=[history], count=1)
        self.assertEqual(panel['evaluation_requests'][0]['original_index'], 30010)

    def test_exhaustion_reports_shortfall_without_replacement(self):
        with self.assertRaisesRegex(ValueError, 'has 1 eligible requests; requires 2'):
            data.choose_evaluation([prepared(30010)], {}, manifest(), count=2)

    def test_manifest_authentication_does_not_rewrite_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'INPUTS.json'
            path.write_text(json.dumps(manifest()))
            before = path.read_bytes()
            with patch.object(data, 'INPUT_IDENTITY', data.identity(path)):
                self.assertEqual(data.original_inputs(path), manifest())
                self.assertEqual(path.read_bytes(), before)
                path.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'differs'):
                    data.original_inputs(path)

    def test_projection_accepts_only_complete_input_only_pinned_reservoirs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'SOURCE.jsonl'
            with path.open('w') as stream:
                for i in range(50000):
                    stream.write(json.dumps(source(i)) + '\n')
            rows = list(data.projected_rows(path, data.identity(path)))
            self.assertEqual(len(rows), 50000)
            self.assertEqual(sum(row['pool'] == 'evaluation' for row in rows), 20000)
            self.assertEqual(rows[30000]['source_identity']['raw_index'], 30000)
            for invalid in [source(50000), source(0) | {'answer': 'unused'},
                            source(30000) | {'pool': 'train'},
                            source(0) | {'source_identity': source(0)['source_identity'] | {'revision': 'moving'}}]:
                path.write_text(json.dumps(invalid) + '\n')
                with self.assertRaisesRegex(ValueError, 'pinned input reservoirs'):
                    list(data.projected_rows(path, data.identity(path)))
            path.write_text(json.dumps(source(0)) + '\n')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                list(data.projected_rows(path, data.identity(path)))


if __name__ == '__main__':
    unittest.main()
