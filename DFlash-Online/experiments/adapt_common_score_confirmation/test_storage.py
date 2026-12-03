import tempfile
import unittest
from pathlib import Path

from .runtime import read, write_json
from .storage import compact_history, retire_predecessor


class RetentionTests(unittest.TestCase):
    def test_cumulative_rows_verified_before_summary_compaction(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            bucket = dict(transition='D7', rows=[{'target': 1}], paired_blocks=[{'x': 2}],
                          response_readouts=[{'forecast': [3]}], cohort={'responses': 1})
            old = base/'events/event_007/PREDICTOR_PUBLICATION.json'
            new = base/'events/event_009/PREDICTOR_PUBLICATION.json'
            write_json(old, dict(history=dict(buckets=[bucket]), event=7))
            write_json(new, dict(history=dict(buckets=[dict(bucket, rows=[])]), event=9))
            with self.assertRaisesRegex(ValueError, 'preserve all prior'):
                compact_history(base, 9)
            self.assertEqual(read(old)['history']['buckets'][0], bucket)
            write_json(new, dict(history=dict(buckets=[bucket, {'transition':'D8'}]), event=9))
            compact_history(base, 9)
            result = read(old)
            self.assertTrue(result['summary_only'])
            self.assertEqual(result['history']['buckets'][0], dict(transition='D7', rows_count=1,
                paired_blocks_count=1, response_readouts_count=1, cohort={'responses':1}))
            self.assertEqual(read(new)['history']['buckets'][0], bucket)
            compact_history(base, 9)  # Resume does not erase the first receipt.

    def test_external_e6_is_not_retired_and_local_successor_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)/'arms/CURRENT'
            parent = Path(directory)/'external_e6.pt'; parent.write_bytes(b'parent')
            retire_predecessor({'root': directory}, base, {'event':7})
            self.assertTrue(parent.exists())
            old = base/'old.pt'; old.parent.mkdir(parents=True); old.write_bytes(b'old')
            old_export = base/'old_export'; old_export.mkdir()
            (old_export/'model.safetensors').write_bytes(b'old_export')
            write_json(base/'boundaries/event_007.json', dict(state=str(old), export=str(old_export)))
            record = dict(event=8, boundary=dict(state=str(base/'new.pt'), export=str(base/'new_export')))
            with self.assertRaisesRegex(ValueError, 'Current complete'):
                retire_predecessor({'root':directory}, base, record)
            self.assertTrue(old.exists())
            (base/'new.pt').write_bytes(b'new')
            (base/'new_export').mkdir(); (base/'new_export/model.safetensors').write_bytes(b'export')
            retire_predecessor({'root':directory}, base, record)
            self.assertFalse(old.exists())
            self.assertTrue(parent.exists())
            self.assertTrue((base/'new.pt').exists())
