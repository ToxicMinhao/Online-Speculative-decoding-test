"""CPU admission checks bind own publications, optional endpoints and exact work."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from experiments.ok_coding.storage import identity
from . import prepare as P
from .test_data import Tokenizer, source
from .test_serving import references


def write_export(path, *, hidden=2, values=1.):
    path.mkdir(parents=True, exist_ok=True)
    P.write_json(path / 'config.json', dict(hidden_size=hidden, num_hidden_layers=5, vocab_size=3))
    save_file({'layer.weight': torch.full((hidden, 3), values, dtype=torch.bfloat16)}, path / 'model.safetensors')


class ParentTests(unittest.TestCase):
    def test_parent_uses_next_publication_and_rejects_wrong_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / 'arms/CURRENT'
            export = base / 'trainer/events/event_006/export'
            write_export(export)
            recovery = export.parent / 'training_state.pt'
            recovery.write_bytes(b'retained-state-not-loaded-by-preparation')
            publication = base / 'events/event_006/PREDICTOR_PUBLICATION.json'
            P.write_json(publication, dict(event=6, deployed_version='P6'))
            P.write_json(root / 'sealed/PLAN.json', dict(root=str(root)))
            status = dict(status='completed', events_completed=6, global_step=768, presentations=1536,
                checkpoint=str(export), recovery=str(recovery), history_publication=str(publication),
                final_state_check=dict(status='passed', export_exact=True, live_scientific_state_exact=True,
                    completed_event=6, global_step=768, presentations=1536, experiment_arm='CURRENT'))
            P.write_json(base / 'STATUS.json', status)
            history = SimpleNamespace(version='P7', buckets=[dict(transition='D0', rows=[{}])])
            with patch.object(P.ContinuationHistory, 'from_publication', return_value=history) as imported:
                parent, _, _ = P.inspect_parent(root, 'CURRENT')
                imported.assert_called_once_with(dict(event=6, deployed_version='P6'), 'CURRENT', event=6)
                self.assertEqual(parent['checkpoint_predictor_version'], 'P6')
                self.assertEqual(parent['next_predictor_version'], 'P7')
                self.assertEqual(parent['files']['recovery'], identity(recovery))
                history.version = 'P6'
                with self.assertRaisesRegex(ValueError, 'next-event'):
                    P.inspect_parent(root, 'CURRENT')
                history.version = 'P7'
                status['recovery'] = str(base / 'wrong_state.pt')
                P.write_json(base / 'STATUS.json', status)
                with self.assertRaisesRegex(ValueError, 'own artifacts'):
                    P.inspect_parent(root, 'CURRENT')

    def test_optional_baselines_require_published_weights_and_compatible_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, hidden in [('F', 2), ('OSD', 2), ('AREPO', 4)]:
                write_export(root / name, hidden=hidden)
            inventory = {name: dict(checkpoint=str(root / name), source_report='retained/ENDPOINT_IDENTITIES.json',
                expected_identity=identity(root / name / 'model.safetensors')) for name in ('OSD', 'AREPO')}
            endpoints, available = P.baseline_endpoints(inventory, root / 'F')
            self.assertEqual(set(endpoints), {'F', 'OSD'})
            self.assertEqual(available['AREPO']['status'], 'incompatible')
            changed = deepcopy(inventory)
            changed['OSD']['expected_identity']['sha256'] = '0' * 64
            endpoints, available = P.baseline_endpoints(changed, root / 'F')
            self.assertEqual(set(endpoints), {'F'})
            self.assertIn('published endpoint identity', available['OSD']['reason'])
            changed['OSD'] = dict(status='unavailable', reason='retired', source_report='retained report')
            endpoints, available = P.baseline_endpoints(changed, root / 'F')
            self.assertEqual(available['OSD']['status'], 'unavailable')

    def test_forecast_respects_contingency_and_both_operational_caps(self):
        value = dict(raw_elapsed_hours=20., planning_elapsed_hours=30.,
                     raw_occupied_card_hours=40., planning_occupied_card_hours=60.)
        P.validate_forecast(value)
        with self.assertRaises(RuntimeError):
            P.validate_forecast(dict(value, planning_occupied_card_hours=121.))
        with self.assertRaises(ValueError):
            P.validate_forecast(dict(value, planning_elapsed_hours=19.))


class PreparationTests(unittest.TestCase):
    def test_full_plan_keeps_training_and_seals_all_adapters_without_gpu_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'confirmation'
            common_root, current_root = root / 'common', root / 'current'
            draft = root / 'frozen'
            write_export(draft)
            source_root = root / 'source'
            source_root.mkdir()
            warmups = [dict(request_id=f'w{i}', source_id=f'w{i}', request_index=i,
                prompt_ids=[60000+i], max_new_tokens=2048, stop_token_ids=[151645,151643]) for i in range(2)]
            original = dict(train_requests=[dict(prompt_ids=[50000+i]) for i in range(7424)], warmup_requests=warmups)
            original_copy = deepcopy(original)
            P.write_json(root / 'original.json', original)
            P.write_json(root / 'P0.json', {'historical': 'model'})
            P.write_json(root / 'warmups.json', references(warmups))
            P.write_json(root / 'old-panel.json', {})
            config = root / 'ADAPT.yaml'
            config.write_text('run_id: old\noutput_dir: old\ntraining:\n  max_steps: 7424\n  learning_rate: 0.0003\n')
            parent_plan = dict(root=str(common_root), reference_root=str(current_root), shared_root='shared_E4',
                manifest=str(root / 'original.json'), target='target', draft=str(draft), worker_python='worker',
                training_python='training', serving={'block_size':16}, devices={'A':'GPUA','B':'GPUB'},
                canonical_provenance={}, configs={'ADAPT':str(config)}, original_config=str(config),
                historical_records='historical', discount_model=str(root / 'P0.json'),
                warmup_canonicals=str(root / 'warmups.json'), evaluation_inputs=str(root / 'old-panel.json'))
            parents = {}
            for arm, location in [('CURRENT', current_root), ('COMMON_SCORE', common_root)]:
                parent = dict(plan=str(location / 'sealed/PLAN.json'), recovery_bytes=1000, weight_bytes=100,
                              root=str(location), next_predictor_version='P7' if arm=='CURRENT' else 'J7')
                plan = dict(parent_plan, root=str(location))
                history = SimpleNamespace(p0_model={'historical':'model'})
                parents[arm] = (parent, plan, history)
            files = dict(source_manifest={'commit':'execution', 'clean':True},
                source_receipt={'input_projection_identity':{'bytes':1,'sha256':'projection'}},
                exposure={'fingerprints':{},'coverage':{'scope':'retained'}}, inventory={'paths':[]},
                baseline_inventory={name:dict(status='unavailable',reason='not retained',source_report='published')
                                    for name in ('OSD','AREPO')},
                forecast=dict(raw_elapsed_hours=20.,planning_elapsed_hours=30.,
                              raw_occupied_card_hours=40.,planning_occupied_card_hours=60.))
            paths = {}
            for key, value in files.items():
                path = root / (key + '.json')
                P.write_json(path, value)
                paths[key] = str(path)
            args = SimpleNamespace(output_root=str(output), current_root=str(current_root), common_root=str(common_root),
                source_root=str(source_root), commit='execution', projection='projection',
                recorded_inputs=[str(root / 'old-panel.json')], **paths)
            with patch.object(P, 'inspect_parent', side_effect=lambda path, arm: parents[arm]), \
                 patch.object(P, 'original_inputs', return_value=original), \
                 patch.object(P, 'projected_rows', side_effect=lambda *args: (source(i) for i in range(30000,31025))), \
                 patch.object(P, 'load_tokenizer', return_value=Tokenizer()), \
                 patch.object(P, 'gpu_inventory', return_value={'processes':[]}), \
                 patch.object(P, 'host_memory', return_value={}), \
                 patch.object(P, 'compiler_snapshot', return_value={'allocated_bytes':0}), \
                 patch.object(P, 'boundary', return_value={'admitted':True}):
                plan = P.prepare(args)
                with self.assertRaises(FileExistsError):
                    P.prepare(args)
            self.assertEqual(original, original_copy)
            self.assertEqual(plan['manifest'], str(root / 'original.json'))
            self.assertEqual(plan['events'], list(range(7,59)))
            self.assertEqual(plan['inherited_counters_per_arm'], [768,1536,6])
            self.assertEqual(plan['final_counters_per_arm'], [7424,14848,58])
            self.assertEqual(plan['budgets']['new_adam'], 13312)
            self.assertEqual(plan['budgets']['new_presentations'], 26624)
            self.assertEqual(plan['budgets']['readout_response_forwards_max'], 13312)
            self.assertEqual(plan['budgets']['scored_generations'], 9216)
            self.assertEqual(plan['budgets']['warmup_generations'], 72)
            self.assertEqual(plan['serving_methods'], ['CURRENT','COMMON_SCORE','F'])
            self.assertEqual(len(P.read(plan['serving_schedule'])), 36)
            self.assertEqual(len(P.read(plan['evaluation_inputs'])['evaluation_requests']), 1024)
            self.assertEqual(plan['binding'], P.digest({key:value for key,value in plan.items() if key!='binding'}))
            self.assertEqual(P.read(output / 'PREPARATION.json')['optimizer_steps'], 0)
            self.assertEqual(P.read(output / 'QUALIFICATION.json'), P.read(output / 'PREPARATION.json'))
            self.assertIn('not executed by preparation', P.read(output / 'QUALIFICATION.json')['historical_tensor_restoration'])
            self.assertIn('event_058', plan['endpoints']['COMMON_SCORE']['recovery'])


if __name__ == '__main__':
    unittest.main()
