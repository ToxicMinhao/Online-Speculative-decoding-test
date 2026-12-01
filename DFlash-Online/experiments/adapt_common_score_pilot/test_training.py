"""CPU checks for warm restoration, first scheduled probe, and wrapper wiring."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.adapt_common_score_pilot import campaign as C, training as T
from experiments.adapt_online_refresh_pilot import training as original
from experiments.ok_continuation.test_resume import fixture, runtime
from online_feedback.rng import capture_rng, restore_rng


def boundary(arm, count):
    state = fixture('osd_first_error', count)
    contract = {'binding': 'original', 'method': 'ADAPT'}
    for number, event in enumerate(state['events'], 1):
        for row in event['records']:
            row.update(learning_rate=3e-4 if row['optimizer_stepped'] else None, metrics={'loss': 1.})
        if number < 4:
            continue
        event.update(method='ADAPT', dataset='OpenCodeInstruct', experiment_arm='BOOTSTRAP' if number == 4 else arm,
                     predictor_version='P0' if number == 4 else ('J' if arm == 'COMMON_SCORE' else 'P')+str(number),
                     **{original.SCHEMA: contract})
        for row in event['records']:
            row['response_observation'] = dict(record_id=row['record_id'], loss=1.,
                sampled_anchors=deepcopy(row['sampled_anchors']),
                ratio_metrics={'repair_pair_auxiliary': [.1, 1.]}, sum_metrics={},
                continuation_repair={'continuation_active_response': 0.},
                prefix_allocation=dict.fromkeys(('changed_positions', 'changed_blocks', 'weight_moved',
                    'prefix_weight_before', 'prefix_weight_after', 'mass_error_abs_sum', 'delta_numerator',
                    'mass_violations', 'bounds_violations', 'support_violations', 'nonfinite_values'), 0.))
    state.update(algorithm_contract={original.SCHEMA: contract},
                 experiment_arm='BOOTSTRAP' if count == 4 else arm)
    trainer = object.__new__(T.PilotTrainer)
    trainer.__dict__.update(vars(runtime(state)))
    trainer.experiment_arm = arm
    trainer.parent_events = deepcopy(state['events'][:3])
    trainer.inherited_events = deepcopy(state['events'][:4])
    if count > 4:
        trainer.contract[T.SCHEMA] = {'binding': 'new', 'experiment_arm': arm}
        state['algorithm_contract'] = deepcopy(trainer.contract)
        for event in state['events'][4:]:
            event[T.SCHEMA] = deepcopy(trainer.contract[T.SCHEMA])
    return state, trainer


class TrainingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        rng = capture_rng()
        self.addCleanup(lambda: restore_rng(rng))

    def test_own_warm_state_and_rng_are_identical_across_arm_labels(self):
        state, _ = boundary('CURRENT', 4)
        saved = deepcopy(state)
        draws = []
        for arm in (*T.ARMS, *T.ARMS):
            _, trainer = boundary(arm, 4)
            trainer._load_scientific(state)
            original.validate_finite_state(state, trainer)
            self.assertEqual((trainer.global_step, trainer.presentations, len(trainer.events)), (512,1024,4))
            self.assertEqual(trainer.core.accumulation_remainder, 0)
            self.assertEqual(original.native.differences(dict(trainer.bundle.draft_model.state_dict()), state['draft_state_dict']), [])
            self.assertEqual(original.native.differences(trainer.backend.optimizer.state_dict(), state['backend']['optimizer']), [])
            draws.append(torch.rand(3))
            for moments in trainer.backend.optimizer.optimizer.state.values():
                moments['exp_avg'].add_(1.)
            self.assertEqual(original.native.differences(state, saved), [])
        self.assertTrue(torch.equal(*draws))

    def test_final_metadata_accepts_only_own_e5_e6_and_preserved_e4(self):
        for arm in T.ARMS:
            state, trainer = boundary(arm, 6)
            result = trainer._validate_boundary_metadata(state, 6)
            self.assertEqual((result['global_step'], result['presentations']), (768,1536))
            self.assertEqual(trainer.event_numbers(), (5,6))
            for changed in ('experiment_arm', 'global_step'):
                bad = deepcopy(state)
                bad[changed] = 'OTHER' if changed == 'experiment_arm' else 769
                with self.assertRaises(ValueError):
                    trainer._validate_boundary_metadata(bad, 6)
            bad = deepcopy(state); bad['events'][3]['predictor_version'] = 'J5'
            with self.assertRaises(ValueError):
                trainer._validate_boundary_metadata(bad, 6)
            with self.assertRaises(ValueError):
                trainer._validate_boundary_metadata(state, 7)

    def test_contract_pins_horizon_events_and_joint_predictor_seed(self):
        T.write_json(self.root/'parent.json', {'binding':'original'})
        plan = dict(binding='new', parent_plan=str(self.root/'parent.json'))
        for arm in T.ARMS:
            contract = T.experiment_contract(plan, arm)
            self.assertEqual(contract['final_counters'], [768,1536,6])
            self.assertEqual(contract['inherited_horizon'], 7424)
            self.assertEqual(contract['events'], [5,6])
            self.assertEqual(contract['inherited_predictor'], 'J5' if arm == 'COMMON_SCORE' else 'P5')
            self.assertFalse(contract['reset_optimizer']); self.assertFalse(contract['reset_seed'])

    def probe_trainer(self, arm):
        trainer = object.__new__(T.PilotTrainer)
        parameter = torch.nn.Parameter(torch.zeros((2,3), dtype=torch.bfloat16))
        trainer.bundle = SimpleNamespace(draft_model=SimpleNamespace(
            named_parameters=lambda: [('layers.0.self_attn.k_proj.weight', parameter)]))
        trainer.experiment_arm, trainer.global_step = arm, 512
        trainer._active_event = 'disposable_startup'
        trainer.output_root = self.root/arm; trainer.output_root.mkdir()
        trainer.plan = {'root':str(self.root), 'reference_root':str(self.root/'retained')}
        self.patcher = patch('experiments.adapt_common_score_pilot.report.first_update_probe', return_value={'status':'unavailable'})
        self.patcher.start(); self.addCleanup(self.patcher.stop)
        trainer._probe_inputs = [{'record_id':'r1'}, {'record_id':'r2'}]
        trainer.response_records = [{'sampled_anchors':[1]}, {'sampled_anchors':[2]}]
        calls = []
        def ordinary_step():
            calls.append(trainer._active_event)
            with torch.no_grad():
                parameter.add_(.125)
            parameter.grad = None
            return torch.tensor(3.)
        trainer.backend = SimpleNamespace(optimizer=SimpleNamespace(step=ordinary_step))
        trainer._install_first_update_probe()
        return trainer, parameter, calls

    def test_first_probe_excludes_startup_and_later_updates(self):
        trainer, parameter, calls = self.probe_trainer('COMMON_SCORE')
        trainer.backend.optimizer.step()
        self.assertFalse((trainer.output_root/'FIRST_UPDATE_PROBE.pt').exists())
        trainer._active_event = 'event_005'; parameter.grad = torch.full_like(parameter, 2.)
        before = parameter.detach().clone()
        trainer.backend.optimizer.step()
        evidence = torch.load(trainer.output_root/'FIRST_UPDATE_PROBE.pt', weights_only=False)
        self.assertTrue(torch.equal(evidence['gradient'], torch.full_like(parameter, 2.)))
        self.assertTrue(torch.equal(evidence['before'], before))
        self.assertTrue(torch.equal(evidence['after'], parameter))
        self.assertEqual(evidence['observation'], 'response_mean_pre_clip')
        trainer.global_step = 513; parameter.grad = torch.full_like(parameter, 7.)
        trainer.backend.optimizer.step()
        after = torch.load(trainer.output_root/'FIRST_UPDATE_PROBE.pt', weights_only=False)
        self.assertTrue(torch.equal(after['gradient'], evidence['gradient']))
        self.assertEqual(len(calls), 3)

    def test_joint_probe_is_durable_before_comparison(self):
        trainer, parameter, calls = self.probe_trainer('COMMON_SCORE')
        trainer._active_event = 'event_005'; parameter.grad = torch.ones_like(parameter)
        def compare(root):
            self.assertTrue((trainer.output_root/'FIRST_UPDATE_PROBE.pt').is_file())
            self.assertTrue((trainer.output_root/'FIRST_UPDATE_PROBE.json').is_file())
            raise ValueError('fixture mismatch')
        with patch('experiments.adapt_common_score_pilot.report.first_update_probe', side_effect=compare):
            with self.assertRaisesRegex(ValueError, 'fixture mismatch'):
                trainer.backend.optimizer.step()
        self.assertEqual(len(calls), 1)
        self.assertTrue((trainer.output_root/'FIRST_UPDATE_PROBE.pt').is_file())

    def test_campaign_uses_original_choices_and_own_current_shadow(self):
        choices, manifest = {'4':[1], '5':[2], '6':[3], '7':[4]}, {'train_requests':[1,2,3]}
        T.write_json(self.root/'choices.json', choices); T.write_json(self.root/'manifest.json', manifest)
        plan = dict(root=str(self.root), reference_root=str(self.root/'retained'), diagnostic_inputs=str(self.root/'choices.json'),
                    manifest=str(self.root/'manifest.json'))
        T.write_json(self.root/'parent.json', plan); plan['parent_plan'] = str(self.root/'parent.json')
        for event in (5,6):
            T.write_json(self.root/f'retained/arms/CURRENT/events/event_{event:03d}/STATE.json',
                         dict(predictor_model={'event':event}, predictor_version=f'P{event}'))
        captured = []
        def run(plan, arm, *, resume, continuation):
            captured.append((arm, continuation))
            return {'status':'not_executed_fixture'}
        with patch.object(C.native, '_run_arm', side_effect=run):
            for arm in T.ARMS:
                C.run_arm(plan, arm)
        for arm, hooks in captured:
            self.assertEqual(hooks.events, (5,6)); self.assertTrue(hooks.refresh)
            self.assertIs(hooks.trainer, T.PilotTrainer)
            if arm == 'COMMON_SCORE':
                for event in (5,6):
                    kwargs = hooks.before_kwargs(SimpleNamespace(low_constant=lambda:.3), event)
                    self.assertEqual(kwargs, dict(shadow_model={'event':event},
                                                 shadow_version=f'P{event}', low_constant=.3))
                self.assertTrue(callable(hooks.complete_transition))
            else:
                self.assertFalse(hasattr(hooks, 'before_kwargs'))
        T.write_json(self.root/'wrong.json', {'5':[99]}); plan['diagnostic_inputs'] = str(self.root/'wrong.json')
        with patch.object(C.native, '_run_arm', side_effect=AssertionError('must reject before execution')):
            with self.assertRaisesRegex(ValueError, 'selections'):
                C.run_arm(plan, 'COMMON_SCORE')


if __name__ == '__main__':
    unittest.main()
