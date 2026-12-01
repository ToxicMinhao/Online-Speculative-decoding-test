"""Short warm ADAPT forks and completed-boundary recovery; CPU-only fixtures."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from experiments.adapt_online_refresh_pilot import training as T, campaign as C, predictor as P
from experiments.ok_continuation.test_resume import runtime
from online_feedback.rng import capture_rng, restore_rng
from test_full_k_training import own_state
from test_tail_adapt_training import attach_observations
from test_adapt_online_refresh_predictor import fixture, next_bucket


def boundary_fixture(arm='ONLINE', event=7):
    state, _ = own_state('K', event)
    contract = {'binding': 'b' * 64, 'method': 'ADAPT'}
    trainer = SimpleNamespace(experiment_arm=arm, config_text=state['config_text'],
        contract={T.SCHEMA: contract}, parent_events=deepcopy(state['events'][:3]))
    for number, row in enumerate(state['events'][3:], 4):
        # Original PAIR/CONTROL/ADAPT history stays byte-for-byte unchanged.
        attach_observations(row, 'ADAPT', contract)
        row.pop('tail_adapt_warm_confirmation_v1')
        row.update(experiment_arm='BOOTSTRAP' if number == 4 else arm,
            predictor_version='P0' if arm == 'FROZEN' or number == 4 else f'P{number}',
            **{T.SCHEMA: contract})
    state.update(algorithm_contract=trainer.contract,
                 experiment_arm='BOOTSTRAP' if event == 4 else arm)
    return state, trainer


def test_seven_physical_events_and_four_logical_events():
    executions = [(arm, event) for arm in T.ARMS for event in T.arm_events(arm)]
    assert executions == [('BOOTSTRAP', 4), ('FROZEN', 5), ('FROZEN', 6), ('FROZEN', 7),
                          ('ONLINE', 5), ('ONLINE', 6), ('ONLINE', 7)]
    assert len(executions) * 128 == 896
    assert len(executions) * 256 == 1792
    assert T.event_input_slice(4) == slice(384, 512)
    assert T.event_input_slice(7) == slice(768, 896)
    for event in (3, 8, 58, True, 4.):
        with pytest.raises(ValueError):
            T.event_input_slice(event)
    with pytest.raises(ValueError):
        T.arm_events('TAIL')


def test_actual_adapt_history_and_bootstrap_are_identical_in_both_forks():
    state, trainer = boundary_fixture(event=4)
    before = deepcopy(state)
    for arm in ('FROZEN', 'ONLINE'):
        trainer.experiment_arm = arm
        assert T.validate_boundary_metadata(state, trainer, 4)['global_step'] == 512
    assert not T.native.differences(before, state)
    for arm in ('FROZEN', 'ONLINE'):
        state, trainer = boundary_fixture(arm)
        assert T.validate_boundary_metadata(state, trainer, 7)['presentations'] == 1792
        assert all(row['method'] == 'ADAPT' for row in state['events'][3:])
        state['events'][0]['event_id'] = 'rewritten'
        with pytest.raises(ValueError, match='history changed'):
            T.validate_boundary_metadata(state, trainer, 7)


def test_foreign_arm_partial_counters_and_changed_objective_fail():
    for mutate in (lambda s: s.update(experiment_arm='FROZEN'),
                   lambda s: s.update(global_step=895),
                   lambda s: s['events'][5].update(method='ONLINE'),
                   lambda s: s['events'][5].update(event_id='event_007'),
                   lambda s: s['events'][5]['records'][0]['response_observation']['prefix_allocation'].update(mass_violations=1)):
        state, trainer = boundary_fixture()
        mutate(state)
        with pytest.raises(ValueError):
            T.validate_boundary_metadata(state, trainer, 7)


def test_warm_bf16_state_and_rng_load_remain_independent_of_experiment_label():
    rng = capture_rng()
    try:
        state, _ = own_state('K', 4)
        original = deepcopy(state)
        outputs = []
        for arm in ('FROZEN', 'ONLINE'):
            trainer = runtime(state)
            trainer.__class__ = T.WarmRefreshTrainer
            trainer.experiment_arm = arm
            trainer._load_scientific(state)
            T.validate_finite_state(state, trainer)
            assert trainer.global_step == 512 and trainer.presentations == 1024
            outputs.append(torch.rand(5))
            # Mutating the loaded CPU buffers checks alias isolation without
            # invoking Adam or PyTorch's accelerator graph-capture probe.
            for item in trainer.backend.optimizer.optimizer.state.values():
                item['step'].add_(1)
                item['exp_avg'].add_(.1)
            assert all(float(item['step']) == 513 for item in trainer.backend.optimizer.optimizer.state.values())
            assert not T.native.differences(original, state)
        assert torch.equal(*outputs)
    finally:
        restore_rng(rng)


def test_parent_restoration_checks_original_adapt_metadata_and_exact_loaded_state(tmp_path):
    from safetensors.torch import save_file
    rng = capture_rng()
    try:
        source, _ = own_state('K', 3)
        trainer = runtime(source)
        trainer.__class__ = T.WarmRefreshTrainer
        trainer.arm, trainer.experiment_arm = 'ADAPT', 'BOOTSTRAP'
        trainer.cfg = SimpleNamespace(run_id='fixture')
        trainer.strategy = SimpleNamespace(checkpoint_state_filter=lambda state: dict(state))
        trainer.backend.state_dict = lambda: dict(model=trainer.bundle.draft_model.state_dict(),
            optimizer=trainer.backend.optimizer.state_dict())
        trainer.output_root = tmp_path
        trainer.parent_recovery = tmp_path/'parent.pt'
        torch.save(source,trainer.parent_recovery)
        export = tmp_path/'export'
        export.mkdir()
        save_file(source['draft_state_dict'],export/'model.safetensors')
        trainer.plan = {'parents':{'ADAPT':{'export':str(export)}}}
        trainer.parent_config_text = trainer.original_config_text = source['config_text']
        trainer.pilot_contract = source['algorithm_contract']
        trainer.parent_algorithm_contract = {'historical':True}
        trainer.pilot_plan = {'binding':'historical'}
        trainer.completed_event, trainer.predictor_version = 3, 'P0'
        def parent_gate(state, context):
            assert context.arm == 'ADAPT'
            assert context.contract == source['algorithm_contract']
            assert not T.native.differences(source,state)
            return {'status':'passed'}
        with patch.object(T.pilot,'validate_boundary',parent_gate):
            trainer._restore(trainer.parent_recovery)
        receipt = C.read(tmp_path/'RESUME_CHECK.json')
        assert receipt['exact_weights_optimizer_rng_counters_history']
        assert trainer.global_step == 384 and trainer.presentations == 768
        assert trainer.parent_events == source['events']
    finally:
        restore_rng(rng)


def test_reconcile_training_commit_never_replays_adam(tmp_path):
    event_root = tmp_path/'trainer/events/event_005'
    export = event_root/'export'
    export.mkdir(parents=True)
    (export/'model.safetensors').write_bytes(b'fixture')
    record = dict(phase='training', event=5, arm='ONLINE', predictor_version='P5')
    state = dict(global_step=640, presentations=1280, events=[{}]*4+[dict(event_id='event_005')],
                 experiment_arm='ONLINE', predictor_version='P5')
    torch.save(state, tmp_path/'trainer/training_state.pt')
    C.write_json(event_root/'RESULT.json', dict(status='completed', checkpoint_path=str(export)))
    ledger = C.WorkLedger(tmp_path/'WORK.jsonl')
    ledger.reserve_counts({'response_forward':256,'response_backward':256,'presentation':256}, 'event_005')
    for index in range(128):
        operation = ledger.reserve('ADAPT')
        if index != 127:
            ledger.complete(operation)
    recovered = C.reconcile_training_commit(tmp_path, record)
    assert recovered['phase'] == 'trained' and recovered['recovered_committed_training']
    assert Path(recovered['boundary']['state']).stat().st_ino == (tmp_path/'trainer/training_state.pt').stat().st_ino
    assert C.reconcile_training_commit(tmp_path, recovered) == recovered
    work = C.work_summary(tmp_path/'WORK.jsonl')
    assert work['completed']['production.adam'] == 128
    assert work['completed']['production.presentation'] == 256
    assert len(work['reconciled_failures']) == 2 and not work['unresolved']
    (tmp_path/'trainer/training_state.pending.pt').write_bytes(b'uncommitted')
    with pytest.raises(ValueError, match='not committed'):
        C.reconcile_training_commit(tmp_path, dict(record, phase='training'))


def test_atomic_predictor_publication_resume_does_not_refit_or_double_insert(tmp_path):
    model, bucket = fixture()
    history = P.PredictorHistory(model, bucket)
    transition = next_bucket(bucket, 4)
    record = dict(phase='labels_ready', predictor_version='P0')
    path = tmp_path/'PREDICTOR_PUBLICATION.json'
    updated, receipt = C.publish_history(4, record, history, transition, path)
    stale_history = P.PredictorHistory(model, bucket)
    with patch.object(P, 'fixed_scaler_fit', side_effect=AssertionError('duplicate fit')):
        restored, repeated = C.publish_history(4, record, stale_history, transition, path)
    assert repeated == receipt and restored.to_dict() == updated.to_dict()
    assert restored.version == 'P5' and len(restored.refreshes) == 1
    with pytest.raises(ValueError, match='different data'):
        C.publish_history(4, record, stale_history, dict(transition, changed=True), path)


def test_completed_readout_reuse_and_monotonic_phases(tmp_path):
    path = tmp_path/'after.json'
    C.write_json(path, {'status': 'completed', 'draft_forwards': 64})
    assert C.completed_readout(path, lambda: pytest.fail('duplicate forward'))['draft_forwards'] == 64
    record = {'phase': 'trained'}
    C.save_phase(tmp_path/'STATE.json', record, 'labels_ready')
    with pytest.raises(ValueError, match='backwards'):
        C.save_phase(tmp_path/'STATE.json', record, 'trained')
    C.write_json(path, {'status': 'failed'})
    with pytest.raises(ValueError, match='reconciliation'):
        C.completed_readout(path, lambda: None)


class FakeBackend:
    loading_s = 0.
    failed = False
    def __init__(self, root):
        self.root, self.checkpoint_id = Path(root), ''
    def generate(self, prompt_ids, **kw):
        name = kw['session_id'] + '_' + str(kw['request_index'])
        capture = self.root/(name+'.capture.pt')
        capture.parent.mkdir(parents=True, exist_ok=True)
        capture.write_bytes(b'capture')
        return dict(record_id=name, purpose='serving', session_id=kw['session_id'],
            request_index=kw['request_index'], checkpoint_id=self.checkpoint_id,
            prompt_ids=prompt_ids, response_ids=[3, 4], metadata={'capture': {'feature_path': str(capture)}})
    def prepare_feedback(self, response, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'packet')
        terminal = path.with_suffix('.terminal.pt')
        terminal.write_bytes(b'terminal')
        return dict(status='prepared', eligible=True, terminal_feature={'tensor_path':str(terminal)},
                    teacher_preparation_s=0., feature_persistence_s=0.)
    def _call(self, *args):
        return {}
    def close(self):
        pass


class FakeTrainer:
    trained = []
    starts = []
    def __init__(self, plan, arm, output, *, completed_event, predictor_model, predictor_version, **kw):
        self.arm, self.output = arm, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.latest = self.output/'training_state.pt'
        self.events = [{} for _ in range(completed_event)]
        self.global_step, self.presentations = completed_event*128, completed_event*256
        self.predictor_model, self.predictor_version = predictor_model, predictor_version
        self.recipe = SimpleNamespace(passes_per_event=2, max_events=58, responses_per_event=128)
    def train_event(self, event_id, paths, passes=2):
        event = int(event_id[-3:])
        self.trained.append((self.arm,event,self.predictor_version))
        self.events.append({'event_id':event_id})
        self.global_step, self.presentations = event*128,event*256
        export = self.output/'events'/event_id/'export'
        export.mkdir(parents=True)
        (export/'model.safetensors').write_bytes(b'weights')
        torch.save(dict(global_step=self.global_step, presentations=self.presentations,
            events=self.events, experiment_arm=self.arm, predictor_version=self.predictor_version), self.latest)
        result = dict(status='completed', checkpoint_path=str(export), costs={'training_s':0.})
        C.write_json(export.parent/'RESULT.json', result)
        return result
    def replace_predictor(self, model, version):
        self.predictor_model, self.predictor_version = model, version
    def verify_boundary(self, export):
        return dict(status='passed')
    def close(self):
        pass


def mock_campaign(tmp_path, monkeypatch):
    import sys
    from experiments.adapt_online_refresh_pilot import readout
    model, bucket = fixture()
    C.write_json(tmp_path/'p0.json', model)
    C.write_json(tmp_path/'manifest.json', {'train_requests':[
        dict(request_index=i,request_id=f'r{i}',prompt_ids=[1,2]) for i in range(896)]})
    C.write_json(tmp_path/'diagnostic.json', readout.choose_inputs())
    C.write_json(tmp_path/'INITIAL_HISTORY.json', P.PredictorHistory(model,bucket).to_dict())
    plan = dict(root=str(tmp_path), parents={'ADAPT':{'recovery':'retained-state','export':'retained-export'}},
                discount_model=str(tmp_path/'p0.json'), manifest=str(tmp_path/'manifest.json'),
                diagnostic_inputs=str(tmp_path/'diagnostic.json'),binding='fixture',execution_commit='fixture')
    monkeypatch.setitem(sys.modules, 'experiments.adapt_online_refresh_pilot.runtime',
                        SimpleNamespace(boundary=lambda plan: {'status':'passed'}))
    monkeypatch.setattr(C, 'pin_retained_graph_runtime', lambda base: None)
    monkeypatch.setattr(C, 'create_backend', lambda plan, path: FakeBackend(path))
    def activate(backend, path, destination):
        backend.checkpoint_id = str(path)
        return {'status':'published'}
    monkeypatch.setattr(C, 'check_publication', activate)
    monkeypatch.setattr(C, 'WarmRefreshTrainer', FakeTrainer)
    monkeypatch.setattr(C, 'online_record_check', lambda *a, **k: None)
    monkeypatch.setattr(C, 'begin_event_profile', lambda: None)
    monkeypatch.setattr(C, 'finish_event_profile', lambda p: {})
    FakeTrainer.trained, FakeTrainer.starts = [], []
    def startup(trainer, paths, output):
        FakeTrainer.starts.append((trainer.arm,len(trainer.events),len(paths)))
        return {'adam_steps':0}
    monkeypatch.setattr(C, 'discarded_startup', startup)
    def bindings(trainer, features, indices, path, *, event):
        result = {'event':event,'features':[dict(anchors=[3]) for _ in indices]}
        C.write_json(path,result)
        return result
    monkeypatch.setattr(readout, 'seal_bindings', bindings)
    def boundary(trainer, bindings, path, *, phase, event, **kw):
        expected = event-1 if phase == 'before' else event
        assert len(trainer.events) == expected
        assert FakeTrainer.starts[-1][0] == trainer.arm
        result = {'status':'completed','wall_s':0.}
        C.write_json(path,result)
        return result
    monkeypatch.setattr(readout, 'read_boundary', boundary)
    monkeypatch.setattr(readout, 'complete_transition', lambda directory, *, event: next_bucket(bucket,event))
    return plan


def test_seven_event_campaign_uses_shared_state_and_next_event_predictors(tmp_path, monkeypatch):
    plan = mock_campaign(tmp_path,monkeypatch)
    for arm in T.ARMS:
        result = C.run_arm(plan,arm)
        assert result['status'] == 'completed'
        assert result['events_completed'] == (4 if arm == 'BOOTSTRAP' else 7)
    assert FakeTrainer.trained == [('BOOTSTRAP',4,'P0'),('FROZEN',5,'P0'),('FROZEN',6,'P0'),
        ('FROZEN',7,'P0'),('ONLINE',5,'P5'),('ONLINE',6,'P6'),('ONLINE',7,'P7')]
    assert FakeTrainer.starts == [('BOOTSTRAP',3,2),('FROZEN',4,2),('ONLINE',4,2)]
    assert (tmp_path/'arms/BOOTSTRAP/trainer/events/event_004/training_state.pt').exists()
    for arm in ('FROZEN','ONLINE'):
        assert not (tmp_path/f'arms/{arm}/trainer/events/event_005/export/model.safetensors').exists()
        assert not (tmp_path/f'arms/{arm}/trainer/events/event_006/training_state.pt').exists()
        assert (tmp_path/f'arms/{arm}/trainer/events/event_007/training_state.pt').exists()
    assert not list(tmp_path.glob('arms/*/events/*/loop/features/*.pt'))


@pytest.mark.parametrize('phase',['trained','labels_ready','predictor_published','completed'])
def test_completed_boundary_resume_never_retrains_or_doubleinserts(tmp_path,monkeypatch,phase):
    plan = mock_campaign(tmp_path,monkeypatch)
    ordinary = C.save_phase
    failed = False
    def interrupted(path, record, current, **fields):
        nonlocal failed
        ordinary(path,record,current,**fields)
        if current == phase and not failed:
            failed = True
            raise RuntimeError('simulated boundary interruption')
    monkeypatch.setattr(C,'save_phase',interrupted)
    with pytest.raises(RuntimeError,match='simulated'):
        C.run_arm(plan,'BOOTSTRAP')
    monkeypatch.setattr(C,'save_phase',ordinary)
    C.run_arm(plan,'BOOTSTRAP',resume=True)
    assert FakeTrainer.trained == [('BOOTSTRAP',4,'P0')]
    publication = C.read(tmp_path/'arms/BOOTSTRAP/events/event_004/PREDICTOR_PUBLICATION.json')
    assert publication['next_version'] == 'P5'
    assert len(publication['history']['refreshes']) == 1
    assert C.read(tmp_path/'arms/BOOTSTRAP/STATUS.json')['events_completed'] == 4


def test_sigterm_unwinds_owned_separate_session_and_restores_handler(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time
    script = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path
import pytest
from test_adapt_online_refresh_training import mock_campaign, FakeBackend, FakeTrainer
from experiments.adapt_online_refresh_pilot import campaign as C
root = Path(sys.argv[1])
patches = pytest.MonkeyPatch()
plan = mock_campaign(root, patches)
class Backend(FakeBackend):
    def __init__(self, path):
        super().__init__(path)
        self.worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], start_new_session=True)
        (root/'WORKER_PID').write_text(str(self.worker.pid))
    def _call(self, *args):
        raise AssertionError('No extra receipt RPC is allowed after interruption')
    def close(self):
        os.killpg(self.worker.pid, signal.SIGTERM)
        self.worker.wait(timeout=10)
        (root/'BACKEND_CLOSED').write_text(str(self.worker.returncode))
class Trainer(FakeTrainer):
    def close(self):
        assert self.failed
        (root/'TRAINER_CLOSED').write_text('closed after failed interruption')
def startup(*args):
    (root/'READY').write_text('prepared; waiting for supervisor')
    while True:
        time.sleep(.1)
patches.setattr(C, 'create_backend', lambda plan, path: Backend(path))
patches.setattr(C, 'WarmRefreshTrainer', Trainer)
patches.setattr(C, 'discarded_startup', startup)
def prior(signum, frame):
    raise AssertionError('Prior handler must be restored after, not used during, campaign')
signal.signal(signal.SIGTERM, prior)
try:
    C.run_arm(plan, 'BOOTSTRAP')
except C.CampaignInterrupted:
    (root/'HANDLER_RESTORED').write_text(str(signal.getsignal(signal.SIGTERM) is prior))
    assert not FakeTrainer.trained
    raise SystemExit(23)
raise AssertionError('Interrupted campaign must not succeed or retry')
'''
    process = subprocess.Popen([sys.executable, '-c', script, str(tmp_path)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic()+30
        while not (tmp_path/'READY').exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.05)
        assert (tmp_path/'READY').exists(), process.communicate(timeout=5)
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 23, (stdout,stderr)
        assert (tmp_path/'BACKEND_CLOSED').exists() and (tmp_path/'TRAINER_CLOSED').exists()
        assert (tmp_path/'HANDLER_RESTORED').read_text() == 'True'
        status = C.read(tmp_path/'arms/BOOTSTRAP/STATUS.json')
        assert status['status'] == 'failed' and status['interrupted_signal'] == 'SIGTERM'
        assert status['failed_phase'] == 'prepared' and not status['automatic_retry']
        assert C.read(tmp_path/'arms/BOOTSTRAP/events/event_004/STATE.json')['phase'] == 'prepared'
        worker = int((tmp_path/'WORKER_PID').read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(worker,0)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        if (tmp_path/'WORKER_PID').exists():
            try:
                os.killpg(int((tmp_path/'WORKER_PID').read_text()),signal.SIGKILL)
            except ProcessLookupError:
                pass
