"""Rolling retention, original-clock accounting and worker cleanup boundaries."""

import gzip
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.tail_adapt_confirmation import campaign, runtime, storage


def test_work_ledgers_keep_phase_counts_and_failures_separate(tmp_path):
    path = tmp_path/'WORK.jsonl'
    production = runtime.WorkLedger(path)
    qualification = runtime.WorkLedger(path, 'qualification')
    production.call({'adam': 1}, 'actual_update', lambda: None)
    qualification.call({'adam': 1}, 'disposable_update', lambda: None)
    def interrupted():
        raise RuntimeError('unknown completion')
    with pytest.raises(RuntimeError):
        production.call({'feedback_generation': 1}, 'interrupted', interrupted)
    summary = runtime.work_summary(path)
    assert summary['completed'] == {'production.adam': 1, 'qualification.adam': 1}
    assert summary['attempted']['production.feedback_generation'] == 1
    assert len(summary['failures']) == len(summary['unresolved']) == 1


def test_compiler_startup_observation_is_retained_without_double_counting(tmp_path):
    path = tmp_path/'WORK.jsonl'
    qualification = runtime.WorkLedger(path, 'qualification')
    startup = runtime.WorkLedger(path, 'startup')
    qualification.call({'adam': 1, 'presentation': 2}, 'warm_loader', lambda: None)
    startup.append(dict(state='observation', label='loader_compile_startup',
        counts={'response_forward': 2, 'response_backward': 2, 'adam': 0}))
    summary = runtime.work_summary(path)
    assert summary['completed'] == {'qualification.adam': 1, 'qualification.presentation': 2}
    assert summary['attempted'] == summary['completed']
    observed, = summary['separately_observed_work']
    assert observed['phase'] == 'startup'
    assert observed['counts'] == {'response_forward': 2, 'response_backward': 2, 'adam': 0}
    assert not summary['unresolved']


def test_original_clock_charges_two_cards_and_survives_phase_completion(tmp_path, monkeypatch):
    runtime.write_json(tmp_path/'CLOCK.json', dict(first_model_load_epoch=10., processes=[
        dict(started_epoch=20.,ended_epoch=40.,physical_gpus=['A','B']),
        dict(started_epoch=60.,ended_epoch=None,physical_gpus=['A'])]))
    monkeypatch.setattr(runtime.time,'time',lambda:100.)
    assert runtime.clock_status(tmp_path) == dict(elapsed_s=90.,occupied_card_s=80.)


def test_storage_admits_remaining_peak_not_just_current_free_space(tmp_path, monkeypatch):
    plan = dict(root=str(tmp_path), source_root=str(tmp_path/'source'),
        compiler_baseline={'allocated_bytes': 0}, storage={'peak_bytes':73_000_000_000,'external_bytes':1_000_000_000})
    monkeypatch.setattr(runtime,'allocated_bytes',lambda roots:12_000_000_000)
    monkeypatch.setattr(runtime,'compiler_snapshot',lambda:{'allocated_bytes':0})
    monkeypatch.setattr(runtime.shutil,'disk_usage',lambda path:SimpleNamespace(free=459_000_000_000))
    with pytest.raises(RuntimeError,match='storage admission'):
        runtime.boundary(plan)
    monkeypatch.setattr(runtime.shutil,'disk_usage',lambda path:SimpleNamespace(free=460_000_000_000))
    assert runtime.boundary(plan)['remaining_reserved_bytes'] == 60_000_000_000


def test_rolling_retirement_keeps_two_complete_states_and_current_export(tmp_path):
    root=tmp_path/'run'; base=root/'arms/TAIL'
    latest=base/'trainer/training_state.pt'
    latest.parent.mkdir(parents=True)
    trainer=SimpleNamespace(latest=latest)
    markers=[]
    for event in (4,5,6):
        replacement=latest.with_suffix('.pending')
        replacement.write_bytes(bytes([event])*16)
        replacement.replace(latest)
        export=base/'trainer/events'/f'event_{event:03d}'/'export'
        export.mkdir(parents=True)
        (export/'model.safetensors').write_bytes(bytes([event]))
        trainer.events=[None]*event
        trainer.global_step,trainer.presentations=128*event,256*event
        marker=storage.save_boundary(base,trainer,export)
        markers.append(marker)
        storage.retire_window(root,base,event,[],[],[])
    assert not Path(markers[0]['state']).exists()
    assert Path(markers[1]['state']).read_bytes()==bytes([5])*16
    assert Path(markers[2]['state']).read_bytes()==bytes([6])*16
    assert latest.stat().st_ino==Path(markers[2]['state']).stat().st_ino
    assert not (Path(markers[1]['export'])/'model.safetensors').exists()
    assert (Path(markers[2]['export'])/'model.safetensors').exists()


def test_evidence_compression_preserves_bytes_and_resume_result(tmp_path):
    base=tmp_path/'run/arms/TAIL'
    event=base/'events/event_004'
    trainer_event=base/'trainer/events/event_004'
    event.mkdir(parents=True);trainer_event.mkdir(parents=True)
    raw=b'{"utf8":"\xe2\x9c\x93","tokens":[1,2]}\n'
    response=event/'response.json';response.write_bytes(raw)
    result=trainer_event/'RESULT.json';result.write_text('{"status":"completed"}')
    observations=trainer_event/'observations.jsonl';observations.write_bytes(raw)
    native=base/'native/trace.json';native.parent.mkdir();native.write_bytes(raw)
    storage.compress_completed_records(base,4,[{'metadata':{'native_trace_path':str(native)}}])
    for path in (response,observations,native):
        assert not path.exists()
        assert gzip.open(str(path)+'.gz','rb').read()==raw
    assert result.exists() and not Path(str(result)+'.gz').exists()


def test_retirement_cannot_delete_historical_or_symlink_targets(tmp_path):
    root=tmp_path/'run';root.mkdir()
    historical=tmp_path/'historical.pt';historical.write_bytes(b'keep')
    link=root/'link.pt';link.symlink_to(historical)
    for path in (historical,link):
        with pytest.raises(ValueError,match='within this run'):
            storage.retire_files(root,[path],root/'retirement.json','fixture')
    assert historical.read_bytes()==b'keep'


def test_serving_worker_is_closed_even_if_trainer_cleanup_fails(tmp_path, monkeypatch):
    from experiments.tail_adapt_confirmation import training
    root=tmp_path/'run';base=root/'arms/TAIL'
    runtime.write_json(base/'STATUS.json',dict(status='failed',phase='idle_boundary',events_completed=58,
        checkpoint='/current/export',recovery='/complete/state',event_costs=[]))
    runtime.write_json(root/'inputs.json',{'train_requests':[]})
    runtime.write_json(root/'diagnostics.json',{})
    plan=dict(root=str(root),manifest=str(root/'inputs.json'),diagnostic_inputs=str(root/'diagnostics.json'),
        binding='fixture',execution_commit='fixture',parents={'TAIL':{'export':'/original/export'}})
    backend=SimpleNamespace(loading_s=0.,failed=False,generate=lambda *a,**k:None,
        prepare_feedback=lambda *a,**k:None,_call=lambda *a,**k:{},closed=False)
    backend.close=lambda:setattr(backend,'closed',True)
    class Trainer:
        def __init__(self,*args,**kwargs): pass
        def train_event(self,*args,**kwargs): raise AssertionError('No completed event should repeat')
        def verify_boundary(self,path): return {'status':'passed'}
        def close(self): raise RuntimeError('trainer cleanup failure')
    monkeypatch.setattr(training,'WarmConfirmationTrainer',Trainer)
    monkeypatch.setattr(campaign,'create_backend',lambda *a,**k:backend)
    monkeypatch.setattr(campaign,'check_publication',lambda *a,**k:{})
    monkeypatch.setattr(campaign,'pin_retained_graph_runtime',lambda *a,**k:None)
    monkeypatch.setattr(campaign,'boundary',lambda *a,**k:{})
    with pytest.raises(RuntimeError,match='trainer cleanup failure'):
        campaign.run_arm(plan,'TAIL',resume=True)
    assert backend.closed
    assert runtime.read(base/'STATUS.json')['status']=='failed'
