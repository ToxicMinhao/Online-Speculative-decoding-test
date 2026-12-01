"""CPU integration of sealed E4 preparation and the actual two-phase launcher."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from experiments.adapt_cumulative_pilot import prepare as P, launch as L, analysis, report
from experiments.adapt_online_refresh_pilot import launch as original_launch, predictor as rolling
from experiments.adapt_online_refresh_pilot.readout import choose_inputs
from test_adapt_cumulative_predictor import publication


def preparation_fixture(tmp_path, monkeypatch, publication):
    parent_root = tmp_path/'PR70'
    sealed = parent_root/'sealed'
    shared = parent_root/'arms/BOOTSTRAP'
    state = shared/'trainer/events/event_004/training_state.pt'
    state.parent.mkdir(parents=True)
    state.write_bytes(b'original complete E4 fixture')
    export = state.parent/'export'
    export.mkdir()
    (export/'model.safetensors').write_bytes(b'original E4 export fixture')
    P.write_json(shared/'STATUS.json', dict(status='completed',global_step=512,
        presentations=1024,events_completed=4))
    P.write_json(shared/'events/event_004/PREDICTOR_PUBLICATION.json',publication)
    values = dict(discount_model=publication['history']['p0_model'], diagnostic_inputs=choose_inputs(),
        manifest={'train_requests':[dict(request_index=i,request_id=f'r{i}',prompt_ids=[1]*(i%3+1))
                                    for i in range(896)]},
        evaluation_inputs=dict(evaluation_requests=[dict(request_id=f'e{i}',prompt_ids=[i]) for i in range(128)],
                               warmup_requests=[dict(request_id=f'w{i}',prompt_ids=[i]) for i in range(2)]),
        canonicals={'retained':'evaluation'},warmup_canonicals={'retained':'warmup'})
    parent = dict(root=str(parent_root),binding='original PR70',target='/target',draft='/draft',
        worker_python='/native-python',training_python='/training-python',
        serving={'precision':'bfloat16','concurrency':1},devices={'A':'GPU-A','B':'GPU-B'},
        canonical_provenance={'retained':'PR70'},original_config='/original-config',historical_records='/D0')
    for key,value in values.items():
        path = sealed/(key+'.json')
        P.write_json(path,value)
        parent[key] = str(path)
    config = sealed/'ADAPT.yaml'
    config.write_text(yaml.safe_dump(dict(run_id='original PR70',output_dir='/PR70/trainer',
        horizon=7424,precision='bfloat16',seed=17,accumulation=2)))
    parent['configs'] = {'ADAPT':str(config)}
    P.write_json(sealed/'PLAN.json',parent)
    source_manifest = tmp_path/'SOURCE.json'
    P.write_json(source_manifest,dict(commit='fixture-execution-revision',clean=True))
    args = SimpleNamespace(root=str(tmp_path/'CUMULATIVE'),parent_plan=str(sealed/'PLAN.json'),
        source_manifest=str(source_manifest),commit='fixture-execution-revision')
    monkeypatch.setattr(P,'gpu_inventory',lambda: {'processes':[]})
    monkeypatch.setattr(P,'host_memory',lambda: {'fixture':'CPU only'})
    monkeypatch.setattr(P,'compiler_snapshot',lambda: {'fixture':'no native compilation'})
    monkeypatch.setattr(P,'boundary',lambda plan: {'status':'passed','fixture':'no resource queries'})
    # Building the seed fixture may fit once; importing it during prepare may not.
    monkeypatch.setattr(rolling,'fixed_scaler_fit',lambda *a,**kw: pytest.fail('E4 was refitted'))
    checked = []
    def check_historical(plan,panel):
        assert panel == values['evaluation_inputs']
        assert plan['historical_root'] == str(parent_root)
        assert plan['historical_report'] == str(parent_root/'report')
        assert not (Path(args.root)/'sealed/PLAN.json').exists()
        checked.append(plan['execution_commit'])
        return {'status':'fixture historical rows validated'}
    monkeypatch.setattr(analysis,'load_historical',check_historical)
    return args,parent,values,checked


def test_prepare_imports_e4_then_launches_only_candidate_and_evaluation(tmp_path, monkeypatch, publication):
    before = deepcopy(publication)
    args,parent,values,checked = preparation_fixture(tmp_path,monkeypatch,publication)
    plan = P.prepare(args)
    root = Path(args.root)
    assert checked == [args.commit]
    assert plan['parent_plan'] == args.parent_plan
    assert plan['execution_commit'] == args.commit and plan['base_commit'] == P.BASE_COMMIT
    assert Path(plan['source_root']) == Path(P.__file__).resolve().parents[2]
    assert set(plan['parents']) == {'CUMULATIVE'}
    assert plan['parents']['CUMULATIVE']['recovery'].endswith('BOOTSTRAP/trainer/events/event_004/training_state.pt')
    assert plan['parents']['CUMULATIVE']['export'].endswith('BOOTSTRAP/trainer/events/event_004/export')
    assert plan['manifest'] == parent['manifest']
    for key in ('discount_model','diagnostic_inputs','evaluation_inputs','canonicals','warmup_canonicals'):
        assert Path(plan[key]).read_bytes() == Path(parent[key]).read_bytes()
    assert set(P.read(plan['diagnostic_inputs'])) == {'4','5','6','7'}
    old_config,new_config = [yaml.safe_load(Path(path).read_text())
                             for path in (parent['configs']['ADAPT'],plan['configs']['ADAPT'])]
    for value in (old_config,new_config):
        value.pop('run_id');value.pop('output_dir')
    assert new_config == old_config
    receipt = P.read(root/'PREPARATION.json')
    assert receipt['parent_counters'] == [512,1024,4] and receipt['inherited_predictor'] == 'P5'
    assert receipt['cohort'] == dict(rows=3200,blocks=1350,responses=192)
    assert receipt['e4_refits'] == receipt['optimizer_steps'] == receipt['draft_forwards'] == 0
    assert P.read(plan['parent_predictor_publication']) == before == publication
    storage = plan['storage']
    assert storage['complete_state_copies'] == storage['export_copies'] == 2
    responses = values['manifest']['train_requests']
    windows = [responses[start:start+128] for start in (512,640,768)]
    expected_feature_peak = (max(sum(len(r['prompt_ids'])+2048 for r in window) for window in windows)
        + max(len(r['prompt_ids'])+2049 for window in windows for r in window))*49164
    parent_sizes = plan['parents']['CUMULATIVE']
    assert storage['peak_bytes'] == (2*(parent_sizes['recovery_bytes']+200_000_000)
        + 2*parent_sizes['weight_bytes']+expected_feature_peak+5_000_000_000)
    assert storage['historical_parents_reused_in_place']
    assert plan['budgets'] == dict(physical_events=3,new_feedback=384,new_adam=384,new_presentations=768,
        readout_response_forwards_max=384,scored_generations=384,warmup_generations=12,
        serving_activations=6,qualification_adam=0)

    # Exercise the actual inherited launch loop with inert CPU process handles.
    launched,reports = [],[]
    class Process:
        returncode = 0
        def __init__(self,command,**kwargs):
            self.pid = 1000+len(launched)
            launched.append((command,kwargs))
        def poll(self):
            return 0
    monkeypatch.setattr(original_launch.subprocess,'Popen',Process)
    monkeypatch.setattr(original_launch,'gpu_inventory',lambda: {'processes':[]})
    monkeypatch.setattr(original_launch,'boundary',lambda plan: {'status':'passed'})
    monkeypatch.setattr(original_launch,'clock_status',lambda root: {'elapsed_s':0.,'occupied_card_s':0.})
    monkeypatch.setattr(report,'write_report',lambda plan: reports.append(plan['execution_commit']))
    status = L.run(root/'sealed/PLAN.json')
    assert status['status'] == 'completed'
    assert [row['phase'] for row in status['phases']] == ['training_CUMULATIVE','evaluation']
    assert len(launched) == 2 and reports == [args.commit]
    for index,(command,settings) in enumerate(launched):
        module = 'campaign' if index == 0 else 'serving'
        extra = ['--arm','CUMULATIVE'] if index == 0 else []
        assert command == [plan['training_python'],'-u','-m','experiments.adapt_cumulative_pilot.'+module,
                           '--plan',str(root/'sealed/PLAN.json'),*extra]
        assert settings['cwd'] == plan['source_root'] and settings['start_new_session']
        assert settings['env']['CUDA_VISIBLE_DEVICES'] == ('GPU-B' if index == 0 else '')
        assert settings['env']['PYTHONPATH'].split(':')[0] == plan['source_root']
    assert P.read(root/'CLOCK.json')['processes'][0]['physical_gpus'] == ['GPU-A','GPU-B']
    assert P.read(root/'CLOCK.json')['processes'][1]['physical_gpus'] == ['GPU-A']
    assert not (root/'arms').exists()  # The process fixture launches no model work.


@pytest.mark.parametrize('field,value',[('status','running'),('events_completed',3),
                                       ('global_step',384),('presentations',768)])
def test_prepare_rejects_non_e4_parent_before_sealing(tmp_path, monkeypatch, publication, field, value):
    args,parent,_,checked = preparation_fixture(tmp_path,monkeypatch,publication)
    path = Path(parent['root'])/'arms/BOOTSTRAP/STATUS.json'
    status = P.read(path)
    status[field] = value
    P.write_json(path,status)
    with pytest.raises(ValueError,match='complete retained PR70 shared E4'):
        P.prepare(args)
    assert not checked and not (Path(args.root)/'sealed/PLAN.json').exists()
