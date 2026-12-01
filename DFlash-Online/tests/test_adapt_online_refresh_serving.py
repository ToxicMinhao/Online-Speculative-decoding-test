"""Native serving validator retained in the exact new two-arm schedule."""
import json
import pytest

from experiments.adapt_online_refresh_pilot import serving
from experiments.adapt_online_refresh_pilot.analysis import summarize_serving
from experiments.repair_conditional_kl_pilot.test_evaluation import Backend, Ledger, inputs


def execute(tmp_path,backend,*,references_mutation=None):
    panel,warmups,refs,warmrefs=inputs()
    if references_mutation is not None:references_mutation(refs)
    # The retained bundles' AR member must not be consulted.
    refs={k:{'AR':None,'F':v} for k,v in refs.items()}
    warmrefs={k:{'AR':None,'F':v} for k,v in warmrefs.items()}
    ledger=Ledger()
    def activate(arm,checkpoint,slot):
        backend.checkpoint=checkpoint
        return backend,{}
    result=serving.execute(dict(execution_commit='fixture',devices={'A':'GPU0'},canonical_provenance={'source':'PR56'}),
        tmp_path/'evaluation',panel,warmups,refs,warmrefs,{'FROZEN':'frozen-event7','ONLINE':'online-event7'},
        activate=activate,boundary=lambda slot:{'quiet':True},ledger=ledger)
    return result,ledger


def test_schedule_has_exact_groups_and_counterbalanced_arm_order():
    panel,*_=inputs(); schedule=serving.schedule(panel)
    assert serving.schedule_summary(schedule)['activations']==12
    assert [r['method'] for r in schedule[:4]]==['FROZEN','ONLINE','ONLINE','FROZEN']
    assert schedule[0]['request_ids']==[r['request_id'] for r in panel[:64]]
    schedule[0]['method']='ONLINE'
    with pytest.raises(ValueError):serving.schedule_summary(schedule)


def test_all_native_records_retained_without_historical_call_gate(tmp_path):
    result,ledger=execute(tmp_path,Backend())
    assert result['completed_valid']==792 and result['invalid']==0 and result['unknown']==0
    assert ledger.counts=={'scored_generation':768,'warmup_generation':24}
    rows=[json.loads(line) for line in (tmp_path/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    result=summarize_serving(rows)
    assert result['totals']['ONLINE']['verification_calls']==0
    assert result['totals']['FROZEN']['output_tokens']==128
    assert result['generation_accounting']['activations']==12
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('transport',[False,True])
def test_failed_or_unknown_raw_work_is_preserved(tmp_path,transport):
    backend=Backend(malformed=not transport,transport_failure=transport)
    with pytest.raises((ValueError,RuntimeError)):execute(tmp_path,backend)
    status=json.loads((tmp_path/'evaluation/STATUS.json').read_text())
    assert status['attempted']==1 and status['unattempted']==791
    assert status['unknown']==int(transport) and status['invalid']==int(not transport)
    if not transport:
        row=json.loads((tmp_path/'evaluation/MEASUREMENTS.jsonl').read_text())
        assert not row['valid_measurement']
        assert len(list((tmp_path/'evaluation/raw').glob('*.json')))==1
    with pytest.raises(FileExistsError):execute(tmp_path,backend)


def test_canonical_change_is_rejected_before_native_generation(tmp_path):
    def changed(refs):next(iter(refs.values()))['response_ids']=[151643]
    with pytest.raises(ValueError,match='reference identity'):
        execute(tmp_path,Backend(),references_mutation=changed)


def test_sigterm_unwinds_status_and_ledger_then_closes_owned_backend(tmp_path,monkeypatch):
    import signal
    from experiments.repair_conditional_kl_pilot import campaign, production
    from experiments.adapt_online_refresh_pilot import runtime
    from experiments.tail_adapt_confirmation.runtime import write_json, work_summary

    panel,warmups,refs,warmrefs=inputs()
    write_json(tmp_path/'inputs.json',dict(evaluation_requests=panel,warmup_requests=warmups))
    write_json(tmp_path/'refs.json',refs);write_json(tmp_path/'warmrefs.json',warmrefs)
    for arm in serving.ARMS:
        checkpoint=tmp_path/arm/'export';checkpoint.mkdir(parents=True)
        (checkpoint/'model.safetensors').write_bytes(b'CPU fixture')
        write_json(tmp_path/'arms'/arm/'STATUS.json',dict(status='completed',events_completed=7,
            global_step=896,presentations=1792,checkpoint=str(checkpoint)))
    class TerminatedBackend(Backend):
        failed=False
        loading_s=0.
        closed=False
        def publish(self,checkpoint):
            self.checkpoint=checkpoint
            return None
        def generate(self,*args,**kwargs):
            signal.raise_signal(signal.SIGTERM)
            raise AssertionError('SIGTERM must unwind generation')
        def _call(self,*args,**kwargs):
            raise AssertionError('No additional receipt RPC after termination')
        def close(self):
            assert signal.getsignal(signal.SIGTERM)==signal.SIG_IGN
            signal.raise_signal(signal.SIGTERM)  # Cleanup survives repeated stop.
            self.closed=True
    backend=TerminatedBackend()
    monkeypatch.setattr(campaign,'create_backend',lambda *a,**k:backend)
    monkeypatch.setattr(production,'quiet_evaluation',lambda *a,**k:{'quiet':True})
    monkeypatch.setattr(runtime,'boundary',lambda *a,**k:{'status':'passed'})
    previous=signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt,match='SIGTERM'):
        serving.run(dict(root=str(tmp_path),evaluation_inputs=str(tmp_path/'inputs.json'),
            canonicals=str(tmp_path/'refs.json'),warmup_canonicals=str(tmp_path/'warmrefs.json'),
            execution_commit='fixture',devices={'A':'GPU0'},canonical_provenance={'source':'PR56'}))
    assert signal.getsignal(signal.SIGTERM)==previous
    assert backend.closed and backend.failed
    status=json.loads((tmp_path/'evaluation/STATUS.json').read_text())
    assert status['status']=='failed' and status['attempted']==1 and status['unknown']==1
    work=work_summary(tmp_path/'SERVING_WORK.jsonl')
    assert work['attempted']['production.warmup_generation']==1
    assert 'production.warmup_generation' not in work['completed']
    assert len(work['failures'])==1
