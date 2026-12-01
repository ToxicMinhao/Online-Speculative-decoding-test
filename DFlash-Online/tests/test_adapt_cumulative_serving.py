"""The new single-arm schedule and its retained-reference identity bridge."""
import json
from pathlib import Path

import pytest

from experiments.adapt_cumulative_pilot import serving, analysis
from experiments.adapt_online_refresh_pilot import serving as prior_serving, analysis as prior_analysis
from experiments.adapt_online_refresh_pilot.report import table
from experiments.repair_conditional_kl_pilot.test_evaluation import Backend, Ledger, inputs
from experiments.tail_adapt_confirmation.runtime import write_json


def execute(root, *, prior=False, malformed=False):
    panel,warmups,refs,warmrefs=inputs()
    module=prior_serving if prior else serving
    backend=Backend(malformed=malformed);ledger=Ledger()
    def activate(method,checkpoint,slot):
        backend.checkpoint=checkpoint
        return backend,{}
    plan=dict(execution_commit=analysis.HISTORICAL_EXECUTION if prior else 'new-fixture',
        devices={'A':'GPU0'},canonical_provenance={'source':'PR56'})
    result=module.execute(plan,root/'evaluation',panel,warmups,refs,warmrefs,
        {arm:arm+'-event7' for arm in module.ARMS},activate=activate,boundary=lambda _:dict(quiet=True),ledger=ledger)
    rows=[json.loads(line) for line in (root/'evaluation/MEASUREMENTS.jsonl').read_text().splitlines()]
    return result,rows,ledger


def historical_fixture(root):
    old=root/'old';old.mkdir();report=old/'report';report.mkdir()
    _,rows,_=execute(old,prior=True)
    summary=prior_analysis.summarize_serving(rows)
    panel,warmups,refs,warmrefs=inputs();ordinals={r['request_id']:i for i,r in enumerate(panel)}
    table(report/'ALL_REPEATS.csv',[dict(request_ordinal=ordinals[r['request_id']],
        **{k:r[k] for k in ('activation','repeat','group','method',*analysis.TIMES[:-1],*analysis.COUNT_FIELDS,
                           'finish_reason','valid_measurement')},
        residual_s=r['request_latency_s']-r['native_generate_s']-r['cache_maintenance_s'])
        for r in rows if r['phase']=='scored'])
    # Deliberately reverse public CSV row order: ordinal, never row number,
    # must recover the true identity from the retained INPUTS record.
    table(report/'PER_REQUEST.csv',[dict(request_ordinal=ordinals[r['request_id']],
        **{a+'_'+k:r[a][k] for a in prior_analysis.ARMS for k in (*analysis.TIMES,*analysis.COUNT_FIELDS,'finish_reason')})
        for r in reversed(summary['paired'])])
    config={'precision':'bfloat16','concurrency':1}
    write_json(report/'SERVING_SUMMARY.json',summary)
    write_json(report/'RUN.json',dict(status='completed',execution_commit=analysis.HISTORICAL_EXECUTION,serving_configuration=config))
    plan=dict(root=str(root),historical_root=str(old),historical_report=str(report),execution_commit='new-fixture',
        serving=config,target='/target',draft='/draft',worker_python='/native-python',devices={'A':'GPU0'},
        canonical_provenance={'source':'PR56'},canonicals=str(root/'refs.json'),warmup_canonicals=str(root/'warmrefs.json'))
    write_json(old/'sealed/PLAN.json',{k:plan[k] for k in ('target','draft','worker_python','serving')})
    write_json(root/'refs.json',refs);write_json(root/'warmrefs.json',warmrefs)
    return plan,dict(evaluation_requests=panel,warmup_requests=warmups)


def test_single_arm_exact_396_valid_native_records_and_no_comparator(tmp_path):
    result,rows,ledger=execute(tmp_path)
    assert result['completed_valid']==396 and result['unknown']==0 and result['invalid']==0
    assert ledger.counts=={'scored_generation':384,'warmup_generation':12}
    assert {r['method'] for r in rows}=={'CUMULATIVE'}
    summary=analysis.summarize_candidate(rows)
    assert summary['generation_accounting']==dict(scored=384,warmups=12,activations=6,completed=396,valid=396)
    panel,*_=inputs();schedule=serving.schedule(panel)
    assert serving.schedule_summary(schedule)['activations']==6
    assert [r['request_ids'] for r in schedule][::2]==[[r['request_id'] for r in panel[:64]]]*3
    schedule[0]['method']='ONLINE'
    with pytest.raises(ValueError):serving.schedule_summary(schedule)


def test_historical_csv_alignment_uses_retained_input_identity_and_common_draws(tmp_path):
    plan,requested=historical_fixture(tmp_path)
    historical=analysis.load_historical(plan,requested)
    new=tmp_path/'new';new.mkdir();_,rows,_=execute(new)
    combined=analysis.compare_historical(analysis.summarize_candidate(rows),historical)
    assert combined['requests']==128 and combined['primary_comparison']=='CUMULATIVE_vs_ONLINE'
    assert set(combined['totals'])=={'CUMULATIVE','ONLINE','FROZEN'}
    assert combined['historical_source']['new_historical_generations']==0
    assert combined['bootstrap']['seed']==20261130 and combined['bootstrap']['shared_across_metrics_and_contrasts']
    assert combined['automatic_adoption_rule'] is None
    for baseline in ('ONLINE','FROZEN'):
        contrast=combined['contrasts']['CUMULATIVE_vs_'+baseline]
        assert contrast['request_latency_s_degradation_pct']['value']==0.
        assert contrast['observed_within_plus_0_1_pct'] and not contrast['latency_bound_established']
        assert contrast['ties']==128
    json.dumps(combined,allow_nan=False)
    requested['evaluation_requests'][0]['prompt_ids']=[999]
    with pytest.raises(ValueError,match='input identities'):analysis.load_historical(plan,requested)


def test_single_arm_retains_invalid_return_and_cannot_relabel_as_historical(tmp_path):
    with pytest.raises(ValueError,match='validity failure'):execute(tmp_path,malformed=True)
    status=json.loads((tmp_path/'evaluation/STATUS.json').read_text())
    assert status['attempted']==1 and status['invalid']==1 and status['unknown']==0
    assert len(list((tmp_path/'evaluation/raw').glob('*.json')))==1
    with pytest.raises(FileExistsError):execute(tmp_path)


def test_candidate_forecast_display_distinguishes_historical_online_and_d_init():
    result=analysis.display_names(dict(ONLINE_over_P0={'log_loss':{'value':1}},
        predictions=[dict(rho_ONLINE=.7)],history=['D0','D4','D5','D6']))
    assert 'CUMULATIVE_over_P0' in result and result['predictions'][0]['rho_CUMULATIVE']==.7
    assert result['history']==['D_init','D4','D5','D6']
