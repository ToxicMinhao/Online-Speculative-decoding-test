"""Read-only, CPU-only audit of PR75 training, history, work and costs.

Uses only Python's standard library. No production validator, fitter, tensor
loader or model is imported. Large receipts are read one event at a time.
The sole writes are compact audit artifacts beneath --output.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import traceback


ARMS = ("CURRENT", "COMMON_SCORE")
EVENTS = tuple(range(7, 59))
COST_FIELDS = ("training_s", "collection_s", "teacher_preparation_s", "feature_persistence_s",
               "checkpoint_save_s", "export_s", "readout_before_s", "readout_after_s", "fit_s")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Audit:
    def __init__(self, root, output):
        self.root, self.output = Path(root), Path(output)
        self.checks, self.files, self.events, self.histories = [], {}, [], {}
        self.work, self.costs, self.protected = {}, {}, []

    def check(self, name, passed, detail=None):
        self.checks.append(dict(check=name, passed=bool(passed), detail=detail))

    def read(self, path):
        path = Path(path)
        raw = path.read_bytes()
        self.files[str(path)] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        return json.loads(raw)

    def hash_file(self, path, expected=None):
        path = Path(path)
        h = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                h.update(chunk)
                size += len(chunk)
        actual = dict(bytes=size, sha256=h.hexdigest())
        self.files[str(path)] = actual
        if expected is not None:
            self.check("protected/" + str(path), all(actual[k] == expected[k] for k in actual))
        self.protected.append(dict(path=str(path), actual=actual, historical_expected=expected,
                                   historical_identity_checked=expected is not None))
        return actual

    def ledger(self, path, label):
        attempts, completions, failures = {}, set(), []
        duplicates, orphans = [], []
        h = hashlib.sha256()
        size = 0
        with Path(path).open("rb") as stream:
            for raw in stream:
                h.update(raw); size += len(raw)
                row = json.loads(raw)
                operation = row.get("operation")
                if row["state"] == "attempted":
                    if operation in attempts: duplicates.append(operation)
                    attempts[operation] = row
                elif row["state"] == "completed":
                    if operation in completions: duplicates.append(operation)
                    if operation not in attempts: orphans.append(operation)
                    completions.add(operation)
                elif row["state"] == "failed":
                    failures.append(row)
                else:
                    failures.append(dict(unhandled_record=row))
        self.files[str(path)] = dict(bytes=size, sha256=h.hexdigest())
        attempted, completed = Counter(), Counter()
        for operation, row in attempts.items():
            for kind, count in row["counts"].items():
                key = row["phase"] + "." + kind
                attempted[key] += count
                if operation in completions: completed[key] += count
        result = dict(attempted=dict(attempted), completed=dict(completed),
                      unresolved=sorted(set(attempts)-completions), failures=failures,
                      duplicate_operations=duplicates, orphan_completions=orphans)
        self.check(label + "/closed_unique_operations", not result["unresolved"] and not failures and not duplicates and not orphans)
        self.work[label] = result
        return result

    def history(self, plan, arm):
        base = self.root / "arms" / arm
        parent = self.read(plan["parents"][arm]["predictor_publication"])
        final = self.read(base / "events/event_058/PREDICTOR_PUBLICATION.json")
        history = final["history"]
        prefix = "P" if arm == "CURRENT" else "J"
        self.check(arm + "/full_own_E6_and_E58_publications", not parent.get("summary_only") and not final.get("summary_only")
                   and parent["event"] == 6 and final["event"] == 58)
        self.check(arm + "/E7_next_predictor", parent["next_version"] == prefix + "7"
                   and parent["deployed_version"] == prefix + "6")
        buckets = history["buckets"]
        self.check(arm + "/all_cumulative_buckets", [b["transition"] for b in buckets] == ["D0"] + [f"D{i}" for i in range(4, 59)])
        self.check(arm + "/inherited_history_unchanged", buckets[:4] == parent["history"]["buckets"])
        self.check(arm + "/inherited_versions_unchanged", all(history["versions"].get(k) == v for k, v in parent["history"]["versions"].items()))
        self.check(arm + "/historical_scaler_unchanged", history["p0_model"] == parent["history"]["p0_model"])
        self.check(arm + "/all_versions_keep_scaler", all(all(model[k] == history["p0_model"][k] for k in ("mean", "scale", "constant"))
                   for model in history["versions"].values()))
        refreshes = [r for r in history["refreshes"] if r["completed_event"] >= 7]
        self.check(arm + "/one_refresh_per_event", [r["completed_event"] for r in refreshes] == list(EVENTS))
        self.check(arm + "/inherited_refreshes_unchanged", [r for r in history["refreshes"] if r["completed_event"] <= 6] == parent["history"]["refreshes"])
        used, previous, summaries = {}, parent["next_version"], []
        low_history = [row for b in buckets[:4] for row in b["rows"] if row.get("role") == "LOW"]
        for event, bucket, refresh in zip(EVENTS, buckets[4:], refreshes, strict=True):
            expected = prefix + str(event + 1) if refresh["status"] == "fitted" else previous
            self.check(f"{arm}/E{event}/causal_refresh", bucket["predictor_version"] == previous
                       and refresh["previous_version"] == previous and refresh["for_event"] == event + 1
                       and refresh["requested_version"] == prefix + str(event+1) and refresh["version"] == expected
                       and refresh["status"] in ("fitted", "skipped") and refresh["fit"]["status"] == refresh["status"]
                       and refresh["fit_history"] == ["D0"] + [f"D{i}" for i in range(4, event+1)])
            self.check(f"{arm}/E{event}/bucket_digest", digest(bucket) == refresh["bucket_identity"])
            used[event] = previous
            low_constant = None
            if arm == "COMMON_SCORE":
                counts = Counter((r["record_id"], r["anchor"]) for r in low_history)
                blocks = Counter(record for record, anchor in counts)
                prevalence = math.fsum(r["target"] / (len(blocks)*blocks[r["record_id"]]*counts[r["record_id"], r["anchor"]]) for r in low_history)
                low_constant = struct.unpack("f", struct.pack("f", prevalence))[0]
            summaries.append(dict(event=event, used=previous, next_version=expected,
                                  bucket_digest=refresh["bucket_identity"], cohort=bucket["cohort"],
                                  past_low_constant=low_constant, refresh=refresh))
            low_history.extend(r for r in bucket["rows"] if r.get("role") == "LOW")
            previous = expected
        self.check(arm + "/final_next_publication", final["next_version"] == previous == history["version"]
                   and final["deployed_version"] == used[58] and final["refresh"] == refreshes[-1]
                   and history["model"] == history["versions"][previous])
        self.histories[arm] = dict(initial_version=parent["next_version"], final_used=used[58], next_version=previous,
                                   initial_buckets=[b["cohort"] for b in buckets[:4]], events=summaries,
                                   final_rows=sum(len(b["rows"]) for b in buckets),
                                   models={name: digest(model) for name, model in history["versions"].items()})
        return history, used, {r["event"]: r for r in summaries}

    def arm(self, plan, arm, report_events, report_costs):
        base = self.root / "arms" / arm
        status = self.read(base / "STATUS.json")
        resume = self.read(base / "trainer/RESUME_CHECK.json")
        self.check(arm + "/completed_endpoint", (status["status"], status["events_completed"], status["global_step"], status["presentations"]) == ("completed", 58, 7424, 14848))
        self.check(arm + "/native_restoration_receipt", resume["status"] == "passed" and resume["restored_from"] == plan["parents"][arm]["recovery"]
                   and resume["inherited_events"] == 6 and resume["global_step"] == 768 and resume["presentations"] == 1536
                   and not resume["optimizer_reset"] and resume["exact_weights_optimizer_rng_counters_history"]
                   and resume["extra_optimizer_steps"] == 0)
        self.check(arm + "/native_final_state_receipt", status["final_state_check"]["status"] == "passed"
                   and status["final_state_check"]["export_exact"] and status["final_state_check"]["live_scientific_state_exact"])
        history, versions, history_rows = self.history(plan, arm)
        self.check(arm + "/restored_next_version", resume["active_predictor_version"] == versions[7] == resume["e6_next_publication_version"])
        costs = {r["event"]: r for r in status["event_costs"]}
        self.check(arm + "/exact_event_cost_coverage", sorted(costs) == list(EVENTS) and len(status["event_costs"]) == 52)
        ledger = self.ledger(base / "WORK.jsonl", arm)
        expected = dict(adam=6656, presentation=13312, response_forward=13312, response_backward=13312,
                        feedback_generation=6656, teacher_preparation=6656, diagnostic_response_forward=6656)
        for key, count in expected.items():
            self.check(arm + "/ledger/" + key, ledger["completed"].get("production."+key) == count)
        self.check(arm + "/startup_counts", all(ledger["completed"].get("startup."+k) == n for k,n in (("response_forward",2),("response_backward",2),("adam",0))))
        for event in EVENTS:
            tag = f"{arm}/E{event}"
            location = base / "events" / f"event_{event:03d}"
            result = self.read(base / "trainer/events" / f"event_{event:03d}" / "RESULT.json")
            self.check(tag + "/budget", (result["status"], result["passes"], result["response_presentations"], result["optimizer_steps"], result["start_step"], result["end_step"])
                       == ("completed",2,256,128,(event-1)*128,event*128))
            self.check(tag + "/recipe", result["reduction"] == "response_mean" and result["experiment_arm"] == arm
                       and result["predictor_version"] == versions[event] and result["dataset"] == "OpenCodeInstruct")
            prepared = self.read(location / "PREPARED.json")
            features = prepared["features"]
            indices = [r["source_index"] for r in features]
            ids = {r["record_id"] for r in features}
            expected_inputs = self.training_inputs[(event-1)*128:event*128]
            self.check(tag + "/own_original_input_window", indices == list(range((event-1)*128,event*128)) and len(ids)==128
                       and [r["record_id"] for r in features] == [r["request_id"] for r in expected_inputs])
            self.check(tag + "/prepared_feature_binding", ids == {r["record_id"] for r in result["features"]})
            records = result["records"]
            coverage = Counter((r["record_id"], r["pass"]) for r in records)
            self.check(tag + "/two_passes_once_each", coverage == Counter({(rid,p):1 for rid in ids for p in (0,1)}))
            counters = finite = observations = anchor_bindings = rate = 0
            allocation_error = 0.0
            for index, row in enumerate(records):
                stepped = index % 2 == 1
                counters += row["optimizer_stepped"] == stepped and row["optimizer_step_after"] == (event-1)*128+(index+1)//2
                rate += row["learning_rate"] == (3e-4 if stepped else None)
                observation = row["response_observation"]
                observations += observation["record_id"] == row["record_id"]
                anchor_bindings += observation["sampled_anchors"] == row["sampled_anchors"]
                values = [observation["loss"], *observation["sum_metrics"].values(), *observation["continuation_repair"].values()]
                values += [v for pair in observation["ratio_metrics"].values() for v in pair]
                finite += all(math.isfinite(float(v)) for v in values)
                allocation = observation["common_allocation"] if arm == "COMMON_SCORE" else observation["allocation"]
                coefficients = allocation["common"] if arm == "COMMON_SCORE" else allocation["candidate"]
                allocation_error = max(allocation_error, abs(math.fsum(coefficients)-math.fsum(allocation["beta"])))
            for name, count in (("optimizer_windows",counters),("constant_learning_rate",rate),("observation_identity",observations),
                                ("anchors_unmodified",anchor_bindings),("finite_metrics",finite)):
                self.check(tag + "/"+name, count == 256, dict(checked=count,expected=256))
            self.check(tag + "/training_seconds", result["costs"]["training_s"] == sum(r["training_s"] for r in records))
            binding = self.read(location / "diagnostics/BINDINGS.json")
            self.check(tag + "/diagnostic_scope", binding["responses"]==64 and len(binding["features"])==64
                       and len(set(binding["input_indices"]))==64 and set(binding["input_indices"])<=set(indices)
                       and all(b["anchors"]==sorted(set(b["anchors"])) and len(b["anchors"])<=64 for b in binding["features"]))
            bucket = self.read(location / "TRANSITION.json")
            final_bucket = history["buckets"][event-3]
            self.check(tag + "/own_transition_retained_exactly", bucket == final_bucket)
            bound = {(b["record_id"],a) for b in binding["features"] for a in b["anchors"]}
            block_lookup = {(b["record_id"],b["anchor"]):b for b in bucket["paired_blocks"]}
            self.check(tag + "/paired_blocks_cover_bindings", set(block_lookup)==bound and len(block_lookup)==len(bucket["paired_blocks"]))
            good = 0
            occurrences = set()
            for row in bucket["rows"]:
                block=block_lookup[row["source_record_id"],row["anchor"]]
                key=(row["record_id"],row["anchor"],row["position"])
                occurrences.add(key)
                good += (json.loads(row["record_id"]) == [f"D{event}",row["source_record_id"]]
                         and row["source_record_id"] in ids and row["predictor_version"] == versions[event]
                         and row["target"] == int(block["child_L"]>=row["position"])
                         and len(row["features"])==12 and all(math.isfinite(v) for v in row["features"]))
            self.check(tag + "/causal_follower_rows", good==len(bucket["rows"])==len(occurrences))
            if arm == "COMMON_SCORE":
                self.check(tag + "/past_LOW_only_constant", all(row["constant_probability"]==history_rows[event]["past_low_constant"] for row in bucket["rows"]))
                self.check(tag + "/same_event_CURRENT_shadow", all(row["shadow_version"]==self.histories["CURRENT"]["events"][event-7]["used"] for row in bucket["rows"]))
            deployed=self.read(location/f"PREDICTOR_AFTER_{event:03d}.json")
            self.check(tag + "/published_predictor_matches_final_history", digest(deployed)==self.histories[arm]["models"][history_rows[event]["next_version"]])
            c=costs[event]
            computed=dict(arm=arm,event=event,predictor_version=versions[event],presentations=256,optimizer_steps=128,feedback_responses=128,
                          **result["costs"],collection_s=prepared["collection_s"],
                          teacher_preparation_s=sum(r["teacher_preparation_s"] for r in prepared["preparation"]),
                          feature_persistence_s=sum(r["feature_persistence_s"] for r in prepared["preparation"]),
                          readout_before_s=bucket["costs"]["before"]["wall_s"],readout_after_s=bucket["costs"]["after"]["wall_s"],
                          fit_s=history_rows[event]["refresh"]["fit_wall_s"])
            for key in COST_FIELDS:
                reported=float(report_events[arm,event][key])
                self.check(tag+"/reported_cost/"+key, math.isclose(computed[key],reported,rel_tol=1e-12,abs_tol=1e-9))
            for phase in ("before","after"):
                w=bucket["costs"][phase]["work"]
                self.check(tag+"/readout/"+phase,w["response_reads_completed"]==64 and w["draft_forwards_completed"]<=64
                           and w["optimizer_steps"]==w["backwards"]==w["teacher_forwards"]==0)
            computed.update(fitting_rows=sum(b["cohort"]["rows"] for b in history["buckets"][:event-2]),
                            new_follower_rows=len(bucket["rows"]),positive_follower_labels=sum(r["target"] for r in bucket["rows"]),
                            next_predictor=history_rows[event]["next_version"],allocation_mass_max_absolute_error=allocation_error)
            self.events.append(computed)
            del result, prepared, bucket
            if event % 10 == 0 or event == 58: print(f"audited {arm} E{event}",flush=True)
        totals={key:sum(e[key] for e in self.events if e["arm"]==arm) for key in COST_FIELDS}
        self.check(arm+"/reported_cost_totals",totals==report_costs["new_totals"][arm])
        self.costs[arm]=dict(new_totals=totals,worker_wall_s=status["worker_wall_s"],startup=status["startup"],
                            backend_loading_s=status["backend_loading_s"],trainer_loading_s=status["trainer_loading_s"])

    def run(self):
        plan=self.read(self.root/"sealed/PLAN.json")
        self.check("sealed_plan_binding",digest({k:v for k,v in plan.items() if k!="binding"})==plan["binding"])
        run=self.read(self.root/"report/RUN.json")
        costs=self.read(self.root/"report/COSTS.json")
        qualification=self.read(self.root/"QUALIFICATION.json")
        self.check("qualification_CPU_scope",qualification["status"]=="passed" and qualification["optimizer_steps"]==0
                   and qualification["draft_forwards"]==0)
        self.qualification_scope=qualification["scope"]
        self.check("source_execution_identity",run["execution_commit"]==plan["execution_commit"]=="d5f30ef8397ce4a05c03a8c9001977a665ccbde5")
        source=self.read(plan["source_manifest"])
        self.check("source_manifest_identity",source["commit"]==plan["execution_commit"] and source["clean"])
        for row in source["files"]:
            self.hash_file(Path(plan["source_root"]).parent/row["path"],row)
        for parent in plan["parents"].values():
            for key,identity in parent["files"].items():
                path=parent["predictor_publication"] if key=="predictor_publication" else parent[key]
                if key=="export":path=Path(path)/"model.safetensors"
                self.hash_file(path,identity)
        self.hash_file(plan["manifest"],dict(bytes=32309622,
            sha256="df7194e667126f34f8e2ab2f6e22e2e5480cd7921728ceb4f946bd3a0cce6581"))
        for key in ("evaluation_inputs","serving_schedule","discount_model","diagnostic_inputs","warmup_canonicals"):
            self.hash_file(plan[key])
        self.training_inputs = self.read(plan["manifest"])["train_requests"]
        for path in plan["configs"].values():self.hash_file(path)
        expected_exports=self.read(self.root/"evaluation/EXPORTS_UNCHANGED.json")
        for name,path in plan["endpoints"].items():
            self.hash_file(Path(path["checkpoint"])/"model.safetensors",expected_exports[name])
        with (self.root/"report/EVENT_SUMMARY.csv").open() as stream:rows=list(csv.DictReader(stream))
        report_events={(r["arm"],int(r["event"])):r for r in rows}
        self.check("104_report_events",len(rows)==len(report_events)==104)
        for arm in ARMS:self.arm(plan,arm,report_events,costs)
        serving=self.ledger(self.root/"SERVING_WORK.jsonl","serving")
        expected=dict(canonical_generation=1024,scored_generation=15360,warmup_generation=120,activation=60,canonical_activation=1)
        for key,value in expected.items():self.check("serving_work/"+key,serving["completed"].get("production."+key)==value)
        reported=self.read(self.root/"report/WORK_ACCOUNTING.json")
        for arm in (*ARMS,"serving"):
            self.check(arm+"/reported_physical_work",all(self.work[arm][k]==reported["physical"][arm][k] for k in ("attempted","completed")))
        clock=self.read(self.root/"CLOCK.json")
        processes=clock["processes"]
        self.check("closed_native_processes",len(processes)==3 and all(p["ended_epoch"] is not None and p["exit_code"]==0 for p in processes))
        elapsed=max(p["ended_epoch"] for p in processes)-clock["first_model_load_epoch"]
        cards=sum((p["ended_epoch"]-p["started_epoch"])*len(p["physical_gpus"]) for p in processes)
        supervisor=self.read(self.root/"STATUS.json")
        final_clock=supervisor["clock"]
        self.check("operational_caps",elapsed<=plan["limits"]["elapsed_s"] and cards<=plan["limits"]["occupied_card_s"]
                   and final_clock["elapsed_s"]<=plan["limits"]["elapsed_s"]
                   and final_clock["occupied_card_s"]==cards)
        self.check("final_supervisor_completed",supervisor["status"]=="completed")
        self.clock=dict(model_phase_complete_elapsed_s=elapsed,final_supervisor_elapsed_s=final_clock["elapsed_s"],
                        occupied_card_s=cards,report_snapshot=costs["campaign"],
                        final_minus_report_elapsed_s=final_clock["elapsed_s"]-costs["campaign"]["elapsed_s"],limits=plan["limits"])
        resources=[]
        for path in sorted((self.root/"arms").glob("*/ADMISSION_LOAD_*.json"))+sorted((self.root/"arms").glob("*/events/*/ADMISSION_*.json")):
            resources.append(self.read(path))
        path=self.root/"evaluation/BOUNDARIES.jsonl"
        for line in path.read_text().splitlines():resources.append(json.loads(line)["resources"])
        self.check("recorded_storage_admissions",all(r["charged_bytes"]<=plan["limits"]["new_allocated_bytes"] and r["free_bytes"]>=plan["limits"]["reserve_bytes"]+r["remaining_reserved_bytes"] for r in resources))
        self.storage=dict(recorded_boundaries=len(resources),minimum_free_bytes=min(r["free_bytes"] for r in resources),
                          maximum_charged_bytes=max(r["charged_bytes"] for r in resources),scope="Recorded admission points, not continuous filesystem monitoring")
        self.cost_comparison={key:dict(current=self.costs["CURRENT"]["new_totals"][key],common=self.costs["COMMON_SCORE"]["new_totals"][key],
                             difference=self.costs["COMMON_SCORE"]["new_totals"][key]-self.costs["CURRENT"]["new_totals"][key],
                             relative_change_pct=100*(self.costs["COMMON_SCORE"]["new_totals"][key]/self.costs["CURRENT"]["new_totals"][key]-1)) for key in COST_FIELDS}

    def save(self, error=None):
        self.output.mkdir(parents=True,exist_ok=True)
        failures=[r for r in self.checks if not r["passed"]]
        result=dict(status="passed" if not error and not failures else "incomplete" if error else "failed",error=error,
                    checks=self.checks,failures=failures,events=self.events,histories=self.histories,work=self.work,costs=self.costs,
                    cost_comparison=getattr(self,"cost_comparison",None),clock=getattr(self,"clock",None),storage=getattr(self,"storage",None),
                    qualification_scope=getattr(self,"qualification_scope",None),protected=self.protected,
                    limitations=["Native restoration/final tensor equality are retained execution receipts, not independently replayed in this audit.",
                                 "Fresh file hashes check retained artifacts; input files lacking historical hashes receive current identities only.",
                                 "Follower targets checked against retained paired-block child-prefix lengths; raw GPU logits are not regenerated.",
                                 "Source and checkpoint hash checks are CPU reads; no GPU, tensor loading, optimizer updates, fitting or generation.",
                                 "Own-feedback arms differ. Cost comparisons are event-work observations, not matched-batch kernel benchmarks; nested timers must not be summed blindly."])
        (self.output/"RESULT.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        (self.output/"INPUT_IDENTITIES.json").write_text(json.dumps(self.files,indent=2)+"\n")
        print(json.dumps(dict(status=result["status"],checks=len(self.checks),failures=len(failures),events=len(self.events),error=error)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    audit=Audit(args.root,args.output)
    try:
        audit.run()
    except Exception:
        audit.save(traceback.format_exc())
        raise
    audit.save()
    return int(any(not row["passed"] for row in audit.checks))


if __name__=="__main__":
    raise SystemExit(main())
