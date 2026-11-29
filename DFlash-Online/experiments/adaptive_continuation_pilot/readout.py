"""One fixed diagnostic schedule and optimizer-free native endpoint readouts."""

import argparse
import json
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch

from experiments.continuation_value_diagnostic.native import ReadOnlyEndpoint
from experiments.ok_coding.storage import identity
from online_feedback.rng import preserve_rng
from online_feedback.storage import write_json


ENDPOINTS = ("parent", "TAIL", "CONST", "ADAPT")
DIAGNOSTIC_SEED = 20261128


def seal_diagnostic_bindings(trainer, features, path):
    """Draw at most64 native anchors once, without advancing training RNG."""
    path = Path(path)
    if path.exists():
        raise FileExistsError("Diagnostic schedule already sealed: " + str(path))
    if len(features) != 128 or len({row["record_id"] for row in features}) != 128:
        raise ValueError("The common diagnostic pool requires128 distinct responses")
    started = time.perf_counter()
    device = next(trainer.bundle.draft_model.parameters()).device
    bindings = []
    with preserve_rng(), torch.no_grad():
        random.seed(DIAGNOSTIC_SEED)
        np.random.seed(DIAGNOSTIC_SEED)
        torch.manual_seed(DIAGNOSTIC_SEED)
        for ordinal, feature in enumerate(features):
            if identity(feature["path"]) != feature["identity"]:
                raise ValueError("Prepared feature changed before diagnostic selection")
            raw = torch.load(feature["path"], map_location="cpu", weights_only=True)
            if str(raw["record_id"]) != str(feature["record_id"]):
                raise ValueError("Diagnostic feature has a different response identity")
            tensors = trainer._batch(raw).tensors
            loss_mask = tensors["loss_mask"]
            seq_len = tensors["input_ids"].shape[-1]
            available = int(((loss_mask[:, :-1] > .5) & (loss_mask[:, 1:] > .5)).sum())
            chosen = []
            if available:
                anchors, keep = trainer._original_sampler(
                    seq_len, loss_mask.to(device), device,
                    max_valid_anchors=min(64, available))
                chosen = anchors[keep].cpu().tolist()
            if chosen != sorted(set(chosen)) or len(chosen) != min(64, available):
                raise ValueError("Native sampler changed diagnostic anchor coverage")
            bindings.append(dict(ordinal=ordinal, record_id=str(feature["record_id"]),
                feature_path=str(feature["path"]), feature_identity=feature["identity"],
                anchors=chosen, available_valid_anchors=available, physical_shard=ordinal % 2))
    result = dict(schema="adaptive_continuation_diagnostic_bindings_v1", status="sealed",
        seed=DIAGNOSTIC_SEED, selection="original native sampler, at most64 anchors per response",
        features=bindings, responses=len(bindings), blocks=sum(len(row["anchors"]) for row in bindings),
        maximum_response_forwards=4 * sum(bool(row["anchors"]) for row in bindings),
        training_rng_preserved=True, draft_forwards=0, head_projections=0, backwards=0,
        optimizer_steps=0, wall_s=time.perf_counter() - started)
    write_json(path, result)
    return result


def selected_bindings(plan, shard):
    sealed = json.loads(Path(plan["diagnostic_bindings"]).read_text())
    rows = sealed["features"]
    if (sealed["status"] != "sealed" or sealed["seed"] != DIAGNOSTIC_SEED
            or len(rows) != 128 or {row["ordinal"] for row in rows} != set(range(128))
            or len({row["record_id"] for row in rows}) != 128
            or any(row["physical_shard"] != row["ordinal"] % 2
                   or row["anchors"] != sorted(set(row["anchors"]))
                   or len(row["anchors"]) > 64 for row in rows)):
        raise ValueError("Diagnostic schedule differs from its sealed cohort or geometry")
    return sorted((row for row in rows if row["physical_shard"] == shard),
                  key=lambda row: row["ordinal"])


def endpoint_export(plan, endpoint):
    if endpoint == "parent":
        return plan["parent_export"], plan["parent_export_identity"]
    status = json.loads((Path(plan["root"]) / "arms" / endpoint / "STATUS.json").read_text())
    if (status["status"] != "completed" or status["global_step"] != 384
            or status["presentations"] != 768 or status["completed_event"] != 3):
        raise ValueError("Final readout requires the completed event3 endpoint")
    return status["checkpoint"], status["checkpoint_identity"]


def validate_receipt(receipt, binding, endpoint):
    n = len(binding["anchors"])
    expected_work = dict(response_reads_attempted=1, response_reads_completed=1,
        draft_forwards_attempted=int(n > 0), draft_forwards_completed=int(n > 0),
        head_calls_attempted=(n + 7) // 8, head_calls_completed=(n + 7) // 8,
        blocks_completed=n, backwards=0, optimizer_steps=0, teacher_forwards=0,
        feedback_generations=0, serving_generations=0)
    if (receipt["status"] != "passed" or receipt["endpoint"] != endpoint
            or receipt["record_id"] != binding["record_id"]
            or receipt["anchors"] != binding["anchors"]
            or receipt["feature_identity"] != binding["feature_identity"]
            or len(receipt["blocks"]) != n or receipt["work"] != expected_work
            or receipt["rng_before"] != receipt["rng_after"]
            or not all(receipt[key] for key in ("parameters_unchanged", "gradients_unchanged",
                                                "runtime_restored", "rng_preserved"))):
        raise ValueError("Native readout changed bindings, work, or read-only state")


@torch.no_grad()
def score_parent_receipt(receipt, binding, discounts, *, device="cpu"):
    """Reuse compact margins for frozen forecasts and response-wide allocation."""
    from online_feedback.adaptive_continuation import adaptive_scores_from_margins
    from online_feedback.continuation_repair import high_pool_coefficients
    from online_feedback.kplus import group_terms, redistribute_response

    started = time.perf_counter()
    blocks = receipt["blocks"]
    if not blocks:
        return dict(record_id=receipt["record_id"], response_ordinal=binding["ordinal"],
                    blocks=[], followers=[], allocations={}, denominator=1e-6,
                    draft_forwards=0, head_projections=0, wall_s=time.perf_counter() - started)
    labels = torch.tensor([block["labels"] for block in blocks], device=device)
    proposals = torch.tensor([block["proposals"] for block in blocks], device=device)
    valid = torch.tensor([block["valid"] for block in blocks], dtype=torch.bool, device=device)
    margins = torch.zeros_like(labels, dtype=torch.float32)
    for i, block in enumerate(blocks):
        for position in block["positions"]:
            margins[i, position["position"]] = position["margin"]
    scored = {mode: adaptive_scores_from_margins(margins, proposals == labels, valid, discount)
              for mode, discount in discounts.items()}
    common = scored["ADAPT"]
    slots = torch.arange(16, device=device)
    first = torch.where(valid & (proposals != labels), slots, 16).amin(-1)
    selection = valid & (slots <= first.unsqueeze(-1))
    weights = torch.exp(-((slots - 1).clamp_min(0).float()) / 7).expand_as(margins) * valid
    zeros = torch.zeros_like(margins)
    # Preserve the qualified eight-block chunk then complete-response reduction.
    pieces = [group_terms(zeros[start:start + 8], proposals[start:start + 8], labels[start:start + 8],
                          weights[start:start + 8], selection[start:start + 8])
              for start in range(0, len(blocks), 8)]
    terms = tuple(sum((part[index] for part in pieces[1:]), pieces[0][index]) for index in range(6))
    selected_weight = sum((weights[start:start + 8] * selection[start:start + 8]).sum()
                          for start in range(0, len(blocks), 8))
    _, native = redistribute_response(margins.new_zeros(()), selected_weight, terms)
    repairs = first < 16
    block_beta = weights.gather(-1, first.clamp_max(15).unsqueeze(-1)).squeeze(-1)
    beta = block_beta[repairs]
    high = common["high"][repairs]
    score_sets = dict(TAIL=common["old_score"],
                      CONST=scored["CONST"]["score"], ADAPT=common["score"])
    denominator = selected_weight + 1e-6
    allocations = {}
    for mode, scores in score_sets.items():
        repair_scores = scores[repairs]
        moments = []
        for start in range(0, len(blocks), 8):
            part = slice(start, start + 8)
            keep = repairs[part]
            moments.append((block_beta[part][keep] * common["high"][part][keep] * scores[part][keep]).sum())
        weighted_score = sum(moments[1:], moments[0])
        coefficients, ordinary, diagnostics = high_pool_coefficients(
            beta, high, repair_scores, native, weighted_score)
        allocations[mode] = dict(coefficients=coefficients.cpu().tolist(),
            effective_coefficients=(coefficients / denominator).cpu().tolist(),
            native_coefficients=ordinary.cpu().tolist(),
            diagnostics={key: value.item() if isinstance(value, torch.Tensor) else value
                         for key, value in diagnostics.items()})
    block_rows = []
    for i, (anchor, block) in enumerate(zip(binding["anchors"], blocks, strict=True)):
        block_rows.append(dict(anchor=anchor,
            **{key: block["roles"][key] for key in ("L", "e", "K", "m")},
            high=bool(common["high"][i]), low=bool(common["low"][i]),
            scores={mode: float(values[i]) for mode, values in score_sets.items()},
            shared_score=float(common["shared_score"][i])))
    followers = []
    for i, j in common["eligible"].nonzero().cpu().tolist():
        followers.append(dict(anchor=binding["anchors"][i], position=j,
            features=common["features"][i, j].cpu().tolist(),
            rho_CONST=float(scored["CONST"]["discounts"][i, j]),
            rho_ADAPT=float(common["discounts"][i, j])))
    return dict(record_id=receipt["record_id"], response_ordinal=binding["ordinal"],
        blocks=block_rows, followers=followers, allocations=allocations,
        repair_anchors=[anchor for anchor, selected in zip(binding["anchors"], repairs.cpu().tolist()) if selected],
        denominator=float(denominator), native_high_mass=float(native["kplus_W2"] * native["kplus_coefficient2"]),
        arithmetic="CPU FP32 scoring from saved native margins; eight-block moments then response pooling",
        scope="Fixed at most64-anchor diagnostic pool, not the up-to512-anchor training pool",
        draft_forwards=0, head_projections=0, wall_s=time.perf_counter() - started)


def run_readout(plan, endpoint, shard):
    """Read one disjoint half-cohort, with no training optimizer or extra probe."""
    if endpoint not in ENDPOINTS or shard not in (0, 1):
        raise ValueError("Unknown diagnostic endpoint or physical shard")
    physical_gpu = plan["devices"][("A", "B")[shard]]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_gpu):
        raise ValueError("Readout process is not bound to its designated physical GPU")
    bindings = selected_bindings(plan, shard)
    root = Path(plan["root"]) / "readouts" / endpoint
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / f"STATUS_gpu{shard}.json"
    if status_path.exists():
        raise FileExistsError("Preserve the previous diagnostic attempt: " + str(status_path))
    status = dict(status="running", endpoint=endpoint, shard=shard,
        execution_commit=plan["execution_commit"], physical_gpu=physical_gpu,
        planned_response_reads=len(bindings), completed_response_reads=0,
        planned_response_forwards=sum(bool(row["anchors"]) for row in bindings),
        completed_ordinals=[], start_epoch=time.time(), additional_qualification_forwards=0)
    write_json(status_path, status)
    adapter = None
    closure_error = None
    try:
        export, export_identity = endpoint_export(plan, endpoint)
        discounts = None
        if endpoint == "parent":
            from online_feedback.adaptive_continuation import FrozenDiscount
            discount_model = json.loads(Path(plan["discount_model"]).read_text())
            discounts = {mode: FrozenDiscount(mode, discount_model) for mode in ("CONST", "ADAPT")}
        adapter = ReadOnlyEndpoint.load(plan["configs"]["TAIL"], export, export_identity,
                                       endpoint=endpoint, allowed_endpoints=ENDPOINTS)
        write_json(root / f"LOADING_gpu{shard}.json", adapter.loading)
        for binding in bindings:
            if identity(binding["feature_path"]) != binding["feature_identity"]:
                raise ValueError("Diagnostic input feature changed after schedule sealing")
            receipt = adapter.read_response(binding, root / f'{binding["ordinal"]:03d}.json')
            validate_receipt(receipt, binding, endpoint)
            if discounts is not None:
                scoring = score_parent_receipt(receipt, binding, discounts)
                write_json(root / f'SCORING_{binding["ordinal"]:03d}.json', scoring)
                status["parent_scoring_s"] = status.get("parent_scoring_s", 0.0) + scoring["wall_s"]
            status["completed_ordinals"].append(binding["ordinal"])
            status["completed_response_reads"] += 1
            status["work"] = dict(adapter.work)
            write_json(status_path, status)
        status["status"] = "completed"
    except BaseException as error:
        status.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        original_failure = status["status"] == "failed"
        if adapter is not None:
            status["work"] = dict(adapter.work)
            try:
                closed = adapter.close()
            except BaseException as error:
                closure_error = error
                closed = dict(status="failed", endpoint=endpoint, work=status["work"], error=repr(error))
                status.update(status="failed", closure_error=repr(error))
            write_json(root / f"ENDPOINT_STATE_gpu{shard}.json", closed)
        work = status.get("work", {})
        status.update(end_epoch=time.time(),
            unattempted_response_reads=len(bindings) - work.get("response_reads_attempted", 0),
            unattempted_response_forwards=status["planned_response_forwards"]
                - work.get("draft_forwards_attempted", 0))
        status["elapsed_s"] = status["end_epoch"] - status["start_epoch"]
        write_json(status_path, status)
        if closure_error is not None and not original_failure:
            raise closure_error
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--endpoint", choices=ENDPOINTS, required=True)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    run_readout(json.loads(args.plan.read_text()), args.endpoint, args.shard)


if __name__ == "__main__":
    main()
