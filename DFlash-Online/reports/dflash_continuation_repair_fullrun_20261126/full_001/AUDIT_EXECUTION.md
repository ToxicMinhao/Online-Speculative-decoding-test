# Audit execution and reporting notes

The completed execution remained immutable. CPU audits ran with CUDA hidden on the host retaining the original raw files, avoiding a redundant multi-gigabyte transfer. Only compact publication artifacts and audit receipts were retrieved. Their identities were checked against a fresh execution-host inventory before publication.

## Commands and pinned inputs

`RUN` denotes the authenticated original run root, `TOOLS` the separately staged audit scripts, and `PYTHON` the pinned experiment Python. `SOURCE_MANIFEST`, `EXTERNAL_STORAGE` and `EXTERNAL_MAP` are authenticated private locators; the map explicitly resolves retained native paths without guessing replacements. Output directories are new and preserve earlier attempts. The complete local invocation records remain with the private audit evidence.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

"$PYTHON" "$TOOLS/postflight_inventory.py" postflight \
  --plan "$RUN/sealed/PLAN.json" \
  --plan-sha256 a3c6e9d6206b751b0d4f8e55526e7abdce4a65a332b1aa030bb33cb2148204a2 \
  --original-clock-epoch 1795738374.2656422 \
  --external-storage "$EXTERNAL_STORAGE" --output "$AUDIT/postflight_001"

"$PYTHON" "$TOOLS/audit_serving_validity.py" \
  --plan "$RUN/sealed/PLAN.json" --raw-root "$RUN" \
  --external-map "$EXTERNAL_MAP" --output "$AUDIT/serving/SERVING_VALIDITY_AUDIT.json"

"$PYTHON" "$TOOLS/audit_statistics_independent.py" \
  --plan "$RUN/sealed/PLAN.json" --raw-root "$RUN" \
  --external-map "$EXTERNAL_MAP" --output "$AUDIT/statistics/STATISTICS_AUDIT.json"

"$PYTHON" "$TOOLS/audit_completed_work.py" --root "$RUN" \
  --source-manifest "$SOURCE_MANIFEST" --external-map "$EXTERNAL_MAP" \
  --tensor-inventory "$AUDIT/postflight_001/FINAL_TENSOR_INVENTORY.json" \
  --postflight "$AUDIT/postflight_001/POSTFLIGHT.json" \
  --zstd "$ZSTD" --output "$AUDIT/work_001"

"$PYTHON" "$TOOLS/extract_recorded_physical_work.py" \
  --root "$RUN" --zstd "$ZSTD" --output "$AUDIT/physical_work_001"
```

The report builder requires separate passed serving, statistics, work, resource and postflight receipts. It authenticates and reads the same 116 compact event archives and final result, then emits public ordinal tables. The final build is `public_002`; `public_001` remains preserved as an intermediate reporting artifact. Rebuilding a CPU report performed no model work and did not change measurements or confidence intervals.

## Report-only corrections and validation

Before live postflight, its expected limit schema was corrected to include the two fields already present in the sealed plan: forecast multiplier 1.25 and fixed allowance 3,600 seconds. All resource limits remain unchanged. **19 postflight CPU tests pass.**

The report adds the native/cache timing decomposition and narrows the module-work wording. Event receipts contain instrumented draft, layer, head and objective-chunk invocations; these may include checkpoint recomputation but do not independently identify compiler invocations, kernel launches or a separate recomputation subtotal. **22 report-builder CPU tests pass.** The independent work reducer's 14 focused tests pass; unchanged serving/statistical auditors retain their 11 and five passing readiness tests.

The serving audit passed 9,639,199 checks; statistical re-reduction passed 128 comparisons; work accounting passed 806,876 checks. The live postflight passed plan, source/protected inputs, retention, process/clock and storage checks. These counts describe different scopes and are not independent experimental samples.

The original failed BASE event-1 packaging receipt and exact-state continuation remain reported. Post-commit packaging failure is distinct from the zero failed model-operation slots. No qualification, event-1 updates, or completed serving slots were repeated during this audit/publication task.

Generated report-file identities remain in `PROVENANCE.json`; audit stubs refer to the exact original audit receipts copied into `audit_details`. The publication manifest additionally binds the final summaries, audit tools and supplements. Private input inventories are retained but never copied into this public package.
