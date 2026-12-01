# Common-score ADAPT pilot

Run only COMMON_SCORE E5/E6 from the retained shared E4 state, then compare with retained CURRENT E6. The common allocator preserves total repair mass while using the same joint continuation score for every repair. All original losses, precision, optimizer, data stream and serving settings remain fixed.

```bash
python -m experiments.adapt_common_score_pilot.run \
  --shared-root /data/sources/minhao/runs/dflash_adapt_online_refresh_20261130/pilot_001 \
  --reference-root /data/sources/minhao/runs/dflash_adapt_low_continuation_gpu_20261201/pilot_001 \
  --output-root /data/sources/minhao/runs/dflash_adapt_common_score_20261201/pilot_001
```

Use `--prepare-only` for CPU admission and the five-view replay. Source identity is read from the staged `SOURCE.json`; prepare records it with the input paths. `--resume` preserves the original clock and completed work; a partial training event still requires explicit reconciliation.

New work is 256 Adam steps, 512 presentations, 256 own-feedback generations, at most256 paired diagnostic response forwards, and 768 scored generations plus24 warmups. Qualified disposable startup is2F/2B/0Adam, separate. Keep CURRENT if observed latency degradation exceeds+0.1%; report confidence intervals independently. No further events or automatic tuning.
