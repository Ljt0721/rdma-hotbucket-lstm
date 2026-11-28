# Shared-rule pilot

See [`../../docs/shared-rule-model-comparison-2026-11-13.md`](../../docs/shared-rule-model-comparison-2026-11-13.md).

- `inputs/`: byte-identical synthetic CRUD and the frozen calibration/control plan.
- `forecasts/`: fifteen frozen predictor exports and their separately measured costs.
- `source-v1.tar.gz`: original controller deployment.
- `vm-all-models/`: retained interrupted attempt; a final-reply/disconnect race
  caused a missing receiver log entry. Do not pool its timings with the rerun.
- `source-v2-graceful-close.tar.gz`: sequenced KV protocol-v3 close handshake.
- `analysis-and-runner-v2.tar.gz`: runner and early independent audit snapshot.
- `vm-all-models-v2/`: completed canonical full-grid rerun, including no action;
  16 runs, 210 independently recomputed decisions, 34,412 receiver-matched RPCs.
- `final-source-and-analysis.tar.gz`: final adapters, tests, source, analysis,
  plotting and explanatory record; earlier failed data remain separate.

Prediction is offline and past-only. The actual VM replay does not execute neural
inference. Adding the two measured stage costs produces accounting, not a measured
online end-to-end pipeline. Each method has one randomized-order run on this
single workload; no confidence intervals or universal performance ranking follow.

Independent analysis verifies every rule decision, expiry/write invalidation,
sender/receiver record and graceful-close sequence. It also records no-copy-prefix
timing variation and groups identical per-node RPC workloads to expose noise.
Failed runs, unused copies and unfavorable timings are retained.
