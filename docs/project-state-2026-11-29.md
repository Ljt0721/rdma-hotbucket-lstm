# Project state: 29 November 2026

This is a recovery checkpoint, not a new model-performance result. The latest complete
comparison remains the 13 November experiment. Existing code and evidence were preserved
without rewriting history, dropping failed runs, or tuning against the old test results.

## Code paths

| Path | Entry point | What is real | What is not established |
| --- | --- | --- | --- |
| Local dashboard simulation | `dashboard/server/index.mjs`, `build/hotbucket_sim.exe` | Local entity storage, allocation and simulator execution | Actual distributed request latency |
| Dashboard Real RDMA mode | `hotbucket_rdma_sim` and replica services in `rdma-hotbucket-lab/build-test` | Accepted copies send real bytes over persistent RDMA connections | Remote CRUD and online neural inference |
| Remote KV benchmark | `rdma/rdma_kv_main.cpp`, `src/remote_kv.cpp` | Remote CRUD, snapshots, replica installation, read splitting and invalidation | Independent writers, crash recovery or production allocator performance |
| Shared-rule predictor comparison | `ml/shared_rule_forecasts.py`, `scripts/run_shared_model_kv.py` | Past-only frozen forecasts control actual remote KV copies | Online inference or a statistically stable winner |

Remote KV values are volatile RAM, not durable disk records. The dashboard's HBKV file
is a separate experiment-control persistence layer. Five logical memory services share
one VM, and both VMs share one Windows host. Soft-RoCE validates the software API and
protocol; it is not a physical RNIC throughput measurement.

## Lab startup checked today

Both VM files were started with VMware `vmrun ... start ... nogui`:

- Memory: `C:\Users\csqlj\Documents\Virtual Machines\Ubuntu\Ubuntu.vmx`.
- Compute: `C:\Users\csqlj\Documents\Virtual Machines\RDMAClient\RDMAClient.vmx`.

SSH aliases `rdma-memory` and `rdma-client` resolve to `192.168.64.128` and
`192.168.64.130`. Both returned their expected hostnames and an ACTIVE `rxe_ens37`
device. The dashboard readiness endpoint confirmed both devices and the saved calibration.
Initial SSH attempts timed out while the guests booted; later checks passed without
changing their addresses or network configuration.

The dashboard is served at `http://127.0.0.1:5173`; its API is at
`http://127.0.0.1:8787`. A hidden Node parent runs `dashboard/scripts/dev.mjs`,
which starts both services. Startup logs are in
`results/dashboard/startup-2026-11-29.log` and its `.stderr.log` companion.
VM receivers are started on demand by a run, not left listening after each experiment.

The shared-rule benchmark uses `/home/ljt/rdma-shared-rule-20261113/build/`
on both guests. Its KV executable still has the recorded SHA256:

```text
2bc79233f4e12c996838182dc50de62c2ad10220f195fd11114ac3cd8095b0df
```

This is not the dashboard's older `/home/ljt/rdma-hotbucket-lab/build-test` build.
Do not replace either directory implicitly while starting the other workflow.

## Read the experiments in this order

1. `real-twitter-utility-experiment.md`: the historical 1.761% aggregate simulator
   improvement. Its uncertainty interval includes zero; it is not real KV acceleration.
2. `paper-baseline-experiment-2026-11-08.md`: later calibration/accounting, paper-derived
   controller adaptations, the 1.248% simulator result and the unfavorable VM-copy result.
   These are not complete reproductions of the original published systems.
3. `remote-kv-implementation.md`: actual remote CRUD and the single-coordinator consistency boundary.
4. `parallel-kv-and-lstm-status-2026-11-13.md`: parallel GETs, timing variability,
   and the distinction between the dashboard LSTM and the experimental Utility-LSTM.
5. `foundation-model-screen-2026-11-13.md`: forecast accuracy and inference overhead,
   not an end-to-end ranking.
6. `shared-rule-model-comparison-2026-11-13.md`: the latest complete comparison.
   All 16 rows passed recorded RPC/decision checks. Identical network work still had
   materially different elapsed times. Existing LSTM adapters made no copies; many
   copies from other methods were unused or invalidated by later writes.

## Checkpoints and evidence

The previous local commit was `af98592` on `agent/open-source-survey`; `main` was
left unchanged. New checkpoint work uses `research/rdma-kv-baseline`, retaining the
earlier branch as a historical reference. Runtime/training source and tests are saved
in commit `6e0a4fc`, separately from the documentation and curated experiment evidence.

Before editing, a binary-capable tracked diff and a source/checkpoint archive were
saved under `.runtime/recovery-2026-11-29/`. This local recovery archive is not a
complete backup of datasets or raw experiments. Original result directories remain
in place; no recursive cleanup or history rewriting was performed.

The default topology-transfer checkpoint and small Utility-LSTM checkpoint are
versioned. Foundation weights, full training corpora, raw RPC logs and generated
graphs remain local. `results/README.md` explains exactly which evidence is committed.
Fresh clones need dependencies and appropriate datasets/weights for new training;
the committed summaries alone cannot reproduce every historical audit.

## Checks at this checkpoint

- Windows simulator and both C++ test executables rebuilt successfully.
- Core and remote-KV C++ tests passed.
- All 45 Python tests in `tests/` and `ml/tests/` passed.
- The dashboard production build passed.
- Both VM SSH/RDMA checks and the dashboard RDMA readiness endpoint passed.
- A headed browser rendered the page and selected Real RDMA mode. A short readiness
  run (`26d3cbc3-c79e-40da-948b-588b531b88c8`) completed eight windows and two actual
  replica copies, matched by receiver commit messages. It used the dashboard's older
  replica-only path, not the separate remote-CRUD benchmark. The only observed browser
  error was a missing `favicon.ico`, which did not affect this check.
- All 89 newly staged evidence files were checked against their local byte content;
  Git line-ending conversion is disabled for these experiment directories.

These are readiness/regression checks, not new throughput results. No model was
retrained and no original experiment summary was modified during recovery.

## Next work, before a new model search

1. Stabilize repeated paired no-action/Recent-window runs and measure resource contention.
2. Check frozen model feature/target scaling on development data only. A low output
   cannot be fixed by selecting a favorable threshold on an already inspected test.
3. Model useful replica lifetime: forecast read demand together with write/invalidation
   risk, and include all measured copying and control costs.
4. Connect a small candidate set to an online remote-KV loop. Keep offered demand
   independent of routing, and count unfinished or rejected work.
5. Freeze the design before evaluating new independent traces and larger entity counts.

The current 100,000-entity dashboard mode is not a completed 100,000-entity remote
RDMA stress test. Physical-server scaling and cross-datacenter placement remain future work.
