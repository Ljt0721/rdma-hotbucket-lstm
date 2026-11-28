# Experiment evidence and retention

This directory contains historical evidence, not a single interchangeable benchmark.
Selected settings, summary tables, no-action controls and audit reports are versioned.
Git attributes disable line-ending conversion for evidence so saved input hashes
remain valid on Windows and Linux.
An audit report records a check performed against the full local data; the report alone
does not let a fresh clone independently repeat that check.

## Canonical batches

| Directory | Meaning | Important boundary |
| --- | --- | --- |
| `paper-baselines-2026-11-08/model-repeated/` | Repeated six-policy simulator comparison | Accounted service time, not remote CRUD makespan |
| `paper-baselines-2026-11-08/vm-repeated/` | Local CRUD plus real remote copies | Not the later fully remote KV path |
| `remote-kv-2026-11-12/paired-v3/` | Remote CRUD correctness and sequential timing | One synthetic workload, no learned controller |
| `remote-kv-2026-11-13/parallel32-read-heavy/` | Bounded cross-node GET batches | Three repeats per policy; five logical services on one VM |
| `remote-kv-2026-11-13/sequential1-read-heavy/` | Serial reference cohort | Not interleaved with the parallel cohort |
| `foundation-screen-2026-11-12/context*/plots-combined/` | Offline forecast accuracy and model-call measurements | Different history cohorts; not KV speedup |
| `shared-rule-2026-11-13/vm-all-models-v2/` | Fifteen frozen predictors plus no action under one controller | One run per method, offline forecasts, noisy Soft-RoCE |

The shared-rule input trace, plan, offered counts and fifteen small forecast exports are
also versioned. They permit replaying the same decisions without downloading or invoking
the foundation models. Frozen forecast timing values are historical measurements, not
live inference during a new VM replay.

## Local-only material

Raw per-run CSVs, RPC and receiver logs, interrupted attempts, training datasets,
foundation-model downloads, exported graphs, binaries and source archives are intentionally
ignored by Git. They have not been deleted or moved. On this machine they remain under
their original `results/`, `data/`, `.cache/` and build directories. Downloaded checkpoints
are not redistributed under the project's license.

For example, a complete audit of the shared-rule batch requires the local `runs/`
subdirectory, not just the versioned `audit.json`:

```powershell
python scripts/analyze_shared_model_kv.py --input-dir results/shared-rule-2026-11-13/vm-all-models-v2
```

Keep old evidence immutable. A new replay must use a new output directory. Back up the
local raw data separately when moving machines; a Git push is not a backup of ignored files.
See `docs/project-state-2026-11-29.md` for the recovery snapshot and continuation plan.
