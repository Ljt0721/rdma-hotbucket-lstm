# Paired policy experiment: 8 November 2026

## Question and current answer

Does a learned copy decision improve accounted service time relative to simple policies and no
adaptive copying, when all policies receive the same workload?

The calibrated model replay gives Utility-LSTM a small advantage over Recent-window. The three-trace
VM experiment does not. These are development experiments, not evidence of a confirmed full-system
speedup or a win against the original NetKV/KVSwitch systems. No new neural training was performed.

## Implemented comparisons

The command-line harness now compares six policies: `no-action`, `reactive`, `kvswitch`,
`netkv-inspired`, `recent-window`, and `lstm`. The last one uses the existing Utility-LSTM predictions
and guarded-residual policy. Policy definitions and departures from the papers are documented in
[baseline-reproduction.md](baseline-reproduction.md).

The KVSwitch adaptation was corrected to count GET and PUT queries for popularity, consistent with
its Equation (1). NetKV-inspired implements frequency-derived replica counts and deterministic
virtual-key placement. It omits the paper's adaptive balls-and-bins threshold, approximate counters,
DPDK proxy and full write/routing protocol. These are **paper-derived controller adaptations**, not
faithful reproductions of complete published systems.

Both adaptations select a threshold multiplier from `0.5, 1, 2, 4, 8` on the existing 13 validation
traces, using the chronological 70-85% interval. Each payload setting has its own search. Both
selected 8; this boundary optimum is only the best of the tested values. Thresholds were frozen
before the repeated comparison. Validation output, untuned comparisons and failures are retained.

## Setup and data

- Two VMware Ubuntu VMs: `rdma-client` (192.168.64.130) and `rdma-memory` (192.168.64.128).
  Both have an active RXE/Soft-RoCE device. They share the Windows host; there is no physical RNIC.
- Five logical memory-node services run as separate processes on the memory VM, ports 7780-7784.
  The experiment uses `/home/ljt/rdma-paper-baselines-20261108`, not the existing dashboard build.
- Each run starts fresh routing state and receiver processes. Connections are persistent during
  that run; the experiment cleans up only its own server PIDs afterwards. VMs remain running.
- 1,024 generated battlefield entities, 64 buckets, five modeled nodes; the same initial data is
  used for all policies. Each trace supplies 1,000,000 bucket-aggregated GET/PUT operations in
  30-second observation windows. The original production key order and values are not replayed.
  Multiple requests target the representative entity key of a bucket.
- Each run additionally creates 1,000 deterministic entities and deletes 100 of those entities.
  These operations are synthetic and local, not original Twitter CREATE/DELETE operations.
- The data comes from the existing Twitter-derived development corpus. It has already been used
  and inspected during earlier work. The directory name `confirmation-long` does not make it an
  untouched test set. Some legacy manifest split labels are also not a new experimental split.
- Model replay: ten traces, six policies, five measured repetitions plus one discarded warm-up per
  trace/policy: **300 measured runs, including 50 no-action controls**, plus 60 saved warm-ups.
- VM replay: clusters 019, 020 and 022, the same six policies and repetitions: **90 measured runs,
  including 15 no-action controls**, plus 18 saved warm-ups. This is a fixed small subset, not a
  representative sample of every possible workload.
- Policy order is deterministically randomized within each trace/repetition. Requests, predictions,
  thresholds and calibration inputs are frozen and copied into each experiment's `inputs/` folder.

## Calibration and measurement definitions

The Soft-RoCE calibration used 4 KiB, 64 KiB, 256 KiB, 1 MiB and 4 MiB serialized bundles, with three
warm-ups and 15 measured operations per size. For 4 MiB, median RDMA WRITE completion was 438.566 ms.
The fitted median acknowledged-copy model has a 2.679 ms intercept and 123.767 ms/MiB slope.
These are measurements of this virtualized RXE setup, not expected physical RDMA performance.

The model-only batch uses a 4 MiB minimum modeled bucket size. The VM batch instead transfers actual
serialized representative buckets, roughly 8-9 KiB, with no artificial 4 MiB floor. **The two batches
therefore have different payload conditions and must not be pooled or compared as equivalent.**

| Saved field | Meaning | Not a valid interpretation |
|---|---|---|
| `completion_ms` | Sum of modeled per-window service/queue time, copy costs and charged inference overhead; actual acknowledged copy latency substitutes for estimated copy latency in VM mode | Measured end-to-end remote CRUD makespan |
| `policy_decision_ms` | Measured time spent inside all policy decision calls, including counterfactual calculations | Neural forward-pass latency alone |
| `completion_with_decision_ms` | `completion_ms + policy_decision_ms`; primary plotted accounting metric | Full application wall time |
| `rdma_write_ms`, `rdma_end_to_end_ms` | Actual sender WRITE completion and receiver-acknowledged replication times in VM mode | Physical-RNIC latency, or remote GET/PUT latency |
| `crud_actual_ms` | Wall time inside local C++ entity operations and local replica-copy calls | Distributed KV request latency |
| `program_elapsed_ms` | Actual simulator process wall time | Original workload's elapsed production time |
| `harness_wall_ms` | Runner wall time including SSH/server lifecycle and result collection | Service throughput benchmark |

The LSTM path uses a frozen prediction CSV and the existing 0.09815 ms inference charge when a learned
prediction is used. It does **not** execute a neural forward pass on the VM. Policy computation is
measured separately. Node service capacity and queueing still come from the simulator's assumptions;
calibrating replication alone does not validate the service model.

## Results

Values below average repetitions within each trace, then average traces. The metric is accounted
time (`completion_with_decision_ms`), expressed in seconds per trace, not actual program runtime.

| Policy | Model replay, ten traces (s) | VM-copy replay, three traces (s) |
|---|---:|---:|
| No adaptive copying | 35.984 | 22.633 |
| Reactive copying | 32.652 | 24.090 |
| KVSwitch-style | 38.278 | 22.633 |
| NetKV-inspired | 38.358 | 22.633 |
| Recent-window | 28.451 | 22.857 |
| Utility-LSTM | 28.096 | 22.870 |

Model replay: summing accounted time over the ten traces gives Utility-LSTM a **1.248% reduction
relative to Recent-window**. The mean of per-trace percentage reductions is 0.850%; its exploratory
trace-bootstrap 95% interval is **-0.628% to 3.224%**, including zero. The two percentages use different
aggregation rules. The interval is for the mean per-trace percentage, not the weighted reduction.
Repeated deterministic replays are not additional independent workload samples.

VM-copy replay: Utility-LSTM is **0.055% slower than Recent-window** on the summed accounted metric.
Both are around 1% slower than no adaptive copying. The learned and recent-window policies have
the same copy window/bucket schedule in all 15 paired repetitions (destination equality was not
checked by that schedule comparison). They each average seven copies per trace. The tuned
paper-derived policies make no copies on this subset, so their service component matches no-action;
this is not proof that those original systems always choose no action.

All 430 measured VM copies have matching receiver commit records and contiguous per-session sequence
numbers. All replayed local operations completed without a reported CRUD failure. These checks
validate the recorded copy path and local operations, not concurrent remote mutable-KV correctness.

Actual VM process wall times average 95.122 ms for no-action, 137.164 ms for Recent-window and
147.414 ms for Utility-LSTM. They are saved separately and plotted in `measured_runtime.png`.
These short CPU/transfer replays do not wait out the original production observation intervals or
serve requests through a remote-KV API. They must not be interpreted as processing a production
distributed workload in those times. They also do not show a learned-method runtime advantage.

The model replay's earlier 1.761% figure is not the result of this batch. Calibration and accounting
changed; the current result must be reported under its own settings. The negative VM result is kept,
not discarded or used to retune this comparison after the fact.

## What the system still does not measure

The receiver stores real serialized bucket snapshots. However, GET/UPDATE/CREATE/DELETE still execute
in the simulator's local C++ store, not through a complete remote-KV protocol. Later writes are not
coherently propagated to those remote snapshots, and simulated replica expiry is not a verified
remote deletion protocol. Thus this is not yet a correct, fully remote mutable distributed KV store.
The actual small copied snapshots and the modeled request-serving state must not be confused.

This experiment is also not a 100,000-entity scalability test. Entity placement, request identity,
remote consistency, load measurement, connection warm-up and request-path benchmarking still need
work before a full-system claim. Five logical processes on one VM do not establish five-host scaling.

## Saved evidence and checks

Root: `results/paper-baselines-2026-11-08/`.

- `calibration/`: raw transfer samples and fitted models.
- `threshold-validation-model/`, `threshold-validation-vm/`: all 260 validation replays and selected thresholds.
- `model-repeated/`, `vm-repeated/`: canonical repeated batches, immutable inputs, raw `windows.csv`,
  command files, stdout/stderr, VM receiver logs, summary CSVs and audit reports.
- Each canonical batch has a **dedicated `no_action_summary.csv`**. Full unoptimized per-window data
  is under `runs/<trace>/repeat-XX-no-action/windows.csv`; warm-ups are saved separately.
- `plots/plot_data.csv` records exact plotting values; `paired_statistics.json` records exploratory
  statistics. The five PNG plots do not require rerunning experiments.
- `model-replay/` is the retained initial failed path/encoding attempt. `model-replay-v2/` and
  `vm-smoke/` are preliminary untuned checks, not the canonical repeated comparison.
- `source-tuned.tar.gz` preserves the run-time source snapshot. Later audit/plotting changes are
  preserved separately in `analysis-tools-final.tar.gz`; they do not overwrite recorded run inputs.

`audit_paper_baselines.py` verifies the complete paired run grid, immutable input/output checksums,
GET/PUT demand fingerprints, actual local CRUD counts, zero failures, no-action's zero replicas, and
VM sender/receiver copy agreement. Both canonical batches pass.

The deployed Linux binary SHA256, verified on both VMs after the batch, is
`82e371551b98e61a86b5cdd50f2d73b1629fc26ebb18cf10020e8bebfd6ebc28`.
`src/main.cpp`: `340d23feda58b3c179e053de4efd302d7b97a23e106d1b297255be6b17b39ed6`.
`src/policies.cpp`: `eb7b5a2b858e0bb62f9185886c776ec70bbba1bfb0fd89e3bab60490ee16ba03`.
The experiment-owned receiver processes were absent after cleanup; both VMs remained running.

## Reproduce analysis

Run from the repository root:

```powershell
python scripts/audit_paper_baselines.py --input-dir results/paper-baselines-2026-11-08/model-repeated
python scripts/audit_paper_baselines.py --input-dir results/paper-baselines-2026-11-08/vm-repeated
python scripts/plot_paper_baselines.py --input-dir results/paper-baselines-2026-11-08/model-repeated
python scripts/plot_paper_baselines.py --input-dir results/paper-baselines-2026-11-08/vm-repeated
```

## Next experiment

First implement and verify remote GET/PUT and replica consistency, then replay the same original-key
CRUD schedule across policies and measure real end-to-end batch makespan. Separately test measured
payload size, sustained-hotspot duration and controller margin on validation data. Reserve new
uninspected traces before further model selection. Do not describe a wider model search or a new
LSTM training result until those experiments have actually been run.
