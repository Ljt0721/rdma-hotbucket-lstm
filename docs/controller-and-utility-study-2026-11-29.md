# Controller correctness, granularity and useful-read decisions

This round follows the training/runtime audit. It keeps model quality, decision
quality, in-memory component cost and actual Soft-RoCE replay time separate.
No result here establishes global SOTA or a production-cluster improvement.

## Implementation changes

1. The shared-model runner now passes the frozen bucket count to both server and
   client. Previously, services silently defaulted to 16 buckets. Historical
   16-bucket experiments are unaffected; larger layouts would have been invalid.
2. An opt-in `--route-aware-load 1` fixes expired-replica load accounting. Reads
   previously served by an expired replica return to their home in the next-window
   counterfactual. Live replicas retain their observed routing split. The default
   legacy rule is preserved for ablation; the independent Python audit handles both.
3. The primary map is keyed by `(bucket, key)`. A snapshot uses a bucket range
   lookup instead of scanning every primary record on the server. Record order,
   versions, capacity checks, wire format and invalidation semantics are unchanged.
4. Repetition offsets allow interleaved blocks across controller/layout variants,
   retaining randomized policy order and a no-action control in every block.

The new remote build is isolated at `/home/ljt/rdma-controller-opt-20261129`.
The dashboard VM build is not replaced. Both guests use the same executable.
The VM clock differs from the host's source-file timestamps; the build emitted
future-timestamp warnings. Compilation succeeded and all three Linux CTest suites
passed. The measurements use monotonic durations, not cross-machine wall clocks.

## Snapshot component experiment

The old and indexed implementations execute the same workload: 100,000 entities,
64-byte values, and 1,000 bucket snapshots. Each bucket-count setting has one warmup
per implementation and five paired measurements with randomized implementation
order. Record counts, keys, value lengths and leading bytes are checked.

The comparison is CPU-only in one VM. It does not establish remote 100,000-entity
CRUD throughput, network speedup or allocator-memory savings. Creation overhead is
reported alongside snapshot improvement; the index is not free.

Raw measurements and binary hashes: `results/controller-study-2026-11-29/snapshot-pairs/`.

Five-pair means (all 1,000 snapshots together):

| Buckets | Old snapshot ms | Indexed snapshot ms | Old create ms | Indexed create ms |
| --- | ---: | ---: | ---: | ---: |
| 64 | 1,261.77 | 60.15 | 27.58 | 32.15 |
| 1,024 | 1,304.56 | 7.75 | 28.07 | 31.29 |

The component is about 21x/168x faster for snapshot lookup/construction, with extra
creation work. These ratios must not be relabelled as whole-system speedups.

## Cost-focused model screen

The existing 1,024-bucket development corpus is used without changing its held-out
development rows. A forward inner split is constructed from TRAIN only, with
nonoverlapping future label horizons: 4,255 public fit cases, 1,773 public tune
cases, and 684 purged cases. Synthetic series are split by complete series IDs,
not neighboring windows. Public-only and mixed fitting are explicit alternatives.

Candidates: EWMA, write-aware EWMA, Poisson/EWMA survival integration, a shrunk
prefix-mean lookup table, LightGBM, histogram gradient boosting and a utility-weighted
logistic gate. Never-copy and always-copy-eligible remain explicit controls.
Thirteen methods are frozen after inner selection; all results are retained.

The decision proxy is `g = 0.5 * useful_offered_GETs - copy_cost`. Copy costs are
1, 4, 16, 64 and 256 read equivalents. A mistaken action has regret `abs(g)`;
the classifier uses that magnitude as its sample weight. Its score is not a
calibrated probability. Hyperparameters are selected by public inner-tune regret,
not external validation WAPE and never VM wall time. This is a simple cost-sensitive
classification/regression screen, **not an implementation of SPO+**.

The inner-selected overall configuration is public-only LightGBM with 15 leaves.
On external public development data its WAPE is 42.52%; fixed Poisson/EWMA is
41.55%, write-aware EWMA 43.50%, and plain EWMA 50.90%. Point error and decision
quality rank methods differently: at cost 64, selected LightGBM saves 35,196.5
read equivalents versus EWMA's 33,732.5 and Poisson/EWMA's 34,413.5. This single
operating point is illustrative, not a selected universal gain; every cost and
negative utility outcome is in the tables. The existing three-seed LSTM average
of about 42.04% comes from a different selection procedure and is diagnostic only.

Independent audit rebuilt the split and inner selection, recomputed 210 inner and
130 external score rows, and restored all 13 saved checkpoints without fitting.
Three negative external utility rows remain. An optional CPU-topology probe printed
a Windows locale/core-detection warning; the process completed and artifact replay
passed. No missing metric was substituted. These are offered-demand cost proxies,
not actual replica hits, overload measurements or measured RDMA benefits.

An additional 88-configuration cheap-baseline screen uses the same purged public
inner-tune population and utility objective. Read-history contexts are two, three
or six original bins; EWMA alpha is 0.1/0.3/0.5/0.8, and mutation priors vary. The
future horizon stays three original bins. No raw rebinning or changed test horizon
is disguised as a parameter improvement. The selected tuned write-aware EWMA
achieves public WAPE 41.55% and synthetic 34.11%. It is a genuinely strong cheap
alternative. The Poisson variant chosen by utility has public WAPE 42.93%; utility
and WAPE still select different operating behavior. All 88 inner configurations,
four frozen family choices and both external domains are retained separately.

## Physical Replay Design

The predeclared matrix has four variants and three interleaved blocks:

- Legacy versus route-aware accounting on identical previously consumed seed-2902
  requests, forecasts and export charges. Three predictors plus no-action per arm.
- Twenty versus eighty buckets for a new declared synthetic entity sequence.
  Five predictors plus no-action per arm. CRUD order, bytes and primary homes are
  identical; both bucket counts are divisible by five. There are 256 entities,
  32 windows, 2,341 CRUD operations and 4 KiB values.

Occasional unrelated-key writes deliberately collide in the coarse layout but not
the fine layout. Therefore, the granularity study includes invalidation, candidate
eligibility and copy-size effects; it is not an isolated bandwidth experiment or
evidence about production frequencies of these collisions. Each layout has its
own no-action control. Model comparisons are made within a layout.

All operations use real remote KV bytes and persistent RDMA API sessions on RXE.
Five logical memory-node processes share one VM, and both VMs share one physical
host. The trace is replayed without real-time pacing. Predictions are frozen,
past-only CPU outputs; measured call costs are added separately and are not a
measured online end-to-end inference pipeline.

Calibration is intentionally shared and frozen. The 6.82 ms copy estimate comes
from previous 474-479-byte verification installs, whereas this layout copies
roughly 12-52 KiB of values. Actual snapshot/install and DROP RPC costs must be used
for attribution; the heuristic is not claimed to be size calibrated.

Recent-window predicts raw demand; survival models predict pre-invalidation reads
divided by three. Their units can enter the common score, but their semantics
differ: the controller still uses one number as total and movable demand. This is
a remaining modeling limitation, not fixed by the route-accounting patch.

Matching per-node RPC signatures identify policies that did the same work. Timing
differences inside such groups are not evidence of learned replication benefit.
All three repeats and both controls must remain, including unfavorable timings.

## Completed Matrix Results

All 60 measured replays completed, with 179,823 receiver-matched RPCs and 1,440
independently recomputed controller decisions. Twelve correctness-verification
runs precede these measurements and are not included in the 60-run count.

On the old 16-bucket trace, route-aware accounting increases LSTM's copy count
from 15 to 17 and replica GETs from 637 to 664. This matches Recent-window's counts;
it does not prove identical targets or request schedules. Under the fixed rule:

| Policy | Measured replay mean s | Sample SD s | Offline forecast ms |
| --- | ---: | ---: | ---: |
| No action | 9.927 | 0.264 | 0 |
| Recent-window | 9.230 | 0.096 | 1.12 |
| LSTM | 9.222 | 0.064 | 9.25 |

After adding the separately measured forecast charge, Recent-window and LSTM are
about 9.2308 and 9.2317 seconds. There is no reliable learned advantage here.
The correction is supported by routing/copy evidence, not by claiming a small
timing difference as a breakthrough.

The 20/80-bucket synthetic stress test shows 160 versus 411 replica GETs, with
10 versus 12 copies. Finer buckets preserve reads across unrelated-key writes,
but also yield five unserved copies versus two in the coarse layout. The measured
timings have substantial variation. In every fine-layout block, LSTM and
Recent-window have identical recorded RPC work. Their apparent replay differences
are +14.75%, -14.17% and +7.20%, respectively: a direct warning against selecting
one favorable run or attributing these differences to better replication.

The conclusion is not that every predictor is equivalent. It is that this cheap-copy
operating region maps many different forecasts onto the same actions. Further
forecast-error reduction alone need not reduce network work. Cost- and lifetime-
sensitive decisions, size-calibrated copy costs and separate total/movable-demand
semantics are more useful next targets than another unconstrained model search.

## Approved Power-Plan Diagnostic

The host was using a Windows plan named Silent, with about 3.16 GiB available
physical memory at one observed instant. This alone does not prove paging or
explain timing variation. No user application was closed and no memory allocation
or VM setting was changed.

With explicit user approval, an additional three-block paired test temporarily
alternated the existing Silent and Performance plans, waiting ten seconds after
each switch. Every arm replays the exact frozen route-fixed requests with no-action,
Recent-window and LSTM. All 18 measurements completed: 66,756 receiver-matched
RPCs, 480 recomputed decisions, and nine identical-work power pairs. Binaries,
workloads, forecasts and offline prediction charges are identical across conditions.

| Policy | Silent mean s | Performance mean s |
| --- | ---: | ---: |
| No action | 9.979 | 9.722 |
| Recent-window | 9.427 | 9.054 |
| LSTM | 9.414 | 9.313 |

No-action and Recent-window are faster in all three paired Performance runs; LSTM
is faster in two and slower in one. Three repeats do not establish a universal
hardware gain or a learned advantage. This tests Windows-plan effects on VM replay,
not GPU training, live inference, physical RNICs, or verified OEM fan/TGP settings.
The cached offline forecast charges were not remeasured under each power profile.

The original Silent GUID was restored in `finally` and separately verified afterward:
`64a64f24-65b9-4b56-befd-5ec1eaced9b3`. A unit test injects a child-process failure
and checks restoration. The round now includes **78 actual remote-KV timing runs**,
**246,579 receiver-matched RPCs**, and **1,920 independently recomputed decisions**;
the CPU-only snapshot experiment is additional and is not counted as remote CRUD.

## Evidence And Reproduction

Source, input-equivalence checks, trained small-model artifacts, audits and selected
tables are kept in Git. Large raw RPC logs, full profiler output and the original
public corpus remain local. Choose new output folders to repeat experiments.
The execution runner was reconstructed after the run by removing a later
validation-only guard; its bytes match the runner hash in all 18 cohort settings.
This is recorded as reconstruction, not a startup capture. The archived model
screen source remains the executed version; later process-local CPU-limit setup
avoids the Windows core-topology probe without changing saved results.

```powershell
python -m ml.utility_screen --output-dir results/new-utility-screen --regime both --jobs 4
python scripts/audit_utility_screen.py --models results/new-utility-screen --restore-checkpoints
python scripts/run_snapshot_benchmark.py --output-dir results/new-snapshot-pairs
python scripts/validate_controller_inputs.py --root results/controller-study-2026-11-29
python scripts/run_controller_matrix.py --study-root results/controller-study-2026-11-29 --output-dir results/new-controller-matrix --repeat 3
```

The validation command intentionally refuses to overwrite an existing equivalence
record. VM commands require the isolated build on both guests; the ordinary frontend
startup does not recreate this research setup.

Primary methodological references consulted:

- [Pegasus, OSDI 2020](https://www.usenix.org/conference/osdi20/presentation/li-jialin): selective hot-object replication and load-aware forwarding with coherence. We do not reproduce its programmable-switch design or transfer its published gains.
- [Smart Predict, then Optimize](https://arxiv.org/abs/1710.08005): prediction error and downstream decision error need not have the same ranking. Its SPO+ training method is not used here.
- [Decision Trees for Decision-Making, ICML 2020](https://proceedings.mlr.press/v119/elmachtoub20a): decision-aware tree learning is prior work, not a claimed novelty of our screen.
