# Transport and replica-survival study, 29 November 2026

## Purpose and claim boundary

Separate three questions: can the runtime become faster, can useful replica demand
be predicted, and does that prediction beat a cheap controller in actual remote CRUD?
An answer to one question is not evidence for the others. Nothing in this record
establishes a universal SOTA model or guarantees an assessment grade.

The dashboard and its default checkpoint remain unchanged. These are isolated
command-line experiments on two VMware guests with RXE/Soft-RoCE. Five logical
services share one memory VM and two vCPUs. Values are actual RAM records; CRUD,
snapshot installation, read routing and invalidation run over the RDMA protocol.
There is still one coordinating writer and at most one outstanding RPC per node.

## Transport control

The earlier transport slept for 50 microseconds after an empty CQ poll. The new
optional `HOTBUCKET_CQ_WAIT=event` path uses nonblocking completion channels, arms
notifications before polling again, acknowledges all retrieved events, and polls
both the CQ channel and CM disconnect channel. The original sleep path remains the
default and is preserved for comparison. Registered buffers and sequence checks
are not removed. This follows the notification/race guidance in the official
[rdma-core completion-event manual](https://github.com/linux-rdma/rdma-core/blob/master/libibverbs/man/ibv_get_cq_event.3).

`scripts/profile_cq_wait.py` ran two verification cases, one excluded warm-up per
mode, and five measured randomized-order pairs with no copies. Every measured run
executed the same 2,216 business operations, 2,048 successful byte-verified GETs and
2,256 sender/receiver-matched RPCs. All recorded per-node RPC work signatures agree.
The actual same compiled binary was used in both modes on both guests.

| Completion wait | Mean replay (s) | SD (s) | Coefficient of variation |
| --- | ---: | ---: | ---: |
| Sleep polling | 8.1114 | 0.2049 | 2.526% |
| CQ events | 6.6634 | 0.1285 | 1.928% |

The ratio of means gives a 17.85175% reduction, and event waiting was faster in all
five pairs. This is a local transport result, not an AI gain, physical-RNIC result,
or proof that the entire earlier timing instability was caused by sleeping. The
new control used one synthetic workload; repetitions are not independent workloads.
No GPU training overlapped these measured runs.

The deployed transport-only KV binary SHA256 is
`ebb5616ae566baf77d2c7143a0237559e2f3abe727627119c771daafb10de0ee`,
in `/home/ljt/rdma-event-wait-20261129/build` on both VMs. Historical experiment
directories and the dashboard build were not overwritten.

## Learning useful replica demand

The new target is the cumulative offered GET count that a copied bucket could serve
before its first invalidating mutation, within three observation windows. It is
not merely the future peak load. Features are six recent windows of relative GET,
relative PUT, write presence, read ratio and quiet-window age. No node ID, bucket
ID or cluster-size-specific output layer is used. Predictions are scaled back by
the observed bucket demand rather than a fixed company-specific request capacity.

The existing public request-count corpus has already been inspected and is used
as development data only. Targets end by 70% for training and 85% for validation.
Only observed hot buckets without a mutation in the latest window are candidates.
This leaves 8,133 training and 3,472 validation cases from five of the seventeen
imported traces; the other twelve have no eligible cases under this rule. These
are correlated bucket windows, not thousands of independent server deployments.

The count files do not preserve within-window request order or successful-write
status. Labels therefore conservatively treat any PUT as an invalidating mutation
at the beginning of its window. This is a lower-bound proxy, not exact production
replica lifetime. Rebuilding labels from ordered request records is still needed.
Offered GET demand is not a guarantee of successful replica reads either.

The first development run used log-scaled asymmetric Huber loss. A second used
MSE on useful-read ratios to estimate a conditional mean rather than a log-domain
median. Both tested LSTM, GRU and MLP with seeds 42, 43 and 44, plus LightGBM and
model-free baselines. The networks have 5,025, 3,777 and 1,025 parameters respectively.
These first attempts were too conservative when transferred to read-dense traffic.
Their negative results are retained, not replaced by the later run.

The mixed run adds 3,954 training cases from 128 generated Markov demand/write
series and 1,007 validation cases from 32 separately generated series. They are
explicitly tagged synthetic. The generator is separate from the remote CRUD trace
generator. Neural checkpoint selection averages public and synthetic validation
loss equally; each domain and every training seed are reported separately. Model
and EWMA-alpha choices use development validation, not the remote replay outcomes.

Synthetic data improves coverage of long read-heavy periods, but does not establish
transferability to a new company. In particular, the mixed model's aggregate score
is dominated by high-volume synthetic cases. Public-only scores remain necessary.
On that public development subset, even the never-copy/zero predictor has lower
absolute forecast error than the learned models. A favorable combined score must
not hide this failure.

## Actual remote transfer pilots

Every method uses the same ordered synthetic entity-state CRUD trace, primary
mapping, read batches, memory rules, copy budget, TTL and cost model. Costs were
frozen from the preceding independent event-mode controls and verification:
read 3.2209 ms, write 2.9627 ms, snapshot-to-install span 6.8179 ms. These are
heuristic calibration values for this software setup, not exact queueing costs.

Model predictions are computed offline from past-only inputs. CPU calls are timed
and saved separately. Actual VM batch time includes remote CRUD, copies, invalidation,
checks and logs. Summing the two stages is accounting, not online end-to-end inference.
No artificial sleep is added to the measured replay to create a model advantage.
The public observations represent 30-second windows, but the VM windows are replay
partitions executed as fast as possible. This is not a paced 90-second-ahead control
experiment and does not establish actual overload prevention at production arrival rates.

### Public-only training transfer

Seed `2026112901` has 3,440 business operations and 3,072 successful reads. Six methods
including no action ran three times each. All 66,528 measured RPCs and 600 controller
windows passed independent saved-output audits.

| Method | Actual mean (s) | Copies/run | Successful replica GETs/run |
| --- | ---: | ---: | ---: |
| No action | 10.8545 | 0 | 0 |
| Recent-window | 10.2113 | 16 | 556 |
| EWMA | 10.3705 | 11 | 399 |
| Write-aware EWMA | 10.6531 | 9 | 320 |
| Useful-read LSTM | 10.7823 | 0 | 0 |
| Useful-read GRU | 11.2912 | 0 | 0 |

The neural methods made no copies and do not beat Recent-window here. Their differences
from the no-action time are not a learned optimization because their RPC work is identical.
The raw and inference-accounted values are retained separately.

### Mixed training and common-gate ablation

Seed `2026112902` completed eight methods including no action, with three repeats
each. Independent checks matched 88,872 RPCs and recomputed 840 controller windows.

| Method, historical forecast gate | Actual mean (s) | Copies/run | Successful replica GETs/run |
| --- | ---: | ---: | ---: |
| No action | 10.9252 | 0 | 0 |
| Recent-window | 9.8052 | 17 | 664 |
| EWMA | 10.0721 | 12 | 480 |
| Write-aware EWMA | 10.3768 | 8 | 320 |
| Validation-tuned write-aware EWMA | 10.4221 | 8 | 320 |
| Mixed useful-read LSTM | 10.3222 | 15 | 532 |
| Mixed useful-read GRU | 10.4649 | 6 | 216 |
| Mixed useful-read MLP | 10.4723 | 6 | 163 |

The LSTM now acts and reduces actual replay mean by about 5.52% versus no action,
but remains about 5.27% slower than Recent-window before inference accounting.
This is not a proven learned advantage. Comparisons between this seed and the first
pilot cannot isolate the effect of retraining, because the request trace also changed.
The frozen LSTM/GRU/MLP checkpoints were selected by validation loss, not replay time.
The EWMA alpha grid selected 0.3, so the two write-aware EWMA rows have identical work;
their timing difference is not an algorithmic improvement.

The forecast-gate ablation uses a separate isolated build and output directory.
It is post-hoc development work on this consumed trace, not
an untouched test. It preserves the frozen model forecasts and changes the same
controller gate for every method.

The ablation retains the observed severe-demand filter. It removes the second
future-severity gate and requires only positive estimated copy payoff. Averaged
useful reads can be below a severe-demand threshold while still repaying a cheap
copy; rejecting them automatically confounds demand forecasting with payback.
The historical default gate remains available and its unfavorable results remain saved.

The completed payoff-gate ablation has 24 measured runs, 89,151 receiver-matched RPCs
and 840 independently recomputed decisions. Its compiled binary is isolated under
`/home/ljt/rdma-payback-gate-20261129/build`, not substituted into either earlier cohort.

| Method, common payoff gate | Actual mean (s) | SD (s) | Copies/run | Replica GETs/run |
| --- | ---: | ---: | ---: | ---: |
| No action | 11.5685 | 1.0967 | 0 | 0 |
| Recent-window | 9.9106 | 0.3356 | 17 | 664 |
| EWMA | 10.0627 | 0.1113 | 17 | 664 |
| Write-aware EWMA | 10.6183 | 1.3214 | 16 | 639 |
| Validation-tuned write-aware EWMA | 10.3386 | 0.7181 | 16 | 639 |
| Mixed useful-read LSTM | 10.3124 | 0.1663 | 15 | 637 |
| Mixed useful-read GRU | 10.3190 | 1.2128 | 15 | 637 |
| Mixed useful-read MLP | 10.1192 | 0.0328 | 15 | 611 |

GRU copies increase from six to fifteen, and its replica-served reads from 216 to
637, with exactly the same frozen model outputs and request bytes. This establishes
that the extra threshold constrained its actions. It does not establish a causal
wall-time improvement across cohorts: the cohorts were sequential, not interleaved.
The current LSTM and GRU serve the same number of replica reads but do not have
identical per-node RPC work signatures.

Recent-window still has the lowest measured mean. After adding the separately timed
forecast stage, paired changes relative to Recent-window average -4.19% for LSTM,
-4.02% for GRU and -2.20% for MLP; negative means slower. LSTM is slower in all three
pairs. GRU ranges from +1.43% to -13.95%; an attractive early run did not survive the
full repetition set. None of these numbers is a proven learned win.

Runtime variability is not solved. The no-action repeats include a 12.812-second
run, and the two identical write-aware EWMA work plans have visibly different times.
All such samples are retained. Comparing only a neural row against the noisier
no-action mean would overstate its value; the cheap Recent-window control is essential.

## Outcome and practical interpretation

- Event waiting gives a reproducible local transport improvement in the paired control.
- Useful-read prediction, relative features and mixed-domain training make the models
  operational, but do not make them better than Recent-window in these pilots.
- A common payoff gate removes one semantic mismatch between demand and useful reads.
  The meaningful output is changed decisions and actual replica use, not a model name.
- Small model overhead is not the principal observed gap: forty frozen LSTM calls cost
  9.25 ms, GRU 9.77 ms and MLP 3.87 ms, versus roughly ten seconds of remote replay.
  This still excludes live inference-network delay; it is not an online-overhead bound.
- A plausible explanation is that small snapshots and cheap copying favor responsive
  rules; the current design does not isolate this explanation. A real payload-size and
  read/write-mix study is needed before assuming expensive forecasting can repay itself.
  Do not simulate a more expensive copy and label that time as an actual transfer.
- The data need better labels before another blind parameter search. Within-window
  GETs before the first mutation are lost by the conservative 30-second proxy. A
  bucket-wide invalidation policy also makes hotness and replica lifetime different.

All three model cohorts total 66 measured runs and 244,551 receiver-matched RPCs;
including the transport controls, 267,111 measured RPCs passed checks. The three
training studies retain 27 neural fits and three LightGBM fits, with all seeds and
negative results. These repeated synthetic workloads do not replace independent
production workloads. No additional confirmatory test is claimed when no method
has beaten the strong baseline in the development pilots.

## Evidence and next requirements

Primary directories are `results/event-wait-2026-11-29/paired-negative-control/`
and `results/replica-survival-2026-11-29/`. Settings, source hashes, all no-action
controls, ordered workloads, forecast files, checkpoints, epoch logs, raw RPCs and
receiver logs are retained. Small selected evidence is committed; raw data are local.
The mixed preparation/training and new exports save their source snapshots. The
earliest exploratory v1/v2 training saves source hashes but not a standalone copy
of the script at run time; do not claim complete source archival for those attempts.
The mixed model's sixteen saved forecast methods passed metric recomputation;
all nine neural checkpoints reproduce their saved validation predictions within
the checked CPU/GPU tolerance (`rtol=0.001`, `atol=0.002` useful reads). Both Linux CTest suites and all 53 Python
tests pass. Transport and model plots were visually checked for labels and clipping.

The FYP2 report rubric emphasizes a justified design, completed implementation/testing,
new outcomes and thorough comparison/discussion. The current evidence strengthens
those parts but is not a guarantee of a high grade. The report must retain the
negative model comparison and the limits below, rather than promising a SOTA result.

Before a final thesis performance claim: rebuild request-order lifetime labels,
reserve new independent production-trace intervals, integrate online inference,
test multiple workloads and entity counts, and separate actual overload from a
relative bucket-demand label. The 100,000-entity remote stress test is not complete.
No experiment in this round demonstrates multi-writer correctness or crash recovery.
