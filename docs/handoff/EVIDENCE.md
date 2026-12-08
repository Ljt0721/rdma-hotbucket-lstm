# Experiment evidence and corrected interpretations

Snapshot: 2 December 2026. Newer explicit user requirements take precedence over
old delivery plans, but must not retroactively change historical measurements.

## Results worth retaining

| Result | Evidence | Interpretation |
| --- | --- | --- |
| Utility-LSTM: 1.761% lower aggregate modeled time than RW on ten Twitter-derived traces | [Historical utility experiment](../real-twitter-utility-experiment.md), `results/real-trace-utility-confirmation/unseen-long-frozen/` | Simulator result. Paired trace mean improvement was 1.296%, with bootstrap 95% interval -0.001% to 3.810%. Not a statistically established remote-KV gain. |
| Event CQ waiting: 8.1114 s to 6.6634 s, about 17.85% lower | [Transport study](../optimization-round-2026-11-29.md), `results/event-wait-2026-11-29/` | Five paired local Soft-RoCE measurements on one workload. Engineering improvement, not AI. |
| Indexed bucket snapshots: 1304.56 ms to 7.75 ms | [Controller study](../controller-and-utility-study-2026-11-29.md), `results/controller-study-2026-11-29/snapshot-pairs/` | CPU-only component benchmark: 100,000 entities, 1,000 snapshots, 1,024 buckets. Creation became slightly more expensive. Not whole-system or remote 100k acceleration. |
| Coalesced RW: 10.057 s to 4.383 s, about 56.4% lower | [Coalescing study](../coalescing-and-predictor-study-2026-11-29.md), `results/coalescing-study-2026-11-29/` | Same 2,341 logical CRUD operations; backend GETs 2,056 to 364. Coalescing and physical-load accounting changed jointly. Not an isolated AI or deduplication-only gain. |
| Route-corrected RW and LSTM: roughly 9.2308 and 9.2317 s including separately measured forecasts | [Controller study](../controller-and-utility-study-2026-11-29.md) | No reliable learned advantage. Three repetitions; forecast computation was offline, not live VM inference. |
| Useful-read LSTM public WAPE 42.04% versus write-aware EWMA 43.50% | [Training/data audit](../training-runtime-and-data-audit-2026-11-29.md), `results/gpu-runtime-2026-11-29/severe1024-models/` | Development forecast result under a redesigned candidate population. Not a completion-time gain or proof of general transfer. |

Different experiments use different costs, workloads, allocator limits and
semantics. Do not combine these percentages into a cumulative speedup.

## Latest hindsight diagnosis

Read [the full diagnosis](../hindsight-diagnostic-2026-12-02.md) before changing
the controller. Main inputs and summaries are in
`results/hindsight-2026-12-02/`.

Reduction of summed modeled completion time relative to existing RW:

| Corpus and interval | Frozen LSTM | Hindsight RW candidate | Hindsight all buckets |
| --- | ---: | ---: | ---: |
| 48 synthetic traces, final 36 windows | 2.05% | 3.84% | 17.18% |
| Ten Twitter samples, full interval | 1.76% | 1.27% | 21.67% |
| Same Twitter samples, six common no-action history windows | 3.95% | 2.36% | 12.65% |

- `original-order/` is the main 58-trace study: 290 policy replays.
- `twitter-common-history6/` is a post-hoc sensitivity check: 50 replays.
- `experiment-a/` is the initial grouped-request pilot, not the main synthetic
  result. Request order changed routing; keep its negative audit flags.
- References use future requests over H=4, at most one added copy per window and
  one live replica per bucket. They replan greedily, assuming no further copies
  inside each local counterfactual. They are NOT a global optimum or an upper bound.
- Hindsight search cost is excluded from modeled service time and logged separately.
  These references cannot be deployed and their gains are not evidence that a
  past-only predictor can attain the same decisions.
- The expanded reference loses on 14/48 synthetic traces; its worst change is
  -65.46%. Do not omit these traces or call local lookahead universally beneficial.
- In the common-history Twitter check, 11/16 selected copies are below the current
  severe threshold. All 16 have observed history, and current GET counts are at
  least one quarter of the threshold. Some are steady, not newly warming up.
- Only three exact selected `(trace, window, bucket)` combinations occur in the old
  frozen Twitter prediction CSV. Candidate/export/horizon rules can all affect
  coverage. Absence does not identify which rule caused exclusion.
- Expanded-candidate RW/EWMA may capture the same opportunity. Give them the same
  expansion before attributing any improvement to learning.

Recorded checks for this historical batch: 1,200 randomized request-run
equivalence cases, counterfactual tests, 93 Python tests and 204 comparisons with
the regular simulator. These checks were not rerun during handoff preparation.

## Corrections that must survive a chat change

1. **Coalesced no-action 3.904 s versus RW 4.383 s does not prove harmful copying.**
   Both made ZERO copies and performed identical network work. Timing differences
   inside this group are evidence of noise, not a copying effect.
2. **Unused copies costing 0.38% do not establish a global headroom bound.** This
   counts direct recorded spans of five unused copies in one replay, not the
   counterfactual benefit of other copy times, buckets, targets or routing.
3. **The legacy simulator does not invalidate on PUT.** It synchronously counts
   writes on replicas; actual remote KV invalidates replicas before mutation.
   Align an explicit mode and retain the old mode for historical reproduction.
4. **Not every filtered positive-label rate is below one per thousand.** Counts
   22/24,312, 9/5,853 and 9/5,866 give about 0.0905%, 0.1538% and 0.1534% under one
   historical 4 MiB model. The 82,893 unfiltered labels are another denominator.
5. **The ten imported confirmation samples are only 242--554 seconds each.** The
   original Twitter collection covers a week; these samples do not establish
   learned daily or weekly seasonality.
6. **A guarded RW fallback does not guarantee no regression.** Extra actions,
   model costs and changed later state can make the whole trajectory worse.
7. **Different forecast values can produce identical actions.** Plain coalescing
   study predictors made the same 12 copies and had identical per-node RPC work.
   Different elapsed times in that group are not learned-decision improvements.
8. **The larger bucket experiments included several changes.** Candidate
   eligibility, invalidation collisions, copy size and replica service all change.
   Do not attribute their total difference to a single factor without an ablation.
9. **No physical RNIC/cloud result exists in the handoff evidence.** Actual local
   RDMA bytes and correct verbs use are not proof of physical hardware scaling.
10. **Forecast improvement, F1 and total service time are different endpoints.**
    A model can improve point prediction without changing useful replica work.

## Data and model history

The original proposal uses six 30-second windows to forecast one next window.
Utility/survival experiments later use three future windows; H=4 is a diagnostic
setting matching the legacy inclusive TTL convention. Freeze a final definition
and explain changes rather than silently mixing them.

The historical development corpus contains 17 imported Twitter sources. The ten
formerly independent confirmation traces have now been repeatedly inspected and
are development/diagnostic data for subsequent model selection, not a new final test.

Twitter aggregate-count reconstruction is not original ordered production CRUD.
The later request-order survival labels use stable timestamp/original-row ordering,
but released timestamps do not reveal true distributed happens-before, operation
success or actual cache hits. Generated tank CRUD and Markov augmentation are
explicitly synthetic, not company production traces.

Corrected survival targets count GETs before the first invalidating write, rather
than discarding every GET in the first future window containing a write. This fixes
a label error; it did not itself establish a learned advantage. These are offered
reads, not guaranteed successful replica hits or an exact TTL/eviction model.

The 1,024-bucket aligned dataset has 6,712 public training and 2,943 public validation
cases, plus 3,954/1,007 synthetic cases. Earlier 64-bucket metrics use another
population; comparing their WAPEs is not a paired model improvement.

GPU training has been used and recorded. For tiny 32-unit networks, CPU can be
competitive; training-loop GPU utilization is not a research endpoint. The verified
12-epoch, three-repeat mean LSTM timings were CPU/4 threads 1.555 s and fused CUDA
1.504 s, with variability. GPU settings and numerical differences are in the
training/data audit, not grounds to restart a hardware-maximization task.

## Timing and replication contracts for the next experiment

- Preserve identical logical requests, order, values, expected outcomes, primary
  placement and seeds within each comparison. Correctness must not change by policy.
- Record no-action in every repeated block; interleave/randomize policy order.
- Count real snapshot, install, invalidation, metadata/routing and prediction work.
  State explicitly whether connection setup, warmup, initialization, audit logging
  and offline forecast preparation are included or reported separately.
- A historical 4 MiB logical copy-cost input is not an actual 4 MiB transfer.
  Later KV snapshots were roughly 12--52 KiB; the old 6.82 ms install estimate came
  from much smaller verification payloads. Recalibrate on cloud payload sizes.
- Raw demand and useful pre-invalidation reads have different meanings. Do not
  use one model number as both total node demand and transferable read demand
  without documenting that assumption.
- Logical offered demand should not be replaced by policy-altered physical load
  as an invariant prediction target. Actual workload backpressure still needs study.
- Replaying trace windows as fast as possible does not demonstrate real 30-second
  lead time or actual production arrival-rate overload prevention.
- Report modeled milliseconds, actual replay time and live controller time
  separately. Never add artificial delay to make replication/modeling look useful.

## Sources and backups

Use [results/README.md](../../results/README.md), raw result paths above, and the
settings/audit/input-hash files for each cohort. A saved audit report is evidence of
a past check, not a replacement for the raw data needed to rerun that check.

No raw logs, datasets or models were moved or deleted during this handoff. The
handoff is an evidence index, not a full backup of ignored data or conversation logs.

## Cloud pilot 2026-12-05

Four Alibaba Cloud ECS instances ran the same KV executable (SHA256
`eec7b4cfd5e1a923449849ca53ff9f4d791a7c5c2806a7dd037e098782111441`).
All four reported an active erdma_0 on eth0 with MTU 1024. The coordinator
connected to three memory servers at distinct private IPv4 addresses. A and B
and C identify separate instances. Physical host placement is unknown.

| Destination | Mean 8-byte RDMA WRITE latency (µs) | Average 65,536-byte RDMA WRITE bandwidth (perftest MB/sec) |
| --- | ---: | ---: |
| A | 14.01 | 4935.79 |
| B | 11.86 | 4943.31 |
| C | 14.33 | 2109.29 |

Each entry is one diagnostic run of 1,000 iterations with one RDMA-CM QP.
The first attempts to C encountered a CM error. Later attempts after waiting
for the server succeeded. Some perftest output reports variable CPU frequency.
These observations establish connectivity. Sustained capacity and variance
need separate measurements.

The application verification used 16 and 31 buckets. Each verified 19 reads,
including replica reads, mutation, delete/recreate, TTL and a 64 KiB binary
round trip. All three sessions closed with matching sequences. A separate
closed-port case returned a connection error. Ambiguous mid-write failures
on real hardware remain untested.

The mixed synthetic pilot ran one paired block without warmup. Each run
completed 952 application requests plus eight window markers and checked 720
successful reads. No-action took 348.590 ms and matched all 976 receiver RPCs.
Reactive took 342.332 ms and matched all 994 receiver RPCs, with seven copies
and 165 replica GETs. The recorded copy messages ranged from 3,974 to 5,889
bytes, and the individual copy operations took 0.647 to 0.858 ms. The batch
measurements exclude connection setup. Neither predictor ran in this pilot.

Private raw evidence is in the repository parent's `cloud-20261205-042456/`
directory, including the failed attempts, source archive, node/build logs,
`pilot-01/summary.csv`, per-run audits, `verify-31/` and cleanup logs. Keep
management addresses and the local SSH configuration private. The new runner
accepts repeated `--memory-node SSH_HOST IPV4 PORT` arguments in node-ID
order. Set `HOTBUCKET_SSH_CONFIG` for a run-specific OpenSSH configuration.
Each server binds its specified experiment IP. Limit ingress at the network
boundary before starting listeners. The private pilot used temporary host
rules scoped to the coordinator and its KV ports and removed them after exit.

Before final comparisons, align simulator mutation semantics, measure possible
node bottlenecks and calibrate costs across the intended payloads. Freeze a
fresh workload and a matched four-policy protocol before final repetitions.

## Five paired cloud repetitions, 5 December 2026

The fixed mixed trace and four binaries matched the pilot hashes. One warmup
pair preceded five measured pairs. All 12 replays passed the workload oracle
and receiver audit. Every connection passed the close-sequence audit.
No-action averaged 346.82 ms (sample SD 2.44). Reactive averaged 349.71 ms
(SD 6.23). Reactive minus no-action was +2.89 ms on average, with a paired
t 95% interval of -6.68 to +12.46 ms. Reactive was faster in two pairs.
Each reactive run made seven copies and served 165 replica reads. The sample
describes run-to-run variation on one fixed trace. The standalone pilot and
the warmup are excluded. The run did not include learned forecasts.

Private evidence is in the parent workspace under
`cloud-20261205-042456/paired-20261205-064319/`. See `RESULTS.md`,
`pairs.csv`, `statistics.json`, the raw run folders and the archive manifest.

## Four-instance cloud forecast replay, 5 December 2026

Development acceptance used one coordinator and three private eRDMA memory
endpoints. No-action, Recent-window and survival-LSTM replayed the same
2,341 logical operations on the existing 80-bucket synthetic development
trace, with a read batch limit of 32. Each verified 2,048 successful GETs.
Independent replay audits matched 7,361 RPCs and reproduced 48 window decisions.

Each predictor made 12 identical placements and served 411 reads from replicas.
Five copies per predictor received zero reads. At window 6 the models forecast
65.00 and 46.49 GETs respectively for bucket 74, both selected node 0, and the
copy served zero reads. At window 8 both selected bucket 50 and node 0 and
that copy served 57 reads. Their per-node RPC operation, status and byte-count
sequences matched. Timing variation between them does not identify a learned
placement gain.

Single-run batch times were 802.16 ms (no-action), 701.41 ms (Recent-window)
and 693.78 ms (LSTM). Including separately measured offline forecasts gives
802.16, 703.31 and 706.00 ms respectively, excluding connection setup.
These are acceptance runs on an examined development workload. An independent
four-policy comparison with repeated trials remains outstanding. Raw inputs,
checkpoint, decisions, receiver logs and audit are in the parent workspace's
`cloud-forecast-dev-20261205-081759/` directory.

## Cloud core freeze, 8 December 2026

[Audited four-policy and concurrency results](../../results/cloud-freeze-2026-12-08/README.md) cover 96 runs including warmups. The controlled concurrency interaction on the development trace was +122.57 ms of additional time saved by replication. The frozen forecast comparison measured no reliable LSTM advantage on the three fixed synthetic traces.

The [four-source cloud replay](../../results/cloud-real-multi-2026-12-08/) completed 192 runs. Neither physical-load predictor copied on these eight excerpts. The current synthetic-trained checkpoint and the earlier [mixed Twitter/synthetic training data](../../data/training/replica-severe1024-2026-11-29/) have separate provenance.

[Single-copy pressure pairs](../../results/cloud-pressure-pairs-v1/RESULTS.md) used 18 calibrations and 120 randomized measured runs. No detectable completion-time gain on four sub-threshold real excerpts. Two synthetic positive controls saved 6.86 and 5.77 ms under high offered load. Queue measurements are client-side. Complete verified logs are in the adjacent cloud-pressure-pairs-v1 workspace directory.

[Real Twitter near-threshold pairs](../../results/cloud-threshold-pairs-v1/RESULTS.md) screened 1.6M source rows under a fixed rule; six distinct excerpts from four clusters, 18 calibrations and 120 paired-arm replays. All six high-pressure completion-time intervals included zero. No comparison survived a supplementary Holm adjustment across 12 completion-time comparisons. Full per-request and four-node archives remain in cloud-threshold-pairs-v1.
