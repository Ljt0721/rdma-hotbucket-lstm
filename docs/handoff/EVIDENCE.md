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
