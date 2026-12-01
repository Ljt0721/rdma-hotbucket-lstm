# Hindsight diagnostics before further model selection

## Scope

This round tests whether useful replica decisions exist outside Recent-window's
choices. It does not train a new model, replace the dashboard, run a new physical
RDMA benchmark, or establish a theoretical performance bound.

Two previously inspected corpora are reused: 48 synthetic traces from the corrected
pre-hot confirmation corpus and ten Twitter-derived confirmation traces. They are
diagnostic/development data now, not a new untouched final test set.

## Corrections to the proposed interpretation

1. A finite-horizon greedy hindsight policy is not a global optimum. A small gain
   does not prove that all deployable methods have little headroom; a large gain
   does not prove the necessary information exists in past observations.
2. The earlier coalesced runs averaging 3.904 s without action and 4.383 s with RW
   both made zero copies and performed identical remote work. Their difference
   cannot show that replication was harmful. The identical-work controls expose
   timing noise instead.
3. The 0.38% unused-copy span describes only the directly recorded time of unused
   copies in that small RDMA replay. It does not bound the benefit of earlier
   copying, a different bucket/target, or different subsequent routing.
4. The legacy mathematical simulator synchronously counts PUT work on every
   replica. It does not invalidate replicas on PUT. The actual remote-KV backend
   invalidates bucket replicas before mutations. These semantics must be aligned
   before a cost/write-rate sweep is interpreted as predicting real backend behavior.
5. The historical positive counts 22/24,312, 9/5,853 and 9/5,866 apply to filtered
   candidate labels under a particular 4 MiB cost model, not all Twitter requests.
   Their rates are about 0.0905%, 0.1538% and 0.1534%; not every partition is below
   one per thousand. The 82,893 unfiltered labels are a different denominator.
6. These ten imported Twitter samples cover only 242-554 seconds each. The original
   source collection spans much longer periods, but these particular samples do
   not support learning daily or weekly seasonality.
7. Learning heuristic parameters does not guarantee performance no worse than RW:
   learning overhead, poor parameter choices and already-paid copy costs remain.
   [LAH, OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/xia)
   really does learn cache-level heuristic parameters, according to its official
   abstract. It is a relevant design direction, not a proof that our proposed
   window/threshold/TTL controller has a non-degradation guarantee.

Likewise, deciding to study when learning helps is a useful research question,
not by itself evidence that nobody has studied such tradeoffs. Claims about
GreenHDFS, SCADS, Kleio or a paper called Seer still need precise scope and citations.

## Policies and Shared Rules

Five policies replay exactly the same ordered requests:

- No action: never create a replica.
- Recent-window: the existing two-window linear trend and cost-aware placement.
- Frozen LSTM: existing pre-hot checkpoint exports on synthetic traces; existing
  guarded-residual exports on Twitter. No fitting or new threshold selection.
- Hindsight RW candidate: use the exact same past-only candidate selector as RW,
  then evaluate that candidate's copy/no-copy outcome using the next H windows.
  The future decides whether to copy and which target to use. RW's forecast-based
  benefit gate is not imposed on this diagnostic.
- Hindsight all buckets: evaluate every currently unreplicated bucket with the
  same lookahead/cost evaluator, then apply the largest positive local net gain.

Both references add at most one copy per window and at most one live replica per
bucket. Their state evolves according to their own previous choices. The local
counterfactual assumes no further new copies during its lookahead; the real
reference chooses again at the next window. This is receding-horizon greedy
control, not an optimization over complete future action sequences.

H=4 is fixed in advance to cover the existing simulator's inclusive TTL convention:
TTL=3 created at w remains live through w+3. The scored interval truncates lookahead
at its end. This does not change the existing model's three-window target. Every
candidate's no-copy time, best-copy time, selected target and net utility is logged.
No-copy remains available even when all copies are unhelpful.

Hindsight search CPU time is separately recorded and excluded from modeled service
time. Future access makes it non-deployable regardless of that runtime. Causal
model replay uses existing fixed offline inference charges, not live inference.

## Request Order and Capacity Checks

Synthetic requests are regenerated with the original generator, parameters and
seed, not reconstructed by grouping the aggregate CSV. Their per-window GET/PUT
counts must exactly match the frozen CSV before any policy runs. An ordered FNV64
fingerprint is saved per window. Twitter inputs retain their existing aggregated
GET/PUT reconstruction, which is not the original production operation order.

An initial grouped-synthetic pilot is retained under `experiment-a/`. It is not the
main result: request ordering changed routing. Its negative historical comparison
is preserved, not overwritten.

The diagnostic uses the logical placement/service-cost model without the small
display allocator's RAM constraint. Some historical synthetic runs instead used
2 KiB representative node pools and rejected copies at allocation time. For example,
`ramp-02-s73028` takes 25,300.407 modeled ms with the regular simulator's 2 KiB
setting, versus 22,214.607 ms with 64 KiB. Hence old synthetic percentages must not
be combined with this experiment's allocator-unconstrained comparisons.

All 174 causal replays in the primary study were checked against the regular
simulator with 64 KiB representative pools: modeled totals match printed rounding
and copy counts match. The extra 30 causal replays in the common-history study
also match. This checks the new execution path, not physical memory capacity.
The 4 MiB logical copy-cost input is distinct from representative record RAM size.

Historical full-Twitter RW and LSTM aggregate results reproduce to rounding,
including the earlier 1.761% accounted simulator change. Historical synthetic
comparison flags are deliberately retained as false where the allocator matters.

## Results

Observed reduction in summed modeled completion time relative to RW:

| Corpus and Scored Interval | Frozen LSTM | Hindsight RW Candidate | Hindsight All Buckets |
| --- | ---: | ---: | ---: |
| 48 synthetic traces, final 36 windows | 2.05% | 3.84% | 17.18% |
| 10 Twitter samples, full interval | 1.76% | 1.27% | 21.67% |
| Same Twitter samples, common six-window no-action history | 3.95% | 2.36% | 12.65% |

The last row changes the scored interval and initial state for every method.
It is a post-hoc sensitivity check, not a new independent LSTM success. Only one
Twitter trace improves with LSTM there; four lose small inference charges and
five tie. Do not promote the 3.95% number into a confirmed performance claim.

The common-history control prevents hindsight from copying before any useful
past context exists. In that control, RW uses 117,677.359 modeled ms, restricted
hindsight 114,903.017 ms, and all-bucket hindsight 102,787.491 ms.

All-bucket hindsight is still worse than RW on 14 of 48 synthetic traces; the worst
per-trace change is -65.46%. Local future benefit does not guarantee a good global
sequence. These negative rows are included in summaries and plots.

The primary 58-trace run contains 290 policy replays. The six-window sensitivity
contains another 50 policy replays. The initial order-changing pilot is separate.
These are deterministic mathematical service-time results, not wall-clock RDMA
measurements or 340 independent workload samples.

## What the Reference Actions Reveal

In the Twitter common-history control, the expanded reference creates 16 copies.
Eleven selected buckets are currently below the severe threshold, but all sixteen
have at least one GET in their past six windows, and all have current GET counts
at least one quarter of the severe threshold. They are not completely unseen keys.

The existing frozen Twitter prediction CSV requires a current severe hotspot.
Its neural branch therefore cannot approve the eleven below-threshold actions
under that gate. The RW fallback is separate and can still act on a rising trend.
Only three of the sixteen exact `(trace, window, bucket)` combinations have rows
in that frozen CSV. Missing rows can reflect candidate and horizon/export rules;
the count alone does not identify which rule excluded each case.

This makes candidate coverage a concrete next experiment. It does not establish
that every hindsight action is predictable, that its placement is attainable
without future information, or that removing the gate alone gives a 12.65% gain.
Overlapping local lookahead utilities must not be summed as realized global savings.

Below-threshold does not necessarily mean warming up. For example, the selected
`twitter-cluster035` bucket 18 has six past counts `[940, 967, 806, 973, 933, 827]`:
substantial repeated traffic, not a monotonic rise. A simple persistence rule with
a larger candidate set and longer planning horizon might capture that opportunity.
It must be tested before attributing the opportunity to deep learning.

## Next Experiments

1. Align an opt-in simulator mutation/invalidation mode with the remote-KV backend;
   preserve the old write-fanout mode for reproducibility. Retain ordered mutations
   when importing requests, rather than pretending aggregate counts reveal order.
2. Compare a simple expanded-candidate RW/EWMA rule with expanded-candidate LSTM
   and LightGBM. Give every predictor the same candidate budget, cost rule, placement
   choices, planning horizon, TTL and backend optimizations. Separate the candidate-expansion gain from
   the learned prediction gain.
3. Expand TRAIN candidate labels below the severe threshold and predict useful
   replica service/lifetime, not just whether current heat continues. Treat bucket
   size, copy bandwidth and write behavior as decision inputs. A utility-ms model
   trained for one cost cannot silently become a model for every cost setting.
4. Freeze a complete cost/read-write/lifetime grid and report all cells, including
   negative results. Use separate development and untouched final traces. If only
   high-headroom cells receive expensive training, mark all other learned-method
   cells as not evaluated rather than implying a universal result.
5. Return to paired Soft-RoCE replay only after finding a material, causal gain in
   the aligned simulator. Do not compare 1% differences against 10% timing noise.

## Reproduction

```powershell
.\scripts\build_windows.ps1 -OutputDirectory build-hindsight-new
python -u scripts/run_hindsight_study.py `
  --executable build-hindsight-new/hotbucket_hindsight.exe `
  --output-dir results/hindsight-new/original-order --workers 2 --horizon 4
python scripts/summarize_hindsight_study.py --input-dir results/hindsight-new/original-order
python -u scripts/run_hindsight_study.py `
  --executable build-hindsight-new/hotbucket_hindsight.exe `
  --output-dir results/hindsight-new/twitter-history6 --corpus twitter --common-history 6
python scripts/summarize_hindsight_study.py --input-dir results/hindsight-new/twitter-history6
python scripts/analyze_hindsight_opportunities.py --input-dir results/hindsight-new/twitter-history6
python scripts/validate_hindsight_replay.py `
  --input-dir results/hindsight-new/original-order `
  --executable build-hindsight-new/hotbucket_sim.exe
```

The runner refuses existing output directories and records input, prediction,
source and executable hashes. Window logs, candidate tables and request fingerprints
remain local. Selected summaries, audits, source archive and hashes are versioned.
The diagram-free report and figures use modeled milliseconds explicitly.

Validation: 1,200 randomized exact request-run equivalence cases, literal/fast
counterfactual tests, the existing C++ core and remote-KV test programs, 93 Python
tests, and 204 regular-simulator causal replay comparisons. No VM build, frontend,
original model artifact or original result file was replaced.
