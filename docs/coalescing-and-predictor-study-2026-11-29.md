# Read coalescing and frozen-predictor comparison

## Question and result boundary

This experiment asks two different questions:

1. Does another frozen predictor make better copy decisions than Recent-window?
2. Can reducing redundant remote reads improve the same logical KV workload?

The first question has a negative result on this development trace. The four
predictors emit identical per-node remote operation sequences. The second has a
large descriptive improvement on a deliberately duplicate-heavy synthetic workload.
This is not evidence of a neural forecasting gain, a new coalescing algorithm,
production performance, physical-RNIC speed, or universal SOTA.

## Implementation

`RemoteKvCluster::GetMany(keys, true)` collects first occurrences of each key in
one existing read batch, fetches those keys through the real remote-KV endpoint,
and expands actual responses back into input order. Status, version, route and
payload are shared; each logical response is still validated against the byte-exact
CRUD oracle. Misses can also be shared. There is no cache across calls, windows,
mutations or replica changes, and no additional queueing delay is introduced.

The current API permits one caller/writer coordinator. Workers join before a
mutation or control operation. This restriction is essential: the implementation
does not establish correctness with independent concurrent writers or multiple
coordinators. It is not a general replacement for a distributed coherence protocol.

Duplicate suppression is an established technique. For example, the official
[Go singleflight documentation](https://pkg.go.dev/golang.org/x/sync/singleflight)
describes sharing the result of one in-flight call among duplicate callers. Our
C++ implementation is bounded batch deduplication, not a port or reproduction of
the Go package and not a claim to invent request coalescing.

Three added operation-log columns retain provenance: `backend_get`, `read_batch`,
and `shared_from_index`. An independent Python audit checks the earlier same-key
source in the same uninterrupted batch, response identity, and the exact physical
GET RPC multiset. Existing receiver acknowledgements and contiguous sequence
checks remain. Every logical operation and every network request stays auditable.

The optional `--physical-load 1` makes copy decisions use actual backend GET
counts. Forecasts are multiplied by the last closed window's backend/logical read
ratio, with no future observations. This is a simple causal scaling heuristic,
not a learned future deduplication ratio. The severe-demand threshold remains 20
backend reads. Both flags are off by default; the dashboard build is unchanged.

## Frozen Design

- Existing synthetic development trace, seed 2026113701; not an untouched test.
- 256 entities, five logical memory processes, 80 buckets, 32 windows, 4 KiB values.
- Two Ubuntu guests on one Windows host. All five memory processes share the
  memory guest. Actual Soft-RoCE RDMA WRITE request/response transport is used,
  not physical RNICs or five separate machines.
- 2,341 application CRUD operations, including 2,056 GETs. Of those GETs, 2,048
  return existing values and eight are expected misses. WINDOW controls are extra.
- Existing batches of at most 32 consecutive GETs; writes and windows are barriers.
- Two backend arms: plain and coalesced with physical-load accounting.
- Each arm retains no-action, Recent-window, survival LSTM, Poisson/EWMA and
  utility LightGBM. Three interleaved blocks; method order randomized within blocks.
- LightGBM is the earlier public inner-tune winner, not selected by these timings.
  Poisson/EWMA is the frozen analytical baseline. No model is retrained here.
- RW and LSTM forecast CSV bytes and export timings are retained from the parent
  experiment. New forecasts use past-only features. All forecast calls are offline
  CPU calls, separately charged to replay time; this is not online VM inference.

The isolated Release binary in `/home/ljt/rdma-coalescing-20261129` is identical
on both guests: SHA256 `d0fa75a033960940ee3287ab957538944dfffa28acb4ebe4220eecdab71ef20a`.
Build source, binary hash, input hashes, frozen checkpoints and source snapshots
are saved with the experiment. Default system power settings were not changed.
Other user programs were not closed. There is substantial host/guest timing noise.

## Main Measurements

Three-run means, seconds. Accounted stage time is measured replay plus separately
measured offline forecast calls. It is not a measured live-AI end-to-end latency.

| Configuration | Accounted stage s | Backend GETs | Copies |
| --- | ---: | ---: | ---: |
| No proactive action, plain backend | 11.729 | 2,056 | 0 |
| Recent-window, plain backend | 10.057 | 2,056 | 12 |
| No proactive action, coalesced backend | 3.904 | 364 | 0 |
| Recent-window, coalesced backend | 4.383 | 364 | 0 |

The ratio of RW means is a 56.41% reduction. The three paired reductions are
45.62%, 53.16% and 68.14%, all in the same direction. Backend GETs fall 82.30%.
All 2,341 logical operations remain, with correct values and expected misses.
No-action is retained as a control, not renamed as a learned policy.

Coalescing and physical-load accounting are changed together in this arm. Thus
the whole improvement cannot be attributed to deduplication alone: it also avoids
replicas after deduplication removes severe backend demand. An additional
coalescing-with-logical-load arm would be needed to separate those contributions.

All four predictors in the plain arm make 12 identical copies and serve 411
physical replica GETs, with identical recorded per-node operation/status/byte-count
sequences. All methods, including no-action, also have identical network work
within the coalesced arm. Individual model timings fluctuate substantially despite
that equality; the apparently faster LightGBM/coalesced measurements are not a
predictor-performance claim. Count-based work reduction is the stronger evidence.

Five of RW's 12 copies serve no later GET before expiry/invalidation. Their mean
recorded copy span is 37.49 ms, about 0.38% of measured replay. Merely eliminating
those spans offers little headroom relative to the observed timing noise. This
is a diagnostic of identifiable unused-copy work, not a counterfactual measurement
or a global upper bound on every possible predictor/controller improvement.

Thirty timed replays passed the independent audit: 49,950 sender/receiver-matched
RPCs and 576 independently recomputed controller windows. Verification-mode runs
are additional and excluded from those timing totals. The full result table,
paired differences and identical-work flags are retained, including negative rows.

## Unique-Key Negative Control

A second declared synthetic workload has 64 entities, 256-byte values and 14
windows. Each read batch contains unique keys, but keys recur across batches.
Two updates and following reads exercise mutation barriers. Both backends run
no-action and RW in three interleaved blocks: 12 additional timed replays.

Each run has 898 logical GETs and 898 physical GETs, with zero coalesced GETs.
RW makes three identical copies in both arms; per-node network work is identical.
RW's three paired timing changes are -1.76%, +1.60% and +9.82%, where positive means
coalescing is faster. No-action changes are -1.84%, +6.86% and -0.21%.
These mixed differences do not establish a stable timing benefit or a measured
upper bound on coalescing's CPU overhead. No 3.47% mean change is claimed as a
performance improvement when no remote work was removed.

This control is deliberately different in payload size and entity count from the
main workload; compare backends within each workload, not absolute times across
workloads. Its small size does not validate every production key distribution.
The RW control table is generated directly from the last closed count. Forecast
call time is not measured and is charged zero identically to both backend arms;
it is not represented as a measured zero-cost model implementation.

Together, 42 timed replays passed: 62,400 sender/receiver-matched RPCs and 612
independently recomputed controller windows. Twelve verification-mode runs are
additional. Final checks: 92 Python tests and three Linux CTest suites passed.
The dashboard and its original VM build remain unchanged.

## Reproduction

From the repository root, with the isolated VM binary already built and both
guests reachable:

```powershell
python -m ml.export_coalescing_study `
  --parent results/controller-study-2026-11-29/layout-seed3701/buckets-80 `
  --screen results/controller-study-2026-11-29/utility-screen `
  --output-dir results/coalescing-new/frozen
python -u scripts/run_coalescing_matrix.py `
  --inputs-root results/coalescing-new/frozen `
  --output-dir results/coalescing-new/matrix --repeat 3
python scripts/analyze_coalescing_matrix.py `
  --input-dir results/coalescing-new/matrix
python -m ml.coalescing_unique_control `
  --parent results/controller-study-2026-11-29/layout-seed3701/buckets-80 `
  --output-dir results/coalescing-new/unique-parent
python -m ml.export_coalescing_study `
  --parent results/coalescing-new/unique-parent `
  --screen results/controller-study-2026-11-29/utility-screen `
  --output-dir results/coalescing-new/unique-frozen
python -u scripts/run_coalescing_matrix.py `
  --inputs-root results/coalescing-new/unique-frozen `
  --output-dir results/coalescing-new/unique-matrix --repeat 3 --models recent-window
python scripts/analyze_coalescing_matrix.py `
  --input-dir results/coalescing-new/unique-matrix
```

Raw operations, RPC CSVs and receiver logs stay local under
`results/coalescing-study-2026-11-29/`. Curated input/output hashes, summaries,
source snapshots and checkpoints are versioned. The runner refuses to overwrite
existing experiment folders. It starts and cleans up only its own memory services.

## Research Implication

Do not keep increasing neural model size to solve a decision rule that already
maps all predictions to the same action. First measure the amount of avoidable
work. Once coalescing is applied equally to all predictors, assess copy decisions
on separate workloads with multiple distinct hot keys, different copy sizes,
write invalidation and hotspot lifetimes. Cheap baselines must receive the same
backend improvements. Training should target useful read service or measured net
copy benefit, with closed-window inputs and an untouched final evaluation split.

Neither this trace nor the unique-key control establishes production
trace generalization, 100,000-entity remote CRUD, multiwriter safety, client
concurrency scaling or physical-RNIC results. These remain separate experiments.
