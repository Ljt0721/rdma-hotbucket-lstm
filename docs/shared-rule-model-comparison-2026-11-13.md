# Shared-rule model comparison, 13 November 2026

## Question

When the observed workload, candidate filter, placement calculation, copy budget,
replica lifetime, read routing and consistency protocol are held fixed, how do
different frozen predictors change replica decisions and measured remote CRUD time?

This is a transfer pilot using one synthetic workload, not a new training result,
a production-trace experiment, a universal SOTA ranking or a statistically stable
speedup claim. Prediction is performed offline from past observations. Real CRUD
and copying execute on the VMs. Those stages are measured and reported separately.

## Workload And Causality

The fixed seed is 20261113. The workload starts with 128 tank-state entities,
variable-size JSON attribute maps, 16 hash buckets and five logical memory nodes.
It has 48 observation windows. Each window contains 32 normal GETs concentrated
on a moving bucket, two UPDATEs, a DELETE, an expected missing-key GET, and a CREATE.
Hotspot durations include short and sustained episodes, specified before export.

There are 1,904 business operations: 176 CREATEs, 96 UPDATEs, 48 DELETEs and
1,584 GETs. There are 1,536 successful byte-verified reads and 48 expected misses,
plus 48 separate window markers. This is not the 100,000-entity target scale.

The exact workload SHA256 is
`d925942e5b4ad1abf69f1723f8da79ca0c135034a7fab60bf21b9d095322d5b1`.
Model inputs are offered bucket GET/PUT counts before read routing, so copying
does not erase the demand being predicted. All methods receive the same past
observations, rather than policy-dependent post-copy physical load as model input.

The first 32 windows run without adaptive copies for every method. Forecast origin
`w` sees only windows `w-32` through `w-1`. Predictions are produced at origins
32 through 45 for the next three windows. Later origins are not evaluated because
their full three-window outcome would extend beyond this finite trace.
No future counts are used for candidate selection, model normalization or features.
There is no model fitting, threshold search or model selection on this workload.

Windows here are replay partitions, not a paced production arrival process.
Requests run as fast as the protocol permits; the program does not wait out
30 seconds per partition. A three-window forecast is therefore not a measured
real-time 90-second lead-time guarantee in this experiment.

## Methods

The point-forecast group contains thirteen methods:

- Last value; Recent-window one-step extrapolation held over the benefit horizon;
  three-step recent trend; EWMA with alpha 0.3; frozen Ridge; frozen small demand LSTM.
- Toto 2.0 at 4M, 22M and 313M; Chronos-2; Chronos-Bolt Tiny; TiRex-2; TimesFM 3.

Two existing LSTMs are tested as explicitly identified adapters:

- `persistence-lstm`: its predicted future GET share is multiplied by latest observed
  cluster request count; its persistence classifier supplies the decision weight.
- `utility-lstm-gate`: its benefit classifier supplies the decision weight and the
  latest GET count supplies demand. Its old simulator-trained utility-ms head is
  NOT used. Its guarded-residual Recent-window fallback is NOT used either.

The point forecasters supply a weight of one, not a claim of calibrated certainty.
The LSTM classifier weights have different label meanings. Consequently, these
legacy adapters are deployment-method comparisons, not clean neural-architecture
ablations against the count forecasters. Disabling their old controllers is
intentional: every row must use the same new rule rather than retaining a special
fallback or safety margin for one model.

The 32-window demand LSTM and Ridge reuse frozen artifacts from the earlier
foundation screen. The two legacy LSTMs consume their trained six-window feature
schema within the same available history. Their original scaling is retained.
Nominal capacity 20 and typical request count 37 are feature reference values,
not measured physical overload thresholds. They do not claim actual VM capacity.

Foundation checkpoints remain frozen at the previously recorded revisions.
Neural forecasting uses the RTX 4060 through the isolated Torch environment;
statistical predictors and Ridge use CPU. This is not necessarily the best device
for each model: the small LSTM's CPU path may be more efficient than GPU dispatch.
The earlier output-preserving Toto 4M CPU graph is not used in this GPU pilot;
its measured GPU export cost is not a lower bound on optimized deployment cost.
Two model warm-up calls and loading are excluded from per-window model timing and
recorded separately. TimesFM weights are used for academic, non-production testing.

## One Shared Rule

Only the prediction adapter changes. The following settings are frozen for all rows:

| Setting | Common value |
| --- | --- |
| Eligible candidates | At most two busiest buckets from the latest observed window, at least 20 GETs |
| Existing replicas | Do not add a second replica to an already replicated bucket |
| Recent writes | Do not copy a bucket with a mutation in the last observed window |
| Forecast GET gate | Predicted mean GETs at least 20 |
| Classifier-weight gate | At least 0.5; point forecasters have weight one |
| Benefit horizon and TTL | Three windows |
| Copy budget | At most one new replica per window |
| Read splitting | Same primary/replica round-robin coordinator |
| Request concurrency | GET batches at most 32; one outstanding RPC per node |
| Consistency | Wait for all reads before writes/control; invalidate replicas before primary mutation |

Cost inputs are medians from the previous, separate remote experiment, not selected
after observing this workload: read RPC 16.4095325 ms, write RPC 15.25458 ms, and
acknowledged snapshot/installation copy 33.335464 ms. All calibration source hashes
are in `inputs/plan.json`. These are noisy local Soft-RoCE calibration values, not
physical-RNIC constants or certified accurate future service-time predictions.

The controller estimates per-node serial work from the preceding window's routed
GET/PUT counts. It replaces candidate demand with the forecast, tries splitting
half its reads to each alternative node, and calculates the reduction in the
largest node-work estimate over three windows. The classifier weight scales that
estimated benefit. It selects the target with the greatest positive
`weighted benefit - estimated copy cost`, with deterministic tie order.
This is a shared heuristic, not an exact queueing model. Invalidation and actual
copy work still happen remotely and are included in measured replay time.

The one C++ function is `ChooseSharedCopy`. The independent Python audit recomputes
every recorded window from offered demand, actual routed reads, replica expiry and
mutation history. It checks that the accepted target and cost arithmetic agree.
Thus the comparison does not rely merely on giving several different controllers
similar names or similar parameter descriptions.

## Measurements

- `actual_rdma_batch_ms`: actual replay wall time, including real remote CRUD,
  replication, invalidation, window controls, worker creation/join, validation and logs.
- `offline_prediction_charge_ms`: measured export calls using past-only data,
  including adapter preprocessing and GPU transfers/synchronization where applicable.
- `accounted_stage_total_ms`: the sum of those two non-overlapping stage measurements.
  It is NOT measured online end-to-end model inference on the VM.
  This is serial-stage accounting; an asynchronous deployment might overlap model
  work with request serving. That overlap and the effect of late predictions on
  copy timing are not measured by frozen replay.
- Model loading, two model warm-ups, trace parsing, session setup, SSH and service
  lifecycle are excluded from the main replay value. Setup remains separately saved.
- The first 32 windows form a common no-copy prefix. Their RPC time envelope is a
  negative-control diagnostic: a large difference here cannot be a benefit of a
  predictor that has not yet acted. The post-prefix RPC envelope is also saved.
  These timestamp envelopes are diagnostics, not replacements for batch wall time.

The analysis also groups methods with identical recorded per-node RPC operation,
key, status and byte-count sequences. Large wall-time differences inside such a
group cannot be explained by different replication work. They are preserved as
a noise diagnostic rather than being presented as a predictor's speedup.
An unserved copy is one whose replica served no successful GET in this batch;
it is not automatically a false hotspot prediction, because a later write may
invalidate an otherwise useful replica. The trace deliberately preserves those
CREATE/UPDATE/DELETE interactions rather than making all hot buckets immutable.

One randomized-order run per method plus the no-copy control is the predeclared
first pass. There are no per-method confidence intervals from a single run.
All methods start fresh memory-node processes and receive byte-identical inputs.
Five processes on one memory VM and two VMs on one Windows host do not establish
five-host scaling, offered-load saturation or physical-RDMA performance.

## Completed Pilot Results

All fifteen methods and the no-copy control completed. The independent audit
recomputed all 210 controller windows and matched 34,412 measured RPCs to receiver
records. All 80 measured sessions passed the graceful-close sequence check; the
separate initial verification also passed. Every run has the same 1,904 business
operations and 1,536 successful byte-verified reads. The experiment-owned server
processes were absent after cleanup, and the VM RDMA devices remain active.

These are single-run observations, displayed in the predefined model order rather
than sorted as a leaderboard. Prediction-call cost is separate from real replay.

| Method | Actual replay (s) | Offline prediction (s) | Copies | Replica GETs |
| --- | ---: | ---: | ---: | ---: |
| No action | 30.062 | 0 | 0 | 0 |
| Last value | 36.560 | 0.0003 | 5 | 65 |
| Recent trend | 34.683 | 0.0023 | 5 | 65 |
| EWMA | 25.681 | 0.0140 | 2 | 0 |
| Ridge | 32.750 | 0.0035 | 0 | 0 |
| Small demand LSTM | 29.480 | 0.0279 | 0 | 0 |
| Recent-window | 34.553 | 0.0003 | 5 | 65 |
| Toto 4M | 35.310 | 0.8694 | 3 | 13 |
| Toto 22M | 30.100 | 1.1227 | 2 | 0 |
| Toto 313M | 26.793 | 4.6144 | 3 | 13 |
| Chronos-2 | 36.532 | 1.0699 | 3 | 26 |
| Chronos-Bolt Tiny | 26.945 | 0.6236 | 0 | 0 |
| TiRex-2 | 25.854 | 3.0925 | 5 | 26 |
| TimesFM 3 | 35.558 | 8.0737 | 3 | 13 |
| Existing persistence LSTM | 32.440 | 0.0432 | 0 | 0 |
| Utility-LSTM gate | 28.826 | 0.0431 | 0 | 0 |

No winner or percentage speedup is established by this table:

1. Six methods, including no action, Ridge, Bolt and all three LSTM rows, have
   identical recorded RPC work. Their real replay times nevertheless range from
   26.945 to 32.750 seconds. That difference cannot be attributed to different
   copying work. The complete groups are in `rpc_work_equivalence.json`.
2. The common no-copy prefix ranges from 17.153 to 25.465 seconds before any
   predictor is allowed to act. This is a direct negative-control warning about
   environmental/runtime variation. Repeated, resource-controlled runs are needed.
3. Last value, Recent-window and recent trend produce identical RPC work here.
   Toto 4M, Toto 313M and TimesFM 3 also produce one identical work plan. Larger
   models do not demonstrate a better action plan on this particular trace.
4. The existing persistence LSTM predicts only 0.566-10.365 GETs for these candidates,
   below the shared threshold of 20. Utility-LSTM's classifier scores range from
   0.000118 to 0.002255, below the common 0.5 gate. These are the directly observed
   reasons those models do not act. This does not establish that LSTM as an
   architecture cannot work; their frozen training targets/scales and this new
   synthetic transfer setting differ.
5. There are 36 copied instances across methods, of which 22 serve no successful
   replica GET. Several are immediately invalidated by a later mutation. Many
   methods repeat the same actions, so these are not 36 independent experiments.
   Hotspot persistence alone is insufficient if a bucket-wide snapshot cannot
   remain valid long enough to serve reads. Per-copy read counts are retained.

The current rule excludes buckets written in the preceding window, but it does
not forecast future writes or explicitly estimate snapshot survival time. That is
a concrete limitation exposed by the mutable CRUD trace. A next validation-only
design should investigate write/invalidation cost and target scaling, stabilize
the runtime baseline, and only then compare revised models on new workloads.
No model, rule threshold, or workload was retuned to remove these negative findings.

Sixteen focused Python tests passed. Windows shared-rule/core tests and both
Linux CTest suites passed; the full VM run additionally exercised 80 measured
protocol-v3 session closures. The final PNG was visually inspected for labels,
legends and clipping. These checks do not prove universal concurrency correctness.

## Interrupted First Attempt And Transport Fix

`vm-all-models/` is an interrupted attempt. TiRex-2 and EWMA completed, but the
Chronos-Bolt run was rejected because its sender had one more completed RPC than
the receiver's commit log. Its data and failure status are retained, not pooled
with the canonical rerun.

The observed sequence exposed a shutdown race: the client could receive the last
reply and disconnect before the receiver drained that reply's SEND completion and
logged the commit. KV protocol version 3 adds a sequenced CLOSE message. The server
handles it only after previous replies and commit logs finish, then initiates CM
disconnect. That disconnect acknowledges close to the client. The close SEND is
unsignaled; registered buffers remain alive until this acknowledgement. There is
no artificial sleep, weakened commit audit, or application data substituted from
the oracle. Replica-only protocol version 2 remains unchanged.

The canonical rerun uses the same frozen forecasts, workload and cost settings.
Both VMs use KV binary SHA256
`2bc79233f4e12c996838182dc50de62c2ad10220f195fd11114ac3cd8095b0df`.
Each accepted run must have complete sender/receiver matches and a close sequence
exactly one beyond the last business RPC on every connection. Close errors reject
the run rather than being silently ignored. Close teardown is outside batch timing.

## Files And Reproduction

Root: `results/shared-rule-2026-11-13/`.

- `inputs/`: immutable workload, offered counts, fixed model set and calibration plan.
- `forecasts/`: all fifteen frozen predictor outputs, weights/revision hashes, adapter
  descriptions, per-window timing and any export failures.
- `source-v1.tar.gz`: first attempt's source, before graceful closing.
- `source-v2-graceful-close.tar.gz`: compiled protocol/controller fix.
- `analysis-and-runner-v2.tar.gz`: audit and runner snapshot after metadata refinements.
- `vm-all-models/`: retained interrupted batch, not the canonical result.
- `vm-all-models-v2/`: complete-grid rerun destination, raw per-run logs and controls.
- `vm-all-models-v2/audit.json`: complete model grid, 210 rule decisions and
  34,412 sender/receiver matches.
- `vm-all-models-v2/plots/comparison.csv`: full exact numerical results; the PNG
  separates measured replay from offline prediction and warns against ranking.
- `vm-all-models-v2/rpc_work_equivalence.json`: identical recorded RPC workloads
  and their observed timing ranges.
- `final-source-and-analysis.tar.gz`: final source, tests, adapters, audit/plot
  code and this record. It preserves later analysis separately from the compiled
  source snapshots and does not rewrite measured inputs.

Choose a new output directory when repeating; old evidence is never overwritten:

```powershell
python -u scripts/run_shared_model_kv.py `
  --inputs results/shared-rule-2026-11-13/inputs `
  --forecasts results/shared-rule-2026-11-13/forecasts `
  --output-dir results/shared-rule-new-run --repeat 1
python scripts/analyze_shared_model_kv.py --input-dir results/shared-rule-new-run
```

The frontend and its checkpoint are not replaced. No model was trained or tuned
by this experiment, and no GitHub push is part of this stage.
