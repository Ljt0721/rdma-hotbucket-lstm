# Forecasting model screen, 12-13 November 2026

## Decision

Keep the existing production predictor unchanged for now. This screen found promising
forecasting candidates, not a proven faster KV system or a universal SOTA model.

- With six observations, EWMA had the lowest aggregate GET forecast error among the nine
  tested methods. Its persistent-hotspot F1 was also highest in that cohort.
- With 32 observations, TimesFM 3 had the lowest aggregate GET error among the twelve
  tested methods, but its lead over Toto 4M was only 0.0048 percentage points.
- Toto 4M is a more practical next challenger than the much larger candidates under this
  measured Windows runtime. Chronos-Bolt Tiny is a useful second efficiency reference.
- Toto 313M did not improve upon Toto 4M here. Larger models are not automatically better
  for these traces.
- A shared replication controller must still compare the candidate forecasts with exact
  Recent-window, reactive copying, the existing Utility-LSTM, and no adaptive copying.

All figures below describe forecasting and model-call cost, not total CRUD completion time.

## Primary Sources

| Work | Verified source | Why tested | Reading and publication boundary |
| --- | --- | --- | --- |
| Toto 2.0 | [Paper](https://arxiv.org/abs/2605.20119), [official code](https://github.com/DataDog/toto) | Observability-oriented pretraining; small and large checkpoints under one architecture | Abstract and selected architecture/evaluation sections read; cite as an arXiv report, not an invented conference acceptance |
| Chronos-2 | [Paper](https://arxiv.org/abs/2510.15821), [official code](https://github.com/amazon-science/chronos-forecasting) | Frozen multivariate forecasting without company-specific retraining | Abstract and selected method/evaluation sections read; arXiv report |
| TiRex-2 | [Paper](https://arxiv.org/abs/2607.01204), [official code](https://github.com/NX-AI/tirex-2) | Recurrent xLSTM design; potential relevance to arriving measurements | Abstract and selected architecture/streaming sections read; conference-status claims were not independently verified |
| TimesFM 3 | [Google Research announcement](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/), [official code](https://github.com/google-research/timesfm) | Recent multivariate zero-shot model | Official announcement and implementation inspected; this announcement is not a peer-reviewed paper |

The three PDFs, official Google page, download URLs, and SHA256 checksums are saved in
`../../references/foundation-models-2026-11-12/`. This is not a claim to have read every
page of all three PDFs. Authors' benchmark SOTA claims were not independently reproduced.

Seven official checkpoints were exercised: Toto 4M, 22M and 313M; Chronos-2;
Chronos-Bolt Tiny; TiRex-2; and TimesFM 3. The 2.5B Toto headline checkpoint was not tested.
Bolt is an older lightweight reference, not a new Chronos-2 size variant.

## Data And Task

The source is the project's existing Twitter cache-derived request-count corpus. Each
sample has two channels for one hash bucket: GET count and PUT count per 30-second
window. Node IDs, bucket IDs, server count, and future measurements are not model inputs.
The model predicts both channels for the next three windows, or 90 seconds. Ranking
metrics here use GET demand because the proposed copying action distributes reads.

The imported source contains 17 traces, normally the first one million requests per
trace; cluster026 contains 80,000 requests. It is a prefix of production logs, not a
complete production day. The importer aggregates operations into GET/PUT categories;
this screen is not an exact CRUD protocol replay and does not model delete semantics.
Hashing requests into 64 buckets is our experimental mapping, not the source company's
physical server layout. Short imported prefixes and sparse long traces restrict the
conclusions.

The screen uses these already-inspected traces as development data. Some retain historical
`test` labels in the older manifest; those traces are NOT an untouched final test now.
Within each trace, training target horizons end by 70% of its duration and validation
target horizons end by 85%. The remaining 15% is not evaluated by this screen, but it
must not be described as historically unseen. Legacy frozen dataset metadata says
"No final test consumed"; this means no separate final-test stage in this screen, not
that all source data were previously unseen. No source hashes or old metadata were
rewritten to conceal this distinction.

Eligible origins have at least one GET in their most recent six observed windows.
Selection uses observed history only, followed by seeded uniform sampling per trace.
Caps are 128 training and 96 validation cases per trace, with seed 42. Input windows
can overlap, so cases are correlated, not independent experimental repetitions.

| Cohort | Observed history | Training cases | Validation cases | Validation traces | Persistent-hot positives |
| --- | --- | ---: | ---: | ---: | ---: |
| Short | 6 x 30 seconds = 3 minutes | 2,048 | 1,440 | 16 | 26 |
| Long | 32 x 30 seconds = 16 minutes | 512 | 576 | 6 | 7 |

Two long-cohort validation traces have no eligible long-context training cases. The
locally trained models must transfer from the other traces. The short and long cohorts
contain different cases: their scores cannot establish a causal benefit from longer
history. Toto's low-level adapter requires complete 32-observation patches, so this
implementation refuses six-observation inputs instead of labelling invented zero
padding as observed data. This is an adapter limitation, not proof that no Toto API
can accept short histories.

For a persistent-hotspot proxy, a trace's threshold is its 95th percentile of positive
GET counts in the chronological training period only. A positive case exceeds that
threshold in at least two of its next three windows. This is a relative demand label,
NOT evidence of measured server overload. Some sparse traces have thresholds of only
two or three requests per window. Raw spikes were preserved rather than removed as
outliers. The older manifest's capacity and severe-hotspot labels are not used here.

## Comparable Settings

- Statistical baselines: last observed value; two-point linear extrapolation; EWMA with
  fixed alpha 0.3. The `recent-trend` forecast is NOT the complete C++ Recent-window
  replication policy and is not a fitted regression model.
- Ridge: alpha 1; fitted on training cases only. Small LSTM: one layer, hidden size 32,
  40 fixed epochs, AdamW, learning rate 0.003, transformed Huber loss, seed 42.
- Small LSTM is a new direct-demand forecasting baseline. It is NOT the existing
  guarded Utility-LSTM and its poor long-cohort score does not invalidate that model
  or establish that LSTMs in general fail.
- Frozen official foundation weights: no fine-tuning on validation. Each immutable
  checkpoint revision is recorded in its `metrics.json` and the audited CSV.
- Foundation models use their official normalization. Ridge and small LSTM use a
  reversible scale/log transform based on observed input only. No common future scaler.
- Median forecasts; negative request counts clamped to zero for every method.
- Chronos-2 shares information between GET and PUT within a case, not across cases
  (`cross_learning=False`). Bolt forecasts the two channels separately.
- TiRex-2 uses the native eager fallback without Triton, CUDA graphs or flex attention.
  The public forecast call recomputes history. Its minimum internal padding is 128
  observations even with `pad_context=False`. No incremental-state speedup was measured.
- TimesFM uses `use_symmetric_averaging=False`; this is not a reproduction of every
  leaderboard recipe. Its weights carry the TimesFM non-commercial license and are
  used here only for academic, non-production testing. Code and weights have different
  licenses; company deployment cannot be inferred from code availability.

The local host reports an AMD Ryzen AI 9 HX 370 CPU. The isolated environment uses
Python 3.12.12 and Torch 2.14.1+cu126, with the RTX 4060 Laptop GPU for neural inference
and small-LSTM training. The older project Python
environment and system driver were not replaced. CPU profiling uses one Torch/BLAS
thread. A 64-case forecast is four API calls of 16 cases, after two warm-ups, with five
timed repetitions. These are 64 independent bucket-origin cases, not one simultaneous
physical-node snapshot. GPU measurements synchronize and include input/output transfer.
Download, model loading, training, and compilation are outside the timed inference call
and are recorded separately where applicable. CPU results measure the current public
Python API, not an optimized Linux server implementation. They are not request latency.

## Short-History Results

WAPE is total absolute GET forecast error divided by total observed GET count. Lower
is better; it is not the percentage of perfectly predicted requests. F1 combines
missed and false persistent-hotspot alarms. With only 26 positive cases, it is
exploratory rather than a reliable cross-company ranking.

| Model | GET WAPE (%) | Persistent-hot F1 | CPU, 64 cases (ms) |
| --- | ---: | ---: | ---: |
| Last value | 7.839 | 0.471 | 0.018 |
| Recent trend | 20.251 | 0.104 | 0.081 |
| EWMA | 6.720 | 0.724 | 0.306 |
| Ridge | 7.580 | 0.702 | 0.532 |
| Small LSTM | 7.408 | 0.654 | 2.257 |
| Chronos-2 | 7.248 | 0.609 | 3,709.513 |
| Chronos-Bolt Tiny | 7.386 | 0.568 | 211.898 |
| TiRex-2 | 6.838 | 0.691 | 8,708.215 |
| TimesFM 3 | 7.267 | 0.635 | 7,939.824 |

EWMA is the strongest cheap baseline in this particular cohort. None of the tested
frozen foundation checkpoints beats its aggregate WAPE or F1 here. This result is
worth preserving, not hiding by reporting only the long-history cohort.

## Long-History Results

| Model | GET WAPE (%) | Persistent-hot F1 | CPU, 64 cases (ms) | GPU, 64 cases (ms) |
| --- | ---: | ---: | ---: | ---: |
| Last value | 7.549 | 0.387 | 0.032 | n/a |
| Recent trend | 18.828 | 0.093 | 0.045 | n/a |
| EWMA | 6.156 | 0.600 | 1.226 | n/a |
| Ridge | 19.221 | 0.186 | 1.094 | n/a |
| Small LSTM | 45.101 | 0.000 | 4.347 | 13.687 |
| Toto 4M | 5.788 | 0.571 | 215.789 | 259.627 |
| Toto 22M | 5.841 | 0.571 | 615.749 | 325.333 |
| Toto 313M | 5.836 | 0.533 | 7,424.166 | 1,058.357 |
| Chronos-2 | 5.845 | 0.571 | 4,260.387 | 769.617 |
| Chronos-Bolt Tiny | 5.802 | 0.571 | 215.835 | 214.582 |
| TiRex-2 | 5.840 | 0.615 | 8,975.909 | 871.722 |
| TimesFM 3 | 5.783 | 0.667 | 10,039.584 | 2,666.094 |

Toto 4M's aggregate WAPE is about 5.97% lower relative to EWMA's WAPE. That is an error
reduction, NOT a 5.97% KV performance gain. Its F1 is lower than EWMA's. TimesFM's lead
in WAPE is too small for a strong superiority claim without more data.

There are only seven positives. TimesFM has 5 true positives, 3 false positives and
2 false negatives; Toto 4M has 4, 3 and 3; EWMA has 6, 7 and 1. A single classification
changes F1 substantially. Forecast-error, missed-hotspot and false-copy objectives
therefore give different rankings.

Aggregate WAPE also emphasizes high-volume traces. The equal-trace mean WAPE is
69.617% for EWMA, 63.552% for Toto 4M, 63.242% for Chronos-2 and 64.080% for TimesFM.
Several sparse traces exceed 100% WAPE. `by_trace.csv` preserves those failures.
It would be misleading to describe all traces as having approximately 6% error.

## CPU Graph Experiment

The accepted fixed-shape export is `toto4m-cpu-graph-v5/result.json`. It lowers the
two unit-scaling libraries' custom autograd wrappers to their exact forward operation
inside a guarded inference-only export context. Installed dependencies and training
semantics are not modified. Before tracing, outputs are bitwise equal on all 576 cases.
After tracing, each graph is saved and loaded again from disk before evaluation.

| Same-process measurement | CPU median (ms) |
| --- | ---: |
| Eager Toto 4M, 64 cases | 202.549 |
| Reloaded graph, 64 cases | 110.111 |
| Reloaded graph, one case | 7.799 |

The paired model-call speed ratio is 1.840x (about 45.6% less elapsed time), not KV
throughput improvement. Maximum absolute forecast difference is 0.0004883 requests,
within the fixed `rtol=0.001, atol=0.001` tolerance. WAPE and all 576 hotspot classifications
match the eager result, including its seven positive predictions. Zero, constant,
training, one-case and partial-batch probes pass.
Only context 32, two channels, horizon 3, and batch sizes 1 or 16 are supported; smaller
microbatches are padded with duplicate cases and the extra outputs are discarded.

The experiment uses one CPU thread, two warm-ups and five repetitions, with eager
timed before the graph. This is a preliminary local timing, not a confidence interval
from interleaved independent trials. Conversion takes 9.851 seconds and is outside
the inference timing. TorchScript is deprecated in this Torch version; this artifact
demonstrates possible overhead reduction, not a production deployment recommendation.
Do not infer speedup by comparing the graph against another screen's GPU-to-CPU timing.
Failed attempts and partial files are retained and must not be used as accepted graphs.

## What This Means For The FYP

The central question remains whether future read demand justifies a replica after
copying, invalidation, metadata, model inference, and wasted-copy costs are counted.
Foundation forecasting is a possible component, not the research contribution by itself.

The current measurements do not establish that any candidate beats Recent-window in
the complete system. They also do not update or reaffirm the older 1.761% simulated
gain. See `paper-baseline-experiment-2026-11-08.md` and `remote-kv-implementation.md`
for later accounting and actual remote-CRUD limitations. Neither a forecast score
nor a sequential RDMA correctness run proves benefit under concurrent overload.

The next controlled experiment should:

1. Freeze the candidate set and settings before opening a new, uninspected trace set.
   Use more of the original dense request logs and record dataset hashes and exclusions.
   Do not continue tuning on a nominal test set after observing its results.
2. Replay offered GET/PUT demand, before routing changes it. Predict demand persistence,
   then map it to measured node capacity in a separate controller. Feedback from read
   splitting must not be mistaken for disappearance of the original demand.
3. Keep the exact same cost-aware controller, placement, TTL, consistency rules and
   memory budget for EWMA, Toto 4M and the existing Utility-LSTM. Include exact
   Recent-window, reactive copying, and no adaptive copying. Model-free no-action
   measurements must remain in the output, not be replaced with a forecast baseline.
4. Use identical ordered CRUD traces and concurrent clients; measure completed work,
   correctness and actual elapsed time including inference and replication work.
   Count rejected or unfinished requests instead of appearing faster by dropping work.
5. Report paired results per independent trace and repeat run, including regressions.
   Two VMs on one host validate software and contention, not five independent RNIC
   servers or a cross-datacenter deployment. Physical-RDMA claims need actual RNIC data.

## Artifacts

- Canonical short cohort: `results/foundation-screen-2026-11-12/context6-v2/plots-combined/`.
- Canonical long cohort: `results/foundation-screen-2026-11-12/context32-v3/plots-combined/`.
- Each model: `metrics.json`, `predictions.npz`, `cases.csv`, `by_trace.csv`.
- Inputs: `data/training/foundation-screen-2026-11-12/context6/` and `context32/`.
- Run settings record data/source hashes, runtime versions and GPU; model metrics record
  immutable checkpoint revisions. Recompute audits with `scripts.summarize_forecaster_screen`.
- Dependency snapshot: `results/foundation-screen-2026-11-12/requirements-lock.txt`.
  Its TimesFM entry is a local path; portable recreation needs the pinned repository
  commit described in the result README, not that machine-specific URL.
- Final source snapshot: `results/foundation-screen-2026-11-12/screen-source-final.tar.gz`.
  It includes the final pinned adapters, audit code, export experiment, tests and notes.
- Verification: all nine short and twelve long saved model outputs passed metric
  recomputation. The graph audit verified serialized-file hashes and all 576 hotspot
  classifications against the screened checkpoint. Eight focused tests passed in
  both the original Python environment and the isolated forecasting environment.
  Both generated comparison PNGs were visually inspected for labels and clipping.
- No dashboard wiring, VM deployment or production-predictor replacement was performed
  by this screen. The added model adapters and results are local; they have not been
  pushed to GitHub as part of this task.
