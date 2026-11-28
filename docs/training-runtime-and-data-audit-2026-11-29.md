# Training runtime and workload alignment, 29 November 2026

## What changed

- Keep small training arrays on the selected device instead of copying each batch.
- Accumulate detached losses on device, with one training-loss read per epoch.
- Keep validation tensors/masks resident; retain the existing early-stopping rule.
- Optional fused AdamW, with explicit recording of its numerical differences.
- `--device auto` selects fused CUDA for LSTM/GRU and CPU for the small MLP.
  Explicit `--device cpu` and `--device cuda` remain available. This rule is based
  on the current 32-hidden-unit models, not a universal hardware recommendation.
- Record whole-GPU samples every 500 ms, per-fit device/settings, throughput and
  PyTorch peak allocation. Whole-device samples include desktop/other applications.
- Parallelize original-trace preparation with a bounded worker pool (four here).
- Preserve originals and old results. No dashboard, VM protocol or controller default
  was changed in this round. Training improvements are not remote-KV improvements.

## Controlled hardware test

Three models, five runtime settings and three repeats: 45 fits per round. Each fit
uses the same initial weights, permutation, 12 epochs, batch size 256 and 576 updates.
Warmup/staging are separate; timed GPU loops explicitly synchronize. Two rounds are
retained, not just the fastest one. The streamed reference retains per-batch copies
and loss reads but excludes the old DataLoader collation cost.

Verified round, training-loop mean seconds (standard deviation is in the CSV/plot):

| Model | CPU / 1 thread | CPU / 4 threads | CUDA streamed | CUDA resident | CUDA resident + fused |
| --- | ---: | ---: | ---: | ---: | ---: |
| LSTM | 2.133 | 1.555 | 2.280 | 2.304 | 1.504 |
| GRU | 2.003 | 2.567 | 2.474 | 2.130 | 1.628 |
| MLP | 0.553 | 0.551 | 1.455 | 1.508 | 0.963 |

Fused CUDA reduces mean LSTM/GRU loop time by approximately 34% versus streamed CUDA
in this round. It does not beat CPU for every model. Resident-only speedup is **not
stable**: the first round showed about 31% lower LSTM time, but the verified round
did not. Laptop scheduling/other workloads remain a source of variability.

Resident and streamed CUDA produced identical checked predictions in both rounds.
Fused LSTM predictions differ by up to 0.000269 normalized reads after 12 epochs,
failing the strict benchmark equivalence tolerance. This is recorded, not rounded
away. Fused training is an optional numerical implementation, not bitwise equivalence.

Verified monitor: 177 whole-device samples, mean utilization 19.7%, maximum 79%.
The interval includes CPU fits; it is not training-only utilization. These networks
use only tens of MiB of PyTorch allocation and are launch/coordination-heavy; filling
8 GB of VRAM or reaching 100% utilization is not an objective.

The first profiler trace export failed because Kineto could not open the Unicode
workspace path. Its timing and operation tables remain valid; a temporary ASCII
path plus normal file move fixed export. Verified traces are retained locally.
They are not claimed as available in the first attempt.

## Label correctness and the negative result

The former label discarded all GETs in the first future window containing a write.
The new label counts GETs before that write, using stable `(timestamp, original row)`
ordering. All 16,080,000 accepted original requests were checked against the original
aggregate grid. There are 1,001 adjacent timestamp inversions; they are sorted, not
dropped. Same-second ordering is still only the released file order. Operation
success, actual cache hits and real distributed happens-before are unavailable.
Earlier metadata's top-level phrase "file order" is imprecise; its per-source
`ordering` fields record the actual stable timestamp/row sorting. New metadata uses
the explicit wording. Saved targets/results were not relabelled again.
Every observed non-read invalidates the entire bucket, matching our current policy.
TTL expiry and other eviction causes are not represented by this target.

For exactly the same 3,472 public validation cases, 967 labels changed. Total useful
offered reads rose from 4,987 to 8,949. Features, cases, splits and synthetic samples
were checked identical. Two full cohorts (nine neural fits and one LightGBM each)
use the same new runtime, fused settings and shuffle schedule. Both are evaluated
against **the same corrected truth**, not different target definitions.

Public WAPE averaged over three seeds: LSTM 116.49% (old-label control) versus
118.34% (corrected-label training); GRU 111.69% versus 116.50%. Write-aware EWMA is
92.27%; the zero predictor is 100%. Thus fixing the label did **not** establish a
learned advantage. Combined-domain scores are dominated by high-volume synthetic
examples and cannot override the public-domain negative result. Seed variation is
not uncertainty across independent datasets. These are development results only.

## More important mismatch: training candidates and invalidation granularity

Only 8/3,472 old public validation examples have at least 20 observed GETs in the last
window; the median is three. A per-trace percentile selected mostly quiet buckets,
whereas the remote controller uses a fixed 20-GET candidate threshold. Relative
features allow scale transfer, but do not prove that noisy, low-count histories
represent the read-heavy operating regime. This is a measured data mismatch, not
proof that it alone causes the model deficit.

An exploratory rehash audit covers all 17 sources with the same requests and fixed
candidate rule (last GET >= 20, last PUT = 0). It uses only the development interval
[70%,85%), six history windows and three future windows, each 30 seconds.

| Buckets | Eligible cases | Future windows contain a mutation | Useful / offered future GETs |
| --- | ---: | ---: | ---: |
| 64 | 119 | 95.80% | 24.60% |
| 256 | 1,525 | 67.21% | 54.94% |
| 1,024 | 4,037 | 48.55% | 72.80% |

The populations change when buckets change, so this is not a paired model-speedup
measurement. It supports testing finer replication/invalidation units, while copy
bytes, metadata, TTL and actual completion time still require physical replay.
DistCache's cache-coherence discussion supports considering replication and write
costs, but its switch-based topology is not reproduced by this audit.

## Aligned 1,024-bucket development training

Rebuilt the original requests into 1,024 buckets and checked that folding their
counts back into 64 buckets reproduces every old bucket/window/operation count.
Candidates use the same fixed 20-GET/no-recent-PUT rule rather than a per-trace
percentile. This does not assert that 20 requests constitute physical overload.
Past-only relative features still contain no node IDs or bucket IDs. Split borders
and synthetic series/seeds are unchanged; the real candidate population is new.

There are 6,712 public training and 2,943 public validation cases, plus 3,954/1,007
synthetic cases. All public candidates meet the fixed observed-demand rule. Nine
neural fits and one LightGBM fit completed; automatic scheduling used GPU LSTM/GRU
and CPU MLP. Neural fit-stage wall times total 40.35 seconds, not GPU-active time.

| Predictor | Public WAPE (%) | Synthetic WAPE (%) |
| --- | ---: | ---: |
| Recent-window | 75.79 | 54.33 |
| EWMA | 50.90 | 36.52 |
| Write-aware EWMA | 43.50 | 37.32 |
| LSTM, three-seed mean | 42.04 | 38.88 |
| GRU, three-seed mean | 42.02 | 39.17 |
| MLP, three-seed mean | 42.09 | 39.12 |
| LightGBM | 42.37 | 39.06 |

This is a modest public forecast-error advantage over write-aware EWMA (about
1.46 percentage points for LSTM), **not** a completion-time improvement. Synthetic
EWMA remains better. The selected neural checkpoint uses validation ratio-MSE,
which is not necessarily the WAPE-best seed. Do not select the best seed after
looking at remote times. Larger bucket count, candidate filtering and label
changes are a joint data redesign, not isolated evidence for one model feature.
The 64- and 1,024-bucket WAPEs have different populations and must not be treated as
a paired improvement. No new remote replay is warranted solely by the WAPE table.

## Next experimental priority

Train on candidates that match the deployed decision rule, measure their useful
read lifetime (now implemented in development), and test granularity alongside
model choice in the actual KV path. Then freeze candidates
before replaying the same CRUD sequence through no action, Recent-window, EWMA and
learned methods. Keep actual copy/metadata costs, model call costs and total measured
completion time. Do not tune against a consumed final test. No new VM speedup,
physical-RNIC result, 100,000-entity result or SOTA claim is made by this record.

## Reproduction

Choose new output folders; commands refuse to overwrite existing evidence.

```powershell
python scripts/benchmark_training_runtime.py --dataset data/training/replica-survival-mixed-2026-11-29 --output-dir results/new-hardware-test --epochs 12 --repeat 3 --profile
python -m ml.replica_survival prepare --output-dir data/training/new-severe1024 --label-mode request-order --bucket-count 1024 --candidate-threshold 20 --preparation-workers 4 --synthetic-train-series 128 --synthetic-validation-series 32
python -m ml.replica_survival train --dataset data/training/new-severe1024 --output-dir results/new-model-test --device auto --loss ratio-mse --epochs 80
python scripts/audit_survival_models.py --dataset data/training/new-severe1024 --models results/new-model-test
```

Primary sources consulted:
- [PyTorch performance tuning](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html): synchronization and transfer costs.
- [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html): fused optimizer semantics; tested with installed PyTorch 2.5.1, not assumed from newer examples.
- [Twitter's released trace documentation](https://github.com/twitter/cache-trace): second-resolution request fields and production-cache scope.
- [DistCache, FAST 2019](https://www.usenix.org/system/files/fast19-liu.pdf), Section 2.2: replication/coherence trade-offs, not evidence for an LSTM advantage.
