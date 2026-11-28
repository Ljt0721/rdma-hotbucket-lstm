# Pre-hot Utility-LSTM Experiment

## Why this experiment was needed

The first Utility-LSTM learned whether copying an already severe bucket would save time. Its
checkpoint also required the current bucket to exceed the severe threshold before the controller
could act. Trace inspection showed a repeated one-window delay: Recent-window copied a rising
bucket at window 171, while Utility-LSTM waited until window 172 after the overload appeared.
That behavior did not test the project's intended proactive prediction claim.

The revised method considers at most two candidate buckets per window. Candidates are ranked by
the larger of their current GET count and one-step recent trend, and must currently reach at least
25% of the severe threshold. For each candidate, the simulator replays the next three windows with
and without a copy. The label is the no-copy completion time minus the best-copy completion time,
including the measured Soft-RoCE copy cost. The LSTM therefore learns copy net utility before or
after the threshold, rather than learning hotspot status alone.

## Data and frozen settings

- Six recent 30-second windows and the same five relative load features are used.
- The corrected formal corpus produced 17,040 candidate labels; 8,399 had positive copy utility.
- There were 7,869 labels below the severe threshold, but only 1,061 were beneficial. This makes
  pre-hot copying a selective decision rather than an always-copy rule.
- The model is a one-layer, 32-hidden-unit LSTM with 5,058 parameters.
- Validation classification F1 was 96.79%, and regression utility-sign accuracy was 95.58%.
  Test classification F1 was 97.57%, and regression utility-sign accuracy was 96.27%.
- Median one-thread CPU inference for two candidates was 0.0942 ms.
- Validation froze top-K=2, minimum current-load ratio=0.25, probability gate=0, and predicted-GET
  gate=0. Positive predicted utility and the controller's copy-cost check still had to pass.

During reproducibility review, candidate filtering was corrected so both label generation and
inference filter the minimum current load before taking top-K. The model was retrained after this
change. An earlier seed-62026 confirmation run was therefore treated as exploratory and excluded
from the final claim; the seed-72026 corpus below was generated only after the corrected model and
gates were frozen.

The final confirmation corpus contains 48 newly generated 240-window traces with seeds beginning
at 72026. It was not used for training, architecture choice, candidate-rule choice, or threshold
tuning. The final 15% of every trace was evaluated once. All policies replayed identical requests
and used the measured p50 Soft-RoCE cost model: 2.337 ms fixed cost plus 82.978 ms/MiB.

## Frozen confirmation result

| Method | Mean completion | Mean copies | Mean improvement vs no action |
|---|---:|---:|---:|
| Pre-hot Utility-LSTM | 17,350.62 ms | 8.33 | 61.21% |
| Recent-window | 17,937.62 ms | 8.10 | 56.64% |
| Reactive | 18,248.78 ms | 8.38 | 57.19% |
| No action | 48,307.89 ms | 0.00 | 0.00% |

Pre-hot Utility-LSTM reduced the arithmetic mean by 587.00 ms, or 3.27%, relative to
Recent-window. The paired per-trace mean improvement was 7.51%, with a bootstrap 95% interval from
3.84% to 11.71%. The interval does not cross zero. It won 19 traces and lost 29 because many
burst, stable, and random traces made the same copy decisions; the LSTM then lost about 0.09 ms per
window to inference. Large improvements on ramp and gradual traces outweighed those small losses.

| Pattern | Pre-hot Utility-LSTM | Recent-window |
|---|---:|---:|
| Ramp | 9,498.58 ms | 11,147.96 ms |
| Gradual | 13,713.59 ms | 15,298.82 ms |
| Step | 24,420.52 ms | 24,591.87 ms |
| Random | 26,655.64 ms | 26,778.45 ms |
| Burst | 12,306.30 ms | 12,302.91 ms |
| Stable | 17,509.13 ms | 17,505.74 ms |

## Reproduction

The corrected label file is deterministic; its SHA-256 is
`3D2524C11438AC0DF1C2BBFF215BEBFB7D9D589FAA38AFE449929C5FF9D4157B`.

```powershell
python scripts/generate_counterfactual_labels.py `
  --executable build-hybrid/hotbucket_sim.exe `
  --manifest data/traces/formal/raw/manifest.csv `
  --output-dir data/training/utility-labels/prehot-formal-corrected `
  --rdma-calibration results/rdma-calibration/summary.json `
  --horizon 3 --prehot-top-k 2 --prehot-min-current-ratio 0.25

python -m ml.train_utility_lstm `
  --dataset-dir data/training/prehot-3w `
  --labels data/training/utility-labels/prehot-formal-corrected/labels.csv `
  --output-dir models/comparison/prehot-3w/utility-lstm-seed42-corrected `
  --epochs 160 --patience 20 --batch-size 128 --hidden-size 32 `
  --device cuda --seed 42 --allow-partial-labels
```

## Claim boundary

This result establishes an improvement in the controlled mathematical service-time simulator with
a measured Soft-RoCE copy-cost model. It does not yet establish the same percentage on physical
RNIC hardware, production CRUD traces, a 100,000-entity deployment, or unseen workload families.
The next physical experiment should replay the frozen policies through the persistent RDMA WRITE
path and report both transport measurements and complete workload time.

Raw outputs are stored in `results/model-comparison/prehot-confirmation-corrected-p50/`. The
frozen model is in `models/comparison/prehot-3w/utility-lstm-seed42-corrected/`, and the
independent traces are in `data/traces/prehot-confirmation-corrected/raw/`.
