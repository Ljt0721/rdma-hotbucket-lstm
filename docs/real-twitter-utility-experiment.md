# Real Twitter Trace Utility Experiment

## Research question

Can a low-frequency learned controller reduce total request completion time by adding only those
bucket replicas that are likely to repay measured copy cost, while preserving a strong
Recent-window baseline?

This experiment does not claim to reproduce Twitter's production placement or hardware. It keeps
the request counts and operation mix from the public Twitter cache traces, maps keys to 64 hash
buckets and five simulated memory nodes, and evaluates copies with the simulator service model and
the measured Soft-RoCE copy-cost model.

## Data and split

- Observation window: 30 seconds.
- Model input: six recent windows, or three minutes of bucket and node measurements.
- Prediction horizon: the next three windows, or 90 seconds.
- Development corpus: 17 imported Twitter cluster traces.
- Chronological split within each trace: first 70% training, next 15% validation, final 15% test.
- Independent confirmation: ten longer Twitter clusters that were never imported into the
  development corpus.

The real request traces are not direct copy labels. Paired counterfactual replay therefore runs the
same future requests once without a copy and once with the best available copy target. Net utility
is `no-copy completion time - copy completion time`, including the calibrated 4 MiB copy cost.

The label generator produced 82,893 candidate labels. After matching the sequence dataset and its
current-hotspot requirement, the model used 24,312 training labels, 5,853 validation labels, and
5,866 test labels. The respective positive counts were 22, 9, and 9. This extreme imbalance is a
property of the measured cost setting: most observed hotspots do not last long enough to repay a
4 MiB copy.

## Model and controller

The selected neural model is a one-layer, 32-unit Utility-LSTM with 5,186 parameters. It was trained
on an RTX 4060 with classification, signed utility regression, and decision-regret losses. Seed 42
reached its best validation regret at epoch 115 in 104.17 seconds.

The frozen model's offline test classification found all nine beneficial candidates and produced
three false positives: precision 0.75, recall 1.00, and F1 0.857. These figures only check the model;
the thesis result is the full replay time after copying and inference cost.

The final guarded-residual controller follows this sequence:

1. Preserve any copy already selected by the cost-aware Recent-window baseline.
2. When that baseline does not act, use a cheap rule to retain at most two currently busy buckets.
3. Calculate an optimistic placement bound with 100% hotspot probability. Skip LSTM if even this
   bound cannot repay copy cost.
4. Run one-candidate LSTM inference only for a surviving candidate. The interleaved CPU benchmark
   measured a 0.09815 ms median inference time.
5. Add a residual copy only when model probability is at least 0.50 and estimated placement utility
   is at least 100 ms above copy cost.

The 100 ms safety margin preserved the validation gain. However, it was proposed after inspection
of the first test replay, so its result on that same test interval is post-hoc. The independent
cluster confirmation is the proper check of the finalized controller.

## Development results

| Stage | Recent-window (ms) | Utility-LSTM (ms) | Weighted change |
|---|---:|---:|---:|
| Validation, 13 traces | 78,023.844 | 77,871.300 | +0.196% |
| First untouched test, no 100 ms margin | 57,789.184 | 57,332.684 | +0.790% |
| Post-hoc test with 100 ms margin | 57,789.184 | 57,315.312 | +0.820% |

On the first untouched test, paired mean improvement was 0.997%, with a 95% bootstrap interval from
-0.115% to 3.108%. The interval includes zero. The main improvement came from one correct residual
copy on `twitter-cluster053`; one marginal false-positive copy on `twitter-cluster017` caused a
small loss.

GRU and LightGBM were also tested. GRU had the same classification confusion matrix but slower
single-candidate inference. LightGBM trained in 0.58 seconds and inferred 64 candidates in a 0.2213
ms median, but its validation and test F1 were only 0.706. Neither replaced Utility-LSTM after the
validation comparison.

## Independent confirmation

The finalized controller was frozen before importing ten longer unseen clusters:
`019`, `020`, `022`, `024`, `030`, `032`, `034`, `035`, `042`, and `044`.

| Policy | Total completion time (ms) | Copies per trace | Weighted change vs Recent-window |
|---|---:|---:|---:|
| No action | 359,840.342 | 0.0 | -27.80% |
| Recent-window | 281,578.288 | 2.1 | 0.00% |
| Guarded-residual Utility-LSTM | 276,618.964 | 2.5 | +1.761% |

The learned controller saved 4,959.324 ms in aggregate. It improved two traces, tied four, and was
slower on four only by accumulated 0.09815 ms per-candidate inference charges. Paired mean
improvement was 1.296%; the 95%
bootstrap interval was -0.001% to 3.810%, so the result remains suggestive rather than statistically
conclusive.

On `twitter-cluster024`, Recent-window made no copy, while the learned controller added three
high-margin copies. On `twitter-cluster044`, it preserved the baseline actions and added one copy.
These two traces account for the confirmation gain.

## Reproduction

The primary result files are:

- `results/real-trace-utility-validation/guarded-residual-p50-margin100/`
- `results/real-trace-utility-test/guarded-residual-p50-frozen/`
- `results/real-trace-utility-test/guarded-residual-p50-margin100-posthoc/`
- `results/real-trace-utility-confirmation/unseen-long-frozen/`

The confirmation replay command is:

```powershell
python scripts/run_real_trace_evaluation.py `
  --executable build-hybrid/hotbucket_sim.exe `
  --manifest data/traces/twitter/confirmation-long/manifest.json `
  --prediction-file data/predictions/twitter-utility-lstm-confirmation-long.csv `
  --output-dir results/real-trace-utility-confirmation/unseen-long-frozen `
  --evaluation-start-fraction 0 --evaluation-end-fraction 1 `
  --lstm-min-probability 0.50 `
  --lstm-inference-cost-ms 0.09815 `
  --lstm-hybrid-mode guarded-residual `
  --lstm-min-placement-utility-ms 100 `
  --policies no-action recent-window lstm
```

## Claim boundary

The experiment supports a narrower claim: under this simulator, hash mapping, 4 MiB bucket size,
and measured Soft-RoCE copy-cost model, a guarded residual Utility-LSTM reduced aggregate replay
time on one independent set of longer public request traces. It does not yet prove a consistent
per-trace advantage, production Twitter improvement, or physical-RNIC request-path speedup. More
unseen long traces and a hardware RDMA replay are still required.
