# LSTM training pipeline

This directory turns the simulator's fixed GET/PUT demand into a trainable hot-bucket model. It is
offline: training and inference are not placed in the per-request RDMA path.

For the separate November foundation-model screen, see
[`../docs/foundation-model-screen-2026-11-13.md`](../docs/foundation-model-screen-2026-11-13.md).
Those frozen forecasting checkpoints do not replace this Utility-LSTM pipeline or
establish an end-to-end KV speedup.

## What one sample means

The simulator records one row for each active bucket in every 30-second observation window. The
model input is six consecutive rows for the same bucket, or three minutes of recent history. Each
row contains five measured values:

1. GET count;
2. PUT count;
3. GET ratio within that bucket;
4. the bucket's share of all requests;
5. logical load of the bucket's home node.

By default, the answer used during training is taken from the next window. The model learns two
outputs:

- whether the future GET count crosses the severe-hotspot threshold;
- what share of all requests will be GETs for that bucket.

The first output helps reject weak events. The second gives the later cost-aware policy a demand
estimate. Neither output directly commands replication.

An optional persistence mode changes the question from hotspot onset to hotspot duration. It keeps
only samples whose latest observed window is already severe, labels a sample positive when a chosen
number of future windows remain severe, and predicts mean GET share across that horizon. For the
three-window experiment, use:

```powershell
python -m ml.build_dataset `
  --raw-dir data/traces/formal/raw `
  --output-dir data/training/persistence-3w `
  --sequence-length 6 `
  --prediction-horizon-windows 3 `
  --minimum-persistent-hot-windows 2 `
  --require-current-hotspot
```

This mode deliberately acts after the first overload observation. Its purpose is to avoid paying
copy cost for a short spike while protecting the remaining windows of a sustained hotspot.

## Files

- `generate_traces.py`: runs the C++ simulator in `--trace-only` mode for six workload patterns.
- `dataset.py`: creates rolling sequences, future labels, train-only preprocessing, and saved
  NumPy splits. Cleaned datasets also retain the unmodified features as `x_raw`.
- `build_dataset.py`: command-line entry point for dataset construction.
- `audit_twitter_trace.py`: validates official Twitter rows and writes a data-quality report.
- `model.py`: LSTM, causal TCN, TSMixer, and DLinear models with shared output semantics.
- `train.py`: generic neural-model training with class weighting, gradient clipping, validation early stopping,
  checkpointing, terminal/file logging, and held-out prediction export.
- `train_gbdt.py`: LightGBM hotspot, conditional-load, and hotspot-duration training.
- `predict_gbdt.py`: fixed-horizon or duration-aware LightGBM prediction export.
- `export_predictions.py`: loads the frozen checkpoint and writes only the fields needed by C++.
- `benchmark_inference.py` and `benchmark_gbdt_inference.py`: measure one controller pass over ten
  bucket sequences.

## Data separation

For each trace, target windows are divided in their original order: first 70% for training, next
15% for validation, and final 15% for testing. Context windows may look backward across a boundary,
but their target always belongs to exactly one split. Mean and standard deviation are calculated
from training inputs only. Batches are shuffled only after this temporal separation.

Every policy will later replay the same test requests. A policy may change the serving node, but it
cannot rewrite the original request sequence used as model input.

## Commands

From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
python -m pip install -r ml/requirements.txt
python -m ml.generate_traces --traces-per-pattern 4 --windows 180
python -m ml.build_dataset
python -m ml.train
```

For the larger formal simulation corpus used during development:

```powershell
python -m ml.generate_traces --output-dir data/traces/formal/raw `
  --traces-per-pattern 8 --windows 240 --base-seed 12026
python -m ml.build_dataset --raw-dir data/traces/formal/raw `
  --output-dir data/training/formal
python -m ml.train --dataset-dir data/training/formal `
  --output-dir models/lstm/formal --epochs 60 --patience 8 `
  --batch-size 256 --device cuda
```

The readable log can be followed from another PowerShell terminal while training:

```powershell
Get-Content models/lstm/formal/training.log -Wait
```

`events.jsonl` records the same run as structured events. It includes the environment and command
settings, every epoch, every best-checkpoint update, early stopping, and the final result.

Generated files are intentionally ignored by Git:

```text
data/traces/raw/*.csv       policy-independent simulator rows and manifest
data/training/*.npz         normalized train, validation, and test arrays
data/training/metadata.json feature statistics and sample counts
models/lstm/hotbucket_lstm.pt
models/lstm/metrics.json
models/lstm/training_history.csv
models/lstm/training.log
models/lstm/events.jsonl
models/lstm/test_predictions.csv
```

Classification precision, recall, and F1 are model checks, not the final thesis claim. The final
claim depends on whether replaying fixed test requests with prediction and copying reduces total
completion time after copy and metadata costs are included.

The architecture comparison confirms why this distinction matters. LightGBM has strong held-out
hotspot scores, while DLinear has much weaker F1 but a similar end-to-end completion time. A later
paired counterfactual experiment trains models on the time saved by copying instead. Utility LSTM
is now the fastest learned candidate, but it still does not significantly beat recent-window on
the fresh-seed system replay. See `docs/model-comparison-experiment.md` for the controlled setup
and confidence intervals.

## Counterfactual utility experiment

Generate paired labels by replaying identical future requests with no copy and with one isolated
copy. The measured Soft-RoCE cost model is included in each copied outcome:

```powershell
python scripts/generate_counterfactual_labels.py `
  --manifest data/traces/formal/raw/manifest.csv `
  --output-dir data/training/utility-labels/formal `
  --rdma-calibration results/rdma-calibration/summary.json

python -m ml.train_utility_lstm `
  --dataset-dir data/training/persistence-3w `
  --labels data/training/utility-labels/formal/labels.csv `
  --output-dir models/comparison/persistence-3w/utility-lstm
```

The utility label is simulator-derived evidence, not an observed production counterfactual. The
model predicts whether copying should repay its measured cost; the topology controller still
chooses the destination node.

The current formal test interval has already been evaluated. Further model changes must use
training and validation data only, followed by a new untouched final test corpus. Repeatedly tuning
against the existing formal test results would make the reported comparison optimistic.

## Twitter production trace experiment

The repository also supports the public Twitter in-memory cache traces released with the OSDI
2020 workload study. The local copy is intentionally excluded from Git because the 54 sample
files occupy about 2.9 GiB. Download it once:

```powershell
git clone --depth 1 https://github.com/pelikan-io/cache-trace.git third_party/cache-trace
```

Convert selected production samples into 30-second, 64-bucket traces. Keys are mapped with CRC32
and buckets are assigned to five simulated home nodes. This preserves the real request order and
operation mix, but it does not claim to reproduce Twitter's original node placement.

```powershell
python -m ml.import_twitter_trace `
  --source-dir third_party/cache-trace/samples/2020Mar `
  --output-dir data/traces/twitter/raw `
  --train-clusters 003 004 007 010 013 017 026 037 039 048 053 054 `
  --validation-clusters 031 045 049 `
  --test-clusters 038 050
```

For the local-cluster experiment, build chronological train, validation, and test samples from a
single cluster. Six past windows represent three minutes. A positive label means that at least two
of the next three windows remain severe.

```powershell
python -m ml.build_dataset `
  --raw-dir data/traces/twitter/raw `
  --trace-files twitter-cluster045.csv `
  --output-dir data/training/twitter-cluster045 `
  --sequence-length 6 --prediction-horizon-windows 3 `
  --minimum-persistent-hot-windows 2 --require-current-hotspot `
  --ignore-dataset-split `
  --feature-names get_to_threshold_ratio put_request_share read_ratio request_share home_node_logical_load_ratio cluster_request_rate_ratio

python -m ml.train `
  --dataset-dir data/training/twitter-cluster045 `
  --output-dir models/lstm/twitter-cluster045-balanced `
  --epochs 60 --patience 8 --batch-size 256 --device cuda

python -m ml.evaluate_persistence_baselines `
  --dataset-dir data/training/twitter-cluster045 `
  --output results/twitter-baselines-cluster045.json
```

The current results and their limitations are recorded in
`docs/twitter-real-trace-training.md`. Model scores remain intermediate evidence; the final claim
still requires replaying identical requests through each replication policy and including copy
cost in total completion time.

## Held-out topology experiment

The topology experiment maps the same production request stream into several Node/Bucket layouts.
Training, validation, and test topologies are disjoint, so the final test reuses one frozen model:

```powershell
python -m ml.build_topology_corpus

python -m ml.build_dataset `
  --raw-dir data/traces/twitter/topology `
  --output-dir data/training/twitter-topology-transfer `
  --sequence-length 6 --prediction-horizon-windows 3 `
  --minimum-persistent-hot-windows 2 --require-current-hotspot `
  --feature-names get_to_threshold_ratio bucket_request_to_average_ratio read_ratio home_node_logical_load_ratio home_node_to_average_load_ratio cluster_request_rate_ratio

python -m ml.train `
  --dataset-dir data/training/twitter-topology-transfer `
  --output-dir models/lstm/twitter-topology-transfer `
  --epochs 60 --patience 8 --batch-size 512 --device cuda

python -m ml.evaluate_persistence_baselines `
  --dataset-dir data/training/twitter-topology-transfer `
  --prediction-csv models/lstm/twitter-topology-transfer/test_predictions.csv `
  --output results/twitter-topology-transfer-comparison.json
```

The LSTM never receives Node ID, Bucket ID, Node count, or Bucket count. It uses ratios with the same
meaning under each topology. Changing Bucket count still requires six new observation windows
because rehashing changes bucket membership, but it does not require retraining the checkpoint.

## Audited preprocessing experiment

The source trace can be audited without modifying it:

```powershell
python -m ml.audit_twitter_trace --clusters cluster045 `
  --output results/data-cleaning/twitter-cluster045-audit.json
```

Optional feature cleaning is fitted on the training split only. This command caps only the outer
0.1% of training feature values and then applies standard scaling:

```powershell
python -m ml.build_dataset `
  --raw-dir data/traces/twitter/topology `
  --output-dir data/training/twitter-topology-transfer-winsorized `
  --sequence-length 6 --prediction-horizon-windows 3 `
  --minimum-persistent-hot-windows 2 --require-current-hotspot `
  --feature-names get_to_threshold_ratio bucket_request_to_average_ratio read_ratio home_node_logical_load_ratio home_node_to_average_load_ratio cluster_request_rate_ratio `
  --scaler standard --clip-lower-quantile 0.001 --clip-upper-quantile 0.999
```

The raw audit, four controlled preprocessing variants, measured results, and claim boundary are in
`docs/data-cleaning-experiment.md`. The experiment improved the conservative gate's test F1, but it
did not improve default-threshold F1 or test loss. End-to-end request replay is still required.
