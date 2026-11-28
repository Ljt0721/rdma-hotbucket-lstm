# Experiment index: 2026-11-08

The canonical batches are `model-repeated/` and `vm-repeated/`. See
[`docs/paper-baseline-experiment-2026-11-08.md`](../../docs/paper-baseline-experiment-2026-11-08.md)
for methods, results and limitations.

| Folder | Status and purpose |
|---|---|
| `calibration/` | Completed RXE copy microbenchmark: 75 measured operations plus warm-ups |
| `threshold-validation-model/` | Completed: 130 validation replays, 4 MiB modeled bucket floor |
| `threshold-validation-vm/` | Completed: 130 model-based validation replays, actual-byte bucket sizes; this threshold search itself does not transfer over RDMA |
| `model-repeated/` | Completed: 300 measured runs and 60 warm-ups; 50 no-action controls |
| `vm-repeated/` | Completed: 90 measured runs and 18 warm-ups; 15 no-action controls; 430 measured acknowledged RDMA copies |
| `model-replay/` | Failed initial Windows path/encoding attempt; preserved, not used for results |
| `model-replay-v2/` | Completed preliminary 60-run untuned model check |
| `vm-smoke/` | Completed preliminary six-policy untuned VM check |

Each canonical batch contains:

- `inputs/`: copies of the exact workload CSVs, predictions, calibration and selected thresholds.
- `settings.json`: scope, parameters, checksums and final completion status.
- `summary.csv`: all raw-run metrics, including clearly marked warm-ups.
- `no_action_summary.csv`: measured unoptimized controls, also present in `summary.csv`.
- `window_summary.csv`: per-window accounting and modeled load.
- `runs/<trace>/repeat-XX-<policy>/`: command, raw window output, logs and receiver logs in VM mode.
- `audit.json`: independent integrity checks. No-action must have zero temporary replicas.
- `plots/`: five PNG figures, exact plotting CSV and exploratory trace-level bootstrap statistics.

The data is previously inspected development data. The service component is modeled, even in VM
mode; only bucket replication physically crosses the VMs. Local CRUD is not remote CRUD. Frozen
prediction lookup is not live VM neural inference. The model and VM batches use different payload
sizes and must not be pooled. Negative results and failed preliminary attempts are intentionally kept.
