# Exploratory foundation-model screening

Started 12 November and continued 13 November 2026. See
[`../../docs/foundation-model-screen-2026-11-13.md`](../../docs/foundation-model-screen-2026-11-13.md)
for interpretation, data limits and the next controlled experiment.

## Canonical Results

| Cohort | Model result directories | Verified combined output |
| --- | --- | --- |
| Six observations | `context6-v2`, `context6-timesfm-v3` | `context6-v2/plots-combined/` (9 models) |
| 32 observations | `context32-v3`, `context32-toto313-v4` | `context32-v3/plots-combined/` (12 models) |

`audited_comparison.csv` recomputes accuracy from the saved point predictions.
`audit.json` records the matched data SHA256 and source directory for every model.
The PNGs compare forecast error with model-call cost. They do not measure total KV time.

These are consumed development data, not a new blind final test. Long and short
cohorts differ. There are only 26 and 7 persistent-hotspot positives respectively.

## Earlier And Failed Attempts

- `context32-v1`: preliminary run; TiRex failed because its default path required
  Triton on Windows. Its statistical baselines also had CPU calls in a GPU-labelled
  timing field. Do not use that field or this run for the final comparison.
- `toto4m-cpu-graph-v1`: Unicode-path serialization failure; no accepted graph.
- `toto4m-cpu-graph-v2`: custom gradient operation could not be serialized.
- `toto4m-cpu-graph-v3-console.log`: incorrect input directory in the launch command;
  failed before reading the dataset. No model result was produced.
- `toto4m-cpu-graph-v4`: lowered Datadog's gradient wrapper, but the original
  unit-scaling wrapper still prevented serialization. No accepted graph.
- `toto4m-cpu-graph-v5`: accepted after both forward-only wrappers were lowered,
  serialized graphs reloaded, and all validation/probe checks passed. Paired CPU
  median for 64 cases: 202.549 ms eager, 110.111 ms graph. Model-call result only.

Failures are retained for provenance. Partial graph files from failed attempts are
not production artifacts. Fresh-CPU eager timings in export experiments must not be
compared as if they were the identical runtime path used by the main GPU-to-CPU screen.

## Reproduce

Run from the repository root. Preparation assumes the existing imported Twitter CSVs
and their manifest. The raw data are intentionally not added to Git. New output
directories are required; scripts refuse to overwrite earlier runs.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_forecast_env.ps1
```

TimesFM is installed separately from its official repository at commit
`e51928e27119cb17bebc005be2696b75e0a9e688`:

```powershell
git clone https://github.com/google-research/timesfm.git third_party/timesfm-foundation-reference
git -C third_party/timesfm-foundation-reference checkout --detach e51928e27119cb17bebc005be2696b75e0a9e688
uv pip install --python .venv-forecast/Scripts/python.exe --no-deps third_party/timesfm-foundation-reference
```

The clone and downloads require network access. TimesFM 3 weights are licensed for
non-commercial/non-production use; inspect the actual license before any other use.
The local library version is 3.0.2. The dependency snapshot is `requirements-lock.txt`;
replace its machine-specific TimesFM file URL with the pinned local installation above.

```powershell
python -m ml.screen_forecasters prepare --context 32 `
  --output-dir data/training/foundation-recheck/context32
python -m ml.screen_forecasters prepare --context 6 `
  --output-dir data/training/foundation-recheck/context6

.\.venv-forecast\Scripts\python.exe -u -m ml.screen_forecasters run `
  --dataset-dir data/training/foundation-recheck/context32 `
  --output-dir results/foundation-recheck/context32 --device cuda

.\.venv-forecast\Scripts\python.exe -u -m ml.screen_forecasters run `
  --dataset-dir data/training/foundation-recheck/context6 `
  --output-dir results/foundation-recheck/context6 --device cuda `
  --models last-value recent-trend ewma ridge small-lstm chronos-2 chronos-bolt-tiny tirex-2 timesfm-3
```

The three Toto adapters intentionally require context divisible by 32. The screen uses
frozen public weights and fixed statistical/local model settings, not extensive tuning.
The final source pins all seven checkpoint revisions to those recorded by these runs;
it does not silently download a later revision. Consult each model's saved `metrics.json`
when recreating the exact historical result.

Re-audit existing canonical runs without loading the models or starting the VMs:

```powershell
.\.venv-forecast\Scripts\python.exe -m scripts.summarize_forecaster_screen `
  --input-dir results/foundation-screen-2026-11-12/context6-v2 `
  --extra-input-dir results/foundation-screen-2026-11-12/context6-timesfm-v3
.\.venv-forecast\Scripts\python.exe -m scripts.summarize_forecaster_screen `
  --input-dir results/foundation-screen-2026-11-12/context32-v3 `
  --extra-input-dir results/foundation-screen-2026-11-12/context32-toto313-v4 `
  --graph-dir results/foundation-screen-2026-11-12/toto4m-cpu-graph-v5

.\.venv-forecast\Scripts\python.exe -u -m ml.optimize_toto_cpu `
  --dataset-dir data/training/foundation-screen-2026-11-12/context32 `
  --output-dir results/foundation-recheck/toto4m-cpu-graph

python -m pytest ml/tests/test_forecaster_screen.py ml/tests/test_toto_cpu_graph.py -q
```

The source snapshots preserve earlier implementations. They are not all identical to
the final source: early timing labels and Windows TiRex compatibility were corrected,
then TimesFM and Toto 313M adapters were added. Final source also clarifies historical
test-data reuse and pins checkpoint revisions. Per-run source hashes are authoritative.
