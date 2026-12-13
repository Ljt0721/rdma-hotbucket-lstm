# December 2026 pre-registered studies

When does learned prediction (LSTM) improve hot-bucket replication? Every study below fixed its protocol and froze code hashes before the evaluation split was opened. Metric: share of total time saved versus no replication under the saturated-node model (the busiest node sets each window's time); `*_rw` columns also charge the replica with the bucket's writes.

## Results (evaluation split, N = 16)

| Workload | Lead time | Oracle | Copy-last | EWMA | Ridge (same inputs) | LSTM | Verdict |
|---|---|---|---|---|---|---|---|
| Twitter cache trace, 6 clusters | 1 window | 8.81% | 4.78% | 5.25% | 5.21% | 5.24% | tie with EWMA |
| Wikipedia hourly views, Jan 12–14 2024 | 1 hour | 4.62% | 4.57% | 4.56% | 4.53% | — | no headroom |
| Alibaba block trace, Jan 19–24 2020 | 60 min | 26.92% | 26.44% | 26.44% | 26.46% | 26.46% | not effective |
| Battlefield v1 (high intensity), write-aware | 10 min | 21.76% | 10.01% | 9.96% | 13.14% | 15.73% | LSTM 10/10 |
| Battlefield v4 (historically calibrated), write-aware | 60 min | 32.54% | 29.22% | 29.25% | 29.16% | 29.70% | LSTM 8/10 and 9/10 |

Value of prediction = lead time × tempo of the workload × learnable structure. Details: `battlefield/RESULTS_CN.md`, `battlefield/RESULTS_V4_CN.md`, `alibaba/RESULTS_CN.md`, `logs/`.

## Layout

- `battlefield/` — generators v1–v4, rules with literature (`RULES_V4_CN.md`), protocols (`RULES_CN.md` §6–7, `PROTOCOL_V4_CN.md`), gates (`bf_gate.py`, `bf_gate2.py`, `bf_gate4.py`), frozen hashes, figures.
- `alibaba/` — protocol, preparation and gate for the Alibaba block trace.
- `analysis/` — Twitter and Wikipedia analyses (`lstm_gate.py`, `wiki_gate.py`, headroom bounds).
- `logs/` — every run log and per-scenario CSV, including `V4_EVALUATION_SUMMARY.csv`.
- `report-figures/` — figures used in the thesis and the script that draws them.

## Reproduce battlefield v4

```
cd battlefield
python run_v4_all.py   # checks frozen hashes, generates 3 x 60 scenarios, smoke test, full gate (about 2.5 h on an RTX 4060)
```

Raw traces, aggregated bucket arrays (`*.npz`) and generated scenarios are not committed because of size; the scripts regenerate or re-aggregate them.
