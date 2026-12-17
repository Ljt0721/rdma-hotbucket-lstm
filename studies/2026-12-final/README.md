# December 2026 pre-registered studies

When does learned prediction (LSTM) improve hot-bucket replication? Every study below fixed its protocol and froze code hashes before the evaluation split was opened. Metric: share of total time saved versus no replication under the saturated-node model (the busiest node sets each window's time); `*_rw` columns also charge the replica with the bucket's writes.

## Results (evaluation split, N = 16)

| Workload | Lead time | Oracle | Copy-last | EWMA | Ridge (same inputs) | LSTM | Verdict |
|---|---|---|---|---|---|---|---|
| Twitter cache trace, 6 clusters | 1 window | 8.81% | 4.78% | 5.25% | 5.21% | 5.24% | tie with EWMA |
| Wikipedia hourly views, Jan 12–14 2024 | 1 hour | 4.62% | 4.57% | 4.56% | 4.53% | — | no headroom |
| Alibaba block trace, Jan 19–24 2020 | 60 min | 26.92% | 26.44% | 26.44% | 26.46% | 26.46% | not effective |
| NOAA AIS vessels, 6 US port regions, Jan 17–21 2023, write-aware | 5 min | 29.86% | 26.68% | 27.60% | 28.19% | 28.30% | PASS (vs ridge only +0.10 pt) |
| NOAA AIS, same | 10 / 30 / 60 min | 29.86% | 26.16 / 27.35 / 27.08% | 27.25 / 27.38 / 27.13% | 27.91 / 26.87 / 26.73% | 27.86 / 27.03 / 26.87% | FAIL |
| Battlefield v1 (high intensity), write-aware | 10 min | 21.76% | 10.01% | 9.96% | 13.14% | 15.73% | LSTM 10/10 |
| Battlefield v4 (historically calibrated), write-aware | 60 min | 32.54% | 29.22% | 29.25% | 29.16% | 29.70% | LSTM 8/10 and 9/10 |

Value of prediction = lead time × tempo of the workload × learnable structure. Details: `battlefield/RESULTS_CN.md`, `battlefield/RESULTS_V4_CN.md`, `alibaba/RESULTS_CN.md`, `logs/`.

## Exploratory analyses (post hoc, added 2026-12-17)

Not part of any pre-registered verdict. Ablation and time shuffle report on validation scenarios 40-49; the evaluation scenarios were not re-opened for them.

- `battlefield/exploratory/ablation_gate.py` - LSTM and ridge with own-bucket-only, true 8-neighbour and random 8-bucket inputs, and the same with every scenario's windows shuffled in time. Results: `battlefield/exploratory/results/ABLATION_SUMMARY.txt`.
  - v1, 10 min lead, N=16: LSTM true neighbours 17.28% vs own-bucket 14.31% vs random neighbours 14.33% (10/10 scenarios); after time shuffling LSTM falls to 6.10% (below EWMA 6.54%) while the oracle stays at 22.68%.
  - v4, 60 min lead: neighbour gain +0.28 pt (8/10); the shuffled-time edge over EWMA disappears against a running-mean baseline.
- `battlefield/exploratory/rescore.py` - read share moved to a replica (30/50/70%), time granularity (30 s / 1 min / 5 min) and bucket coarsening (256 -> 64). Results: `battlefield/exploratory/results/RESCORE_SUMMARY.txt`.
- `battlefield/exploratory/node_sweep.py` - number of logical nodes N = 2..128 (k = N/2, 256 buckets) on the evaluation sets of v1, v4 and AIS, non-learned methods. The value of prediction (oracle minus copy-last) is hump-shaped in N and largest at N = 16-32 for all three: v1 11.75 / 12.68 pt, v4 3.32 / 1.20 pt, AIS 3.19 / 3.42 pt at N = 16 / 32, falling to 3.16, 0.03 and 0.49 pt at N = 128. Results: `battlefield/exploratory/results/NODE_SWEEP_SUMMARY.csv`.
- `battlefield/exploratory/robustness.py` - (A) paired sign-flip permutation tests, sign tests, bootstrap CIs and Holm correction for every registered LSTM comparison; (B) five bucket-to-node hash layouts; (C) replica write cost 0 / 0.5 / 1 / 2; (D) replication budget k = 2 / 4 / 8; (E) greedy oracle vs the perfect-balance bound. Results: `battlefield/exploratory/results/ROBUSTNESS.txt`.
- `analysis/stylized_facts.py` - concentration, hot-set persistence, autocorrelation and spatial autocorrelation (Moran's I) for every dataset. Results: `analysis/STYLIZED_FACTS.txt`.

## Real spatial entity-state data: NOAA AIS (pre-registered 2026-12-17)

`ais/PROTOCOL_AIS_CN.md` fixes data (NOAA AIS, 2023-01-01..21, 8 port regions, 16 x 16 grid, 1-minute windows), splits, methods and the verdict rule before any AIS data was downloaded; `ais/FROZEN_SHA256_AIS.txt` holds the hashes the gate checks at start-up. Run `python ais/ais_gate.py` (downloads about 6 GB, resumable). Result (`ais/results/AIS_SUMMARY.txt`): two regions fell below the pre-registered traffic threshold, leaving 6 regions x 5 evaluation days = 30 scenarios. At 5 min lead LSTM beats EWMA (+0.70 pt, 27/30) and ridge (+0.10 pt, 24/30): PASS, but the margin over the equally informed linear model is below the registered 0.5 pt practical-significance line. At 10, 30 and 60 min the criterion fails. Headroom (oracle minus copy-last) is 2.5-3.7 pt, close to battlefield v4 (3.4 pt) and far below v1 (11.8 pt); `analysis/STYLIZED_FACTS.txt` shows the same: AIS hot-set persistence and spatial autocorrelation sit next to v4, not v1. Raw files and prepared arrays are not committed; `ais/data/manifest.csv` records the SHA-256 of every downloaded file.

## Cloud check of the evaluation model (pre-registered 2026-12-18, not yet run)

`cloud-model-check/PROTOCOL_CN.md`: does the saturated-node model predict real wall-clock savings on 3 eRDMA memory nodes? 12 segments (v1, v4, AIS) x 5 replication plans whose predicted savings range from -15% to +22%, 5 randomized blocks, 300 runs. Primary criterion: Pearson r >= 0.80 between the batch-level prediction and the measured saving. All inputs are frozen in `FROZEN_SHA256.txt` before the instances are started; replay traces and plans are regenerated deterministically by `prepare.py` (hashes in `protocol.json`). The client adds a `plan` policy to `rdma_kv_main.cpp`; the server binary is unchanged.


- `battlefield/` — generators v1–v4, rules with literature (`RULES_V4_CN.md`), protocols (`RULES_CN.md` §6–7, `PROTOCOL_V4_CN.md`), gates (`bf_gate.py`, `bf_gate2.py`, `bf_gate4.py`), frozen hashes, figures.
- `alibaba/` — protocol, preparation and gate for the Alibaba block trace.
- `analysis/` — Twitter and Wikipedia analyses (`lstm_gate.py`, `wiki_gate.py`, headroom bounds).
- `logs/` — every run log and per-scenario CSV, including `V4_EVALUATION_SUMMARY.csv`.
- `battlefield/exploratory/`, `ais/` — see the two sections above.
- `report-figures/` — figures used in the thesis and the script that draws them.

## Reproduce battlefield v4

```
cd battlefield
python run_v4_all.py   # checks frozen hashes, generates 3 x 60 scenarios, smoke test, full gate (about 2.5 h on an RTX 4060)
```

Raw traces, aggregated bucket arrays (`*.npz`) and generated scenarios are not committed because of size; the scripts regenerate or re-aggregate them.
