# Parallel KV and LSTM status, 13 November 2026

See [`../../docs/parallel-kv-and-lstm-status-2026-11-13.md`](../../docs/parallel-kv-and-lstm-status-2026-11-13.md).

- `parallel32-read-heavy/`: real remote CRUD, up to one RPC per node in parallel;
  three repeats per policy and one excluded warm-up. No LSTM in this experiment.
- `sequential1-read-heavy/`: identical synthetic input, sequential requests;
  large timing variation retained, including unfavorable copy results.
- Both completed cohorts contain dedicated no-action controls, full RPC/application
  logs, receiver commits, immutable input hashes, independent audits, and plots.
- `source-parallel-v2.tar.gz`: exact compiled source and runner. The v1 archive
  predates additional RPC interval logging and is not the canonical source.
- `source-and-analysis-final.tar.gz`: later analysis, model audits, extra tests
  and the runner's new default remote directory; not a replacement for v2 provenance.
- `utility-lstm-audit/`: frozen Utility-LSTM accuracy reproduced on consumed data.
- `persistence-lstm-audit-gpu/`: historical persistence-model accuracy reproduced.
- `persistence-lstm-audit-v2/`: CPU scores with small device-dependent differences;
  deliberately reports `metrics_differ`, not a fabricated pass.
- `persistence-lstm-audit/`: initial strict audit stopped at the first discrepancy;
  v2 preserves the complete discrepancy and predictions instead.
- `utility-lstm-cpu-*.json`: local model-call timing only. Initial one/64-case
  measurements were launched concurrently; they are not the isolated benchmark.
  Use the `*-isolated.json` files for the later sequentially run measurements.
- `memory-resource-snapshot.log`: a single read-only VM resource snapshot, not
  a continuous profiler or proof of the cause of timing variation.

Neither model was retrained, replaced in the dashboard, or integrated into the new
remote-KV benchmark. No GitHub push was performed by this stage.
