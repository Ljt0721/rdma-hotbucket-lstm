# LSTM status and parallel remote KV, 13 November 2026

## Which LSTM Is Being Discussed?

There are two separate saved models. The dashboard's default model is not the
experimental Utility-LSTM. An environment override can change the dashboard path;
the statements below describe the source default, not an inspected running process.

| Model | Task | Saved historical test evidence | Current role |
| --- | --- | --- | --- |
| `models/lstm/twitter-topology-transfer/hotbucket_lstm.pt` | Predict persistent hotspots from six recent relative-feature windows | 105,414 cases, 13,377 positives; precision 0.2973, recall 0.7022, F1 0.4177 | Default dashboard checkpoint, unless `LSTM_CHECKPOINT_PATH` overrides it |
| `models/comparison/twitter-relative-temporal/utility-lstm-regret/hotbucket_utility_lstm.pt` | Predict whether a copy would save time under the saved simulator/cost assumptions | 5,866 matched cases, 9 positives; precision 0.7500, recall 1.0000, F1 0.8571 | Guarded-residual controller experiments, not the new remote-KV benchmark |

These F1 scores are not directly comparable: tasks, labels, cases and model selection
are different. The many topology-transfer cases are correlated observations from
remapped traces, not 105,414 independent deployments. The nine beneficial-copy
positives are far too few to establish robust production reliability.

Those saved scores use a 0.5 classification threshold. The dashboard source actually
defaults to a more conservative probability gate of 0.74 and an assumed inference
charge of 0.9567 ms. Its model-file score at 0.5 is not the score of that configured
gate, and neither is a live measurement of the dashboard's synthetic requests.
The saved conservative-gate test is precision 0.5437, recall 0.1897 and F1 0.2813:
it deliberately misses more hotspots to reduce false copy decisions. This trade-off
must ultimately be judged by measured total time, not by F1 alone.

The persistence model detects more positives than the saved three-window-mean rule
(F1 0.3471), but also raises many false alarms. That rule is a forecasting check,
not the complete cost-aware Recent-window replication controller. No model should
turn every alarm directly into a data copy.

Both checkpoints have 5,186 parameters. The saved Utility-LSTM training took about
104 seconds on the RTX 4060. This is not a model that requires renting a large GPU
server simply to run or train it. More realistic labels and end-to-end validation
are currently more important than increasing model size.

The small direct-demand LSTM in the November foundation-model screen is a THIRD
baseline. Its long-context F1 of zero does not describe either checkpoint above.

## Existing System Evidence

### Fresh Model Audit

`ml.audit_saved_lstm` reloads the saved weights and prepared test data, fixes the
classification threshold, recomputes predictions without training, and compares
the results with the historical metrics. Hashes of weights, data and labels are
saved alongside probabilities and ground truth.

Utility-LSTM's 5,866-case result reproduces exactly on CPU. The persistence model's
105,414-case historical result reproduces exactly on GPU. CPU inference produces
three fewer false positives at threshold 0.5: F1 0.4177266 instead of 0.4176987.
At threshold 0.74, CPU F1 is 0.2812812 and GPU F1 is 0.2812171. The CPU audit is
explicitly marked `metrics_differ`, not passed. These device-dependent differences
are small, but they are not concealed by changing the old metrics or rounding
before validation. Re-evaluating these consumed tests is not a new generalization
experiment or evidence of new training improvement.

### Fresh Inference Timing

After remote measurements and accuracy audits finished, the Utility-LSTM was
benchmarked locally on CPU with one Torch thread, six windows, six features,
200 warm-ups and 3,000 measured calls. The one-case and 64-case processes were
run successively, not simultaneously.

| Cases per call | Median (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: |
| 1 | 0.3056 | 1.0506 | 2.1824 |
| 64 | 0.81965 | 1.3251 | 1.6478 |

These are model-only API timings on the current Windows host with Torch
2.5.1+cu121. Input feature construction, model loading, network communication,
placement and copying are excluded. The earlier 0.09815 ms inference charge
is historical, not this run's measurement, and was not silently replaced in
any older result. Tail variation remains visible. A small, low-frequency model
is computationally feasible here, but fast inference does not establish correct
copy decisions or end-to-end improvement.

The `*-isolated.json` files are the sequentially run benchmarks above. Earlier
files without that suffix are retained exploratory timings; the initial pair
overlapped, and the `-quiet` run overlapped audit-process initialization. Do not
select the fastest historical timing or pool those settings as one experiment.

The earlier 1.761% simulated time reduction belongs to an older calibration and
accounting setup. In the later November 8 comparison, Utility-LSTM reduced summed
accounted simulator time by 1.248% against Recent-window. The mean per-trace
percentage reduction was 0.850%, with an exploratory 95% interval from -0.628% to
3.224%. These aggregation rules differ, and the interval includes zero.

The three-trace VM-copy comparison was 0.055% slower than Recent-window. It still
served CRUD locally and performed neural inference from a frozen prediction CSV.
It was not the fully remote request path. The remote CRUD path introduced on
November 12 did not run LSTM at all. No result above proves a real KV speedup from
the neural model. See `paper-baseline-experiment-2026-11-08.md` and
`remote-kv-implementation.md` for the complete historical boundaries.

## Parallel Read Implementation

`RemoteKvCluster::GetMany` accepts an ordered list of keys. It plans routes on the
calling coordinator, assigns one worker to each active memory-node endpoint, and
executes those node-local queues concurrently. There is still at most one RPC
outstanding per persistent node connection. The same session is never shared by
simultaneous workers.

The method joins all workers before returning results in input order. UPDATE,
CREATE, DELETE, copying and window expiry stay on the coordinator behind that read
barrier. Writes still invalidate published replicas before changing the primary.
An ambiguous worker failure joins all remaining workers, poisons the coordinator,
and refuses later work rather than returning a potentially stale fallback.

The API still requires one calling coordinator, not independent concurrent writers.
Only consecutive GETs in the same observation window are grouped, up to the
`--read-batch-size` limit. Cross-node GET completion can reorder within a read-only
batch; mutations cannot cross its boundary. Each successful GET is byte-checked
against the same independent oracle as the serial implementation.

`rpc.csv` now records start and finish timestamps. Its audit checks non-overlap on
each persistent node session and calculates actual overlapping GET calls across
nodes. The parallel benchmark reached five overlapping node RPCs, not 32 concurrent
RPCs on one session. Concurrent CSV output is protected by a mutex.

For a grouped GET, `operations.csv.elapsed_ms` is the batch barrier completion time
shared by its members, not an independently measured latency for each read. Do not
sum these values as batch makespan or use them as individual completion-time p99.
The actual makespan comes from `batch_elapsed_ms`; RPC intervals remain separate.

## Controlled Workload

The new `read-heavy` workload is a deterministic synthetic tank-state scenario,
not a real Twitter trace. Seed 42 creates 128 initial entities with variable-size
JSON attribute maps. In each of eight windows, it updates two entities, issues
256 GETs concentrated on a moving bucket, deletes one entity, checks the expected
miss, and creates a new entity.

Every replay has 2,216 business operations: 136 CREATEs, 16 UPDATEs, 8 DELETEs,
and 2,056 GETs. There are 2,048 successful byte-verified reads and 8 expected misses,
plus 8 separate window-control markers. Both policies use identical input bytes:
`ea5a56b8143f662655fa7d81de2505bd7abefee37b325d75c3bcbefd9a2b05e1`.

Five logical server processes run on `rdma-memory`, while the coordinator runs on
`rdma-client`. Both are VMware guests on one host using RXE/Soft-RoCE, not physical
RNICs. The isolated source directory is `/home/ljt/rdma-remote-kv-20261113` on both
guests. Ports 7820-7824 are owned only for each experiment's lifetime.

The two policies are no adaptive copying and the existing elementary reactive
copy rule. That rule copies the previous window's busiest bucket if it received
at least 20 reads, chooses the next logical node, and uses a two-window TTL. It is
not Recent-window or a complete literature-system reproduction. Neither policy
uses LSTM, EWMA or Toto in this stage.

Each policy has one excluded, saved warm-up and three measured repeats with fresh
server state. Policy order is deterministically shuffled within each repeat.
The parallel cohort uses batches of at most 32; the serial cohort uses one read
at a time. Parallel and serial cohorts run successively, not interleaved, so their
cross-cohort timing difference is exploratory rather than a controlled randomized
comparison of concurrency alone.

Measured batch time includes real remote CRUD, the two-hop copy relay, invalidation,
window control, worker creation/join, correctness checks and application logs.
It excludes connection setup, input parsing and SSH/service lifecycle management.
There is no artificial sleep to create a favorable hotspot, no simulated delay
added to these times, and no claim that this closed-loop batch reproduces an
original production arrival rate or demonstrates server queue saturation.

## Measured Remote Results

Each entry averages three measured repeats. SD is variation among repeat runs of
one synthetic workload, not a confidence interval across independent workloads.

| GET mode | Policy | Mean batch (s) | Sample SD (s) | Copies/run | Successful replica GETs/run |
| --- | --- | ---: | ---: | ---: | ---: |
| Up to 32 per batch, one RPC per node | No copy | 31.397 | 1.458 | 0 | 0 |
| Up to 32 per batch, one RPC per node | Reactive copy | 28.051 | 0.656 | 7 | 424 |
| Serial | No copy | 26.870 | 14.181 | 0 | 0 |
| Serial | Reactive copy | 25.213 | 14.929 | 7 | 424 |

Within the parallel cohort, reactive copying reduced the mean by 10.659% and was
faster in each of the three matched repeats. This is a local observation of the
basic copy mechanism, NOT an LSTM improvement or multi-host scaling result.
The serial cohort's mean reduction is 6.164%, but copying was slower in two of its
three paired repeats. Its no-copy timings range from 10.495 to 35.184 seconds;
copy timings range from 12.240 to 41.530 seconds. Reporting only the favorable
mean would hide substantial instability.

The parallel implementation is not established as universally faster than serial.
Its no-copy mean is actually larger than the serial cohort's mean, and the cohorts
were not interleaved. Host scheduling, CPU sharing, idle CQ polling, thermal/power
behavior and RXE processing are possible contributors, not diagnosed causes.
A saved memory-VM resource snapshot shows available RAM and nonzero run-queue
load, but it is not a full performance profile. A stable resource-controlled lab
and measured server-side queueing are needed before publishing small percentage
gains or ranking learned controllers on these wall times.

The two independent saved-output audits matched all 27,162 measured RPCs to
receiver commits, with 12 measured runs and 6 dedicated no-copy controls. Every
run completes the same 2,216 business operations and 2,048 successful byte-verified
GETs. Measured RPC overlap is five in the parallel cohort and one in the serial
cohort. No application correctness failure was recorded. Experiment-owned server
processes and ports were absent after cleanup; the VMs remain running.

## Reproduction And Evidence

The exact compiled source is `results/remote-kv-2026-11-13/source-parallel-v2.tar.gz`.
Both Linux binaries have SHA256
`b71294044bea52e9e6aff77f446b25523d7107f15964582a96f95277aaf51d9f`.
Windows core tests, both Linux CTest suites, the core AddressSanitizer/UBSan run,
and four Python runner tests passed. This does not prove bug-free transport or
multi-writer correctness. No ThreadSanitizer claim is made.

The final portable tests also add malformed batch-response rejection and
post-delete batch misses. Those Windows tests passed after the extra checks;
13 selected Python runner/utility-model tests passed. The exact measured server
binary remains the v2 binary above; tests and analysis added later are preserved
in `source-and-analysis-final.tar.gz`, not relabelled as run-time source changes.

Canonical results are `results/remote-kv-2026-11-13/parallel32-read-heavy/` and
`sequential1-read-heavy/`. The v2 archive preserves the exact experiment runner;
the final runner only changes its default remote directory to the November 13
build. The explicit `--remote-root` used in both batches is unchanged.

Choose new output paths; old experiments are not overwritten:

```powershell
python -u scripts/run_remote_kv.py `
  --remote-root /home/ljt/rdma-remote-kv-20261113 --port-base 7820 `
  --read-batch-size 32 --workload-kind read-heavy --repeat 3 --warmup 1 `
  --output-dir results/remote-kv-new-parallel
python -u scripts/run_remote_kv.py `
  --remote-root /home/ljt/rdma-remote-kv-20261113 --port-base 7820 `
  --read-batch-size 1 --workload-kind read-heavy --repeat 3 --warmup 1 `
  --output-dir results/remote-kv-new-serial
python scripts/audit_remote_kv.py --input-dir results/remote-kv-new-parallel
python scripts/plot_remote_kv.py --input-dir results/remote-kv-new-parallel
```

Each completed cohort retains `no_action_summary.csv`, all inputs, operation logs,
RPC timestamps, receiver commits, commands, setup time, failed attempts if any,
audit reports and plotting data. Saved warm-ups are excluded from plotted means.
The dashboard and its default checkpoint are not modified by this experiment.

## Next Model Comparison

Only after this measurement path is checked should the exact Recent-window rule,
EWMA, Toto and Utility-LSTM use one shared copy-cost/placement controller. The
Utility-LSTM's historical labels assumed a calibrated 4 MiB copy, whereas actual
buckets here are only a few KiB. Transferring its utility scores unchanged would
not be a fair or validated controller calibration. A future comparison must use
new cost measurements, appropriate data, live inference accounting, and preserved
no-action controls. The current synthetic eight-window trace is also too short
for a meaningful 32-window foundation-model comparison.
