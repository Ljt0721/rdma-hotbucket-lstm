# Cost-Aware LSTM Hot-Bucket Replication

Research prototype for testing whether low-frequency LSTM prediction can improve severe read
hotspots in a small RDMA-style entity-state key-value store after data-copy cost is counted.

## Continue from the 2 December 2026 handoff

Read [the handoff entry](docs/handoff/README.md) before resuming development or experiments.
It records the latest evidence, corrected interpretations, required cloud deployment and
the core-freeze target. The dated checkpoints below remain historical records; the handoff
does not replace their source data or claim a new model-performance result.

The project has three separate execution paths: a deterministic C++ simulator, a dashboard
that can send real RDMA replica copies, and a command-line remote KV service where CRUD and
replication both run across VMs. Prediction is currently prepared offline from past-only inputs;
an online neural control loop is not implemented. These paths have different measurement limits
and their results must not be combined as one end-to-end benchmark.

## Resume checkpoint: 29 November 2026

Start with [the project-state index](docs/project-state-2026-11-29.md) for the current
code paths, VM builds, saved experiments and remaining work. At that initial recovery,
the latest complete comparison was dated 13 November: fifteen predictors plus no action use one shared rule.
It establishes neither a stable winner nor an LSTM speedup on real remote CRUD.

Subsequent recovery-day optimization work is recorded separately in
[the 29 November transport and replica-survival study](docs/optimization-round-2026-11-29.md).
Its paired transport gain must not be attributed to the learned model. New controller
variants use isolated VM directories and do not silently replace the dashboard path.

The working branch is `research/rdma-kv-baseline`. Source, tests, the small project-trained
checkpoints and selected result summaries are versioned. Raw RPC logs, training corpora,
downloaded foundation weights and generated archives remain on the lab machine; see
[the evidence retention policy](results/README.md). No historical experiment is relabelled
as a result of this checkpoint.

## Current status

- Hash-bucket entity-state workload (`EntityID -> EntityAttribute` access pattern)
- Moving, read-heavy hotspots
- Multiple simulated memory nodes
- Ten default battlefield entities for detailed debugging and an optional 100,000-entity scale store
- A durable HBKV file containing complete `EntityID -> entity attributes` records
- REST endpoints to create, read, update, and delete entities by `EntityID`
- Browser view of each entity's node, hash bucket, memory offset, allocation size, and attributes
- Temporary bucket replicas backed by copied entity bytes, TTL reclamation, and GET read splitting
- Write-amplification and configurable copy-cost model
- No-action, reactive, recent-window, and cost-aware LSTM policies
- A paper-derived KVSwitch-style baseline in the same policy interface
- Reproducible CSV logs and unit tests
- Policy-independent traces with stable, step, ramp, gradual, burst, and random hotspots
- Chronological train/validation/test construction with task-specific history and forecast horizons
- A small shared LSTM with early stopping, checkpoints, metrics, and test prediction export
- Controlled LSTM, TCN, TSMixer, DLinear, and LightGBM predictor comparison
- A conditional hotspot-load head consistent with probability-weighted copy benefit
- Real Twitter cache-trace replay with paired copy/no-copy utility labels
- Guarded-residual Utility-LSTM with event-triggered inference and a placement safety margin
- Frozen prediction replay with copy cost, measured inference overhead, and paired comparisons
- Versioned bucket bundles containing real entity bytes, allocation boundaries, TTL, and checksum
- RDMA replica services that validate and commit bucket bundles before returning an ACK
- Persistent RDMA sessions with one long-lived QP and registered staging buffer per target node
- Sequence-checked DONE/ACK messages and separate WRITE/end-to-end replication telemetry

The trained LSTM is connected to the replication policy through a prediction CSV. The normal
`hotbucket_sim` keeps the deterministic local copy path. On Linux, `hotbucket_rdma_sim` sends every
accepted copy decision to the selected RDMA replica service and updates routing only after the
remote node validates and commits the bucket. Soft-RoCE is useful for protocol correctness, but
physical-RNIC measurements are still required for hardware performance claims.

The November 2026 foundation-model screen tested Toto 2.0, Chronos-2/Bolt, TiRex-2,
and TimesFM 3 alongside simple forecasting baselines on the RTX 4060. It does not replace
the current controller or establish a KV speedup. Results, model-call costs, data limits
and reproduction commands are in
[`docs/foundation-model-screen-2026-11-13.md`](docs/foundation-model-screen-2026-11-13.md).

The open-source selection and staged implementation plan are documented in
[`docs/open-source-survey.md`](docs/open-source-survey.md). The project deliberately reuses small,
understandable components instead of treating a large paper artifact as the thesis implementation.
The first real-bucket transport result and its current limits are recorded in
[`docs/rdma-replication-milestone.md`](docs/rdma-replication-milestone.md).
After cloning, fetch the read-only references with:

```powershell
git submodule update --init --recursive
```

## Build

### Windows quick start

Build the simulator and tests with the installed MinGW compiler:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```

Run one policy directly:

```powershell
.\build\hotbucket_sim.exe --policy recent-window --output results\recent-window.csv
```

Run all current policies against the same generated request trace:

```powershell
python scripts\run_baselines.py --executable .\build\hotbucket_sim.exe
```

### CMake build

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

On a single-config MinGW build, run:

```bash
./build/hotbucket_sim --policy no-action --output results/no-action.csv
./build/hotbucket_sim --policy reactive --output results/reactive.csv
./build/hotbucket_sim --policy recent-window --output results/recent-window.csv
```

Use the same seed and workload arguments for every policy. The program prints total simulated
completion time, maximum node load, copy count, and the CSV path.

To run all current baselines with exactly the same configuration:

```bash
python scripts/run_baselines.py --executable ./build/hotbucket_sim
```

## Prepare and train the LSTM

Install the two Python dependencies, generate fixed workload traces, build the time-ordered
dataset, and train the first model:

```powershell
python -m pip install -r ml/requirements.txt
python -m ml.generate_traces --traces-per-pattern 4 --windows 180
python -m ml.build_dataset
python -m ml.train
```

The current cost-aware model trains the GET-share head only on severe-hotspot samples. This makes
its two outputs compatible: the classifier estimates hotspot probability, while the regression
head estimates request volume if that hotspot occurs.

```powershell
python -m ml.train --dataset-dir data/training/formal `
  --output-dir models/lstm/conditional-hotspot `
  --epochs 60 --batch-size 256 --conditional-hotspot-regression
```

For a short pipeline check, use two traces per pattern, 120 windows, and 3 training epochs:

```powershell
python -m ml.generate_traces --traces-per-pattern 2 --windows 120
python -m ml.build_dataset
python -m ml.train --epochs 3 --device cpu
```

The persistence model sees six recent 30-second measurements for one bucket after its first severe
window. It predicts whether at least two of the next three windows will remain severe and estimates
their mean GET share. Training artifacts are written to `models/lstm/`; raw and prepared data remain
untracked under `data/`. See [`ml/README.md`](ml/README.md) for the exact fields and split rules.

The topology-transfer experiment trains one shared checkpoint on 2/32, 4/64, and 8/128
Node/Bucket configurations, uses the unseen 3/48 configuration for validation, then performs the
final frozen test on 5/80 and 7/112. It uses relative features rather than Node IDs, Bucket IDs, or
topology sizes. The commands and current results are in
[`docs/topology-transfer-experiment.md`](docs/topology-transfer-experiment.md).

Export frozen test predictions, measure one ten-bucket CPU inference, and replay all four policies:

```powershell
python -m ml.export_predictions --device cuda
python -m ml.benchmark_inference --device cpu --cpu-threads 1
python scripts/run_formal_evaluation.py --bucket-size-mib 4 `
  --lstm-inference-cost-ms 0.9567
python scripts/analyze_lstm_bottleneck.py
```

Decision gates must be selected on validation windows. The tuning script replays identical
validation traces for each probability and predicted-GET gate pair:

```powershell
python -m ml.export_predictions --split validation `
  --output data/predictions/formal-validation.csv
python scripts/tune_policy_validation.py `
  --prediction-file data/predictions/conditional-hotspot-validation.csv `
  --rdma-calibration results/rdma-calibration/summary.json
```

The first controlled result is recorded in
[`docs/first-lstm-evaluation.md`](docs/first-lstm-evaluation.md). It does not show that LSTM beats
the lightweight predictor; that remains an experimental question rather than a promised outcome.
The validation-only gate correction and fresh-seed confirmation are recorded in
[`docs/prediction-improvement.md`](docs/prediction-improvement.md).
The calibrated conditional-regression experiment is recorded in
[`docs/conditional-hotspot-regression.md`](docs/conditional-hotspot-regression.md).
The original frozen-model comparison is recorded in
[`docs/model-comparison-experiment.md`](docs/model-comparison-experiment.md). In that experiment,
no learned model beat the recent-window baseline because learned decisions were restricted to
already severe buckets. The later
[`pre-hot utility experiment`](docs/prehot-utility-experiment.md) removed that unintended gate,
trained on selective pre-hot copy utility, and reduced mean completion time by 3.27% against
Recent-window on a new 48-trace confirmation corpus. This is a controlled simulator result, not
yet a physical-RNIC or production-workload claim.

The public-request-trace extension is documented in
[`docs/real-twitter-utility-experiment.md`](docs/real-twitter-utility-experiment.md). On ten longer
Twitter clusters excluded from model development, the frozen guarded-residual controller reduced
aggregate replay time by 1.761% against Recent-window. The paired bootstrap interval still crosses
zero, so this is promising simulator evidence rather than a claim of consistent production gain.

## Live dashboard

The dashboard streams each completed window through a local Server-Sent Events endpoint. It
displays logical node load, hot-bucket movement, GET/PUT activity, copy decisions, and the
`EntityID -> bucket -> node -> memory offset` placement for the active entity store. Temporary
copies occupy new byte ranges, show their expiry window, and disappear when their TTL ends.

The default entity records are stored in `data/entity-store/entities.hbkv`. The file is the durable
primary snapshot: each value contains the complete entity type, callsign, and typed attribute map.
At the beginning of a run, C++ loads these exact serialized values into the node memory pools. An
accepted copy decision sends the same bytes to a remote replica buffer. Disk persistence is kept
outside the request path; the active simulation and RDMA replication operate on memory.

The dashboard includes an **Entity KV store** panel. It can query a record by `EntityID` and create
a Tank record that appears in the next memory-placement snapshot. The same operations are also
available through the API:

```text
GET    /api/kv/entities
GET    /api/kv/entities/1002
POST   /api/kv/entities
PUT    /api/kv/entities/1002
DELETE /api/kv/entities/1002
```

The current query endpoint reads the durable primary store. RDMA replicas are validated and held
in the remote service's memory for the run, but that service does not yet expose a remote GET API.

The **Local simulation** mode runs the Windows mathematical simulator. The **Real RDMA** mode uses
SSH to control the two Ubuntu VMs, starts one persistent Soft-RoCE replica service for each logical
memory node, and runs the compute-side simulator on the client VM. In this mode the displayed copy
sequence, RDMA WRITE time, and end-to-end acknowledgement time come from real `libibverbs`
operations. A failed VM check stops the run; it does not silently fall back to simulation.

The dashboard also exposes **Cost-aware LSTM**. Before a run, it creates a policy-independent trace
with the selected seed and applies the frozen model to six-window histories. Each prediction uses
only windows earlier than its target. Local mode replays those predictions in the Windows
simulator; Real RDMA mode sends the prediction file to the compute VM and performs every accepted
copy with `IBV_WR_RDMA_WRITE`. This is reproducible offline inference, not online retraining.

The **Same-trace policy comparison** button runs no action, reactive copying, KVSwitch-style
prediction, recent-window prediction, and cost-aware LSTM with the same seed and request order. It
also replays 10,000 CREATEs and 1,000 DELETEs against a real C++ in-memory entity store. The table
keeps actual local CRUD execution time separate from modeled distributed completion time and node
overload rate. See `docs/baseline-reproduction.md` for the scope of every baseline.

### One-time setup after cloning

The current Windows lab machine already has these dependencies. On a fresh checkout, install Git,
Node.js LTS, Python, CMake, and a C++17 compiler, then run:

```powershell
git clone --recurse-submodules https://github.com/Ljt0721/rdma-hotbucket-lstm.git
cd rdma-hotbucket-lstm
git switch research/rdma-kv-baseline
git submodule update --init --recursive

python -m pip install -r ml/requirements.txt
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1

cd dashboard
npm install
cd ..
```

The topology-transfer checkpoint and default HBKV entity snapshot are versioned in the repository,
so normal dashboard use does not require retraining the LSTM.

### Local simulation from a stopped project

Local simulation does not require VMware. From PowerShell, build the C++ programs and start the
API and React development server with one command:

```powershell
cd "C:\Users\csqlj\Desktop\毕设\rdma-hotbucket-lstm"
powershell -ExecutionPolicy Bypass -File scripts/start_dashboard.ps1
```

Then open [http://127.0.0.1:5173](http://127.0.0.1:5173). The first run installs the dashboard's
Node packages. To start it manually:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
cd dashboard
npm install
npm run dev
```

The React development server uses port `5173`; the local simulation API uses port `8787`. Every run
also writes its full CSV data under `results/dashboard/`.

### 100,000-entity scale mode

The normal start command keeps the small ten-entity store because it is convenient for inspecting
individual offsets and attributes. The scale command selects a separate local HBKV file and creates
100,000 records on first use:

```powershell
cd "C:\Users\csqlj\Desktop\毕设\rdma-hotbucket-lstm"
powershell -ExecutionPolicy Bypass -File scripts/start_100k_dashboard.ps1
```

The generated `data/entity-store/entities-100k.hbkv` file is intentionally ignored by Git. On the
current data templates it is about 52.6 MB. Placements above 1,000 allocations do not send every
entity to React. Each node instead returns bounded memory blocks containing at most 10,000 entities;
the rectangle width follows the block's byte span. A specific entity can still be inspected by its
key through the Entity KV store panel.

The LSTM does not receive 100,000 entity records. It receives recent request statistics for each
hash bucket and predicts the next-window bucket load. Entity count still matters to the experiment
because it changes bucket size, replica-copy bytes, memory use, and therefore the cost-benefit
decision.

`Vector3`, `VectorList`, `Record`, and similar names are currently schema labels stored in
`EntityAttribute.value_type`; the corresponding values are UTF-8 strings in the HBKV v1 prototype.
They are not C++ `std::vector` types. This representation keeps heterogeneous battlefield records
easy to inspect. A later binary schema can replace the strings with typed values when serialization
size and per-field update performance become evaluation targets.

The persistent CRUD API is functional at 100,000 records, but HBKV v1 rewrites the snapshot for a
create, update, or delete. It is an experiment-control persistence layer, not the high-frequency
request path. Simulated GET/PUT requests and RDMA replicas operate on memory. An indexed or
log-structured persistent backend remains future implementation work.

### Real RDMA cold start on the current lab machine

Real RDMA mode uses two Ubuntu guests. `Ubuntu.vmx` is the memory VM and `RDMAClient.vmx` is the
compute VM. `RDMA1.vmx` is not part of the current experiment. Starting from two powered-off VMs,
run the following commands in PowerShell:

```powershell
$vmrun = "C:\Program Files (x86)\VMware\VMware Workstation\vmrun.exe"
$memoryVmx = "C:\Users\csqlj\Documents\Virtual Machines\Ubuntu\Ubuntu.vmx"
$clientVmx = "C:\Users\csqlj\Documents\Virtual Machines\RDMAClient\RDMAClient.vmx"

& $vmrun start $memoryVmx nogui
& $vmrun start $clientVmx nogui
& $vmrun list
```

`vmrun list` should report exactly these two running VM files. `nogui` means that VMware may remain
minimized; both guests continue running in the background. Wait for Ubuntu and SSH to finish
starting, then verify the expected hostnames, addresses, and Soft-RoCE devices:

```powershell
ssh -o BatchMode=yes rdma-memory "hostname; ip -brief address; rdma link; ibv_devices"
ssh -o BatchMode=yes rdma-client "hostname; ip -brief address; rdma link; ibv_devices"
```

The expected lab state is:

```text
rdma-memory -> memory-node   -> ens37 192.168.64.128 -> rxe_ens37 ACTIVE
rdma-client -> compute-client -> ens37 192.168.64.130 -> rxe_ens37 ACTIVE
```

If SSH reports `Connection timed out`, first run `& $vmrun list`. A timeout normally means the VM
is powered off, suspended, or has not finished booting; it is not an SSH-key error. If SSH works but
`rdma link` is empty, restart the existing Soft-RoCE boot service and check it again:

```powershell
ssh -t rdma-memory "sudo systemctl restart rdma-rxe-ens37.service; rdma link"
ssh -t rdma-client "sudo systemctl restart rdma-rxe-ens37.service; rdma link"
```

The VM binaries must already exist at
`/home/ljt/rdma-hotbucket-lab/build-test/hotbucket_rdma_replica` and
`/home/ljt/rdma-hotbucket-lab/build-test/hotbucket_rdma_sim`. Verify them, or rebuild the existing
VM source tree when required:

```powershell
ssh rdma-memory "test -x /home/ljt/rdma-hotbucket-lab/build-test/hotbucket_rdma_replica && echo replica-ready"
ssh rdma-client "test -x /home/ljt/rdma-hotbucket-lab/build-test/hotbucket_rdma_sim && echo simulator-ready"

ssh rdma-memory "cmake --build /home/ljt/rdma-hotbucket-lab/build-test -j2"
ssh rdma-client "cmake --build /home/ljt/rdma-hotbucket-lab/build-test -j2"
```

Start the Windows dashboard after both VM checks pass:

```powershell
cd "C:\Users\csqlj\Desktop\毕设\rdma-hotbucket-lstm"
powershell -ExecutionPolicy Bypass -File scripts/start_dashboard.ps1
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173), select **Real RDMA**, select a policy, and
press **Start RDMA run**. The dashboard checks both guests, uploads the durable HBKV snapshot and
optional LSTM predictions, starts one replica service for each selected logical memory node, and
runs the compute-side simulator. It stops the replica services after the run. A failed VM check
stops the run rather than silently falling back to local simulation.

The backend readiness result is also available at:

```text
http://127.0.0.1:8787/api/rdma/health
```

The defaults can be changed before starting the dashboard with `RDMA_MEMORY_HOST`,
`RDMA_CLIENT_HOST`, `RDMA_MEMORY_IP`, `RDMA_REMOTE_ROOT`, `RDMA_REMOTE_BUILD`, and
`RDMA_BASE_PORT` environment variables.

### Why two VMs can display five memory nodes

The two VMs are operating-system hosts, while the node count selected in the dashboard is a logical
cluster size. The compute VM runs one `hotbucket_rdma_sim`. The memory VM starts independent replica
services on ports `7600`, `7601`, and so on. Each logical node has its own node ID, listening port,
RDMA connection/QP, registered memory region, replica map, and sequence counter. This validates
multi-node placement, routing, replication, and protocol correctness.

All logical memory nodes still share one guest CPU, one guest memory system, and one virtual RNIC.
The two-VM setup therefore cannot prove the throughput scaling of five physical servers. Simulation
is used for larger cluster sizes, while this VM setup validates the real verbs/RDMA data path.

### Verify and stop the project

With the dashboard running, a second PowerShell window can run the automated local check:

```powershell
cd "C:\Users\csqlj\Desktop\毕设\rdma-hotbucket-lstm\dashboard"
npm run verify:live
```

This checks recent-window and LSTM runs plus durable entity CREATE, GET, UPDATE, allocation, and
DELETE. It restores the original entity count at the end. Stop the dashboard with `Ctrl+C` in its
terminal. Then shut down both guests gracefully:

```powershell
$vmrun = "C:\Program Files (x86)\VMware\VMware Workstation\vmrun.exe"
$memoryVmx = "C:\Users\csqlj\Documents\Virtual Machines\Ubuntu\Ubuntu.vmx"
$clientVmx = "C:\Users\csqlj\Documents\Virtual Machines\RDMAClient\RDMAClient.vmx"

& $vmrun stop $clientVmx soft
& $vmrun stop $memoryVmx soft
& $vmrun list
```

Use VMware's normal guest shutdown if a `soft` stop does not return. Avoid `hard` except when a
guest is unresponsive because it is equivalent to removing power.

### Debug logs

The Node service writes structured JSONL logs to:

```text
results/dashboard/logs/dashboard-server.jsonl
```

Each run has a UUID `runId`. Log entries record simulator startup, child PID, sanitized run settings,
every completed window, copy decisions, stderr, client disconnects, completion, and exit failures.
The dashboard shows recent events, while the complete backend log is available at:

```text
http://127.0.0.1:8787/api/logs
http://127.0.0.1:8787/api/logs?runId=<run-id>&limit=200
```

## Software RDMA

The optional `hotbucket_rdma_copy` target uses real `rdma_cm` and `libibverbs` calls. It can run on
Linux Soft-RoCE/RXE first and on a physical RNIC later without changing the source-level transport
API. Setup, VM topology, build commands, and limitations are in
[`docs/soft-roce.md`](docs/soft-roce.md).

The replication service maps logical node IDs to consecutive ports. On the memory VM, start five
logical memory-node services at ports 7600-7604:

```bash
bash scripts/start_rdma_replica_nodes.sh 5 7600
```

Then run a policy on the compute VM with real RDMA copies:

```bash
./build-rdma/hotbucket_rdma_sim \
  --policy recent-window --windows 40 \
  --rdma-server 192.168.64.128 --rdma-port-base 7600 \
  --output results/recent-window-rdma.csv
```

The simulator establishes all target-node sessions once before the window loop. The output CSV
distinguishes pure `rdma_write_ms` from steady-state `rdma_end_to_end_ms` and records the
per-session `rdma_sequence`. CM/QP setup is measured by the standalone client, not charged to every
bucket copy.

### Calibrate replica cost

With both VMs running and the current binaries built in `build-test`, measure the complete replica
protocol over several valid bucket sizes:

```powershell
python scripts/run_rdma_calibration.py
```

The script uses one persistent session per size, discards warm-up operations, writes raw samples to
`results/rdma-calibration/measurements.csv`, and writes p50/p95 cost models to
`results/rdma-calibration/summary.json`. A formal replay can consume the measured model directly:

```powershell
python scripts/run_formal_evaluation.py `
  --rdma-calibration results/rdma-calibration/summary.json `
  --calibration-percentile p50
```

The first local result and its limitations are recorded in
[`docs/rdma-cost-calibration.md`](docs/rdma-cost-calibration.md).

With the dashboard running, verify the SSE and dynamic-memory path with:

```powershell
cd dashboard
npm run verify:live
```

## Actual remote KV path

The separate `hotbucket_rdma_kv` executable runs CREATE/GET/UPDATE/DELETE on memory-node processes.
Request and response payloads cross the VMs using persistent RDMA sessions. It adds acknowledged
replica installation, invalidation before writes, version checks and physical window-based expiry.
It currently supports one single-threaded writer/coordinator, not independent writers or recovery.
This path is **not yet wired to the dashboard or an online LSTM controller**. The separate
shared-rule runner can replay frozen predictor outputs through this path. The November 13
update adds bounded parallel GET batches across nodes, while writes and replica changes
remain behind read barriers. The runner now defaults to the isolated
`/home/ljt/rdma-remote-kv-20261113` build; older binaries do not accept its new batch option.

With the updated isolated build deployed on both VMs, verify and run a new paired remote batch:

```powershell
python -u scripts/run_remote_kv.py --verify-only --output-dir results/remote-kv-new-verification
python -u scripts/run_remote_kv.py --repeat 5 --warmup 1 --output-dir results/remote-kv-new-comparison
python scripts/audit_remote_kv.py --input-dir results/remote-kv-new-comparison
python scripts/plot_remote_kv.py --input-dir results/remote-kv-new-comparison
```

The runner saves the unoptimized no-copy control, exact workload, application logs, receiver logs
and measured batch wall times. This initial sequential correctness benchmark is not an overload
throughput test. Setup and measurement limits are in
[the implementation record](docs/remote-kv-implementation.md). Earlier simulator figures below
remain simulator figures; they are not retroactively relabelled as remote-KV measurements.

The parallel/serial experiment, raw measurements, timing instability, and the distinction
between the dashboard LSTM and experimental Utility-LSTM are documented in
[`docs/parallel-kv-and-lstm-status-2026-11-13.md`](docs/parallel-kv-and-lstm-status-2026-11-13.md).

The separate shared-rule pilot connects frozen outputs from fifteen predictors to
one replication/placement rule and replays identical remote CRUD. It uses the isolated
`/home/ljt/rdma-shared-rule-20261113` KV protocol-v3 build, not the dashboard build.
Actual RDMA batch time and offline forecast cost remain separate measurements. See
[`docs/shared-rule-model-comparison-2026-11-13.md`](docs/shared-rule-model-comparison-2026-11-13.md).

## Saved paired paper-policy experiments

The November experiment includes `no-action` (no adaptive copying), reactive copying,
KVSwitch-style, NetKV-inspired, Recent-window and Utility-LSTM under one command-line harness.
The two paper-derived policies are documented adaptations, not complete author-system reproductions.
The saved batches include 300 measured model replays and 90 VM-copy replays, with dedicated
unoptimized controls, raw per-window CSVs and receiver logs. Methods, results and measurement limits
are in [the experiment record](docs/paper-baseline-experiment-2026-11-08.md).

To regenerate plots and independently verify existing data without rerunning VMs:

```powershell
python scripts/audit_paper_baselines.py --input-dir results/paper-baselines-2026-11-08/vm-repeated
python scripts/plot_paper_baselines.py --input-dir results/paper-baselines-2026-11-08/vm-repeated
```

To repeat the model batch, first build the current simulator and choose a **new** output folder:

```powershell
.\scripts\build_windows.ps1 -OutputDirectory build-paper-baselines
python scripts/run_paper_baselines.py `
  --transport simulation --repeat 5 --warmup 1 `
  --calibration results/paper-baselines-2026-11-08/calibration/summary.json `
  --threshold-settings results/paper-baselines-2026-11-08/threshold-validation-model/selected.json `
  --output-dir results/paper-baselines-new-model-run
```

With both VMs running and the isolated November build present on both guests, the VM-copy batch is:

```powershell
python scripts/run_paper_baselines.py `
  --transport soft-roce --entities 1024 --bucket-size-mib 0 --repeat 5 --warmup 1 `
  --trace-ids twitter-cluster019 twitter-cluster020 twitter-cluster022 `
  --calibration results/paper-baselines-2026-11-08/calibration/summary.json `
  --threshold-settings results/paper-baselines-2026-11-08/threshold-validation-vm/selected.json `
  --output-dir results/paper-baselines-new-vm-run
```

This script starts and cleans up its own receiver services. It never overwrites an existing output
folder. The VM run transfers actual serialized bucket bytes, while GET/PUT still run in the local
C++ store and distributed service time remains modeled. Frozen LSTM predictions are replayed; this
is not live model inference or a full remote KV benchmark. The small VM batch did not show an LSTM
advantage. Its no-action and negative results are saved alongside every other policy.

## Repository layout

```text
include/hotbucket/  Core data types and interfaces
src/                Workload, cluster simulator, policies, and main program
tests/              Dependency-free unit tests
ml/                 Trace generation, dataset preparation, LSTM model, and training
scripts/            Repeatable multi-policy experiment runner
configs/            Reproducible run examples and parameter notes
docs/               Research design and upstream attribution
results/            Selected evidence in Git; raw generated data retained locally
third_party/         External research artifacts as Git submodules
```

## Next implementation milestones

The [December 2 hindsight diagnostic](docs/hindsight-diagnostic-2026-12-02.md)
adds explicit future-aware, non-deployable references. It checks RW-restricted and
expanded candidate sets, preserves no-action controls, and separates local hindsight
gains from theoretical bounds or learned-model improvements. The legacy simulation
and remote-KV mutation semantics are not yet aligned; that remains a prerequisite
for transferring a future cost/write-rate sweep to the backend.

The [read-coalescing factorial study](docs/coalescing-and-predictor-study-2026-11-29.md)
compares frozen predictors with and without batch-local duplicate GET suppression.
It retains no-action controls and distinguishes actual network-work reduction from
timing variation among predictors that make identical decisions. This is an opt-in
remote-KV experiment, not a new dashboard feature or a proven learned-model gain.

The subsequent [controller and utility study](docs/controller-and-utility-study-2026-11-29.md)
adds indexed bucket snapshots, an opt-in expired-route accounting fix, paired
granularity tests and cost-focused model selection. Its experiment build is isolated
from the dashboard; in-memory microbenchmarks, prediction proxies and actual remote
replays are reported separately.

The November 29 training update adds device-resident batches, optional fused AdamW,
hardware telemetry and request-order labels. `python -m ml.replica_survival train
--device auto ...` uses the GPU for the small recurrent models and CPU for the MLP.
See [hardware measurements and data audit](docs/training-runtime-and-data-audit-2026-11-29.md)
for commands, repeated timings, negative model results and the new fixed-threshold
dataset. This does not replace the dashboard model or establish a remote-KV speedup.

1. Stabilize repeated no-action and Recent-window timing before interpreting small improvements.
2. Validate model output scaling and account for future writes and replica invalidation cost.
3. Connect a small frozen predictor set to an online remote-KV experiment with identical requests.
4. Reserve new workloads for final comparison, then scale entity count and client concurrency.
5. Use physical RNIC measurements before making hardware-RDMA performance claims.

## Research rule

The original LSTM predicts whether an observed hot bucket will remain hot. The Utility-LSTM variant
instead learns whether a copy repays its measured cost from paired simulator outcomes. Neither
model selects a destination node. A separate controller checks available nodes and rejects actions
whose optimistic benefit cannot cover copy cost plus a safety margin. The latest unseen-cluster
replay improved accounted simulator time, but its confidence interval still includes zero. The
later shared-rule remote experiment does not establish a neural speedup. The thesis must report
both observations and their uncertainty rather than assuming the learned method always wins.
