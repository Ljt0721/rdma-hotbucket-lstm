# Remote KV path: 12 November 2026

This is a new command-line path. The dashboard and the November 8 service-time simulation are not
silently converted into remote-KV benchmarks. Their previous results retain their original limits.

## What actually runs remotely

`hotbucket_rdma_kv` stores entity IDs and binary values in memory-node processes. CREATE, GET,
UPDATE and DELETE execute on those processes, not the client's local store. Each persistent RC
connection uses RDMA WRITE for the request payload, SEND for notification, a reverse RDMA WRITE
for the response payload, and SEND for the reply notification. The client checks sequence numbers,
lengths, checksums, operation and key. This is an RDMA request/response protocol with server CPU
processing, not a CPU-free one-sided RDMA READ index.

The existing replica-only protocol remains the default service. KV sessions have a distinct
handshake magic, so they cannot accidentally connect as replica-only sessions. Registered staging
buffers remain allocated for the session and are never resized after registration.

Primary placement is `bucket = key % bucket_count`, `home = bucket % node_count`. A single writer
coordinator owns routing and uses round-robin reads over the primary and published replicas.

## Copying and correctness

1. Read a versioned bucket snapshot from its actual primary server.
2. Relay those returned bytes through the compute client to the destination server.
3. Wait for a validated installation reply before adding the destination to read routing.
4. Before CREATE, UPDATE or DELETE, remove that bucket's replica routes and wait for remote
   invalidation replies. Only then mutate the primary. Later reads go to the primary until copied again.
5. Explicit monotonic window updates remove expired replica records on the receiver as well as
   the routing entries. Generation checks reject expired snapshot reinstallation and stale routes.

This is compute-relayed copying, not direct server-to-server RDMA. Its two payload hops and all
invalidation operations are included in the measured batch time. Write-heavy workloads can lose
their read replicas frequently; that cost must not be hidden.

Versions do not reset after DELETE/CREATE within a server lifetime. Conditional UPDATE/DELETE can
reject an old version. A missing key in a valid replica is a normal miss; a missing/expired replica
is a separate error. Ambiguous transport failures poison the coordinator: it refuses later operations
instead of guessing whether a write committed or returning an old replica.

The consistency boundary is **one single-threaded coordinator with no independent writers**.
There is no distributed transaction protocol, Raft, multi-writer ownership lease or crash recovery.
Do not reconnect an independent coordinator and assume its empty routing table represents old
server state. Experiments start fresh server processes. Values are volatile RAM, not durable disk data.
Replica TTL uses explicit observation windows, not a real-time autonomous expiry service. The store
limits payload bytes; it is not a production allocator with fully accounted metadata or eviction.

## Validation

Portable core tests cover frame truncation/length limits, duplicate and missing keys, conditional
writes, delete/recreate versions, byte-exact replicated reads, physical TTL cleanup, generation
rejection, atomic capacity rejection and injected invalidation failure. The Linux core was also
checked using AddressSanitizer and UndefinedBehaviorSanitizer; this does not prove a bug-free RDMA
transport or exhaustive concurrency correctness.

VM verification exercises real CREATE/GET/UPDATE/DELETE, a primary-to-client-to-replica copy,
read-after-update, read-after-delete, physical expiry and a 64 KiB binary value. Every successful
application GET in replay is compared byte-for-byte against an independent client-side oracle.
The oracle validates results; it never supplies values to the remote GET implementation.

Sender RPC logs are matched against receiver commits by node, sequence, operation, key, status
and byte counts. Saved inputs and application output hashes allow checks without rerunning VMs.

## Initial timing experiment

The fixed synthetic tank-state workload contains 952 business operations: 136 creates, 80 updates,
8 deletes and 728 reads (including eight expected misses after deletion). There are also eight
window markers. Values are JSON attribute maps with variable-size payloads. It is **not** a real
Twitter/YouTube workload or a 100,000-entity test.

Two elementary policies are compared: `no-action` and `reactive-copy`. The latter copies the previous
window's most-read bucket if it received at least 20 reads; its destination is the next logical node
and its TTL is two windows. It is not the earlier Recent-window predictor or a literature-system
reproduction. No LSTM is run here. This experiment validates the remote path and the cost of its
operations before reconnecting learned controllers.

Each policy runs five measured repetitions after one saved, excluded warm-up. Each run has fresh
servers, an identical input file and a byte-exact output audit. Policy order is deterministically
randomized. Batch wall time includes CRUD, copying, invalidation, window control, validation and log
work; it excludes input parsing and persistent-connection setup, whose time is recorded separately.

Only one request is outstanding at a time. Five logical nodes share a memory VM, and both VMs share
one Windows host. There is no controlled offered-load ramp, no concurrent hotspot saturation and no
physical RNIC. Thus faster/slower batch times cannot establish multi-host throughput scaling or the
value of learned hotspot mitigation. Further concurrency and fair policy integration are required.

Canonical files and measured results are under `results/remote-kv-2026-11-12/paired-v3/`.
`source-v3.tar.gz` records the source used for that comparison; `smoke-v2/` is the earlier verification
run whose old `verified_gets` summary was just a pass count. Do not treat it as a no-action batch.

### Observed results

The completed batch contains ten measured runs, two excluded warm-ups and a separate verification.
The independent audit matched all **10,010 measured RPCs** to receiver records. Every run has the
same 952 business operations and 720 successful byte-verified GETs; its eight missing-key reads are
expected outcomes, not failed operations. Five unoptimized controls are saved separately.

| Policy | Mean batch time | Sample SD | Copies/run | Replica GETs/run | RPCs/run |
|---|---:|---:|---:|---:|---:|
| No copying | 10.668 s | 0.236 s | 0 | 0 | 992 |
| Reactive copying | 11.329 s | 0.584 s | 7 | 165 | 1,010 |

Reactive copying is 6.189% slower in this particular sequential experiment. There is no controlled
overload to alleviate, so this does not disprove hotspot replication under concurrent load. Nor
does it establish a statistically general effect from one synthetic workload. It is a real overhead
measurement and a correctness milestone, not a positive model result. Persistent-session setup
averages 0.327 s and 0.359 s respectively and is excluded from the batch column but retained in CSV.

The Linux KV binary SHA256 matches on both guests:
`a87e4c0689069f6d2e9a55857051707055aa0abca43b54b6b2a7d3061d882111`.
Windows core tests, both Linux CTest suites, five Python harness tests, and the core ASan/UBSan check
passed. A six-sample, two-payload replica-only regression also passed using the new shared transport.
Its folder `replica-v2-regression/` is a compatibility check, **not a replacement cost calibration**;
the fitted two-point line is not evidence of a reliable performance model.

## Build and run

The Windows build script compiles core tests but cannot provide Linux verbs. On each Linux VM, build
the current source with:

```bash
cmake -S /home/ljt/rdma-remote-kv-20261112 -B /home/ljt/rdma-remote-kv-20261112/build -DCMAKE_BUILD_TYPE=Release -DHOTBUCKET_ENABLE_RDMA=ON
cmake --build /home/ljt/rdma-remote-kv-20261112/build -j2
ctest --test-dir /home/ljt/rdma-remote-kv-20261112/build --output-on-failure
```

With both guests running, `rdma link` active and the same source deployed to the isolated path on both
VMs, run from the Windows repository root. Choose a new output directory; old results are never overwritten:

```powershell
python -u scripts/run_remote_kv.py --verify-only --output-dir results/remote-kv-new-verification
python -u scripts/run_remote_kv.py --repeat 5 --warmup 1 --output-dir results/remote-kv-new-comparison
python scripts/audit_remote_kv.py --input-dir results/remote-kv-new-comparison
python scripts/plot_remote_kv.py --input-dir results/remote-kv-new-comparison
```

The runner owns ports 7800-7804 while a run is active and cleans up only its own receiver processes.
VMs remain running afterwards. Do not expose these unauthenticated laboratory services to the Internet.
The React Start Simulation button still invokes its existing backend; it does not start this new path.

Next: add concurrent request generation and server-side load measurements, preserve the single-writer
correctness boundary, calibrate the controller against actual copy/invalidation costs, and then
compare Recent-window and learned models on the same original-key workloads. A model-only timing
gain must not be relabelled as a gain on this remote implementation.
