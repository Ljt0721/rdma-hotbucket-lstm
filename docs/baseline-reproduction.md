# Baseline reproduction and fair comparison

Updated: 2026-11-08

## What the earlier systems optimize

The reviewed systems do not all solve the same problem. They must not be placed in one chart as if
each were a hotspot predictor.

| Work | Main mechanism | How it informs this prototype | Fair policy baseline? |
|---|---|---|---|
| [HERD](https://github.com/efficient/HERD) | One-round-trip request handling using RDMA WRITE and messaging verbs | Persistent connections, queue-pair reuse, batching, and request-path design | No. It changes the transport path rather than hotspot decisions. |
| Pilaf | One-sided RDMA reads with self-verifying records and server-handled writes | Read-path validation and low server CPU overhead | No. It is a KV data-path design. |
| [FUSEE](https://github.com/dmemsys/FUSEE) | Client-centric replicated metadata, two-level memory allocation, and embedded recovery logs | Metadata and memory-management structure | No. It focuses on disaggregated metadata and failures. |
| [DINOMO](https://github.com/utsaslab/dinomo) | Ownership partitioning, adaptive caching, selective replication, and lightweight reconfiguration | Monitoring interfaces and selective replication | Partly. Its complete deployment is too different, but its selective-replication idea is relevant. |
| [NetCache](https://github.com/netx-repo/netcache-p4) | Detect and cache hot keys in a programmable switch | A cache-based hotspot alternative | Not in the common C++ path because it requires P4/BMv2 or Tofino. |
| [KVSwitch](https://doi.org/10.3390/electronics8091008) | Two-interval popularity prediction, threshold-controlled replication, and in-switch redirection | Direct paper-derived predictive replication baseline | Yes, as the documented bucket-level adaptation below. |
| [NetKV](https://faculty.cs.gwu.edu/timwood/papers/16-ICAC-netkv.pdf) | Hot-key frequency detection, adaptive replica counts, and virtual-key placement through a software proxy | Frequency-to-replica rule and virtual-key destination mapping | Only as the explicitly simplified `netkv-inspired` adaptation below. |
| [XStore](https://www.usenix.org/conference/osdi20/presentation/wei) | Learned client cache predicts positions in a remote ordered index | Shows how learned models and fallback paths can reduce RDMA round trips | No. It predicts key positions, not future demand. |

The existing `third_party/rdma_bench` submodule contains HERD-style RDMA examples. The DINOMO
artifact is also retained as a read-only submodule. FUSEE and XStore are studied through their paper
and public repositories but are not copied into the implementation because their systems and
experimental assumptions differ substantially from this small cluster.

## Policies in the common harness

Every policy receives the same initial entity snapshot, seed, node capacities and workload. Imported
traces retain the same bucket-window GET/PUT counts and deterministic replay order across policies;
they do not retain the production trace's original per-key request order. The common routing,
replica lifetime and one-new-copy-per-window limit are shared. Only the decision policy changes.

1. `no-action`: static hash placement with no temporary replicas.
2. `reactive`: copy after the previous window has already exceeded the severe-hotspot threshold.
3. `kvswitch`: bucket-level adaptation of KVSwitch. It combines popularity from the previous two
   windows, uses the paper's threshold-derived replica count, and chooses the next ring position. The
   current controller installs at most one new replica per period, so the UI calls it **KVSwitch-style**
   rather than claiming a complete Tofino reproduction.
4. `recent-window`: extrapolate the latest two measurements, then copy only when estimated benefit
   exceeds measured copy cost.
5. `lstm`: use frozen LSTM predictions, then apply the same cost-aware copy gate.
6. `netkv-inspired`: use the latest window's total query frequency, request
   `ceil(frequency / threshold)` copies including the primary, and hash a deterministic virtual-key
   name to a destination not already holding that bucket. It does not forecast or use a cost gate.

The November runner exposes all six policies. The existing dashboard comparison still exposes its
original five policies; adding a CLI policy does not automatically add it to the dashboard.

## Paper fidelity and adaptations

KVSwitch Equation (1) estimates popularity from query counts, not GET counts alone. The adaptation
now counts GET and PUT for popularity and replica count. Only GET demand is credited as read-splitting
benefit. The previous GET-only interpretation was corrected and covered by a write-only unit test.
The default history weight is 0.5. This is not a linear-regression fit.

NetKV Sections IV.B-C motivate the frequency-to-replica rule and virtual-key placement. The original
system also has a balls-and-bins threshold calculation, approximate heavy-hitter counters, DPDK proxy
processing, write coordination, and removal of cold replicas. Those parts are **not reproduced**.
This prototype uses exact bucket counters, a fixed validation-selected threshold, hash/modulo
placement with linear probing, shared routing and a shared TTL. It installs one new copy per window,
rather than reproducing the original system's complete action schedule or weighted virtual-key
routing. Neither adaptation is a deployment of the authors' original artifact.

The threshold multiplier is selected separately for each payload setting on 13 existing validation
traces (chronological 70-85% interval), from `0.5, 1, 2, 4, 8`. Both adaptations selected 8 in the
November experiment. This is the best tested value, at the edge of a small grid, not a general optimum.
It is frozen before the subsequent comparison. The already inspected comparison corpus is
development evidence, not a fresh final test set.

Consequently, these experiments compare controller rules under a common harness. They do not
establish that our system beats the original NetKV or KVSwitch systems. Their published throughput
figures must not be put beside this simulator's modeled completion times as comparable measurements.

## Fixed CRUD trace

The dashboard's **Same-trace policy comparison** runs its five policies with one immutable seed. Each
run performs real operations on the same C++ in-memory entity store:

- load the same initial entity snapshot;
- create 10,000 deterministic tank-like entities;
- replay the same GET/UPDATE sequence and moving-hotspot schedule;
- delete the same 1,000 created entity IDs;
- verify every operation and report any failure.

The output deliberately separates two measurements:

- `crud_actual_ms`: wall time inside local C++ CREATE/GET/UPDATE/DELETE calls and
  copying serialized bucket values;
- `total_completion_ms`: distributed completion time estimated from per-node capacity, queueing,
  copy cost, and control overhead.

`crud_actual_ms` is not labelled as RDMA latency because the request operations currently execute in
the local C++ store. Physical RDMA is already used for bucket replication in RDMA mode, but the full
remote GET/UPDATE path remains a later milestone. Formal results must repeat each fixed trace at
least five times after warm-up and report paired differences between policies.

The November command-line batch instead uses 1,024 initial entities, 1,000 synthetic creates and
100 synthetic deletes per run. Its 1,000,000 imported operations per trace are bucket-window
GET/PUT counts applied to representative entity keys, not a full original-key production replay.
See [the experiment record](paper-baseline-experiment-2026-11-08.md) for the saved data and results.
