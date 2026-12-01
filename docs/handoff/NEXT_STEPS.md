# Cloud validation and experiment freeze

Plan snapshot: 2 December 2026. None of the tasks below becomes complete merely
because it appears here. Preserve a dated outcome and evidence for each check.

## First session after handoff

1. Read the handoff entry, evidence and research decisions. Inspect Git status,
   branch and latest user instruction before editing.
2. Confirm that cloud deployment is mandatory and that the core freeze target is
   6 December. Do not divert into GPU utilization or open-ended model searches.
3. Inspect actual endpoint construction and replica-mutation semantics. Propose
   the smallest patch and acceptance tests, then implement under the current task.
4. Ask for cloud account/provider availability and a total spending cap before
   selecting/purchasing instances. No credentials belong in public documents.

## Work package A Multi-host correctness

Primary code entry points:

- `rdma/rdma_kv_main.cpp`: options, network endpoints and coordinator construction.
- `rdma/rdma_replication.cpp`: CM/verbs persistent transport and framing.
- `src/remote_kv.cpp`: CRUD, replica routing, invalidation, snapshots and versions.
- `scripts/run_remote_kv.py`: currently one memory SSH host/IP with per-node ports.
- `scripts/run_shared_model_kv.py` and `scripts/run_coalescing_matrix.py`: isolated
  deployment/forecast-comparison runners, not a general multi-host orchestrator.

Add an explicit node-ID to host/address/port mapping and preserve the old local
topology as an option. Handle server startup, log collection, readiness, errors and
cleanup per host. Validate distinct/invalid endpoints, nondefault bucket counts and
connection failures. Do not clean up unrelated user services or overwrite old VM builds.

Acceptance: one coordinator plus at least two independently addressed memory
instances perform real CRUD and primary-to-coordinator-to-replica transfer. Data
and read routing must be byte-correct after create/update/delete, copy, TTL expiry
and failed/ambiguous transport. Retain the single-writer coordinator boundary.

Multiple instances are not proof of independent physical hosts. Record the actual
instance layout, provider/network limits and any placement guarantees available.

## Work package B Align simulation and measurement

Add a deliberate simulator write-invalidation mode matching remote KV, retaining
the old write-fanout mode for historical replay. Add regression tests around writes
inside a window, expiry boundaries, replica routes, memory capacity and copy completion.
Do not group ordered mutations into a different request sequence.

Before a workload can support the read-hotspot claim, measure whether a node is
actually limiting service while other nodes have spare capacity. Check coordinator
serialization, per-node outstanding-RPC limits, server CPU and network work; do not
treat a displayed modeled load or a fixed 20-GET threshold as physical saturation.

Freeze the meaning of observation time: production logical bins versus paced cloud
load versus unpaced batch replay. If using unpaced windows, describe them as replay
partitions rather than claiming a real 30/90-second warning interval.

Acceptance: controlled histories give matching mutation/replica decisions between
aligned simulation and the tested backend. Discrepancies are reported, not hidden
with artificial sleeps or hand-picked bandwidth assumptions.

## Work package C Cloud deployment

Suggested minimum, not yet purchased: one coordinator/request instance and two
memory instances using the same supported architecture and OS family. No cloud GPU
is required merely to serve the existing small predictor.

Alibaba Cloud CPU eRDMA is a candidate, not a selected in-stock SKU. Official
[configuration guidance](https://www.alibabacloud.com/help/en/ecs/user-guide/configure-erdma-on-a-cpu-instance)
requires a supported instance, driver stack and enabled ERI. Verify current region,
quota, account availability, image, private networking and price before purchase.
Ordinary ECS/CVM branding does not guarantee RDMA. An eRDMA cloud testbed must not
be described as a verified bare-metal RNIC topology unless that is actually rented.

Deployment acceptance:

- RDMA device/provider identified and basic latency/bandwidth tests succeed between instances.
- Identical source/configuration hashes and required CM/verbs capabilities verified.
- Real application remote CRUD and snapshot/install work; no hidden TCP/local fallback.
- Receiver commits, sender sequences, versions, lengths and byte oracle checks agree.
- Private service access only; SSH management is separate from measured RDMA traffic.
- Driver/kernel/device, instance type, topology, payload sizes and test conditions saved.
- Cost calibration uses actual snapshot sizes and the current cloud environment,
  not old Soft-RoCE milliseconds or a fictitious transferred 4 MiB payload.

Cap provisioning/debugging time to protect the deadline, but do not silently cancel
cloud deployment. If it blocks, report the exact issue and reduce experimental
breadth with the user; do not fabricate successful hardware validation.

## Work package D Freeze policies and run final evaluation

Core comparisons from the official proposal are no action, reactive copying,
Recent-window and cost-aware LSTM. At most one additional strong alternative is
useful if already justified; avoid another foundation-model sweep.

The baseline is not a strawman. Existing RW already uses recent trends and cost
gating. Give all relevant predictors the same candidate budget, planning horizon,
placement choices, TTL, invalidation and backend optimizations. Compare candidate
expansion separately from predictor replacement. A simple persistence/write-aware
rule deserves the same information as the model; it is not a full MBal reproduction.

The latest remote experiments use frozen forecast CSVs. To claim an online model,
implement an explicit past-only inference call after a closed observation window,
measure feature construction and inference/control cost, and prevent future-request
access. Small CPU inference is an acceptable design to test; GPU serving is not
required for appearances. Do not call CSV replay live inference.

If training changes, select hyperparameters on training/development data only.
Exclude overlapping future-label horizons across splits and group related synthetic
variants. Set aside truly unused final trace segments/sources before tuning. Old
confirmation samples are no longer fresh. Use ordered real traces where available
and label generated requests/success assumptions explicitly.

Final measurement contract:

- Save a machine-readable plan BEFORE final runs: workload hashes, policy/model
  hashes, configurations, candidate rule, costs, horizons, seeds and selection rule.
- Use the same complete logical workload and correctness oracle for every policy.
  Count failed, rejected or unfinished work; never improve time by dropping requests.
- Keep warmup separate and use at least five paired repetitions after warmup as
  proposed, or explicitly justify an agreed deviation. Randomize/interleave order.
- Primary endpoint is total workload completion time with copy/invalidation and
  actual model/control costs. Setup/initialization/excluded costs are also reported.
- Secondary evidence: actual RPCs/bytes, useful replica reads, unused copies,
  invalidations, per-node load and model-call time. Tail latency needs per-request
  measurement; do not invent p99 from window averages.
- Predeclare a manageable mix of persistent/transient and read-heavy/mixed loads,
  plus a non-hot control. Report every declared case, not only a favorable region.
- Preserve raw runs and uncertainty. If actions/work are identical, do not attribute
  noisy timing differences to a superior predictor.

Acceptance is an auditable result and explanation, not necessarily a positive
LSTM result. It does not by itself guarantee originality, SOTA or an assessment grade.

## Freeze and writing schedule

These are targets from the 2 December discussion, not recorded completions:

| Target | Deliverable |
| --- | --- |
| 2--3 December | Handoff, endpoint/semantics work, cloud budget/availability and fixed measurement contract |
| 4 December | Cloud basic correctness and pilot viability; model/parameter selection frozen on development data |
| 5--6 December | Final fixed-rule comparisons where ready; archived core version, logs and result summaries |
| After core freeze | Thesis, analysis, figures and demo; only documented correctness fixes or separately labelled confirmation runs |

If the cloud or online loop cannot pass acceptance by Sunday, tell the user before
claiming a freeze of completed experiments. Freeze the completed scope/code with
remaining tasks explicit, revise the schedule, and retain cloud as a required delivery.

The thesis should be written in parallel now: architecture, implementation,
datasets, baselines, methodology and limitations do not depend on a winning model.
The official deadline is 30 December 2026, 14:00 Asia/Singapore; submission includes
Word/PDF thesis, similarity report, signed logbook, prototype/demo/process material
and AI-usage documentation. Do not invent past supervisor meetings or signatures.

## Outside the core freeze

Cross-country placement, KNN topology controllers, arbitrary multiwriter support,
Raft tuning, crash recovery, a production allocator and full 100k remote scalability
are not prerequisites to completing this bounded study. A short 100k correctness
or capacity check can be separately considered only after core acceptance and budget.

Avoid unrelated dashboard redesign. A demo must identify which backend it actually
drives; connecting the final cloud path is a bounded integration task, not permission
to imply that the existing frontend already shows the latest benchmark.
