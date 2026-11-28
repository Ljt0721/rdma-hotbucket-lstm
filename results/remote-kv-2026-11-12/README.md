# Remote KV experiment files

`paired-v3/` completed and passed its independent audit: ten measured runs, five no-copy controls,
952 business operations per run and 10,010 receiver-matched measured RPCs. Two saved warm-ups are
excluded. The verification additionally checked read-after-write/delete, expiry and binary values.

Measured mean batch times: no copying **10.668 s**, reactive copying **11.329 s** (6.189% slower in
this one sequential synthetic workload). This is not an LSTM test or a concurrent overload result.

- `inputs/workload.csv`: exact synthetic tank-state CRUD schedule and variable-size values.
- `summary.csv`: per-run measured times, raw RPC counts, copies and replica reads; warm-ups marked.
- `no_action_summary.csv`: measured runs that make no copy, snapshot, invalidation or replica-read calls.
- `runs/verification/`: real remote correctness checks, including physical expiry and binary values.
- `runs/repeat-XX-<policy>/operations.csv`: each application operation in input order.
- `runs/repeat-XX-<policy>/rpc.csv`: actual RDMA request/reply sizes, sequence and timing.
- `runs/repeat-XX-<policy>/server-node-N.log`: receiver commits and memory-record counts.
- `runs/.../audit.json`: byte-checksum oracle, identical schedule and receiver-matching checks.
- `audit.json`: independently repeated whole-batch integrity audit.
- `plots/comparison.csv`, `plots/actual_batch_time.png`: measured results; not simulated service time.

`source-v1.tar.gz`, `source-v2.tar.gz` and `source-v3.tar.gz` preserve implementation stages.
The repeated batch uses v3. `smoke-v2/` is an earlier successful verification, not a timing control.
`sanitizer.log` records the passed core ASan/UBSan test. `replica-v2-regression/` retains the six
measured transfers used to check the older replica-only protocol after the shared transport change;
do not use its two-point fit as a formal cost calibration. `analysis-tools.tar.gz` preserves the
post-run audit/plotting tools and implementation notes.

See [implementation and limits](../../docs/remote-kv-implementation.md). This batch has one outstanding
request, one coordinator, five logical processes on one VM and no LSTM. It does not test overload
mitigation, multi-host scaling, independent writers, recovery or physical-RNIC throughput.
