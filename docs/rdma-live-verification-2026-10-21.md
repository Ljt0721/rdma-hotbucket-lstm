# Live RDMA replication verification, 2026-10-21

## Environment

The memory VM and compute VM both reported `rxe_ens37` as `ACTIVE` and `LINK_UP`. This is Linux
Soft-RoCE: it executes the standard RDMA CM and verbs APIs in software over the VM network. It is
not a hardware-RNIC latency measurement.

## Verified transfer

The compute VM built a replica bundle from the battlefield entity memory cluster rather than using
the synthetic calibration payload. Bucket 43 contained one entity record. A persistent RC queue
pair sent the same 576-byte encoded bundle three times with `IBV_WR_RDMA_WRITE`.

The memory VM accepted sequence numbers 1, 2, and 3, checked the length and checksum, decoded the
bundle, verified target node 0, and committed it into its in-process replica map. The final server
state reported one stored bucket because later generations replaced the same bucket ID.

The captured client run reported:

| Sequence | Encoded bytes | WRITE completion | End to end |
| ---: | ---: | ---: | ---: |
| 1 | 576 | 1.107 ms | 11.797 ms |
| 2 | 576 | 8.713 ms | 10.331 ms |
| 3 | 576 | 11.026 ms | 12.828 ms |

Only three operations were used for protocol verification, so these values are not a performance
benchmark. VM scheduling and the software provider produce large variance. The one-time persistent
session setup was 141.794 ms and was not repeated for each WRITE.

Raw evidence is stored in `results/rdma-live-proof/client.log`, `server.log`, and the two RDMA-link
logs.

## Current boundary

- The transferred bytes are real serialized entity bytes and are stored in the memory VM process.
- The compute VM and memory VM are separate machines at the virtualization level.
- Multiple logical memory nodes are separate server processes and ports on the same memory VM, not
  separate physical hosts.
- The remote replica map is volatile and disappears when the service exits.
- GET/UPDATE replay still uses the compute-side C++ memory store. Remote RDMA READ and remote replica
  expiry are not yet connected to that request path.
- Real RDMA mode charges measured replication end-to-end time to the copy decision, but the final
  thesis comparison still needs fixed-request replay and physical-RNIC confirmation.
