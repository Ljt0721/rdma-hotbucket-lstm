# Frozen-model topology transfer

## Question

Can one shared LSTM predict persistent hot buckets after Node and Bucket counts change, without
retraining on the new topology?

This experiment isolates topology from workload. Every configuration replays the same Twitter
Cluster 045 production request stream. Only key-to-bucket mapping and bucket-to-node mapping change.

## Split

| Split | Node/Bucket configurations | Used to update weights |
|---|---|---|
| Training | 2/32, 4/64, 8/128 | Yes |
| Validation | 3/48 | No; early stopping and gate selection only |
| Test | 5/80, 7/112 | No |

The LSTM receives no topology sizes or identifiers. Its inputs are hotspot-threshold ratio,
bucket load relative to the average bucket, read ratio, node capacity ratio, node load relative to
the average node, and cluster traffic relative to its calibration period.

## Frozen test results

At probability 0.50, the two unseen test topologies contain 105,414 currently hot candidates and
13,377 persistent events.

| Method | Precision | Recall | F1 | Decisions |
|---|---:|---:|---:|---:|
| Copy every current hotspot | 12.69% | 100.00% | 0.225 | 105,414 |
| Latest two windows hot | 25.82% | 37.90% | 0.307 | 19,633 |
| Recent three-window mean | 30.32% | 40.61% | 0.347 | 17,918 |
| Frozen LSTM | 29.73% | 70.22% | 0.418 | 31,598 |

The per-topology LSTM F1 scores are 0.415 for 5/80 and 0.419 for 7/112. The model therefore does not
collapse when the held-out topology changes. It detects substantially more persistent events than
the recent-window rule, at the cost of more candidate actions.

A probability threshold of 0.74 was selected using validation data only. On the frozen test data it
raises precision to 54.36%, lowers recall to 18.97%, and proposes 4,669 candidates. The dashboard
uses this conservative gate before the topology-aware cost check.

Single-threaded CPU inference remains below one millisecond on average: 0.763 ms for a batch of 80
bucket sequences and 0.806 ms for 112 sequences over 500 measured iterations. This controller work
runs once per observation window, not on the RDMA request path.

## Controller boundary

The LSTM only predicts persistence probability and future GET demand. The controller now evaluates
every available target node, excludes the primary and existing replicas, estimates the benefit of
routing reads to each candidate, subtracts copy cost, and chooses the highest positive utility. KNN
is unnecessary for the current 2-16 node prototype; it remains a possible candidate-shortlisting
method for a much larger future topology.

## End-to-end smoke result

An unseen local 5/80 synthetic Step workload was replayed with 10,000 entities and identical request
settings. Total modeled completion time was 136,237.96 ms for no action, 103,840.72 ms for LSTM,
55,069.38 ms for recent-window, and 49,783.32 ms for reactive copying. LSTM improves over no action
but does not beat the simpler policies on this regular synthetic pattern. This is expected evidence
that topology transfer alone does not guarantee workload transfer.

## Claim boundary

The result supports reuse across the tested Node/Bucket configurations for the same workload. It
does not yet prove zero-shot transfer between unrelated companies. That requires heterogeneous
training traces and a leave-one-workload-out experiment. When Bucket count changes, the system also
needs a six-window warm-up because keys are rehashed; reactive handling remains active during that
period.
