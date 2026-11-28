# Training on Twitter production cache traces

## Data source

The data comes from the official `pelikan-io/cache-trace` release used by the OSDI 2020 Twitter
cache workload study. Its 54 public samples contain anonymized production requests with timestamp,
key, key size, value size, client ID, operation, and TTL. The downloaded sample directory is about
2.9 GiB and is licensed CC BY 4.0.

Source: <https://github.com/pelikan-io/cache-trace>

Paper: <https://www.cs.cmu.edu/~juncheny/publications/osdi20-twemcache.pdf>

## Conversion used in this project

- Each anonymized key is mapped to one of 64 experimental buckets with CRC32.
- Each bucket has one of five simulated home nodes.
- GET and GETS are reads. Update and delete operations are counted as write-side demand.
- One observation window is 30 seconds.
- A severe threshold is estimated only from the first 20% of each trace.
- Six observed windows are used to predict the next three windows.
- A candidate is evaluated only after its latest observed window is already severe.
- The target is positive when at least two of the next three windows remain severe.

This design answers whether the first overload is likely to continue. It does not try to predict an
unannounced flash crowd. The original Twitter server placement is not public, so the bucket and node
mapping is part of our experiment rather than a reconstruction of Twitter's deployment.

## What was trained

The shared LSTM has one layer, 32 hidden units, and 5,186 trainable parameters. Its six relative
features are hotspot-threshold ratio, write-request share, read ratio, bucket request share, home
node load ratio, and cluster request-rate ratio. Relative values are used because raw request counts
differ greatly among clusters.

The main chronological dataset contains 36,869 training candidates, 12,994 validation candidates,
and 9,858 untouched test candidates. Only 343 test candidates remain severe in at least two of the
next three windows, so accuracy alone would be misleading.

## Results so far

The balanced shared model achieved 15.46% precision and 90.09% recall on the chronological test
split. It selected 1,999 copy candidates and found 309 of the 343 persistent hotspots. Copying every
currently hot bucket would make 9,858 copy decisions for the same 343 useful cases. The model
therefore removes many clearly weak candidates, although 1,690 selected cases are still false
positives and must be rejected by the later cost check where possible.

The recent-three-window rule is a necessary simple baseline. It achieved 18.65% precision and
30.61% recall, selecting 563 candidates and finding 105 persistent hotspots. Its F1 score was 0.232,
compared with 0.264 for the LSTM. The rule is more selective, while the LSTM finds many more of the
events that continue. The replay experiment must determine whether those additional detections save
more time than their additional copies consume.

Cluster 045 contains more persistent hotspots. Its balanced local model achieved 15.94% precision
and 79.27% recall: 1,368 candidates were selected, 218 were useful, and 57 persistent events were
missed. Copying every current hotspot would make 2,788 decisions for only 275 useful events.
The recent-three-window rule selected 455 candidates but found only 63 of the 275 persistent events.

Cluster 050 is different. Only 23 of 4,420 test candidates are persistent. Conservative training
predicts no copies. This avoids thousands of likely wasted copies but misses all 23 persistent
events. It shows that a workload with rare persistence may not justify LSTM-controlled replication.

An independent-cluster experiment also failed: a model trained on one set of clusters found none of
the 61 persistent test cases in two unseen clusters. The current evidence does not support a single
model that can be deployed unchanged on unrelated workloads. The defensible FYP design is to train
or calibrate from the target local cluster's own history and compare it with simple recent-window
rules.

Raising the probability threshold did not provide a stable shortcut. A threshold selected only on
Cluster 045 validation data produced no positive decisions in its later test period. This is further
evidence of workload drift and is why the final policy must combine prediction with measured copy
cost instead of treating a probability threshold as a complete solution.

## Interpretation and next experiment

Real traces are substantially harder than the earlier synthetic moving-hotspot traces. The useful
question is no longer whether LSTM can predict every hotspot. It is whether a conservative model,
followed by a copy-cost check, reduces total request completion time while avoiding enough useless
replicas.

The next experiment must replay the same held-out request sequence under no copying, reactive
copying, a recent-window rule, and LSTM plus the cost check. The final comparison will use total
completion time and copy count. Prediction precision and recall explain the result but are not the
final performance claim.
