# FYP demo (frontend + backend)

Double-click `start_demo.bat`, or run `python server.py` and open http://127.0.0.1:8765.

- **Overview** — the question, the pipeline and the three findings.
- **Replication Lab** — pick workload (v1 or v4), an evaluation scenario (50–59) and a lead time, press Run. The backend runs the frozen battlefield generator live for that seed (100,000 entities), checks the run is bit-identical to the evaluated scenario, then replays the decisions each method made in the pre-registered evaluation through the same greedy placement and saturated-node scoring. Shows each method's time saved, cumulative curves, and the 16 memory nodes in any window: home buckets coloured by reads, replicas received, buckets copied out, busiest node, and the list of replication operations.
- **Battlefield Replay** — all entities drawn on the map (Blue/Red, reserves lighter), reads per bucket, front line, day/night, the buckets the chosen method replicates and to which node, node loads before/after, and battle events.
- **Results** — every headline table from the thesis.

Needs Python with numpy. Expects `../battlefield/` (generators and saved scenarios) and `../logs/decisions_*_N16.npz` (exported by the evaluation runs). LSTM decisions come from the frozen evaluation runs; no model is retrained here.
