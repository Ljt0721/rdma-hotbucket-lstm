# Controller Study Summary

- **Matrix:** three randomized blocks of fixed, synthetic development workloads on shared-host Soft-RoCE.
  These repeats describe local variability, not independent traces, production performance, physical-RNIC
  scaling, or a stable model ranking. Both 20/80 layouts preserve primary homes with five nodes and
  identical input bytes. The granularity workload deliberately introduces coarse-only write collisions;
  layout changes therefore include gate eligibility, replica lifetime, and snapshot size.
  The common copy-cost heuristic was not calibrated separately by snapshot size. Demand and
  lifetime-eligible forecasts use different targets, so this is a comparison of full policies.
- **Time accounting:** replay is measured. Forecast time is measured offline and reported separately.
  Their sum is stage accounting, not measured online inference. Positive paired savings or reduction
  means the trial was faster than its paired reference. Positive extra forecast time or creation
  overhead means the trial took longer for that phase. SD is the sample SD.
- **RPC work:** identical signatures cannot establish a replication-work gain. Different signatures
  are not evidence of a gain either. The signature includes bucket IDs and does not ignore rehashing,
  so a difference across layouts does not by itself imply a different CRUD stream. No raw RPC logs
  were reopened; audit totals are carried forward from the completed block audits.
- **Snapshot:** the separate in-memory component benchmark does not measure network transfer or
  100,000-entity remote CRUD. Creation overhead is indexed minus scan, paired by repeat.
- **Utility:** all frozen models, domains, and configured copy costs are retained. The cost summary
  uses an equal-weight mean over costs within each domain. These read-equivalent scores are development
  proxies, not RDMA timing results or an independent final test. Blank forecast metrics mean unavailable.

Tables retain all runs and pairs, including controls and identical-work pairs. The figures show all
repeats or all utility cells, without selecting winners.
