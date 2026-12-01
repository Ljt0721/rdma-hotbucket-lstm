# Research decisions and literature relationships

Snapshot: 2 December 2026. This file separates user decisions, historical proposal
settings and proposed next steps. Do not silently turn a proposal into a completed result.

## Decisions and scope

| Item | Status |
| --- | --- |
| Cloud RDMA deployment | REQUIRED by the latest user clarification of the teacher's requirement. Supersedes the optional-cloud delivery plan, but does not edit the original submitted proposal. |
| Freeze | User wants the core experiment frozen this week; 6 December 2026 is the target. Correctness failures require explicit correction and affected reruns. |
| Main outcome | Same logical workload completion time including replication and model/control costs. Prediction metrics and resource counters explain, not replace, this outcome. |
| LSTM | Required research subject in the submitted title/aim, but superiority is a hypothesis. Other models may be compared; a formal scope/title change needs discussion with the user/advisor. |
| No-action control | Mandatory. Keep all requests, expected results and offered work, not a reduced-workload control. |
| Study setting | Small company/lab LAN KV store, near-homogeneous nodes. Cloud is a practical testbed, not a claim of production readiness or global placement. |
| Desired 100k entities | Long-term scale target; local scale UI and CPU microbenchmarks do not complete remote stress validation. |
| KNN/topology | Potential future placement work, separate from the predictor's useful-demand task. Do not expand into cross-datacenter scheduling before the freeze. |
| Server purchase | No provider, region, concrete SKU, inventory, account access or spending cap has been confirmed. No purchase is authorized by this handoff alone. |

The user's initial idea evolved from forecasting an unseen future hotspot toward
assessing whether observed heat will persist long enough to justify action.
Unpredictable onset does not eliminate persistence estimation, but neither temporal
correlation nor an LSTM architecture guarantees useful decisions.

Do not call the problem chaotic without evidence of deterministic dynamics and
sensitive initial conditions. Partial observability, exogenous demand, noise and
policy feedback are not by themselves proof of chaos. Predict offered demand
separately from the physical load changed by our routing whenever possible.

## Closest literature and limits

| Work | Verified idea relevant here | What it does not establish for this project |
| --- | --- | --- |
| [SPORE, SoCC 2013](https://doi.org/10.1145/2523616.2525970), *Understanding and Mitigating the Impact of Load Imbalance in the Memory Caching Tier* | Sampling, overload-triggered popularity-based selective replication and explicit consistency choices. Local abstract/introduction rechecked. | Selective replication or avoiding bookkeeping on lightly loaded nodes is not new; SPORE is not an LSTM bucket controller. |
| [MBal, EuroSys 2015](https://tddg.github.io/assets/pdf/eurosys15-mbal.pdf), *An In-Memory Object Caching Framework with Adaptive Load Balancing* | Section 3 has a cost/benefit analyzer; imbalance must persist across configurable consecutive epochs, four in its implementation. Key replication and progressively larger migrations are distinct phases. | Cost-awareness and persistent-hotspot filtering are established prior art. Its small-key replication can handle short-lived hotspots; duration alone does not determine profitability. |
| [Pegasus, OSDI 2020](https://www.usenix.org/conference/osdi20/presentation/li-jialin) | Selective object replication, load-aware routing and coherence directory on programmable switches; official abstract checked. | Not an off-the-shelf software/RDMA controller. Its throughput result under a latency SLO is not our fixed-trace completion-time result. |
| [Lion, ICDE 2024, author extended paper](https://rucdbmslab.github.io/publication/2024-lion/2024-Lion.pdf), *Minimizing Distributed Transactions through Adaptive Replica Provision* | Relevant sections use a cost model, lightweight LSTM workload prediction and asynchronous proactive replica adjustment. | LSTM plus advance replication is not new. Lion mainly reduces cross-node transactions by co-locating co-accessed partitions; it is not the same read-hotspot utility task. |
| [LAH, OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/xia), *Learning-Augmented Heuristics: Simple Yet Smart, Robust and Interpretable Cache Eviction* | S4-FIFO learns cache-level heuristic parameters with occasional asynchronous learning; official abstract and author artifact checked. | Learning parameters does not guarantee no regression for RW, and eviction-efficiency figures are not remote KV completion-time gains. |
| [FORGE, OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/yang-zhijun), *Mitigating Synchronization Amplification for Memory-Disaggregated Caching Systems* | Group-level and lazy synchronization reduce disaggregated-cache housekeeping costs. Local first pages and official abstract checked. | Not evidence that model accuracy fixes overhead. Gemini's shared report incorrectly called this EuroSys 2026; the PDF says OSDI. |
| [Kleio, HPDC 2019](https://doi.org/10.1145/3307681.3325398) | Relevant hybrid-memory learning/selection ideas and local full-text notes exist in the knowledge base. | Changing tiered-memory management to a multi-node KV setting is not automatically sufficient novelty. Verify the precise mechanism before reproducing it. |
| [QueryBot 5000, SIGMOD 2018](https://doi.org/10.1145/3183713.3196908) and [Sibyl, PACMMOD/SIGMOD 2024](https://doi.org/10.1145/3639308) | Database workload forecasting is prior art; forecast objects and downstream optimization actions matter. | SQL-level versus bucket-level wording alone does not prove a valuable unstudied problem. Preprint dates may differ from the final venue year. |

These are selected scope checks, not a statement that every linked paper was fully
read during this handoff. Do not describe a broad AI-generated literature report
as exhaustive original-source verification. In particular, the Gemini panoramic
report omitted Lion despite its relevance to prediction-driven replication.

Other relevant local reading includes Sandpiper, KVSwitch-related work, Pilaf,
HERD, FUSEE, SMART, Ditto and related memory-disaggregation/cache papers. Exact
titles/venues matter: do not conflate similarly named KVSwitch papers or substitute
a second-hand survey for the original method description.

## Where the literature is stored

The project parent directory contains:

- `FYP2 report/Literature Review Research/Distributed_Storage_Literature_Matrix.xlsx`.
- `FYP2 report/Literature Review Research/papers/`, including local SPORE, MBal and FORGE PDFs.
- `references/` and `references/text/` for earlier downloads/extractions.
- `references/collision_audit_2026/Kleio_full_text_reading_notes.md` and the Kleio PDF/text.
- `class material/`, `FYP2 materials/`, `example/`, and the official files in `final/final/`.

These parent-directory materials are not all part of this Git repository. Preserve
their existing locations. Do not claim a fresh clone contains the entire library.

## Claims to avoid and the defensible question

Do not claim any of the following without new evidence:

- Nobody has used LSTM to predict distributed workloads or drive replication.
- Previous load balancing ignores movement costs or treats predictions as perfect.
- The combination of existing mechanisms is automatically novel or publication-ready.
- A different hardware/data layer alone proves a gap.
- A negative model result is automatically novel or guarantees a high FYP grade.
- A cached object/value, an LLM attention KV-cache and an entity-state KV store
  have interchangeable semantics because they share the letters KV.

The bounded question is whether past-only demand/write information improves
replication decisions beyond strong rules under matched candidate, cost, routing,
consistency and runtime conditions in our small RDMA-oriented KV prototype.

An informative comparison may identify operating regions where simple rules suffice
and where learning helps. That is a research direction to substantiate against
related work, not an already proven unique gap. Keep failures and uncertainty.

## Reference reuse and presentation

The user wants strong, genuine, closely relevant references; more than 20 is allowed.
Critical LR should derive the problem and justify a potential solution, not list papers.
The LR matrix must cover all LR citations, with sufficient method/evaluation detail.
Methods and introduction can also cite sources; the final reference list covers all.

Paper-derived controller adaptations are not full reproductions of published systems.
State the adapted mechanism, omitted hardware/features and consistency differences.
Never present reported peak speedups from another paper as expected gains here.

Use short, clear Chinese explanations and natural, direct English in formal writing.
Do not reformat Word/PPT or change official titles without a specific request.
