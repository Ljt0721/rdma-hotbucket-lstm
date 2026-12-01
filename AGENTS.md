# Project continuity

Before continuing this FYP, read `docs/handoff/README.md`, then its evidence,
research-decisions and next-steps files. The handoff is a dated snapshot, not a
substitute for inspecting current code and the latest user request.

## Current priorities

- Cloud RDMA deployment is REQUIRED by the user's latest clarification. The
  original proposal's optional-cloud wording is no longer the delivery plan.
- Target a core experiment freeze by 6 December 2026. This is a target, not a
  completed milestone or permission to retain incorrect results.
- Finish a small, auditable cloud KV prototype and fair policy comparisons.
  Do not restart an open-ended model search or promise an LSTM/SOTA victory.
- Answer the user in clear Chinese. Explain unfamiliar terms briefly.

## Scientific integrity

- Separate mathematical simulation, replica-only RDMA, actual remote CRUD,
  offline forecast accounting, and live inference. Do not merge their claims.
- No action is a mandatory control. Give simple and learned methods the same
  candidates, costs, placement, backend optimizations and replica semantics.
- Historical test/confirmation traces already inspected are development data
  for further model selection. Reserve new final evaluation data before tuning.
- Preserve negative results, interrupted runs, inputs, hashes and raw logs.
  New experiments use new output directories; never overwrite old evidence.
- Hindsight is finite-horizon greedy diagnosis, not a deployable model or a
  theoretical/global performance bound.
- The legacy simulator's write-fanout semantics differ from remote-KV write
  invalidation. Align them explicitly before claiming simulation-to-cloud transfer.
- A forecast-error improvement, engineering speedup or identical-action timing
  fluctuation is not evidence of a learned replication benefit.
- Read primary sources. Existing prediction/cost-aware replication is prior art;
  different terminology or an unreported combination does not establish novelty.

## Operational boundaries

- The handoff task does not authorize starting training, VMs or experiments.
  Resume those only when requested in the current task.
- Check current Git state before editing; preserve user changes and isolated VM
  experiment builds. Do not replace the dashboard build without a scoped reason.
- Do not edit/reformat the official proposal, thesis or slides unless requested.
- Keep passwords, private keys, cloud tokens, billing details and raw chat history
  out of Git and handoff documents. Do not expose unauthenticated KV services publicly.
- Cloud purchases need the user's account/configuration choices and spending
  authorization. Do not infer a budget from willingness to rent servers.
- Record meaningful new findings and corrected interpretations in the handoff
  and evidence documents so subsequent chats do not resurrect old conclusions.
