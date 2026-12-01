#include "hotbucket/hindsight.hpp"

#include <stdexcept>

namespace hotbucket {

HindsightChoice ChooseHindsightCopy(const ClusterSimulator& state,
    const std::vector<WindowResult>& history, const std::vector<CounterfactualWindow>& future,
    HindsightScope scope, std::size_t severe_get_threshold) {
    if (future.empty()) throw std::invalid_argument("hindsight requires explicit future windows");
    std::vector<std::size_t> buckets;
    if (scope == HindsightScope::RecentWindowCandidate) {
        const auto candidate = SelectRecentWindowCandidate(history, state, severe_get_threshold);
        if (candidate) buckets.push_back(candidate->bucket_id);
    } else if (scope == HindsightScope::AllUnreplicatedBuckets) {
        for (std::size_t bucket = 0; bucket < state.Config().bucket_count; ++bucket)
            if (!state.HasReplica(bucket)) buckets.push_back(bucket);
    } else throw std::invalid_argument("unknown hindsight scope");
    HindsightChoice choice;
    double best = 0;
    for (const auto bucket : buckets) {
        const auto result = EvaluateReplicationFromState(state, bucket, future);
        choice.evaluated.push_back(result);
        if (result.net_utility_ms > best) {
            best = result.net_utility_ms;
            choice.decision = ReplicationDecision{bucket, result.best_target_node, 0.,
                result.no_copy_completion_ms - result.best_copy_completion_ms + result.copy_cost_ms,
                result.copy_cost_ms, "offline greedy hindsight, NOT deployable or globally optimal", 1.};
        }
    }
    return choice;
}

}  // namespace hotbucket
