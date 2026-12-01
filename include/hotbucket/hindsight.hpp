#pragma once

#include "hotbucket/counterfactual.hpp"
#include "hotbucket/policies.hpp"

namespace hotbucket {

enum class HindsightScope { RecentWindowCandidate, AllUnreplicatedBuckets };
struct HindsightChoice {
    std::optional<ReplicationDecision> decision;
    std::vector<ReplicationCounterfactual> evaluated;
};

// Offline diagnostic only: future requests are an explicit, required argument.
HindsightChoice ChooseHindsightCopy(const ClusterSimulator& state,
    const std::vector<WindowResult>& history, const std::vector<CounterfactualWindow>& future,
    HindsightScope scope, std::size_t severe_get_threshold);

}  // namespace hotbucket
