#pragma once

#include "hotbucket/types.hpp"

#include <cstddef>
#include <vector>

namespace hotbucket {

class ClusterSimulator;

struct CounterfactualWindow {
    std::size_t window_id{};
    std::size_t generated_hot_bucket{};
    std::vector<Request> requests;
    std::vector<RequestRun> runs{};
};

struct ReplicationCounterfactual {
    std::size_t bucket_id{};
    std::size_t best_target_node{};
    double no_copy_completion_ms{};
    double best_copy_completion_ms{};
    double copy_cost_ms{};
    double net_utility_ms{};
};

ReplicationCounterfactual EvaluateIsolatedReplication(
    const SimulationConfig& config,
    const std::vector<std::size_t>& bucket_bytes,
    std::size_t bucket_id,
    const std::vector<CounterfactualWindow>& future_windows);

ReplicationCounterfactual EvaluateReplicationFromState(
    const ClusterSimulator& cluster_state,
    std::size_t bucket_id,
    const std::vector<CounterfactualWindow>& future_windows);

double EvaluateNoCopyFromState(const ClusterSimulator& cluster_state,
    const std::vector<CounterfactualWindow>& future_windows);

}  // namespace hotbucket
