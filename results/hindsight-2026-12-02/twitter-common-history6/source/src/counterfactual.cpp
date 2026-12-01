#include "hotbucket/counterfactual.hpp"

#include "hotbucket/cluster.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace hotbucket {

namespace {

double ReplayWindows(ClusterSimulator& cluster,
                     const std::vector<CounterfactualWindow>& windows,
                     double first_window_copy_cost_ms) {
    double completion_ms = 0.0;
    for (std::size_t index = 0; index < windows.size(); ++index) {
        const auto& window = windows[index];
        cluster.BeginWindow(window.window_id);
        const double copy_cost_ms = index == 0 ? first_window_copy_cost_ms : 0.0;
        completion_ms += (window.runs.empty() ? cluster.ProcessWindow(
            window.window_id,
            window.generated_hot_bucket,
            window.requests,
            copy_cost_ms) : cluster.ProcessRuns(window.window_id, window.generated_hot_bucket,
                window.runs, copy_cost_ms)).window_completion_ms;
    }
    return completion_ms;
}

}  // namespace

ReplicationCounterfactual EvaluateIsolatedReplication(
    const SimulationConfig& config,
    const std::vector<std::size_t>& bucket_bytes,
    std::size_t bucket_id,
    const std::vector<CounterfactualWindow>& future_windows) {
    if (bucket_id >= config.bucket_count) {
        throw std::out_of_range("counterfactual bucket is outside the configured cluster");
    }
    if (bucket_bytes.size() != config.bucket_count) {
        throw std::invalid_argument("counterfactual bucket byte vector has the wrong size");
    }
    if (future_windows.empty()) {
        throw std::invalid_argument("counterfactual evaluation needs at least one future window");
    }

    ClusterSimulator initial(config);
    initial.SetBucketBytes(bucket_bytes);
    return EvaluateReplicationFromState(initial, bucket_id, future_windows);
}

double EvaluateNoCopyFromState(const ClusterSimulator& cluster_state,
    const std::vector<CounterfactualWindow>& future_windows) {
    if (future_windows.empty()) throw std::invalid_argument("counterfactual needs future windows");
    ClusterSimulator no_copy(cluster_state);
    return ReplayWindows(no_copy, future_windows, 0.0);
}

ReplicationCounterfactual EvaluateReplicationFromState(
    const ClusterSimulator& cluster_state,
    std::size_t bucket_id,
    const std::vector<CounterfactualWindow>& future_windows) {
    const auto& config = cluster_state.Config();
    if (bucket_id >= config.bucket_count) {
        throw std::out_of_range("counterfactual bucket is outside the configured cluster");
    }
    if (future_windows.empty()) {
        throw std::invalid_argument("counterfactual evaluation needs at least one future window");
    }

    const double no_copy_completion_ms = EvaluateNoCopyFromState(cluster_state, future_windows);

    const auto home_node = cluster_state.HomeNode(bucket_id);
    double best_copy_completion_ms = std::numeric_limits<double>::infinity();
    double selected_copy_cost_ms = 0.0;
    std::size_t best_target_node = home_node;
    for (std::size_t target_node = 0; target_node < config.node_count; ++target_node) {
        if (target_node == home_node ||
            cluster_state.HasReplicaOn(bucket_id, target_node)) {
            continue;
        }
        ClusterSimulator copied(cluster_state);
        const auto first_window = future_windows.front().window_id;
        copied.BeginWindow(first_window);
        double copy_cost_ms = 0.0;
        const ReplicationDecision decision{
            bucket_id,
            target_node,
            0.0,
            0.0,
            0.0,
            "counterfactual forced copy",
            1.0,
        };
        if (!copied.ApplyReplication(decision, first_window, &copy_cost_ms)) {
            throw std::logic_error("counterfactual copy could not be applied");
        }
        const double completion_ms = ReplayWindows(copied, future_windows, copy_cost_ms);
        if (completion_ms < best_copy_completion_ms) {
            best_copy_completion_ms = completion_ms;
            selected_copy_cost_ms = copy_cost_ms;
            best_target_node = target_node;
        }
    }
    if (!std::isfinite(best_copy_completion_ms)) {
        throw std::logic_error("counterfactual state has no available replication target");
    }

    return ReplicationCounterfactual{
        bucket_id,
        best_target_node,
        no_copy_completion_ms,
        best_copy_completion_ms,
        selected_copy_cost_ms,
        no_copy_completion_ms - best_copy_completion_ms,
    };
}

}  // namespace hotbucket
