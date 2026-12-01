#include "hotbucket/hindsight.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace hotbucket;
void Check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void Equal(const WindowResult& a, const WindowResult& b) {
    Check(a.node_operations == b.node_operations && a.window_completion_ms == b.window_completion_ms &&
        a.cluster_max_load_ratio == b.cluster_max_load_ratio && a.copy_cost_ms == b.copy_cost_ms &&
        a.control_overhead_ms == b.control_overhead_ms, "batched replay changed window result");
    for (std::size_t i = 0; i < a.buckets.size(); ++i) {
        const auto& x = a.buckets[i]; const auto& y = b.buckets[i];
        Check(x.get_count == y.get_count && x.put_count == y.put_count && x.replica_count == y.replica_count &&
            x.mean_latency_us == y.mean_latency_us && x.p99_latency_us == y.p99_latency_us &&
            x.home_node_load_ratio == y.home_node_load_ratio, "batched replay changed bucket result");
    }
}
void TestRuns() {
    std::mt19937 random(20261202);
    for (std::size_t test = 0; test < 1200; ++test) {
        SimulationConfig config; config.node_count = 5; config.bucket_count = 8;
        ClusterSimulator cluster(config);
        for (std::size_t bucket = 0; bucket < 8; ++bucket)
            for (std::size_t node = 0; node < 5; ++node)
                if (node != bucket % 5 && random() % 3 == 0) {
                    double cost = 0; cluster.ApplyReplication({bucket, node, 0, 0, 0, "test", 1}, 0, &cost);
                }
        std::vector<Request> requests;
        for (int run = 0; run < 40; ++run) {
            const auto bucket = random() % 8;
            const auto operation = random() % 4 == 0 ? Operation::Put : Operation::Get;
            for (unsigned i = 0, n = random() % 50 + 1; i < n; ++i) requests.push_back({i, bucket, operation});
        }
        const auto runs = EncodeRequestRuns(requests);
        Equal(cluster.ProcessWindow(0, 0, requests, 1.25, .1), cluster.ProcessRuns(0, 0, runs, 1.25, .1));
    }
    SimulationConfig config; ClusterSimulator cluster(config);
    Equal(cluster.ProcessWindow(0, 0, {}, 0), cluster.ProcessRuns(0, 0, {}, 0));
    bool rejected = false;
    try { cluster.ProcessRuns(0, 0, {{0, Operation::Get, 0}}, 0); } catch (const std::invalid_argument&) { rejected = true; }
    Check(rejected, "zero run must fail");
}
CounterfactualWindow Window(std::size_t id, std::size_t bucket) {
    CounterfactualWindow result; result.window_id = id; result.generated_hot_bucket = bucket;
    result.requests.assign(120, Request{bucket, bucket, Operation::Get});
    return result;
}
void TestChoices() {
    SimulationConfig config; config.node_count = 2; config.bucket_count = 2;
    config.node_capacity_per_window = 100; config.bucket_size_mib = 0; config.metadata_cost_ms = .01;
    ClusterSimulator cluster(config);
    std::vector<WindowResult> history;
    for (std::size_t w = 0; w < 2; ++w) history.push_back(cluster.ProcessWindow(w, 0, Window(w, 0).requests, 0));
    const std::vector<CounterfactualWindow> future{Window(2, 1), Window(3, 1)};
    const auto restricted = ChooseHindsightCopy(cluster, history, future, HindsightScope::RecentWindowCandidate, 100);
    Check(restricted.evaluated.size() == 1 && !restricted.decision, "restricted reference must retain past candidate and reject useless copy");
    const auto broad = ChooseHindsightCopy(cluster, history, future, HindsightScope::AllUnreplicatedBuckets, 100);
    Check(broad.decision && broad.decision->bucket_id == 1 && broad.decision->target_node == 0,
          "expanded reference should detect cold-to-hot bucket using explicit future");
    Check(!cluster.HasReplica(0) && !cluster.HasReplica(1), "lookahead must not mutate actual state");
    auto encoded = future;
    for (auto& window : encoded) { window.runs = EncodeRequestRuns(window.requests); window.requests.clear(); }
    const auto fast = ChooseHindsightCopy(cluster, history, encoded, HindsightScope::AllUnreplicatedBuckets, 100);
    Check(fast.evaluated.size() == broad.evaluated.size(), "different candidate enumeration");
    for (std::size_t i = 0; i < fast.evaluated.size(); ++i)
        Check(fast.evaluated[i].net_utility_ms == broad.evaluated[i].net_utility_ms &&
              fast.evaluated[i].best_copy_completion_ms == broad.evaluated[i].best_copy_completion_ms,
              "fast counterfactual differs from literal request replay");
    const auto literal_quiet = EvaluateReplicationFromState(cluster, 0, future);
    Check(std::abs(literal_quiet.net_utility_ms - broad.evaluated[0].net_utility_ms) < 1e-10,
          "unused-bucket shortcut must match literal counterfactual");
    config.metadata_cost_ms = 100000;
    Check(!ChooseHindsightCopy(cluster, history, future, HindsightScope::AllUnreplicatedBuckets, 100).decision,
          "negative utility cannot trigger a copy");
    bool failed = false;
    try { ChooseHindsightCopy(cluster, history, {}, HindsightScope::AllUnreplicatedBuckets, 100); }
    catch (const std::invalid_argument&) { failed = true; }
    Check(failed, "future windows must be explicit and nonempty");
}
int main() {
    try { TestRuns(); TestChoices(); std::cout << "hindsight and exact run replay tests passed\n"; return 0; }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
