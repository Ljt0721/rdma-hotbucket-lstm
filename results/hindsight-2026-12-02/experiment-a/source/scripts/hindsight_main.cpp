#include "hotbucket/hindsight.hpp"
#include "hotbucket/workload.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>

using namespace hotbucket;
namespace {
std::string Value(const std::map<std::string, std::string>& options, const std::string& key,
                  const std::string& fallback) {
    const auto found = options.find(key);
    return found == options.end() ? fallback : found->second;
}
}

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> options;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc || !options.emplace(argv[i], argv[i + 1]).second)
                throw std::invalid_argument("missing or duplicate argument");
        }
        const std::vector<std::string> allowed{"--trace", "--output-dir", "--node-capacity", "--bucket-size-mib",
            "--bandwidth", "--metadata-cost-ms", "--horizon", "--ttl", "--start", "--end", "--predictions",
            "--lstm-probability", "--lstm-mode", "--lstm-margin", "--lstm-inference-ms", "--fast-runs"};
        for (const auto& item : options)
            if (std::find(allowed.begin(), allowed.end(), item.first) == allowed.end()) throw std::invalid_argument("unknown option: " + item.first);
        const auto trace = options.at("--trace"), destination = options.at("--output-dir");
        if (std::filesystem::exists(destination)) throw std::invalid_argument("refusing to overwrite output directory");
        AggregatedTraceWorkload workload(trace, 5, 64);
        const auto& metadata = workload.Metadata();
        SimulationConfig config;
        config.node_count = metadata.node_count; config.bucket_count = metadata.bucket_count;
        config.window_count = metadata.window_count;
        config.node_capacity_per_window = std::stoull(options.at("--node-capacity"));
        config.bucket_size_mib = std::stod(Value(options, "--bucket-size-mib", "4"));
        config.copy_bandwidth_mib_per_ms = std::stod(Value(options, "--bandwidth", "0.012051368554152328"));
        config.metadata_cost_ms = std::stod(Value(options, "--metadata-cost-ms", "2.33723710530255"));
        config.replica_ttl_windows = std::stoull(Value(options, "--ttl", "3"));
        const auto horizon = std::stoull(Value(options, "--horizon", "4"));
        const auto start = std::stoull(Value(options, "--start", "0"));
        const auto end = std::stoull(Value(options, "--end", std::to_string(metadata.window_count)));
        const bool fast = Value(options, "--fast-runs", "1") == "1";
        const auto inference = std::stod(Value(options, "--lstm-inference-ms", "0.09815"));
        if (!horizon || start >= end || end > metadata.window_count || !std::isfinite(inference) || inference < 0)
            throw std::invalid_argument("invalid evaluation interval, horizon or inference charge");
        std::vector<CounterfactualWindow> windows;
        for (std::size_t w = 0; w < end; ++w) {
            auto requests = workload.GenerateWindow(w);
            CounterfactualWindow window{w, workload.HotBucketForWindow(w), {}, {}};
            if (fast) window.runs = EncodeRequestRuns(requests);
            else window.requests = std::move(requests);
            windows.push_back(std::move(window));
        }
        std::vector<LstmBucketPrediction> predictions;
        if (options.count("--predictions")) predictions = LoadLstmPredictionsCsv(options.at("--predictions"), metadata.trace_id);
        std::vector<std::string> names{"no-action", "recent-window", "hindsight-rw-candidate", "hindsight-all-buckets"};
        if (options.count("--predictions")) names.insert(names.begin() + 2, "lstm");
        std::filesystem::create_directories(destination);
        std::ofstream summary(destination + "/summary.csv");
        summary << std::setprecision(12) << "policy,total_completion_ms,copy_cost_ms,inference_charge_ms,copies,evaluated_windows,search_evaluations,diagnostic_search_ms\n";
        for (const auto& name : names) {
            const bool hindsight = name.rfind("hindsight-", 0) == 0;
            auto policy = MakePolicy(hindsight ? "no-action" : name, metadata.severe_get_threshold, predictions,
                std::stod(Value(options, "--lstm-probability", "0.5")), 0., Value(options, "--lstm-mode", "guarded-residual"),
                0., std::stod(Value(options, "--lstm-margin", "100")));
            ClusterSimulator cluster(config);
            std::vector<WindowResult> history;
            double total = 0, copies_ms = 0, inference_ms = 0, search_ms = 0;
            std::size_t copies = 0, evaluations = 0;
            std::ofstream log(destination + "/" + name + ".csv");
            log << std::setprecision(12) << "window,completion_ms,copy_cost_ms,inference_ms,copy_applied,bucket,target,lookahead_windows,local_net_ms,max_load\n";
            std::ofstream audit;
            if (hindsight) {
                audit.open(destination + "/" + name + "-candidates.csv");
                audit << std::setprecision(12) << "window,bucket,target,no_copy_ms,copy_ms,copy_cost_ms,net_ms\n";
            }
            for (std::size_t w = 0; w < end; ++w) {
                cluster.BeginWindow(w);
                std::optional<ReplicationDecision> decision;
                double local_net = 0;
                std::size_t lookahead = 0;
                if (w >= start) {
                    if (hindsight) {
                        lookahead = std::min<std::size_t>(horizon, end - w);
                        const std::vector<CounterfactualWindow> future(windows.begin() + w, windows.begin() + w + lookahead);
                        const auto began = std::chrono::steady_clock::now();
                        const auto choice = ChooseHindsightCopy(cluster, history, future,
                            name == "hindsight-rw-candidate" ? HindsightScope::RecentWindowCandidate : HindsightScope::AllUnreplicatedBuckets,
                            metadata.severe_get_threshold);
                        search_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
                        decision = choice.decision;
                        evaluations += choice.evaluated.size();
                        for (const auto& candidate : choice.evaluated) {
                            audit << w << ',' << candidate.bucket_id << ',' << candidate.best_target_node << ','
                                  << candidate.no_copy_completion_ms << ',' << candidate.best_copy_completion_ms << ','
                                  << candidate.copy_cost_ms << ',' << candidate.net_utility_ms << '\n';
                            if (decision && candidate.bucket_id == decision->bucket_id) local_net = candidate.net_utility_ms;
                        }
                    } else decision = policy->Decide(w, history, cluster);
                }
                double copy_ms = 0;
                const auto applied = decision && cluster.ApplyReplication(*decision, w, &copy_ms);
                if (decision && !applied) throw std::logic_error("selected copy could not be applied");
                const auto charge = w >= start && name == "lstm" && policy->UsedLearnedPredictionLastDecision() ? inference : 0.;
                const auto& window = windows[w];
                auto result = fast ? cluster.ProcessRuns(w, window.generated_hot_bucket, window.runs, copy_ms, charge)
                                   : cluster.ProcessWindow(w, window.generated_hot_bucket, window.requests, copy_ms, charge);
                result.copy_applied = applied; result.decision = decision;
                if (w >= start) {
                    total += result.window_completion_ms; copies_ms += copy_ms; inference_ms += charge; copies += applied;
                    log << w << ',' << result.window_completion_ms << ',' << copy_ms << ',' << charge << ',' << applied
                        << ',' << (decision ? static_cast<long long>(decision->bucket_id) : -1) << ','
                        << (decision ? static_cast<long long>(decision->target_node) : -1) << ',' << lookahead << ',' << local_net << ',' << result.cluster_max_load_ratio << '\n';
                }
                history.push_back(std::move(result));
            }
            summary << name << ',' << total << ',' << copies_ms << ',' << inference_ms << ',' << copies << ','
                    << end - start << ',' << evaluations << ',' << search_ms << '\n';
            std::cout << name << " total_ms=" << total << " copies=" << copies << " diagnostic_search_ms=" << search_ms << '\n';
        }
        std::cout << "scope=Legacy mathematical simulator: PUTs fan out to replicas; NOT remote-KV invalidation. Hindsight is greedy, non-deployable, and NOT a global upper bound.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "hindsight_error=" << error.what() << '\n'; return 1;
    }
}
