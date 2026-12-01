#pragma once

#include "hotbucket/cluster.hpp"
#include "hotbucket/types.hpp"

#include <memory>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hotbucket {

struct LstmBucketPrediction {
    std::size_t window_id{};
    std::size_t bucket_id{};
    double hotspot_probability{};
    double predicted_gets{};
    std::size_t benefit_horizon_windows{1};
    bool requires_current_hotspot{false};
    double predicted_utility_ms{};
    bool has_predicted_utility{false};
};

class ReplicationPolicy {
public:
    virtual ~ReplicationPolicy() = default;
    virtual std::string Name() const = 0;
    virtual bool UsedLearnedPredictionLastDecision() const { return false; }
    virtual std::optional<ReplicationDecision> Decide(
        std::size_t window_id,
        const std::vector<WindowResult>& history,
        const ClusterSimulator& cluster) const = 0;
};

class NoActionPolicy final : public ReplicationPolicy {
public:
    std::string Name() const override;
    std::optional<ReplicationDecision> Decide(
        std::size_t window_id,
        const std::vector<WindowResult>& history,
        const ClusterSimulator& cluster) const override;
};

class ReactivePolicy final : public ReplicationPolicy {
public:
    explicit ReactivePolicy(std::size_t severe_get_threshold);

    std::string Name() const override;
    std::optional<ReplicationDecision> Decide(
        std::size_t window_id,
        const std::vector<WindowResult>& history,
        const ClusterSimulator& cluster) const override;

private:
    std::size_t severe_get_threshold_;
};

class CostAwareRecentWindowPolicy final : public ReplicationPolicy {
public:
    explicit CostAwareRecentWindowPolicy(std::size_t severe_get_threshold);

    std::string Name() const override;
    std::optional<ReplicationDecision> Decide(
        std::size_t window_id,
        const std::vector<WindowResult>& history,
        const ClusterSimulator& cluster) const override;

private:
    std::size_t severe_get_threshold_;
};

struct RecentWindowCandidate {
    std::size_t bucket_id{};
    double predicted_gets{};
};
std::optional<RecentWindowCandidate> SelectRecentWindowCandidate(
    const std::vector<WindowResult>& history, const ClusterSimulator& cluster,
    std::size_t severe_get_threshold);

// Bucket-level adaptation of KVSwitch's two-interval popularity estimate.
// The original system can install several replicas per control period in a
// programmable switch. This prototype adds at most one replica per period so
// every policy uses the same controller and RDMA copy path.
class KvSwitchStylePolicy final : public ReplicationPolicy {
public:
    KvSwitchStylePolicy(std::size_t replication_threshold,
                        double history_weight = 0.5);

    std::string Name() const override;
    std::optional<ReplicationDecision> Decide(
        std::size_t window_id,
        const std::vector<WindowResult>& history,
        const ClusterSimulator& cluster) const override;

private:
    std::size_t replication_threshold_;
    double history_weight_;
};

// NetKV Section IV.B/C adapted to buckets with a fixed, supplied threshold.
// Exact counters and one-copy-per-window replace its detector and adaptive
// balls-and-bins controller; this is not the complete DPDK system.
class NetKvInspiredPolicy final : public ReplicationPolicy {
public:
    explicit NetKvInspiredPolicy(std::size_t replication_threshold);
    std::string Name() const override;
    std::optional<ReplicationDecision> Decide(
        std::size_t window_id,
        const std::vector<WindowResult>& history,
        const ClusterSimulator& cluster) const override;

private:
    std::size_t replication_threshold_;
};

class CostAwareLstmPolicy final : public ReplicationPolicy {
public:
    CostAwareLstmPolicy(std::size_t severe_get_threshold,
                        double minimum_probability,
                        double minimum_predicted_get_ratio,
                        std::vector<LstmBucketPrediction> predictions,
                        std::string hybrid_mode = "none",
                        double minimum_predicted_utility_ms = 0.0,
                        double minimum_placement_utility_ms = 0.0);

    std::string Name() const override;
    bool UsedLearnedPredictionLastDecision() const override;
    std::optional<ReplicationDecision> Decide(
        std::size_t window_id,
        const std::vector<WindowResult>& history,
        const ClusterSimulator& cluster) const override;

private:
    std::size_t severe_get_threshold_;
    double minimum_probability_;
    double minimum_predicted_get_ratio_;
    std::string hybrid_mode_;
    double minimum_predicted_utility_ms_;
    double minimum_placement_utility_ms_;
    std::map<std::pair<std::size_t, std::size_t>, LstmBucketPrediction> predictions_;
    mutable bool used_learned_prediction_last_decision_{false};
};

std::vector<LstmBucketPrediction> LoadLstmPredictionsCsv(
    const std::string& path,
    const std::string& trace_id);

std::unique_ptr<ReplicationPolicy> MakePolicy(const std::string& name,
                                              std::size_t severe_get_threshold,
                                              std::vector<LstmBucketPrediction> lstm_predictions = {},
                                              double lstm_minimum_probability = 0.70,
                                              double lstm_minimum_predicted_get_ratio = 1.0,
                                              std::string lstm_hybrid_mode = "none",
                                              double lstm_minimum_predicted_utility_ms = 0.0,
                                              double lstm_minimum_placement_utility_ms = 0.0);

}  // namespace hotbucket
