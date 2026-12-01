#include "hotbucket/policies.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace hotbucket {

namespace {

const BucketWindowMetrics* HottestUnreplicatedBucket(const WindowResult& result,
                                                      const ClusterSimulator& cluster) {
    const BucketWindowMetrics* selected = nullptr;
    for (const auto& bucket : result.buckets) {
        if (cluster.HasReplica(bucket.bucket_id)) {
            continue;
        }
        if (selected == nullptr || bucket.get_count > selected->get_count) {
            selected = &bucket;
        }
    }
    return selected;
}

std::vector<std::string> SplitCsvRow(const std::string& row) {
    std::vector<std::string> fields;
    std::stringstream stream(row);
    std::string field;
    while (std::getline(stream, field, ',')) {
        if (!field.empty() && field.back() == '\r') {
            field.pop_back();
        }
        if (fields.empty() && field.size() >= 3 &&
            static_cast<unsigned char>(field[0]) == 0xefU &&
            static_cast<unsigned char>(field[1]) == 0xbbU &&
            static_cast<unsigned char>(field[2]) == 0xbfU) {
            field.erase(0, 3);
        }
        fields.push_back(field);
    }
    return fields;
}

std::size_t ColumnIndex(const std::vector<std::string>& header, const std::string& name) {
    const auto found = std::find(header.begin(), header.end(), name);
    if (found == header.end()) {
        throw std::invalid_argument("prediction CSV is missing column: " + name);
    }
    return static_cast<std::size_t>(std::distance(header.begin(), found));
}

std::optional<std::size_t> OptionalColumnIndex(
    const std::vector<std::string>& header, const std::string& name) {
    const auto found = std::find(header.begin(), header.end(), name);
    if (found == header.end()) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(std::distance(header.begin(), found));
}

}  // namespace

std::string NoActionPolicy::Name() const {
    return "no-action";
}

std::optional<ReplicationDecision> NoActionPolicy::Decide(
    std::size_t,
    const std::vector<WindowResult>&,
    const ClusterSimulator&) const {
    return std::nullopt;
}

ReactivePolicy::ReactivePolicy(std::size_t severe_get_threshold)
    : severe_get_threshold_(severe_get_threshold) {}

std::string ReactivePolicy::Name() const {
    return "reactive";
}

std::optional<ReplicationDecision> ReactivePolicy::Decide(
    std::size_t,
    const std::vector<WindowResult>& history,
    const ClusterSimulator& cluster) const {
    if (history.empty()) {
        return std::nullopt;
    }

    const auto& previous = history.back();
    const auto* candidate = HottestUnreplicatedBucket(previous, cluster);
    if (candidate == nullptr || candidate->get_count < severe_get_threshold_) {
        return std::nullopt;
    }

    const auto target = cluster.LeastLoadedAlternative(candidate->bucket_id,
                                                       previous.node_operations);
    if (target == cluster.HomeNode(candidate->bucket_id)) {
        return std::nullopt;
    }

    return ReplicationDecision{
        candidate->bucket_id,
        target,
        static_cast<double>(candidate->get_count),
        0.0,
        cluster.EstimateCopyCostMs(candidate->bucket_id),
        "previous window exceeded the severe-hotspot threshold",
    };
}

CostAwareRecentWindowPolicy::CostAwareRecentWindowPolicy(std::size_t severe_get_threshold)
    : severe_get_threshold_(severe_get_threshold) {}

std::string CostAwareRecentWindowPolicy::Name() const {
    return "recent-window";
}

std::optional<ReplicationDecision> CostAwareRecentWindowPolicy::Decide(
    std::size_t,
    const std::vector<WindowResult>& history,
    const ClusterSimulator& cluster) const {
    const auto candidate = SelectRecentWindowCandidate(history, cluster, severe_get_threshold_);
    if (!candidate) return std::nullopt;
    const auto bucket = candidate->bucket_id;
    const auto predicted_gets = candidate->predicted_gets;
    const auto target = cluster.BestReplicationTarget(
        bucket, predicted_gets, 1.0, 1, history.back().buckets);
    if (!target.has_value() || target->net_utility_ms <= 0.0) return std::nullopt;
    return ReplicationDecision{bucket, target->node_id, predicted_gets, target->expected_benefit_ms,
        target->expected_cost_ms, "recent-window trend predicts benefit above copy cost"};
}

std::optional<RecentWindowCandidate> SelectRecentWindowCandidate(
    const std::vector<WindowResult>& history, const ClusterSimulator& cluster,
    std::size_t severe_get_threshold) {
    if (history.size() < 2) {
        return std::nullopt;
    }

    const auto& previous = history.back();
    const auto& older = history[history.size() - 2];
    const auto* candidate = HottestUnreplicatedBucket(previous, cluster);
    if (candidate == nullptr) {
        return std::nullopt;
    }

    const auto bucket = candidate->bucket_id;
    const double recent_gets = static_cast<double>(previous.buckets[bucket].get_count);
    const double older_gets = static_cast<double>(older.buckets[bucket].get_count);
    const double trend = recent_gets - older_gets;
    const double predicted_gets = std::max(0.0, recent_gets + trend);
    if (predicted_gets < static_cast<double>(severe_get_threshold)) {
        return std::nullopt;
    }

    return RecentWindowCandidate{bucket, predicted_gets};
}

KvSwitchStylePolicy::KvSwitchStylePolicy(std::size_t replication_threshold,
                                         double history_weight)
    : replication_threshold_(replication_threshold),
      history_weight_(history_weight) {
    if (replication_threshold_ == 0) {
        throw std::invalid_argument("KVSwitch replication threshold must be positive");
    }
    if (!std::isfinite(history_weight_) || history_weight_ < 0.0 || history_weight_ >= 1.0) {
        throw std::invalid_argument("KVSwitch history weight must be in [0, 1)");
    }
}

std::string KvSwitchStylePolicy::Name() const {
    return "kvswitch";
}

std::optional<ReplicationDecision> KvSwitchStylePolicy::Decide(
    std::size_t,
    const std::vector<WindowResult>& history,
    const ClusterSimulator& cluster) const {
    if (history.size() < 2) {
        return std::nullopt;
    }

    const auto& current = history.back();
    const auto& previous = history[history.size() - 2];
    std::size_t selected_bucket = cluster.Config().bucket_count;
    double selected_load = 0.0;
    double selected_gets = 0.0;
    std::size_t selected_replica_count = 0;

    for (std::size_t bucket = 0; bucket < cluster.Config().bucket_count; ++bucket) {
        const auto& older_bucket = previous.buckets[bucket];
        const auto& recent_bucket = current.buckets[bucket];
        const double predicted_gets =
            history_weight_ * static_cast<double>(older_bucket.get_count) +
            (1.0 - history_weight_) * static_cast<double>(recent_bucket.get_count);
        const double predicted_load = predicted_gets +
            history_weight_ * static_cast<double>(older_bucket.put_count) +
            (1.0 - history_weight_) * static_cast<double>(recent_bucket.put_count);
        if (predicted_load <= static_cast<double>(replication_threshold_)) {
            continue;
        }
        const auto desired_replicas = std::min(
            cluster.Config().node_count,
            static_cast<std::size_t>(std::ceil(
                predicted_load / static_cast<double>(replication_threshold_))));
        const auto existing_copies = 1 + cluster.ReplicaCount(bucket);
        if (existing_copies >= desired_replicas) {
            continue;
        }
        if (selected_bucket == cluster.Config().bucket_count ||
            predicted_load > selected_load) {
            selected_bucket = bucket;
            selected_load = predicted_load;
            selected_gets = predicted_gets;
            selected_replica_count = desired_replicas;
        }
    }

    if (selected_bucket == cluster.Config().bucket_count) {
        return std::nullopt;
    }

    const auto home = cluster.HomeNode(selected_bucket);
    const auto step = std::max<std::size_t>(
        1, cluster.Config().node_count / selected_replica_count);
    std::size_t target = home;
    for (std::size_t copy = 1; copy < cluster.Config().node_count; ++copy) {
        const auto candidate = (home + copy * step) % cluster.Config().node_count;
        if (candidate != home && !cluster.HasReplicaOn(selected_bucket, candidate)) {
            target = candidate;
            break;
        }
    }
    if (target == home) {
        return std::nullopt;
    }

    const double expected_benefit_ms = cluster.EstimateReplicationBenefitMs(
        selected_bucket, selected_gets, target, current.buckets);
    return ReplicationDecision{
        selected_bucket,
        target,
        selected_gets,
        expected_benefit_ms,
        cluster.EstimateCopyCostMs(selected_bucket),
        "KVSwitch-style two-window estimate exceeds its replication threshold",
    };
}

NetKvInspiredPolicy::NetKvInspiredPolicy(std::size_t replication_threshold)
    : replication_threshold_(replication_threshold) {
    if (replication_threshold_ == 0) {
        throw std::invalid_argument("NetKV threshold must be positive");
    }
}

std::string NetKvInspiredPolicy::Name() const {
    return "netkv-inspired";
}

std::optional<ReplicationDecision> NetKvInspiredPolicy::Decide(
    std::size_t,
    const std::vector<WindowResult>& history,
    const ClusterSimulator& cluster) const {
    if (history.empty()) {
        return std::nullopt;
    }
    const auto& recent = history.back();
    const auto nodes = cluster.Config().node_count;
    const BucketWindowMetrics* selected = nullptr;
    double largest_frequency = 0.0;
    for (const auto& bucket : recent.buckets) {
        const double frequency = static_cast<double>(bucket.get_count) +
                                 static_cast<double>(bucket.put_count);
        if (frequency <= static_cast<double>(replication_threshold_)) {
            continue;
        }
        const auto wanted = static_cast<std::size_t>(std::min(
            static_cast<double>(nodes),
            std::ceil(frequency / static_cast<double>(replication_threshold_))));
        if (1 + cluster.ReplicaCount(bucket.bucket_id) >= wanted) {
            continue;
        }
        if (selected == nullptr || frequency > largest_frequency) {
            selected = &bucket;
            largest_frequency = frequency;
        }
    }
    if (selected == nullptr) {
        return std::nullopt;
    }
    // FNV-1a makes the virtual-key mapping identical on Windows and Linux.
    const auto virtual_key = std::to_string(selected->bucket_id) + "-replica-" +
                             std::to_string(1 + cluster.ReplicaCount(selected->bucket_id));
    std::uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char byte : virtual_key) {
        hash = (hash ^ byte) * 1099511628211ULL;
    }
    const auto start = static_cast<std::size_t>(hash % nodes);
    for (std::size_t offset = 0; offset < nodes; ++offset) {
        const auto target = (start + offset) % nodes;
        if (target == cluster.HomeNode(selected->bucket_id) ||
            cluster.HasReplicaOn(selected->bucket_id, target)) {
            continue;
        }
        const double gets = static_cast<double>(selected->get_count);
        return ReplicationDecision{
            selected->bucket_id, target, gets,
            cluster.EstimateReplicationBenefitMs(
                selected->bucket_id, gets, target, recent.buckets),
            cluster.EstimateCopyCostMs(selected->bucket_id),
            "NetKV-inspired previous-window frequency/threshold and virtual-key placement",
        };
    }
    return std::nullopt;
}

CostAwareLstmPolicy::CostAwareLstmPolicy(
    std::size_t severe_get_threshold,
    double minimum_probability,
    double minimum_predicted_get_ratio,
    std::vector<LstmBucketPrediction> predictions,
    std::string hybrid_mode,
    double minimum_predicted_utility_ms,
    double minimum_placement_utility_ms)
    : severe_get_threshold_(severe_get_threshold),
      minimum_probability_(minimum_probability),
      minimum_predicted_get_ratio_(minimum_predicted_get_ratio),
      hybrid_mode_(std::move(hybrid_mode)),
      minimum_predicted_utility_ms_(minimum_predicted_utility_ms),
      minimum_placement_utility_ms_(minimum_placement_utility_ms) {
    if (minimum_probability_ < 0.0 || minimum_probability_ > 1.0) {
        throw std::invalid_argument("minimum LSTM probability must be between 0 and 1");
    }
    if (minimum_predicted_get_ratio_ < 0.0 || minimum_predicted_get_ratio_ > 1.0) {
        throw std::invalid_argument(
            "minimum predicted GET ratio must be between 0 and 1");
    }
    if (hybrid_mode_ != "none" && hybrid_mode_ != "candidate" &&
        hybrid_mode_ != "veto" && hybrid_mode_ != "residual" &&
        hybrid_mode_ != "guarded-residual") {
        throw std::invalid_argument(
            "LSTM hybrid mode must be none, candidate, veto, residual, or guarded-residual");
    }
    if (minimum_predicted_utility_ms_ < 0.0) {
        throw std::invalid_argument("minimum predicted utility must be non-negative");
    }
    if (minimum_placement_utility_ms_ < 0.0) {
        throw std::invalid_argument("minimum placement utility must be non-negative");
    }
    for (const auto& prediction : predictions) {
        const auto key = std::make_pair(prediction.window_id, prediction.bucket_id);
        if (!predictions_.emplace(key, prediction).second) {
            throw std::invalid_argument("duplicate LSTM prediction for one window and bucket");
        }
    }
}

std::string CostAwareLstmPolicy::Name() const {
    return "lstm";
}

bool CostAwareLstmPolicy::UsedLearnedPredictionLastDecision() const {
    return used_learned_prediction_last_decision_;
}

std::optional<ReplicationDecision> CostAwareLstmPolicy::Decide(
    std::size_t window_id,
    const std::vector<WindowResult>& history,
    const ClusterSimulator& cluster) const {
    used_learned_prediction_last_decision_ = false;
    if (history.empty()) {
        return std::nullopt;
    }

    if (hybrid_mode_ == "residual" || hybrid_mode_ == "guarded-residual") {
        CostAwareRecentWindowPolicy recent_policy(severe_get_threshold_);
        const auto recent_decision = recent_policy.Decide(window_id, history, cluster);
        if (recent_decision.has_value()) {
            return recent_decision;
        }
    }

    const auto& previous = history.back();
    std::optional<std::size_t> hybrid_bucket;
    std::optional<ReplicationDecision> veto_fallback;
    double hybrid_predicted_gets = 0.0;
    if (hybrid_mode_ == "candidate" || hybrid_mode_ == "veto") {
        if (history.size() < 2) {
            return std::nullopt;
        }
        if (hybrid_mode_ == "veto") {
            CostAwareRecentWindowPolicy recent_policy(severe_get_threshold_);
            veto_fallback = recent_policy.Decide(window_id, history, cluster);
            if (!veto_fallback.has_value()) {
                return std::nullopt;
            }
            hybrid_bucket = veto_fallback->bucket_id;
            hybrid_predicted_gets = veto_fallback->predicted_gets;
        }
        if (hybrid_mode_ == "candidate") {
            const auto* candidate = HottestUnreplicatedBucket(previous, cluster);
            if (candidate == nullptr || candidate->get_count < severe_get_threshold_) {
                return std::nullopt;
            }
            const auto& older = history[history.size() - 2];
            const double recent_gets = static_cast<double>(candidate->get_count);
            const double older_gets =
                static_cast<double>(older.buckets[candidate->bucket_id].get_count);
            hybrid_bucket = candidate->bucket_id;
            hybrid_predicted_gets = std::max(
                0.0, recent_gets + (recent_gets - older_gets));
        }
    }
    if (hybrid_mode_ == "veto" &&
        predictions_.find(std::make_pair(window_id, *hybrid_bucket)) ==
            predictions_.end()) {
        return veto_fallback;
    }
    const auto first = predictions_.lower_bound(std::make_pair(window_id, std::size_t{0}));
    if (first == predictions_.end() || first->first.first != window_id) {
        return std::nullopt;
    }
    if (hybrid_mode_ == "guarded-residual") {
        bool can_repay_copy_in_optimistic_case = false;
        for (auto prediction = first;
             prediction != predictions_.end() && prediction->first.first == window_id;
             ++prediction) {
            const auto bucket = prediction->second.bucket_id;
            if (bucket >= cluster.Config().bucket_count || cluster.HasReplica(bucket)) {
                continue;
            }
            const double current_gets =
                static_cast<double>(previous.buckets[bucket].get_count);
            const double older_gets = history.size() < 2
                                          ? current_gets
                                          : static_cast<double>(
                                                history[history.size() - 2]
                                                    .buckets[bucket]
                                                    .get_count);
            const double optimistic_gets = std::max(
                current_gets,
                std::max(0.0, current_gets + (current_gets - older_gets)));
            const auto useful_horizon = std::max<std::size_t>(
                1,
                std::min(prediction->second.benefit_horizon_windows,
                         cluster.Config().replica_ttl_windows));
            const auto target = cluster.BestReplicationTarget(
                bucket, optimistic_gets, 1.0, useful_horizon, previous.buckets);
            if (target.has_value() && target->net_utility_ms > 0.0) {
                can_repay_copy_in_optimistic_case = true;
                break;
            }
        }
        if (!can_repay_copy_in_optimistic_case) {
            return std::nullopt;
        }
    }
    used_learned_prediction_last_decision_ = true;
    const LstmBucketPrediction* selected = nullptr;
    std::size_t selected_target = cluster.Config().node_count;
    double selected_benefit_ms = 0.0;
    double selected_cost_ms = 0.0;
    double selected_utility_ms = 0.0;
    double selected_predicted_gets = 0.0;
    for (auto prediction = first;
         prediction != predictions_.end() && prediction->first.first == window_id;
         ++prediction) {
        const auto& candidate = prediction->second;
        if (candidate.bucket_id >= cluster.Config().bucket_count ||
            (hybrid_bucket.has_value() && candidate.bucket_id != *hybrid_bucket) ||
            cluster.HasReplica(candidate.bucket_id) ||
            (candidate.requires_current_hotspot &&
             previous.buckets[candidate.bucket_id].get_count < severe_get_threshold_) ||
            candidate.hotspot_probability < minimum_probability_ ||
            (candidate.has_predicted_utility &&
             candidate.predicted_utility_ms < minimum_predicted_utility_ms_)) {
            continue;
        }
        const double effective_predicted_gets = hybrid_bucket.has_value()
                                                    ? hybrid_predicted_gets
                                                    : candidate.predicted_gets;
        if (effective_predicted_gets <
            static_cast<double>(severe_get_threshold_) * minimum_predicted_get_ratio_) {
            continue;
        }
        if (hybrid_mode_ == "veto") {
            selected = &candidate;
            selected_predicted_gets = effective_predicted_gets;
            break;
        }

        const auto useful_horizon = std::max<std::size_t>(
            1,
            std::min(candidate.benefit_horizon_windows,
                     cluster.Config().replica_ttl_windows));
        const auto target = cluster.BestReplicationTarget(
            candidate.bucket_id,
            effective_predicted_gets,
            candidate.hotspot_probability,
            useful_horizon,
            previous.buckets);
        const double decision_utility_ms = candidate.has_predicted_utility
                                               ? candidate.predicted_utility_ms
                                               : target.has_value()
                                                     ? target->net_utility_ms
                                                     : 0.0;
        if (target.has_value() &&
            (minimum_placement_utility_ms_ <= 0.0 ||
             target->net_utility_ms >= minimum_placement_utility_ms_) &&
            decision_utility_ms > 0.0 &&
            (selected == nullptr || decision_utility_ms > selected_utility_ms)) {
            selected = &candidate;
            selected_target = target->node_id;
            selected_benefit_ms = target->expected_benefit_ms;
            selected_cost_ms = target->expected_cost_ms;
            selected_utility_ms = decision_utility_ms;
            selected_predicted_gets = effective_predicted_gets;
        }
    }
    if (selected == nullptr) {
        return std::nullopt;
    }
    if (hybrid_mode_ == "veto") {
        auto approved = *veto_fallback;
        approved.reason = "recent-window action approved by LSTM persistence prediction";
        approved.hotspot_probability = selected->hotspot_probability;
        return approved;
    }

    return ReplicationDecision{
        selected->bucket_id,
        selected_target,
        selected_predicted_gets,
        selected_benefit_ms,
        selected_cost_ms,
        hybrid_mode_ == "veto"
            ? "recent-window action accepted by predicted copy utility"
            : hybrid_mode_ == "candidate"
            ? "predicted utility selects the recent-window candidate"
        : hybrid_mode_ == "residual" || hybrid_mode_ == "guarded-residual"
            ? "predicted copy utility fills a recent-window decision gap"
            : selected->has_predicted_utility
            ? "predicted copy utility is positive"
            : selected->requires_current_hotspot
            ? "observed hotspot is predicted to persist long enough to repay copy cost"
            : "LSTM confidence-adjusted benefit exceeds copy cost",
        selected->hotspot_probability,
    };
}

std::vector<LstmBucketPrediction> LoadLstmPredictionsCsv(
    const std::string& path,
    const std::string& trace_id) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open LSTM prediction file: " + path);
    }
    std::string line;
    if (!std::getline(input, line)) {
        throw std::invalid_argument("LSTM prediction file is empty: " + path);
    }
    const auto header = SplitCsvRow(line);
    const auto trace_column = ColumnIndex(header, "trace_id");
    const auto window_column = ColumnIndex(header, "window_id");
    const auto bucket_column = ColumnIndex(header, "bucket_id");
    const auto probability_column = ColumnIndex(header, "hotspot_probability");
    const auto gets_column = ColumnIndex(header, "predicted_gets");
    const auto horizon_column = OptionalColumnIndex(header, "benefit_horizon_windows");
    const auto current_hotspot_column = OptionalColumnIndex(
        header, "requires_current_hotspot");
    const auto utility_column = OptionalColumnIndex(
        header, "predicted_oracle_utility_ms");
    auto maximum_column = std::max(
        {trace_column, window_column, bucket_column, probability_column, gets_column});
    if (horizon_column.has_value()) {
        maximum_column = std::max(maximum_column, *horizon_column);
    }
    if (current_hotspot_column.has_value()) {
        maximum_column = std::max(maximum_column, *current_hotspot_column);
    }
    if (utility_column.has_value()) {
        maximum_column = std::max(maximum_column, *utility_column);
    }
    const auto required_size = 1 + maximum_column;

    std::vector<LstmBucketPrediction> predictions;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        const auto fields = SplitCsvRow(line);
        if (fields.size() < required_size) {
            throw std::invalid_argument("malformed row in LSTM prediction file");
        }
        if (fields[trace_column] != trace_id) {
            continue;
        }
        predictions.push_back(LstmBucketPrediction{
            std::stoull(fields[window_column]),
            std::stoull(fields[bucket_column]),
            std::stod(fields[probability_column]),
            std::stod(fields[gets_column]),
            horizon_column.has_value()
                ? std::max<std::size_t>(1, std::stoull(fields[*horizon_column]))
                : 1,
            current_hotspot_column.has_value()
                ? std::stoull(fields[*current_hotspot_column]) != 0
                : false,
            utility_column.has_value() ? std::stod(fields[*utility_column]) : 0.0,
            utility_column.has_value(),
        });
    }
    if (predictions.empty()) {
        throw std::invalid_argument("no LSTM predictions found for trace: " + trace_id);
    }
    return predictions;
}

std::unique_ptr<ReplicationPolicy> MakePolicy(const std::string& name,
                                              std::size_t severe_get_threshold,
                                              std::vector<LstmBucketPrediction> lstm_predictions,
                                              double lstm_minimum_probability,
                                              double lstm_minimum_predicted_get_ratio,
                                              std::string lstm_hybrid_mode,
                                              double lstm_minimum_predicted_utility_ms,
                                              double lstm_minimum_placement_utility_ms) {
    if (name == "no-action") {
        return std::make_unique<NoActionPolicy>();
    }
    if (name == "reactive") {
        return std::make_unique<ReactivePolicy>(severe_get_threshold);
    }
    if (name == "recent-window") {
        return std::make_unique<CostAwareRecentWindowPolicy>(severe_get_threshold);
    }
    if (name == "kvswitch") {
        return std::make_unique<KvSwitchStylePolicy>(severe_get_threshold);
    }
    if (name == "netkv-inspired") {
        return std::make_unique<NetKvInspiredPolicy>(severe_get_threshold);
    }
    if (name == "lstm") {
        return std::make_unique<CostAwareLstmPolicy>(
            severe_get_threshold,
            lstm_minimum_probability,
            lstm_minimum_predicted_get_ratio,
            std::move(lstm_predictions),
            std::move(lstm_hybrid_mode),
            lstm_minimum_predicted_utility_ms,
            lstm_minimum_placement_utility_ms);
    }
    throw std::invalid_argument("unknown policy: " + name);
}

}  // namespace hotbucket
