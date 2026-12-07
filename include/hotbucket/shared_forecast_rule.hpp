#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace hotbucket {
struct SharedForecast {
    std::size_t bucket{};
    double gets{}, confidence{1.0};
};
struct SharedRuleConfig {
    std::size_t nodes{5}, horizon{3};
    double threshold{20}, minimum_confidence{.5};
    double read_ms{1}, write_ms{1}, copy_ms{1};
    double forecast_min_gets{-1};  // Negative one preserves the historical demand gate.
};
struct SharedRuleDecision {
    bool apply{};
    std::size_t bucket{}, target{};
    double predicted_gets{}, confidence{}, benefit_ms{}, copy_ms{}, net_ms{};
};

inline std::vector<double> ReprojectReadLoads(const std::vector<double>& offered_gets,
        const std::vector<std::vector<double>>& bucket_node_reads,
        const std::vector<bool>& replicated, std::size_t nodes) {
    if (!nodes || bucket_node_reads.size() != offered_gets.size() || replicated.size() != offered_gets.size()) {
        throw std::invalid_argument("invalid read projection dimensions");
    }
    std::vector<double> projected(nodes);
    for (std::size_t bucket = 0; bucket < offered_gets.size(); ++bucket) {
        const auto offered = offered_gets[bucket];
        const auto& reads = bucket_node_reads[bucket];
        if (reads.size() != nodes) throw std::invalid_argument("invalid read projection row dimensions");
        if (!std::isfinite(offered) || offered < 0) throw std::invalid_argument("invalid offered GET count");
        double total = 0;
        for (const auto count : reads) {
            if (!std::isfinite(count) || count < 0) throw std::invalid_argument("invalid routed GET count");
            total += count;
        }
        if (total != offered) throw std::invalid_argument("routed GET counts do not match offered GETs");
        // Only routes still live at the decision boundary keep their prior split.
        if (replicated[bucket]) {
            for (std::size_t node = 0; node < nodes; ++node) projected[node] += reads[node];
        } else {
            projected[bucket % nodes] += offered;
        }
    }
    for (const auto count : projected) {
        if (!std::isfinite(count)) throw std::invalid_argument("projected GET count overflow");
    }
    return projected;
}

inline SharedRuleDecision ChooseSharedCopy(const SharedRuleConfig& config,
        const std::vector<SharedForecast>& forecasts, const std::vector<double>& offered_gets,
        const std::vector<double>& offered_puts, const std::vector<double>& routed_reads,
        const std::vector<double>& routed_writes, const std::vector<bool>& replicated,
        bool threshold_only = false) {
    if (config.nodes < 2 || !config.horizon || routed_reads.size() != config.nodes ||
        routed_writes.size() != config.nodes || offered_gets.size() != offered_puts.size() ||
        replicated.size() != offered_gets.size() || !std::isfinite(config.read_ms) || config.read_ms <= 0 ||
        !std::isfinite(config.write_ms) || config.write_ms <= 0 || !std::isfinite(config.copy_ms) || config.copy_ms <= 0 ||
        !std::isfinite(config.forecast_min_gets) || (config.forecast_min_gets < 0 && config.forecast_min_gets != -1)) {
        throw std::invalid_argument("invalid shared forecast rule dimensions or costs");
    }
    std::vector<double> load(config.nodes);
    for (std::size_t node = 0; node < config.nodes; ++node) {
        load[node] = routed_reads[node] * config.read_ms + routed_writes[node] * config.write_ms;
    }
    SharedRuleDecision best;
    for (const auto& prediction : forecasts) {
        const auto bucket = prediction.bucket;
        if (bucket >= offered_gets.size() || !std::isfinite(prediction.gets) || prediction.gets < 0 ||
            !std::isfinite(prediction.confidence) || prediction.confidence < 0 || prediction.confidence > 1) {
            throw std::invalid_argument("invalid shared forecast");
        }
        if (replicated[bucket] || offered_gets[bucket] < config.threshold || offered_puts[bucket] > 0 ||
            prediction.gets < (config.forecast_min_gets < 0 ? config.threshold : config.forecast_min_gets) ||
            prediction.confidence < config.minimum_confidence) continue;
        const auto home = bucket % config.nodes;
        auto before = load;
        before[home] = std::max(0.0, before[home] - offered_gets[bucket] * config.read_ms) + prediction.gets * config.read_ms;
        const auto original = *std::max_element(before.begin(), before.end());
        for (std::size_t target = 0; target < config.nodes; ++target) {
            if (target == home) continue;
            auto after = before;
            const auto moved = .5 * prediction.gets * config.read_ms;
            after[home] -= moved; after[target] += moved;
            const auto benefit = prediction.confidence * static_cast<double>(config.horizon) *
                (original - *std::max_element(after.begin(), after.end()));
            const auto net = benefit - config.copy_ms;
            if ((threshold_only && !best.apply) || net > best.net_ms) best = {true, bucket, target, prediction.gets, prediction.confidence,
                                          benefit, config.copy_ms, net};
        }
        if (threshold_only && best.apply) break;  // First eligible bucket in demand order.
    }
    return best;
}
}  // namespace hotbucket
