#pragma once

#include "hotbucket/types.hpp"

#include <random>
#include <string>
#include <vector>

namespace hotbucket {

class MovingHotspotWorkload {
public:
    explicit MovingHotspotWorkload(
        const SimulationConfig& config,
        std::vector<std::uint64_t> entity_ids = {});

    std::size_t HotBucketForWindow(std::size_t window_id) const;
    std::vector<Request> GenerateWindow(std::size_t window_id);

private:
    struct HotspotMix {
        std::size_t primary_entity_index{};
        std::size_t secondary_entity_index{};
        double primary_share{};
        double secondary_share{};
    };

    std::size_t ScheduledEntityIndex(std::size_t phase) const;
    HotspotMix MixForWindow(std::size_t window_id) const;

    const SimulationConfig& config_;
    std::vector<std::uint64_t> entity_ids_;
    std::mt19937_64 random_;
};

struct AggregatedTraceMetadata {
    std::string trace_id;
    std::string pattern;
    std::string dataset_split;
    std::size_t node_count{};
    std::size_t bucket_count{};
    std::size_t window_count{};
    std::size_t window_seconds{};
    std::size_t severe_get_threshold{};
    std::size_t maximum_requests_per_window{};
};

class AggregatedTraceWorkload {
public:
    explicit AggregatedTraceWorkload(
        const std::string& path,
        std::size_t fallback_node_count = 0,
        std::size_t fallback_bucket_count = 0);

    const AggregatedTraceMetadata& Metadata() const;
    std::size_t HotBucketForWindow(std::size_t window_id) const;
    std::vector<Request> GenerateWindow(std::size_t window_id) const;

private:
    struct WindowCounts {
        std::vector<std::size_t> gets;
        std::vector<std::size_t> puts;
        std::vector<bool> seen;
        std::size_t declared_requests{};
    };

    AggregatedTraceMetadata metadata_;
    std::vector<WindowCounts> windows_;
};

}  // namespace hotbucket
