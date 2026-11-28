#include "hotbucket/workload.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace hotbucket {

namespace {

std::vector<std::string> ParseCsvRow(const std::string& row) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (std::size_t index = 0; index < row.size(); ++index) {
        const char character = row[index];
        if (character == '"') {
            if (quoted && index + 1 < row.size() && row[index + 1] == '"') {
                field.push_back('"');
                ++index;
            } else {
                quoted = !quoted;
            }
        } else if (character == ',' && !quoted) {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(character);
        }
    }
    if (quoted) {
        throw std::invalid_argument("unterminated quoted CSV field");
    }
    fields.push_back(field);
    return fields;
}

std::map<std::string, std::size_t> HeaderIndices(
    const std::vector<std::string>& header) {
    std::map<std::string, std::size_t> indices;
    for (std::size_t index = 0; index < header.size(); ++index) {
        indices.emplace(header[index], index);
    }
    return indices;
}

std::size_t RequiredColumn(const std::map<std::string, std::size_t>& indices,
                           const std::string& name) {
    const auto found = indices.find(name);
    if (found == indices.end()) {
        throw std::invalid_argument("aggregated trace is missing column: " + name);
    }
    return found->second;
}

std::size_t ParseSize(const std::string& value, const std::string& column) {
    try {
        std::size_t consumed = 0;
        const auto parsed = std::stoull(value, &consumed);
        if (consumed != value.size()) {
            throw std::invalid_argument("trailing characters");
        }
        return static_cast<std::size_t>(parsed);
    } catch (const std::exception&) {
        throw std::invalid_argument(
            "invalid non-negative integer in aggregated trace column " + column +
            ": " + value);
    }
}

}  // namespace

MovingHotspotWorkload::MovingHotspotWorkload(
    const SimulationConfig& config,
    std::vector<std::uint64_t> entity_ids)
    : config_(config), entity_ids_(std::move(entity_ids)), random_(config.seed) {
    if (config_.bucket_count < 2) {
        throw std::invalid_argument("bucket_count must be at least 2");
    }
    if (config_.entity_count < 2) {
        throw std::invalid_argument("entity_count must be at least 2");
    }
    if (entity_ids_.empty()) {
        entity_ids_.reserve(config_.entity_count);
        for (std::size_t index = 0; index < config_.entity_count; ++index) {
            entity_ids_.push_back(1001 + index);
        }
    }
    if (entity_ids_.size() != config_.entity_count) {
        throw std::invalid_argument("entity ID count must match entity_count");
    }
    if (config_.hotspot_duration_windows == 0) {
        throw std::invalid_argument("hotspot_duration_windows must be positive");
    }
    if (config_.read_ratio < 0.0 || config_.read_ratio > 1.0) {
        throw std::invalid_argument("read_ratio must be between 0 and 1");
    }
    if (config_.hotspot_share < 0.0 || config_.hotspot_share > 1.0) {
        throw std::invalid_argument("hotspot_share must be between 0 and 1");
    }
    const auto& pattern = config_.workload_pattern;
    if (pattern != "step" && pattern != "ramp" && pattern != "gradual" &&
        pattern != "burst" && pattern != "random" && pattern != "stable") {
        throw std::invalid_argument(
            "workload_pattern must be step, ramp, gradual, burst, random, or stable");
    }
}

std::size_t MovingHotspotWorkload::ScheduledEntityIndex(std::size_t phase) const {
    if (config_.workload_pattern == "stable") {
        return 2 % entity_ids_.size();
    }
    if (config_.workload_pattern == "random") {
        std::uint64_t value = config_.seed + phase + 0x9e3779b97f4a7c15ULL;
        value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
        value ^= value >> 31U;
        return static_cast<std::size_t>(value % entity_ids_.size());
    }
    return (phase * 3 + 2) % entity_ids_.size();
}

MovingHotspotWorkload::HotspotMix MovingHotspotWorkload::MixForWindow(
    std::size_t window_id) const {
    const auto duration = config_.hotspot_duration_windows;
    const auto phase = window_id / duration;
    const auto offset = window_id % duration;
    const auto primary = ScheduledEntityIndex(phase);
    const auto next = ScheduledEntityIndex(phase + 1);

    if (config_.workload_pattern == "ramp") {
        const double progress = duration == 1
                                    ? 1.0
                                    : static_cast<double>(offset) /
                                          static_cast<double>(duration - 1);
        const double minimum_share = std::min(0.20, config_.hotspot_share * 0.35);
        return HotspotMix{
            primary,
            primary,
            minimum_share + (config_.hotspot_share - minimum_share) * progress,
            0.0,
        };
    }
    if (config_.workload_pattern == "gradual") {
        const double progress = static_cast<double>(offset) / static_cast<double>(duration);
        return HotspotMix{
            primary,
            next,
            config_.hotspot_share * (1.0 - progress),
            config_.hotspot_share * progress,
        };
    }
    if (config_.workload_pattern == "burst") {
        const bool active_burst = offset < std::max<std::size_t>(1, duration / 3);
        return HotspotMix{
            primary,
            primary,
            active_burst ? config_.hotspot_share : std::min(0.12, config_.hotspot_share),
            0.0,
        };
    }
    return HotspotMix{primary, primary, config_.hotspot_share, 0.0};
}

std::size_t MovingHotspotWorkload::HotBucketForWindow(std::size_t window_id) const {
    const auto mix = MixForWindow(window_id);
    const auto entity_index = mix.secondary_share > mix.primary_share
                                  ? mix.secondary_entity_index
                                  : mix.primary_entity_index;
    return entity_ids_[entity_index] % config_.bucket_count;
}

std::vector<Request> MovingHotspotWorkload::GenerateWindow(std::size_t window_id) {
    std::bernoulli_distribution choose_get(config_.read_ratio);
    std::uniform_real_distribution<double> choose_share(0.0, 1.0);
    std::uniform_int_distribution<std::size_t> choose_entity(0, entity_ids_.size() - 1);
    const auto mix = MixForWindow(window_id);

    std::vector<Request> requests;
    requests.reserve(config_.requests_per_window);

    for (std::size_t index = 0; index < config_.requests_per_window; ++index) {
        const double selection = choose_share(random_);
        std::size_t entity_index = 0;
        if (selection < mix.primary_share) {
            entity_index = mix.primary_entity_index;
        } else if (selection < mix.primary_share + mix.secondary_share) {
            entity_index = mix.secondary_entity_index;
        } else {
            entity_index = choose_entity(random_);
            while ((entity_index == mix.primary_entity_index && mix.primary_share > 0.0) ||
                   (entity_index == mix.secondary_entity_index && mix.secondary_share > 0.0)) {
                entity_index = (entity_index + 1) % entity_ids_.size();
            }
        }
        const std::uint64_t entity_id = entity_ids_[entity_index];
        const auto bucket = entity_id % config_.bucket_count;
        requests.push_back(Request{
            entity_id,
            bucket,
            choose_get(random_) ? Operation::Get : Operation::Put,
        });
    }

    return requests;
}

AggregatedTraceWorkload::AggregatedTraceWorkload(
    const std::string& path,
    std::size_t fallback_node_count,
    std::size_t fallback_bucket_count) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open aggregated workload trace: " + path);
    }

    std::string line;
    if (!std::getline(input, line)) {
        throw std::invalid_argument("aggregated workload trace is empty: " + path);
    }
    if (!line.empty() && line.back() == '\r') {
        line.pop_back();
    }
    const auto header = ParseCsvRow(line);
    const auto indices = HeaderIndices(header);
    const auto trace_index = RequiredColumn(indices, "trace_id");
    const auto pattern_index = RequiredColumn(indices, "pattern");
    const auto node_found = indices.find("node_count");
    const auto bucket_count_found = indices.find("bucket_count");
    if (node_found == indices.end() && fallback_node_count == 0) {
        throw std::invalid_argument(
            "aggregated trace has no node_count and no fallback was supplied");
    }
    if (bucket_count_found == indices.end() && fallback_bucket_count == 0) {
        throw std::invalid_argument(
            "aggregated trace has no bucket_count and no fallback was supplied");
    }
    const auto window_index = RequiredColumn(indices, "window_id");
    const auto bucket_index = RequiredColumn(indices, "bucket_id");
    const auto requests_index = RequiredColumn(indices, "requests_per_window");
    const auto threshold_index = RequiredColumn(indices, "severe_get_threshold");
    const auto get_index = RequiredColumn(indices, "get_count");
    const auto put_index = RequiredColumn(indices, "put_count");
    const auto split_found = indices.find("dataset_split");
    const auto seconds_found = indices.find("window_seconds");

    bool first_row = true;
    std::size_t row_number = 1;
    while (std::getline(input, line)) {
        ++row_number;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        const auto fields = ParseCsvRow(line);
        if (fields.size() != header.size()) {
            throw std::invalid_argument(
                "aggregated trace row " + std::to_string(row_number) +
                " has a different field count from its header");
        }

        const auto node_count = node_found == indices.end()
                                    ? fallback_node_count
                                    : ParseSize(fields[node_found->second], "node_count");
        const auto bucket_count = bucket_count_found == indices.end()
                                      ? fallback_bucket_count
                                      : ParseSize(fields[bucket_count_found->second],
                                                  "bucket_count");
        const auto threshold =
            ParseSize(fields[threshold_index], "severe_get_threshold");
        if (first_row) {
            metadata_.trace_id = fields[trace_index];
            metadata_.pattern = fields[pattern_index];
            metadata_.dataset_split = split_found == indices.end()
                                          ? std::string{}
                                          : fields[split_found->second];
            metadata_.node_count = node_count;
            metadata_.bucket_count = bucket_count;
            metadata_.window_seconds = seconds_found == indices.end()
                                           ? 0
                                           : ParseSize(fields[seconds_found->second],
                                                       "window_seconds");
            metadata_.severe_get_threshold = threshold;
            first_row = false;
        } else if (fields[trace_index] != metadata_.trace_id ||
                   fields[pattern_index] != metadata_.pattern ||
                   node_count != metadata_.node_count ||
                   bucket_count != metadata_.bucket_count ||
                   threshold != metadata_.severe_get_threshold) {
            throw std::invalid_argument(
                "aggregated trace metadata changes at row " +
                std::to_string(row_number));
        }

        const auto window_id = ParseSize(fields[window_index], "window_id");
        const auto bucket_id = ParseSize(fields[bucket_index], "bucket_id");
        if (bucket_id >= metadata_.bucket_count) {
            throw std::invalid_argument(
                "aggregated trace bucket is outside bucket_count at row " +
                std::to_string(row_number));
        }
        while (windows_.size() <= window_id) {
            windows_.push_back(WindowCounts{
                std::vector<std::size_t>(metadata_.bucket_count, 0),
                std::vector<std::size_t>(metadata_.bucket_count, 0),
                std::vector<bool>(metadata_.bucket_count, false),
                0,
            });
        }
        auto& window = windows_[window_id];
        if (window.seen[bucket_id]) {
            throw std::invalid_argument(
                "aggregated trace repeats a window/bucket row at line " +
                std::to_string(row_number));
        }
        const auto declared_requests =
            ParseSize(fields[requests_index], "requests_per_window");
        if (window.declared_requests != 0 &&
            window.declared_requests != declared_requests) {
            throw std::invalid_argument(
                "requests_per_window changes inside one trace window");
        }
        window.declared_requests = declared_requests;
        window.gets[bucket_id] = ParseSize(fields[get_index], "get_count");
        window.puts[bucket_id] = ParseSize(fields[put_index], "put_count");
        window.seen[bucket_id] = true;
        metadata_.maximum_requests_per_window =
            std::max(metadata_.maximum_requests_per_window, declared_requests);
    }

    if (first_row || windows_.empty()) {
        throw std::invalid_argument("aggregated workload trace has no data rows");
    }
    for (std::size_t window_id = 0; window_id < windows_.size(); ++window_id) {
        const auto& window = windows_[window_id];
        if (std::find(window.seen.begin(), window.seen.end(), false) !=
            window.seen.end()) {
            throw std::invalid_argument(
                "aggregated trace does not contain every bucket in window " +
                std::to_string(window_id));
        }
        std::size_t observed_requests = 0;
        for (std::size_t bucket = 0; bucket < metadata_.bucket_count; ++bucket) {
            observed_requests += window.gets[bucket] + window.puts[bucket];
        }
        if (observed_requests != window.declared_requests) {
            throw std::invalid_argument(
                "aggregated trace request counts do not match requests_per_window in window " +
                std::to_string(window_id));
        }
    }
    metadata_.window_count = windows_.size();
}

const AggregatedTraceMetadata& AggregatedTraceWorkload::Metadata() const {
    return metadata_;
}

std::size_t AggregatedTraceWorkload::HotBucketForWindow(
    std::size_t window_id) const {
    const auto& gets = windows_.at(window_id).gets;
    return static_cast<std::size_t>(
        std::distance(gets.begin(), std::max_element(gets.begin(), gets.end())));
}

std::vector<Request> AggregatedTraceWorkload::GenerateWindow(
    std::size_t window_id) const {
    const auto& window = windows_.at(window_id);
    std::vector<Request> requests;
    requests.reserve(window.declared_requests);
    const auto first_entity_remainder = 1001 % metadata_.bucket_count;
    for (std::size_t bucket = 0; bucket < metadata_.bucket_count; ++bucket) {
        const auto entity_id = static_cast<std::uint64_t>(
            1001 + (bucket + metadata_.bucket_count - first_entity_remainder) %
                       metadata_.bucket_count);
        for (std::size_t count = 0; count < window.gets[bucket]; ++count) {
            requests.push_back(Request{entity_id, bucket, Operation::Get});
        }
        for (std::size_t count = 0; count < window.puts[bucket]; ++count) {
            requests.push_back(Request{entity_id, bucket, Operation::Put});
        }
    }
    return requests;
}

}  // namespace hotbucket
