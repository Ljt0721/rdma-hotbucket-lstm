#include "hotbucket/cluster.hpp"
#include "hotbucket/counterfactual.hpp"
#include "hotbucket/crud_store.hpp"
#include "hotbucket/entity_memory.hpp"
#include "hotbucket/policies.hpp"
#include "hotbucket/replica_bundle.hpp"
#include "hotbucket/workload.hpp"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void Require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}
void TestHotspotMovesDeterministically() {
    hotbucket::SimulationConfig config;
    config.bucket_count = 32;
    config.hotspot_duration_windows = 3;
    hotbucket::MovingHotspotWorkload workload(config);

    Require(workload.HotBucketForWindow(0) == workload.HotBucketForWindow(2),
            "hotspot should stay for the configured duration");
    Require(workload.HotBucketForWindow(2) != workload.HotBucketForWindow(3),
            "hotspot should move at the next phase");
}

void TestReplicaSplitsReadLoad() {
    hotbucket::SimulationConfig config;
    config.node_count = 2;
    config.bucket_count = 4;
    config.node_capacity_per_window = 100;
    config.base_latency_us = 5.0;
    hotbucket::ClusterSimulator cluster(config);

    std::vector<hotbucket::Request> requests;
    for (std::size_t index = 0; index < 120; ++index) {
        requests.push_back(hotbucket::Request{index * 4, 0, hotbucket::Operation::Get});
    }

    cluster.BeginWindow(0);
    const auto before = cluster.ProcessWindow(0, 0, requests, 0.0);
    const hotbucket::ReplicationDecision decision{0, 1, 120.0, 10.0, 1.0, "test"};
    double copy_cost = 0.0;
    Require(cluster.ApplyReplication(decision, 1, &copy_cost),
            "replication should be applied to the alternative node");
    const auto after = cluster.ProcessWindow(1, 0, requests, copy_cost);

    Require(after.cluster_max_load_ratio < before.cluster_max_load_ratio,
            "replica should reduce the maximum node load");
    Require(after.buckets[0].replica_count == 1,
            "replica should appear in bucket metrics");
}

void TestTenEntitiesAreStoredAcrossFiveMemoryNodes() {
    const auto entities = hotbucket::MakeBattlefieldScenario(10);
    hotbucket::EntityMemoryCluster memory_cluster(5, 64, 2048, 64);
    const auto placement = memory_cluster.Allocate(entities);

    Require(placement.nodes.size() == 5, "placement should contain five memory nodes");
    Require(placement.total_used_bytes > 0, "serialized entities should occupy memory");

    std::size_t allocated_entities = 0;
    for (const auto& node : placement.nodes) {
        Require(node.entities.size() == 2,
                "ten consecutive entity IDs should distribute evenly over five nodes");
        Require(node.used_bytes <= node.capacity_bytes, "node memory pool must not overflow");
        for (const auto& allocation : node.entities) {
            ++allocated_entities;
            Require(allocation.node_id == allocation.bucket_id % 5,
                    "entity should be allocated on its bucket home node");
            Require(allocation.offset_bytes % 64 == 0,
                    "entity allocation should start at a 64-byte boundary");
            Require(allocation.allocated_bytes % 64 == 0,
                    "entity allocation size should be aligned");
            Require(allocation.allocated_bytes >= allocation.serialized_bytes,
                    "allocated memory should contain the serialized entity");
            Require(memory_cluster.ReadSerializedEntity(allocation.entity.entity_id) ==
                        hotbucket::SerializeEntity(allocation.entity),
                    "bytes read from the node pool should match the serialized entity");
        }
    }
    Require(allocated_entities == 10, "all ten battlefield entities should be allocated");
}

void TestDurableEntityStoreRoundTrip() {
    const auto path = std::filesystem::temp_directory_path() /
                      "hotbucket-entity-store-test.hbkv";
    const auto entities = hotbucket::MakeBattlefieldScenario(10);
    hotbucket::SaveEntityStore(path.string(), entities);
    const auto loaded = hotbucket::LoadEntityStore(path.string());
    std::filesystem::remove(path);

    Require(loaded.size() == entities.size(),
            "durable entity store should preserve its record count");
    for (std::size_t index = 0; index < entities.size(); ++index) {
        Require(loaded[index].entity_id == entities[index].entity_id,
                "durable entity store should preserve each key");
        Require(hotbucket::SerializeEntity(loaded[index]) ==
                    hotbucket::SerializeEntity(entities[index]),
                "durable entity store should preserve each serialized value");
        Require(hotbucket::DeserializeEntity(
                    hotbucket::SerializeEntity(entities[index])).entity_id ==
                    entities[index].entity_id,
                "serialized entity bytes should be queryable by their decoded key");
    }
}

void TestWorkloadUsesStoredEntityIds() {
    hotbucket::SimulationConfig config;
    config.entity_count = 3;
    config.bucket_count = 64;
    config.requests_per_window = 200;
    const std::vector<std::uint64_t> entity_ids{501, 9001, 42000};
    hotbucket::MovingHotspotWorkload workload(config, entity_ids);

    for (const auto& request : workload.GenerateWindow(0)) {
        Require(std::find(entity_ids.begin(), entity_ids.end(), request.entity_id) !=
                    entity_ids.end(),
                "workload should access keys loaded from the durable entity store");
    }
}

void TestWorkloadUsesAllocatedBattlefieldEntities() {
    hotbucket::SimulationConfig config;
    config.entity_count = 10;
    config.bucket_count = 64;
    config.requests_per_window = 500;
    hotbucket::MovingHotspotWorkload workload(config);

    for (const auto& request : workload.GenerateWindow(0)) {
        Require(request.entity_id >= 1001 && request.entity_id <= 1010,
                "workload should only access the allocated demo entities");
        Require(request.bucket_id == request.entity_id % config.bucket_count,
                "request bucket should use the same hash mapping as memory placement");
    }
}

void TestRampWorkloadBuildsLoadGradually() {
    hotbucket::SimulationConfig config;
    config.entity_count = 10;
    config.bucket_count = 64;
    config.requests_per_window = 20000;
    config.hotspot_duration_windows = 6;
    config.hotspot_share = 0.75;
    config.workload_pattern = "ramp";
    hotbucket::MovingHotspotWorkload workload(config);
    const auto hot_bucket = workload.HotBucketForWindow(0);

    const auto first = workload.GenerateWindow(0);
    const auto last = workload.GenerateWindow(5);
    std::size_t first_count = 0;
    std::size_t last_count = 0;
    for (const auto& request : first) {
        first_count += request.bucket_id == hot_bucket ? 1 : 0;
    }
    for (const auto& request : last) {
        last_count += request.bucket_id == hot_bucket ? 1 : 0;
    }

    Require(last_count > first_count * 2,
            "ramp workload should create an observable rising hotspot");
}

void TestRandomScheduleIsReproducible() {
    hotbucket::SimulationConfig config;
    config.entity_count = 10;
    config.bucket_count = 64;
    config.hotspot_duration_windows = 3;
    config.workload_pattern = "random";
    config.seed = 2026;
    hotbucket::MovingHotspotWorkload first(config);
    hotbucket::MovingHotspotWorkload second(config);

    for (std::size_t window = 0; window < 30; ++window) {
        Require(first.HotBucketForWindow(window) == second.HotBucketForWindow(window),
                "random hotspot schedule should be repeatable for the same seed");
    }
}

void TestAggregatedTraceReplaysExactBucketCounts() {
    const auto path = std::filesystem::temp_directory_path() /
                      "hotbucket-aggregated-trace-test.csv";
    {
        std::ofstream output(path);
        output << "trace_id,pattern,dataset_split,node_count,bucket_count,window_id,"
                  "window_seconds,bucket_id,requests_per_window,severe_get_threshold,"
                  "get_count,put_count\n";
        output << "real-a,twitter-production,test,2,4,0,30,0,10,4,1,1\n";
        output << "real-a,twitter-production,test,2,4,0,30,1,10,4,0,1\n";
        output << "real-a,twitter-production,test,2,4,0,30,2,10,4,5,0\n";
        output << "real-a,twitter-production,test,2,4,0,30,3,10,4,1,1\n";
        output << "real-a,twitter-production,test,2,4,1,30,0,7,4,0,1\n";
        output << "real-a,twitter-production,test,2,4,1,30,1,7,4,3,0\n";
        output << "real-a,twitter-production,test,2,4,1,30,2,7,4,1,1\n";
        output << "real-a,twitter-production,test,2,4,1,30,3,7,4,1,0\n";
    }

    hotbucket::AggregatedTraceWorkload workload(path.string());
    std::filesystem::remove(path);
    const auto& metadata = workload.Metadata();
    Require(metadata.trace_id == "real-a" && metadata.node_count == 2 &&
                metadata.bucket_count == 4 && metadata.window_count == 2,
            "aggregated trace should preserve topology and window metadata");
    Require(metadata.severe_get_threshold == 4 &&
                metadata.maximum_requests_per_window == 10,
            "aggregated trace should preserve threshold and peak request count");
    Require(workload.HotBucketForWindow(0) == 2 &&
                workload.HotBucketForWindow(1) == 1,
            "aggregated trace should identify the largest GET bucket per window");

    const auto first = workload.GenerateWindow(0);
    Require(first.size() == 10,
            "aggregated replay should create the declared number of requests");
    std::vector<std::size_t> gets(4, 0);
    std::vector<std::size_t> puts(4, 0);
    for (const auto& request : first) {
        Require(request.entity_id % 4 == request.bucket_id,
                "replayed entity IDs should hash back to their bucket");
        if (request.operation == hotbucket::Operation::Get) {
            ++gets[request.bucket_id];
        } else {
            ++puts[request.bucket_id];
        }
    }
    Require(gets == std::vector<std::size_t>({1, 0, 5, 1}) &&
                puts == std::vector<std::size_t>({1, 1, 0, 1}),
            "aggregated replay should preserve every bucket GET and PUT count");
}

void TestAggregatedTraceAcceptsExplicitTopologyFallback() {
    const auto path = std::filesystem::temp_directory_path() /
                      "hotbucket-aggregated-trace-fallback-test.csv";
    {
        std::ofstream output(path);
        output << "trace_id,pattern,dataset_split,window_id,bucket_id,"
                  "requests_per_window,severe_get_threshold,get_count,put_count\n";
        output << "real-b,twitter-production,test,0,0,4,2,2,1\n";
        output << "real-b,twitter-production,test,0,1,4,2,1,0\n";
    }
    hotbucket::AggregatedTraceWorkload workload(path.string(), 2, 2);
    std::filesystem::remove(path);
    Require(workload.Metadata().node_count == 2 &&
                workload.Metadata().bucket_count == 2,
            "explicit topology should fill metadata omitted by an older trace file");
    Require(workload.GenerateWindow(0).size() == 4,
            "fallback topology trace should replay all declared requests");
}

void TestLstmPolicyUsesProbabilityAndCopyCost() {
    hotbucket::SimulationConfig config;
    config.node_count = 2;
    config.bucket_count = 4;
    config.node_capacity_per_window = 100;
    config.base_latency_us = 5.0;
    config.bucket_size_mib = 0.001;
    hotbucket::ClusterSimulator cluster(config);
    cluster.SetBucketBytes({1024, 1024, 1024, 1024});

    hotbucket::WindowResult previous;
    previous.window_id = 4;
    previous.node_operations = {150, 20};
    previous.buckets.resize(4);
    for (std::size_t bucket = 0; bucket < previous.buckets.size(); ++bucket) {
        previous.buckets[bucket].bucket_id = bucket;
        previous.buckets[bucket].home_node = bucket % config.node_count;
    }
    previous.buckets[0].get_count = 150;
    std::vector<hotbucket::WindowResult> history{previous};
    hotbucket::CostAwareLstmPolicy policy(
        100,
        0.70,
        1.0,
        {hotbucket::LstmBucketPrediction{5, 0, 0.90, 180.0}});
    const auto decision = policy.Decide(5, history, cluster);

    Require(decision.has_value(),
            "high-confidence LSTM benefit should pass the copy-cost rule");
    Require(decision->bucket_id == 0, "LSTM policy should select the predicted bucket");
    Require(decision->target_node == 1, "LSTM policy should select the less-loaded node");
    Require(decision->hotspot_probability == 0.90,
            "decision should preserve model confidence for experiment logs");

    hotbucket::CostAwareLstmPolicy uncertain_policy(
        100,
        0.70,
        1.0,
        {hotbucket::LstmBucketPrediction{5, 0, 0.60, 180.0}});
    Require(!uncertain_policy.Decide(5, history, cluster).has_value(),
            "low-confidence prediction should not trigger replication");

    hotbucket::CostAwareLstmPolicy strict_get_policy(
        100,
        0.70,
        1.0,
        {hotbucket::LstmBucketPrediction{5, 0, 0.95, 90.0}});
    Require(!strict_get_policy.Decide(5, history, cluster).has_value(),
            "strict GET gate should reject an under-threshold forecast");
    hotbucket::CostAwareLstmPolicy relaxed_get_policy(
        100,
        0.70,
        0.85,
        {hotbucket::LstmBucketPrediction{5, 0, 0.95, 90.0}});
    Require(relaxed_get_policy.Decide(5, history, cluster).has_value(),
            "validation-tuned GET ratio should allow a high-confidence near-threshold forecast");
}

void TestTopologyAwareControllerChecksEveryCandidateNode() {
    hotbucket::SimulationConfig config;
    config.node_count = 3;
    config.bucket_count = 6;
    config.node_capacity_per_window = 100;
    config.base_latency_us = 5.0;
    config.bucket_size_mib = 0.001;
    hotbucket::ClusterSimulator cluster(config);
    cluster.SetBucketBytes({1024, 1024, 1024, 1024, 1024, 1024});

    std::vector<hotbucket::BucketWindowMetrics> buckets(6);
    for (std::size_t bucket = 0; bucket < buckets.size(); ++bucket) {
        buckets[bucket].bucket_id = bucket;
        buckets[bucket].home_node = bucket % config.node_count;
    }
    buckets[0].get_count = 180;
    buckets[1].get_count = 90;
    buckets[2].get_count = 10;

    const auto target = cluster.BestReplicationTarget(0, 200.0, 0.90, 3, buckets);
    Require(target.has_value(), "controller should find a valid target node");
    Require(target->node_id == 2,
            "controller should choose the candidate with the highest estimated utility");
    Require(target->net_utility_ms > 0.0,
            "a sustained severe hotspot should repay its copy cost");
}

void TestPersistencePolicyRequiresAnObservedHotspot() {
    hotbucket::SimulationConfig config;
    config.node_count = 2;
    config.bucket_count = 4;
    config.node_capacity_per_window = 100;
    config.bucket_size_mib = 0.001;
    config.replica_ttl_windows = 3;
    hotbucket::ClusterSimulator cluster(config);
    cluster.SetBucketBytes({1024, 1024, 1024, 1024});

    hotbucket::WindowResult previous;
    previous.window_id = 4;
    previous.node_operations = {99, 20};
    previous.buckets.resize(4);
    for (std::size_t bucket = 0; bucket < previous.buckets.size(); ++bucket) {
        previous.buckets[bucket].bucket_id = bucket;
        previous.buckets[bucket].home_node = bucket % config.node_count;
    }
    previous.buckets[0].get_count = 99;

    hotbucket::CostAwareLstmPolicy policy(
        100,
        0.70,
        1.0,
        {hotbucket::LstmBucketPrediction{5, 0, 0.95, 180.0, 3, true}});
    Require(!policy.Decide(5, {previous}, cluster).has_value(),
            "persistence mode must not copy before a hotspot is observed");

    previous.buckets[0].get_count = 150;
    previous.node_operations[0] = 150;
    const auto decision = policy.Decide(5, {previous}, cluster);
    Require(decision.has_value(),
            "a persistent observed hotspot should pass the multi-window cost gate");
    Require(decision->reason.find("predicted to persist") != std::string::npos,
            "persistence decisions should be identifiable in experiment logs");
}

void TestControlOverheadIsIncludedInCompletionTime() {
    hotbucket::SimulationConfig config;
    config.node_count = 2;
    config.bucket_count = 4;
    hotbucket::ClusterSimulator cluster(config);
    const auto result = cluster.ProcessWindow(0, 0, {}, 1.25, 0.75);

    Require(std::abs(result.window_completion_ms - 2.0) < 1e-9,
            "completion time should include copy and prediction overhead");
    Require(std::abs(result.copy_cost_ms - 1.25) < 1e-9,
            "copy cost should remain separately observable");
    Require(std::abs(result.control_overhead_ms - 0.75) < 1e-9,
            "prediction overhead should remain separately observable");
}

void TestUtilityPredictionDirectlyControlsCopyDecision() {
    hotbucket::SimulationConfig config;
    config.node_count = 2;
    config.bucket_count = 4;
    config.node_capacity_per_window = 100;
    config.bucket_size_mib = 4.0;
    config.copy_bandwidth_mib_per_ms = 0.012;
    hotbucket::ClusterSimulator cluster(config);

    hotbucket::WindowResult previous;
    previous.window_id = 4;
    previous.node_operations = {150, 20};
    previous.buckets.resize(4);
    for (std::size_t bucket = 0; bucket < previous.buckets.size(); ++bucket) {
        previous.buckets[bucket].bucket_id = bucket;
        previous.buckets[bucket].home_node = bucket % config.node_count;
    }
    previous.buckets[0].get_count = 150;

    hotbucket::CostAwareLstmPolicy positive_policy(
        100,
        0.0,
        0.0,
        {hotbucket::LstmBucketPrediction{5, 0, 0.90, 150.0, 3, true, 25.0, true}});
    const auto positive = positive_policy.Decide(5, {previous}, cluster);
    Require(positive.has_value(),
            "positive predicted utility should bypass the old duplicate cost gate");
    Require(positive->reason.find("predicted copy utility") != std::string::npos,
            "utility decisions should be identifiable in logs");

    hotbucket::CostAwareLstmPolicy margin_policy(
        100,
        0.0,
        0.0,
        {hotbucket::LstmBucketPrediction{5, 0, 0.90, 150.0, 3, true, 25.0, true}},
        "none",
        30.0);
    Require(!margin_policy.Decide(5, {previous}, cluster).has_value(),
            "predicted utility below the configured safety margin should be rejected");

    hotbucket::CostAwareLstmPolicy negative_policy(
        100,
        0.0,
        0.0,
        {hotbucket::LstmBucketPrediction{5, 0, 0.90, 5000.0, 3, true, -1.0, true}});
    Require(!negative_policy.Decide(5, {previous}, cluster).has_value(),
            "negative predicted utility should reject a copy even when load is high");
}

void TestHybridPolicyCanUseOrVetoRecentWindowCandidate() {
    hotbucket::SimulationConfig config;
    config.node_count = 2;
    config.bucket_count = 4;
    config.node_capacity_per_window = 100;
    config.bucket_size_mib = 4.0;
    config.copy_bandwidth_mib_per_ms = 0.012;
    hotbucket::ClusterSimulator cluster(config);

    hotbucket::WindowResult older;
    hotbucket::WindowResult recent;
    older.buckets.resize(4);
    recent.buckets.resize(4);
    recent.node_operations = {150, 10};
    for (std::size_t bucket = 0; bucket < 4; ++bucket) {
        older.buckets[bucket].bucket_id = bucket;
        older.buckets[bucket].home_node = bucket % config.node_count;
        recent.buckets[bucket].bucket_id = bucket;
        recent.buckets[bucket].home_node = bucket % config.node_count;
    }
    older.buckets[0].get_count = 130;
    recent.buckets[0].get_count = 150;
    const std::vector<hotbucket::LstmBucketPrediction> predictions{
        hotbucket::LstmBucketPrediction{5, 0, 0.90, 150.0, 3, true, 25.0, true},
    };

    hotbucket::CostAwareLstmPolicy candidate_policy(
        100, 0.0, 0.0, predictions, "candidate");
    const auto candidate = candidate_policy.Decide(5, {older, recent}, cluster);
    Require(candidate.has_value(),
            "candidate hybrid should allow positive learned utility");
    Require(candidate_policy.UsedLearnedPredictionLastDecision(),
            "candidate hybrid should record that the learned model was consulted");
    Require(std::abs(candidate->predicted_gets - 170.0) < 1e-9,
            "candidate hybrid should use the recent-window trend for placement");

    hotbucket::CostAwareLstmPolicy veto_policy(
        100, 0.0, 0.0, predictions, "veto");
    Require(!veto_policy.Decide(5, {older, recent}, cluster).has_value(),
            "veto hybrid should reject a copy that the recent cost gate cannot repay");
    Require(!veto_policy.UsedLearnedPredictionLastDecision(),
            "veto hybrid should skip learned inference when the cheap cost gate rejects");

    older.buckets[0].get_count = 500;
    recent.buckets[0].get_count = 1000;
    recent.node_operations = {1000, 10};
    hotbucket::CostAwareLstmPolicy missing_prediction_policy(
        100, 0.0, 0.0, {}, "veto");
    const auto fallback = missing_prediction_policy.Decide(5, {older, recent}, cluster);
    Require(fallback.has_value(),
            "veto hybrid should preserve a profitable baseline action when prediction is unavailable");
    Require(!missing_prediction_policy.UsedLearnedPredictionLastDecision(),
            "missing predictions should not incur learned inference overhead");
}

void TestResidualHybridPreservesRecentWindowAndFillsItsGaps() {
    hotbucket::SimulationConfig config;
    config.node_count = 2;
    config.bucket_count = 4;
    config.node_capacity_per_window = 100;
    config.bucket_size_mib = 0.001;
    config.copy_bandwidth_mib_per_ms = 1.5;
    hotbucket::ClusterSimulator cluster(config);
    cluster.SetBucketBytes({1024, 1024, 1024, 1024});

    hotbucket::WindowResult older;
    hotbucket::WindowResult recent;
    older.buckets.resize(4);
    recent.buckets.resize(4);
    recent.node_operations = {90, 10};
    for (std::size_t bucket = 0; bucket < 4; ++bucket) {
        older.buckets[bucket].bucket_id = bucket;
        older.buckets[bucket].home_node = bucket % config.node_count;
        recent.buckets[bucket].bucket_id = bucket;
        recent.buckets[bucket].home_node = bucket % config.node_count;
    }

    older.buckets[0].get_count = 70;
    recent.buckets[0].get_count = 90;
    hotbucket::CostAwareLstmPolicy preserve_recent(
        100,
        0.0,
        0.0,
        {hotbucket::LstmBucketPrediction{5, 1, 0.90, 150.0, 3, false, -10.0, true}},
        "residual");
    const auto recent_decision = preserve_recent.Decide(5, {older, recent}, cluster);
    Require(recent_decision.has_value(),
            "residual hybrid should preserve a beneficial recent-window decision");
    Require(recent_decision->bucket_id == 0,
            "recent-window should remain the primary decision in residual mode");
    Require(recent_decision->reason.find("recent-window trend") != std::string::npos,
            "preserved baseline decisions should remain identifiable in logs");

    older.buckets[0].get_count = 60;
    recent.buckets[0].get_count = 70;
    older.buckets[2].get_count = 60;
    recent.buckets[2].get_count = 60;
    recent.node_operations = {130, 10};
    hotbucket::CostAwareLstmPolicy fill_gap(
        100,
        0.0,
        0.0,
        {hotbucket::LstmBucketPrediction{5, 0, 0.90, 90.0, 3, false, 25.0, true}},
        "residual");
    const auto learned_decision = fill_gap.Decide(5, {older, recent}, cluster);
    Require(learned_decision.has_value(),
            "residual hybrid should use learned utility when recent-window does not act");
    Require(learned_decision->reason.find("decision gap") != std::string::npos,
            "residual learned decisions should remain identifiable in logs");
}

void TestCounterfactualUtilityUsesPairedFutureRequests() {
    hotbucket::SimulationConfig beneficial;
    beneficial.node_count = 2;
    beneficial.bucket_count = 4;
    beneficial.node_capacity_per_window = 100;
    beneficial.bucket_size_mib = 0.001;
    beneficial.copy_bandwidth_mib_per_ms = 1.5;
    beneficial.metadata_cost_ms = 0.0;
    beneficial.replica_ttl_windows = 3;
    std::vector<hotbucket::CounterfactualWindow> hot_windows;
    for (std::size_t window = 5; window < 8; ++window) {
        std::vector<hotbucket::Request> requests(
            200, hotbucket::Request{1004, 0, hotbucket::Operation::Get});
        hot_windows.push_back(
            hotbucket::CounterfactualWindow{window, 0, std::move(requests)});
    }
    const auto positive = hotbucket::EvaluateIsolatedReplication(
        beneficial, {0, 0, 0, 0}, 0, hot_windows);
    Require(positive.best_target_node == 1,
            "counterfactual should choose the only alternative node");
    Require(positive.net_utility_ms > 0.0,
            "replication should help a sustained overloaded bucket");

    hotbucket::SimulationConfig expensive = beneficial;
    expensive.bucket_size_mib = 4.0;
    expensive.copy_bandwidth_mib_per_ms = 0.012;
    std::vector<hotbucket::CounterfactualWindow> quiet_windows;
    for (std::size_t window = 5; window < 8; ++window) {
        std::vector<hotbucket::Request> requests(
            10, hotbucket::Request{1004, 0, hotbucket::Operation::Get});
        quiet_windows.push_back(
            hotbucket::CounterfactualWindow{window, 0, std::move(requests)});
    }
    const auto negative = hotbucket::EvaluateIsolatedReplication(
        expensive, {0, 0, 0, 0}, 0, quiet_windows);
    Require(negative.net_utility_ms < 0.0,
            "replication should lose time when future demand is small and copying is expensive");
}

void TestStatefulCounterfactualPreservesExistingReplicas() {
    hotbucket::SimulationConfig config;
    config.node_count = 3;
    config.bucket_count = 4;
    config.node_capacity_per_window = 60;
    config.bucket_size_mib = 0.001;
    config.copy_bandwidth_mib_per_ms = 1.5;
    config.metadata_cost_ms = 0.0;
    config.replica_ttl_windows = 3;
    hotbucket::ClusterSimulator state(config);
    state.SetBucketBytes({1024, 1024, 1024, 1024});
    double initial_cost = 0.0;
    Require(state.ApplyReplication(
                hotbucket::ReplicationDecision{0, 1, 0.0, 0.0, 0.0, "existing"},
                4,
                &initial_cost),
            "test setup should create an existing replica");

    std::vector<hotbucket::CounterfactualWindow> future;
    for (std::size_t window = 5; window < 8; ++window) {
        future.push_back(hotbucket::CounterfactualWindow{
            window,
            0,
            std::vector<hotbucket::Request>(
                240, hotbucket::Request{1004, 0, hotbucket::Operation::Get}),
        });
    }
    const auto result = hotbucket::EvaluateReplicationFromState(state, 0, future);
    Require(result.best_target_node == 2,
            "stateful counterfactual should preserve and avoid the existing replica");
    Require(!state.HasReplicaOn(0, 2),
            "counterfactual forks must not mutate the source cluster state");
}

void TestReplicaCopiesAndReclaimsEntityBytes() {
    const auto entities = hotbucket::MakeBattlefieldScenario(10);
    hotbucket::EntityMemoryCluster memory_cluster(5, 64, 2048, 64);
    const auto initial = memory_cluster.Allocate(entities);
    const auto bucket_id = static_cast<std::size_t>(1003 % 64);
    const auto replica_bytes = memory_cluster.PrimaryBytesInBucket(bucket_id);

    Require(replica_bytes > 0, "hot bucket should contain serialized entity bytes");
    Require(memory_cluster.CanReplicateBucket(bucket_id, 0),
            "target node should have space for the hot bucket copy");
    Require(memory_cluster.ReplicateBucket(bucket_id, 0, 2),
            "replication should allocate bytes on the target memory node");

    const auto replicated = memory_cluster.Snapshot();
    Require(replicated.total_used_bytes == initial.total_used_bytes + replica_bytes,
            "replica should increase physical memory usage by its aligned byte size");
    Require(memory_cluster.ReadSerializedEntity(1003, 0, true) ==
                hotbucket::SerializeEntity(entities[2]),
            "target node bytes should exactly match the primary entity serialization");

    std::size_t replica_count = 0;
    for (const auto& node : replicated.nodes) {
        for (const auto& allocation : node.entities) {
            replica_count += allocation.is_replica ? 1 : 0;
        }
    }
    Require(replica_count == 1, "snapshot should identify one physical replica");
    Require(memory_cluster.ExpireReplicas(2) == 0,
            "replica should remain valid through its final configured window");
    Require(memory_cluster.ExpireReplicas(3) == 1,
            "expired replica should be removed from target memory");
    Require(memory_cluster.Snapshot().total_used_bytes == initial.total_used_bytes,
            "reclaiming a replica should restore initial physical memory usage");
}

void TestReplicaBundleRoundTripAndCorruptionDetection() {
    const auto entities = hotbucket::MakeBattlefieldScenario(10);
    hotbucket::EntityMemoryCluster memory_cluster(5, 64, 2048, 64);
    memory_cluster.Allocate(entities);
    const auto bucket_id = static_cast<std::size_t>(1003 % 64);

    const auto bundle = memory_cluster.BuildReplicaBundle(bucket_id, 0, 7);
    const auto encoded = hotbucket::EncodeReplicaBundle(bundle);
    const auto decoded = hotbucket::DecodeReplicaBundle(encoded);
    Require(decoded.bucket_id == bucket_id, "bundle should preserve its bucket ID");
    Require(decoded.target_node == 0, "bundle should preserve its target node");
    Require(decoded.expires_after_window == 7, "bundle should preserve its expiry window");
    Require(decoded.records.size() == 1, "test bucket should contain one entity record");
    Require(decoded.records[0].entity_id == 1003,
            "bundle should preserve the replicated entity ID");
    Require(decoded.records[0].bytes.size() == decoded.records[0].allocated_bytes,
            "bundle should contain the complete aligned allocation");
    Require(std::vector<std::uint8_t>(decoded.records[0].bytes.begin(),
                                      decoded.records[0].bytes.begin() +
                                          decoded.records[0].serialized_bytes) ==
                hotbucket::SerializeEntity(entities[2]),
            "bundle payload should match the primary entity bytes");

    auto corrupted = encoded;
    corrupted.back() ^= 0x01U;
    bool rejected = false;
    try {
        static_cast<void>(hotbucket::DecodeReplicaBundle(corrupted));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected, "checksum should reject a corrupted replica bundle");
}

void TestPredictionCsvAcceptsWindowsLineEndingsOnLinux() {
    const auto path = std::filesystem::temp_directory_path() /
                      "hotbucket-prediction-crlf-test.csv";
    {
        std::ofstream output(path, std::ios::binary);
        output << "trace_id,window_id,bucket_id,hotspot_probability,predicted_gets,"
                  "benefit_horizon_windows,requires_current_hotspot,"
                  "predicted_oracle_utility_ms\r\n"
               << "trace-crlf,8,43,0.75,1400.5,3,1,25.5\r\n";
    }
    const auto predictions =
        hotbucket::LoadLstmPredictionsCsv(path.string(), "trace-crlf");
    std::filesystem::remove(path);
    Require(predictions.size() == 1, "CRLF prediction file should load one row");
    Require(predictions[0].window_id == 8 && predictions[0].bucket_id == 43,
            "CRLF prediction row should preserve its identifiers");
    Require(std::abs(predictions[0].predicted_gets - 1400.5) < 1e-9,
            "CRLF prediction row should preserve its numeric value");
    Require(predictions[0].benefit_horizon_windows == 3 &&
                predictions[0].requires_current_hotspot,
            "prediction rows should preserve persistence-control metadata");
    Require(predictions[0].has_predicted_utility &&
                std::abs(predictions[0].predicted_utility_ms - 25.5) < 1e-9,
            "prediction rows should preserve direct utility metadata");
}

void TestLargePlacementUsesBoundedAggregateBlocks() {
    constexpr std::size_t entity_count = 2500;
    constexpr std::size_t block_limit = 500;
    const auto entities = hotbucket::MakeBattlefieldScenario(entity_count);
    hotbucket::EntityMemoryCluster memory_cluster(5, 64, 1024 * 1024, 64);
    const auto snapshot = memory_cluster.Allocate(entities, 1000, block_limit);

    Require(!snapshot.detailed, "large placement should omit individual entity details");
    Require(snapshot.entity_count == entity_count,
            "aggregate placement should retain the primary entity count");
    std::size_t counted_entities = 0;
    for (const auto& node : snapshot.nodes) {
        Require(node.entities.empty(),
                "aggregate placement should not copy entity payloads into the snapshot");
        Require(node.primary_count > 0, "each node should receive primary entities");
        for (const auto& block : node.blocks) {
            Require(block.entity_count > 0 && block.entity_count <= block_limit,
                    "aggregate blocks should obey their entity bound");
            counted_entities += block.is_replica ? 0 : block.entity_count;
        }
    }
    Require(counted_entities == entity_count,
            "aggregate blocks should account for every primary entity");
}

void TestKvSwitchStyleUsesTwoWindowWeightedLoad() {
    hotbucket::SimulationConfig config;
    config.node_count = 5;
    config.bucket_count = 4;
    config.node_capacity_per_window = 500;
    config.bucket_size_mib = 0.0;
    hotbucket::ClusterSimulator cluster(config);

    hotbucket::WindowResult older;
    hotbucket::WindowResult recent;
    older.buckets.resize(config.bucket_count);
    recent.buckets.resize(config.bucket_count);
    recent.node_operations.assign(config.node_count, 0);
    for (std::size_t bucket = 0; bucket < config.bucket_count; ++bucket) {
        older.buckets[bucket].bucket_id = bucket;
        recent.buckets[bucket].bucket_id = bucket;
    }
    older.buckets[0].get_count = 100;
    recent.buckets[0].get_count = 300;

    hotbucket::KvSwitchStylePolicy policy(100, 0.5);
    const auto decision = policy.Decide(2, {older, recent}, cluster);
    Require(decision.has_value(),
            "KVSwitch-style weighted demand above the threshold should create a replica");
    Require(decision->bucket_id == 0 && decision->predicted_gets == 200.0,
            "KVSwitch-style policy should preserve the paper's two-window estimate");
    Require(decision->target_node == 2,
            "KVSwitch-style placement should use the paper's ring step");
}

void TestCrudReplayMutatesRealValuesAndReplicas() {
    auto entities = hotbucket::MakeBattlefieldScenario(10);
    hotbucket::CrudReplayStore store(5, 64);
    store.Load(entities);
    Require(store.Size() == 10, "CRUD store should load all primary entities");
    Require(store.Get(entities[0].entity_id), "CRUD GET should find a primary value");
    Require(store.Update(entities[0].entity_id), "CRUD UPDATE should mutate a primary value");

    const auto bucket = static_cast<std::size_t>(entities[0].entity_id % 64);
    const auto target = (bucket % 5 + 1) % 5;
    Require(store.ReplicateBucket(bucket, target) > 0,
            "CRUD bucket replication should copy serialized values");
    Require(store.Update(entities[0].entity_id),
            "CRUD UPDATE should keep a temporary replica current");
    store.RemoveReplica(bucket, target);
    Require(store.Delete(entities[0].entity_id), "CRUD DELETE should remove the primary value");
    Require(!store.Get(entities[0].entity_id), "deleted values must not be returned");
    Require(store.Size() == 9, "CRUD primary count should follow deletion");
}

void TestPaperPoliciesCountWritesAndRespectExistingCopies() {
    hotbucket::SimulationConfig config;
    config.node_count = 3;
    config.bucket_count = 2;
    hotbucket::ClusterSimulator cluster(config);
    hotbucket::WindowResult recent;
    recent.buckets.resize(2);
    recent.buckets[0].bucket_id = 0;
    recent.buckets[1].bucket_id = 1;
    recent.buckets[0].put_count = 250;
    hotbucket::NetKvInspiredPolicy netkv(100);
    Require(!netkv.Decide(0, {}, cluster), "NetKV must not act before observing demand");
    const auto first = netkv.Decide(1, {recent}, cluster);
    const auto repeat = netkv.Decide(1, {recent}, cluster);
    Require(first && repeat && first->target_node == repeat->target_node,
            "virtual-key placement must be deterministic");
    Require(first->target_node != cluster.HomeNode(0) && first->predicted_gets == 0,
            "write popularity should not be reported as predicted reads");
    Require(cluster.ApplyReplication(*first, 1, nullptr), "first copy should be valid");
    const auto second = netkv.Decide(2, {recent}, cluster);
    Require(second && second->target_node != first->target_node,
            "a subsequent decision must select a different physical node");
    Require(cluster.ApplyReplication(*second, 2, nullptr), "second copy should be valid");
    Require(!netkv.Decide(3, {recent}, cluster), "replicas must not exceed the node count");
    recent.buckets[0].put_count = 100;
    Require(!netkv.Decide(3, {recent}, cluster), "threshold equality must not replicate");

    hotbucket::ClusterSimulator empty(config);
    recent.buckets[0].put_count = 250;
    hotbucket::KvSwitchStylePolicy kvswitch(100);
    const auto weighted = kvswitch.Decide(2, {recent, recent}, empty);
    Require(weighted && weighted->predicted_gets == 0,
            "KVSwitch popularity must include writes without inventing reads");
    bool rejected = false;
    try {
        hotbucket::NetKvInspiredPolicy invalid(0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Require(rejected, "zero NetKV threshold must be rejected");
    Require(hotbucket::MakePolicy("netkv-inspired", 100)->Name() == "netkv-inspired",
            "factory must expose the documented adaptation name");
}

}  // namespace

int main() {
    try {
        TestHotspotMovesDeterministically();
        TestReplicaSplitsReadLoad();
        TestTenEntitiesAreStoredAcrossFiveMemoryNodes();
        TestDurableEntityStoreRoundTrip();
        TestWorkloadUsesStoredEntityIds();
        TestWorkloadUsesAllocatedBattlefieldEntities();
        TestRampWorkloadBuildsLoadGradually();
        TestRandomScheduleIsReproducible();
        TestAggregatedTraceReplaysExactBucketCounts();
        TestAggregatedTraceAcceptsExplicitTopologyFallback();
        TestLstmPolicyUsesProbabilityAndCopyCost();
        TestTopologyAwareControllerChecksEveryCandidateNode();
        TestPersistencePolicyRequiresAnObservedHotspot();
        TestControlOverheadIsIncludedInCompletionTime();
        TestUtilityPredictionDirectlyControlsCopyDecision();
        TestHybridPolicyCanUseOrVetoRecentWindowCandidate();
        TestResidualHybridPreservesRecentWindowAndFillsItsGaps();
        TestCounterfactualUtilityUsesPairedFutureRequests();
        TestStatefulCounterfactualPreservesExistingReplicas();
        TestReplicaCopiesAndReclaimsEntityBytes();
        TestReplicaBundleRoundTripAndCorruptionDetection();
        TestPredictionCsvAcceptsWindowsLineEndingsOnLinux();
        TestLargePlacementUsesBoundedAggregateBlocks();
        TestKvSwitchStyleUsesTwoWindowWeightedLoad();
        TestCrudReplayMutatesRealValuesAndReplicas();
        TestPaperPoliciesCountWritesAndRespectExistingCopies();
        std::cout << "all tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "test failure: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
