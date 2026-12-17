#include "hotbucket/rdma_replication.hpp"
#include "hotbucket/entity_memory.hpp"
#include "hotbucket/shared_forecast_rule.hpp"

#include <arpa/inet.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace hotbucket;
namespace {
using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
void Require(bool value, const std::string& message) { if (!value) throw std::runtime_error(message); }
std::size_t Number(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) throw std::invalid_argument("expected nonnegative integer");
    const auto n = std::stoull(value);
    if (n > std::numeric_limits<std::size_t>::max()) throw std::out_of_range("integer overflow");
    return static_cast<std::size_t>(n);
}
struct Options {
    std::string mode, server = "192.168.64.128", trace, output = "results/remote-kv", policy = "no-action";
    std::size_t nodes = 5, buckets = 16, node = 0, port = 7800, threshold = 20;
    std::size_t read_batch_size = 1;
    std::size_t first_decision = 1, last_decision = std::numeric_limits<std::size_t>::max();
    std::string forecast_file;
    std::string plan_file;
    std::size_t plan_ttl = 1;
    std::size_t experiment_window = 0, experiment_bucket = 0, experiment_target = 0;
    bool experiment_copy = false;
    double experiment_rate = 0;
    bool route_aware_load = false;
    bool coalesce_reads = false, physical_load = false;
    std::vector<std::pair<std::string, std::uint16_t>> endpoints;
    std::string bind_ip;
    SharedRuleConfig rule;
};
Options Parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("use server, verify or replay");
    Options q; q.mode = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string name = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing option value: " + name);
        const std::string value = argv[++i];
        if (name == "--server") q.server = value;
        else if (name == "--bind-ip") q.bind_ip = value;
        else if (name == "--endpoint") {
            const auto split = value.find(':');
            const auto ip = value.substr(0, split);
            in_addr address{};
            Require(split != std::string::npos && inet_pton(AF_INET, ip.c_str(), &address) == 1,
                    "endpoint must be IPv4:port");
            const auto port = Number(value.substr(split + 1));
            Require(port > 0 && port <= 65535, "invalid endpoint port");
            const auto endpoint = std::make_pair(ip, static_cast<std::uint16_t>(port));
            Require(std::find(q.endpoints.begin(), q.endpoints.end(), endpoint) == q.endpoints.end(),
                    "duplicate endpoint");
            q.endpoints.push_back(endpoint);
        }
        else if (name == "--experiment-window") q.experiment_window = Number(value);
        else if (name == "--experiment-bucket") q.experiment_bucket = Number(value);
        else if (name == "--experiment-target") q.experiment_target = Number(value);
        else if (name == "--experiment-copy") q.experiment_copy = Number(value) == 1;
        else if (name == "--experiment-rate") q.experiment_rate = std::stod(value);
        else if (name == "--trace") q.trace = value;
        else if (name == "--output-dir") q.output = value;
        else if (name == "--policy") q.policy = value;
        else if (name == "--nodes") q.nodes = Number(value);
        else if (name == "--buckets") q.buckets = Number(value);
        else if (name == "--node-id") q.node = Number(value);
        else if (name == "--port-base" || name == "--port") q.port = Number(value);
        else if (name == "--copy-threshold") q.threshold = Number(value);
        else if (name == "--first-decision") q.first_decision = Number(value);
        else if (name == "--last-decision") q.last_decision = Number(value);
        else if (name == "--read-batch-size") q.read_batch_size = Number(value);
        else if (name == "--forecast-file") q.forecast_file = value;
        else if (name == "--plan-file") q.plan_file = value;
        else if (name == "--plan-ttl") q.plan_ttl = Number(value);
        else if (name == "--read-cost-ms") q.rule.read_ms = std::stod(value);
        else if (name == "--write-cost-ms") q.rule.write_ms = std::stod(value);
        else if (name == "--copy-cost-ms") q.rule.copy_ms = std::stod(value);
        else if (name == "--forecast-min-gets") q.rule.forecast_min_gets = std::stod(value);
        else if (name == "--route-aware-load") {
            Require(value == "0" || value == "1", "route-aware-load must be 0 or 1");
            q.route_aware_load = value == "1";
        }
        else if (name == "--coalesce-reads" || name == "--physical-load") {
            Require(value == "0" || value == "1", "read optimization flags must be 0 or 1");
            if (name == "--coalesce-reads") q.coalesce_reads = value == "1";
            else q.physical_load = value == "1";
        }
        else throw std::invalid_argument("unknown option: " + name);
    }
    if (!q.nodes || q.nodes > 64 || !q.buckets || q.buckets > 65536 || q.node >= q.nodes ||
        !q.port || q.port > 65535 || (q.endpoints.empty() && q.mode != "server" && q.port > 65536 - q.nodes) || !q.threshold) throw std::invalid_argument("invalid cluster dimensions/port");
    Require(q.endpoints.empty() || (q.mode != "server" && q.endpoints.size() == q.nodes),
            "supply one endpoint per node in node-ID order");
    Require(q.bind_ip.empty() || q.mode == "server", "bind-ip is a server option");
    if (q.policy != "no-action" && q.policy != "reactive-copy" && q.policy != "reactive-matched" && q.policy != "shared-forecast") throw std::invalid_argument("unsupported remote policy");
    Require(q.first_decision <= q.last_decision, "invalid decision interval");
    q.rule.nodes = q.nodes; q.rule.threshold = static_cast<double>(q.threshold);
    if (q.policy == "shared-forecast" && q.forecast_file.empty()) throw std::invalid_argument("forecast file required");
    if (!q.read_batch_size || q.read_batch_size > 1024) throw std::invalid_argument("read batch size must be 1..1024");
    Require(!q.physical_load || q.coalesce_reads, "physical-load requires coalesce-reads");
    return q;
}
const char* OpName(KvOp op) {
    switch (op) {
        case KvOp::Create: return "CREATE";
        case KvOp::GetPrimary: return "GET_PRIMARY";
        case KvOp::Update: return "UPDATE";
        case KvOp::Delete: return "DELETE";
        case KvOp::SnapshotBucket: return "SNAPSHOT";
        case KvOp::InstallReplica: return "INSTALL";
        case KvOp::GetReplica: return "GET_REPLICA";
        case KvOp::DropReplica: return "DROP";
        case KvOp::AdvanceWindow: return "WINDOW";
    }
    throw std::invalid_argument("unknown KV operation");
}
struct NetworkEndpoint : KvEndpoint {
    RdmaReplicaSession session;
    std::size_t node, calls{}, sent{}, received{}, installs{}, drops{}, replica_gets{};
    std::ostream& log;
    std::mutex& log_mutex;
    Clock::time_point epoch;
    NetworkEndpoint(const Options& q, std::size_t id, std::ostream& output, std::mutex& mutex, Clock::time_point origin)
        : session(q.endpoints.empty() ? q.server : q.endpoints.at(id).first,
                  q.endpoints.empty() ? static_cast<std::uint16_t>(q.port + id) : q.endpoints.at(id).second, id,
                  kKvMaxMessageBytes, RdmaService::KeyValue), node(id), log(output), log_mutex(mutex), epoch(origin) {}
    KvMessage Call(const KvMessage& request) override {
        const auto started_ms = Ms(epoch);
        const auto result = session.CallKv(request);
        const auto finished_ms = Ms(epoch);
        ++calls; sent += result.request_bytes; received += result.response_bytes;
        installs += request.op == KvOp::InstallReplica && result.response.status == KvStatus::Ok;
        drops += request.op == KvOp::DropReplica && result.response.status == KvStatus::Ok;
        replica_gets += request.op == KvOp::GetReplica && result.response.status == KvStatus::Ok;
        const std::lock_guard<std::mutex> guard(log_mutex);
        log << node << ',' << result.sequence << ',' << OpName(request.op) << ',' << request.key << ','
            << request.bucket << ',' << static_cast<unsigned>(result.response.status) << ','
            << result.request_bytes << ',' << result.response_bytes << ',' << result.write_completion_ms
            << ',' << result.end_to_end_ms << ',' << started_ms << ',' << finished_ms << '\n';
        return result.response;
    }
};
struct TraceOp { std::size_t index{}, window{}; std::string op; std::uint64_t key{}; std::vector<std::uint8_t> value; };
std::vector<TraceOp> ReadTrace(const std::string& path) {
    std::ifstream stream(path); Require(static_cast<bool>(stream), "cannot read workload");
    std::string line; std::getline(stream, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    Require(line == "index,window,operation,key,value_hex", "unexpected workload schema");
    std::vector<TraceOp> result;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::vector<std::string> fields;
        std::size_t offset = 0, end;
        while ((end = line.find(',', offset)) != std::string::npos) { fields.push_back(line.substr(offset, end - offset)); offset = end + 1; }
        fields.push_back(line.substr(offset));
        Require(fields.size() == 5, "expected five unquoted CSV fields");
        TraceOp op; op.index = Number(fields[0]); op.window = Number(fields[1]); op.op = fields[2]; op.key = Number(fields[3]);
        Require(op.index == result.size() && (result.empty() || op.window >= result.back().window), "unordered workload");
        Require(op.op == "CREATE" || op.op == "GET" || op.op == "UPDATE" || op.op == "DELETE" || op.op == "WINDOW", "invalid workload operation");
        const auto& hex = fields[4]; Require(hex.size() % 2 == 0, "odd hex length");
        const auto digit = [](char c) -> unsigned {
            if (c >= '0' && c <= '9') return static_cast<unsigned>(c - '0');
            if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
            throw std::invalid_argument("invalid value hex");
        };
        for (std::size_t i = 0; i < hex.size(); i += 2) op.value.push_back(static_cast<std::uint8_t>(digit(hex[i]) * 16 + digit(hex[i + 1])));
        Require(op.value.empty() || op.op == "CREATE" || op.op == "UPDATE", "unexpected request value");
        result.push_back(std::move(op));
    }
    Require(!result.empty(), "empty workload");
    return result;
}

// Replication plan: one row per copy, applied right after the window boundary (model-vs-measured check).
std::map<std::size_t, std::vector<std::pair<std::uint32_t, std::size_t>>> ReadPlan(const std::string& path, std::size_t buckets, std::size_t nodes) {
    std::ifstream input(path); Require(static_cast<bool>(input), "cannot open plan");
    std::string line; std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    Require(line == "window,bucket,target", "unexpected plan schema");
    std::map<std::size_t, std::vector<std::pair<std::uint32_t, std::size_t>>> result;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        std::size_t window, bucket, target; std::string extra;
        Require(static_cast<bool>(row >> window >> bucket >> target) && !(row >> extra), "invalid plan row");
        Require(bucket < buckets && target < nodes && bucket % nodes != target, "invalid plan placement");
        result[window].push_back({static_cast<std::uint32_t>(bucket), target});
    }
    return result;
}

struct ForecastWindow { std::vector<SharedForecast> predictions; double prediction_ms{}; };
std::map<std::size_t, ForecastWindow> ReadForecasts(const std::string& path, std::size_t buckets) {
    std::ifstream input(path); Require(static_cast<bool>(input), "cannot open forecasts");
    std::string line; std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    Require(line == "window,bucket,predicted_gets,confidence,prediction_ms", "unexpected forecast schema");
    std::map<std::size_t, ForecastWindow> result;
    while (std::getline(input, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        std::size_t window, bucket; double gets, confidence, cost; std::string extra;
        Require(static_cast<bool>(row >> window >> bucket >> gets >> confidence >> cost) && !(row >> extra), "invalid forecast row");
        Require(bucket < buckets && std::isfinite(gets) && gets >= 0 && std::isfinite(confidence) && confidence >= 0 &&
                confidence <= 1 && std::isfinite(cost) && cost >= 0, "invalid forecast values");
        auto& entry = result[window];
        Require(entry.predictions.empty() || entry.prediction_ms == cost, "inconsistent window inference cost");
        Require(std::none_of(entry.predictions.begin(), entry.predictions.end(), [&](const auto& p) { return p.bucket == bucket; }), "duplicate forecast key");
        entry.prediction_ms = cost; entry.predictions.push_back({bucket, gets, confidence});
    }
    return result;
}

std::size_t Verify(RemoteKvCluster& cluster, const Options& q, const std::vector<NetworkEndpoint*>& peers) {
    Require(q.nodes >= 2, "verification requires at least two nodes");
    const auto key = static_cast<std::uint64_t>(q.buckets);
    auto entity = MakeBattlefieldScenario(1).front(); entity.entity_id = key;
    const auto old = SerializeEntity(entity); entity.callsign = "Tank-updated";
    const auto updated = SerializeEntity(entity);
    Require(cluster.Create(key, old) == KvStatus::Ok, "remote CREATE failed");
    std::size_t verified = 0;
    const auto first = cluster.Get(key);
    Require(first.record.value == old, "first remote GET mismatch"); ++verified;
    const auto version = first.record.version;
    Require(cluster.Create(key, old) == KvStatus::Exists, "duplicate CREATE not rejected");
    Require(cluster.Get(key).record.value == old, "remote GET value mismatch"); ++verified;
    cluster.Replicate(0, 1, 3);
    bool replica_read = false;
    for (int i = 0; i < 4; ++i) {
        const auto value = cluster.Get(key); replica_read |= value.replica;
        Require(value.record.value == old, "replicated GET mismatch");
        ++verified;
    }
    Require(replica_read, "no GET reached remote replica");
    for (const auto& read : cluster.GetMany({key, key, key, key})) {
        Require(read.status == KvStatus::Ok && read.record.value == old, "parallel replicated GET mismatch"); ++verified;
    }
    Require(cluster.Update(key, updated, version) == KvStatus::Ok, "remote UPDATE failed");
    for (int i = 0; i < 4; ++i) { Require(cluster.Get(key).record.value == updated, "stale read after UPDATE"); ++verified; }
    KvMessage inspect; inspect.op = KvOp::GetReplica; inspect.bucket = 0; inspect.key = key; inspect.generation = 1;
    Require(peers[1]->Call(inspect).status == KvStatus::ReplicaUnavailable, "invalidated remote bytes still readable");
    for (const auto& read : cluster.GetMany({key, key})) {
        Require(!read.replica && read.record.value == updated, "stale parallel read after UPDATE"); ++verified;
    }
    Require(cluster.Update(key, old, version) == KvStatus::Conflict, "stale version accepted");
    cluster.Replicate(0, 1, 3);
    Require(cluster.Delete(key) == KvStatus::Ok && cluster.Get(key).status == KvStatus::NotFound, "remote DELETE failed");
    inspect.generation = 2;
    Require(peers[1]->Call(inspect).status == KvStatus::ReplicaUnavailable, "deleted entity retained as readable replica");
    Require(cluster.Create(key, updated) == KvStatus::Ok, "recreate failed");
    const auto recreated = cluster.Get(key);
    Require(recreated.record.version > version && recreated.record.value == updated, "ABA version reset"); ++verified;
    cluster.Replicate(0, 1, 2); cluster.AdvanceWindow(1);
    inspect.generation = 3;
    const auto live = peers[1]->Call(inspect);
    Require(live.status == KvStatus::Ok && live.records.size() == 1 && live.records[0].value == updated, "replica expired early"); ++verified;
    cluster.AdvanceWindow(2);
    Require(peers[1]->Call(inspect).status == KvStatus::ReplicaUnavailable, "replica did not physically expire");
    std::vector<std::uint8_t> binary(65536);
    for (std::size_t i = 0; i < binary.size(); ++i) binary[i] = static_cast<std::uint8_t>((i * 131U) & 255U);
    Require(cluster.Update(key, binary) == KvStatus::Ok && cluster.Get(key).record.value == binary, "binary/large value round trip"); ++verified;
    Require(cluster.Update(key + q.buckets, old) == KvStatus::NotFound, "missing UPDATE created an entity");
    std::cout << "verification_passed=1\n";
    return verified;
}
}

int main(int argc, char** argv) {
    try {
        const auto program_started = Clock::now();
        const auto q = Parse(argc, argv);
        if (q.mode == "server") { RunRdmaKvServer(static_cast<std::uint16_t>(q.port), q.node, q.nodes, q.buckets, 256U * 1024U * 1024U, q.bind_ip); return 0; }
        Require(q.mode == "verify" || q.mode == "replay", "unknown mode");
        const auto trace = q.mode == "replay" ? ReadTrace(q.trace) : std::vector<TraceOp>{};
        const auto forecasts = q.policy == "shared-forecast" ? ReadForecasts(q.forecast_file, q.buckets) : std::map<std::size_t, ForecastWindow>{};
        const auto plan = q.policy == "plan" ? ReadPlan(q.plan_file, q.buckets, q.nodes) : std::map<std::size_t, std::vector<std::pair<std::uint32_t, std::size_t>>>{};
        Require(q.policy != "plan" || q.plan_ttl >= 1, "plan TTL must be positive");
        std::filesystem::create_directories(q.output);
        std::ofstream rpc(q.output + "/rpc.csv"), operations(q.output + "/operations.csv"), events(q.output + "/events.csv");
        std::ofstream decisions(q.output + "/decisions.csv");
        Require(rpc && operations && events, "cannot open output files");
        rpc << std::fixed << std::setprecision(6);
        rpc << "node,sequence,operation,key,bucket,status,request_bytes,response_bytes,request_write_ms,rpc_ms,start_ms,finish_ms\n";
        operations << "index,window,operation,key,status,node,replica,version,value_checksum,elapsed_ms,backend_get,read_batch,shared_from_index\n" << std::fixed << std::setprecision(6);
        events << "window,bucket,target,copied_message_bytes,elapsed_ms\n" << std::fixed << std::setprecision(6);
        decisions << "window,applied,bucket,target,predicted_gets,confidence,estimated_benefit_ms,estimated_copy_ms,estimated_net_ms,prediction_ms\n" << std::fixed << std::setprecision(6);
        std::vector<std::unique_ptr<KvEndpoint>> endpoints;
        std::vector<NetworkEndpoint*> peers;
        std::mutex rpc_mutex;
        const auto connect_started = Clock::now();
        for (std::size_t node = 0; node < q.nodes; ++node) {
            auto endpoint = std::make_unique<NetworkEndpoint>(q, node, rpc, rpc_mutex, program_started);
            peers.push_back(endpoint.get()); endpoints.push_back(std::move(endpoint));
        }
        const auto setup_ms = Ms(connect_started);
        RemoteKvCluster cluster(q.buckets, std::move(endpoints));
        const auto batch_started = Clock::now();
        std::size_t app_ops = 0, copies = 0, verified = 0;
        std::size_t read_batches = 0, max_read_batch = 0;
        std::size_t logical_gets = 0, backend_gets = 0;
        double prediction_charge_ms = 0;
        if (q.mode == "verify") { verified = Verify(cluster, q, peers); copies = 3; }
        else {
            std::map<std::uint64_t, std::vector<std::uint8_t>> oracle;
            std::map<std::uint32_t, std::size_t> recent_gets;
            std::vector<double> offered_gets(q.buckets), offered_puts(q.buckets), node_reads(q.nodes), node_writes(q.nodes);
            std::vector<double> logical_bucket_gets(q.buckets);
            std::vector<std::vector<double>> bucket_node_reads(q.buckets, std::vector<double>(q.nodes));
            Require(q.policy == "plan" || (q.experiment_window >= 3 && q.experiment_bucket < q.buckets && q.experiment_target < q.nodes &&
                    q.experiment_bucket % q.nodes != q.experiment_target && std::isfinite(q.experiment_rate) &&
                    q.experiment_rate >= 0 && q.policy == "no-action"), "invalid paired experiment");
            std::ofstream timing(q.output + "/schedule.csv");
            Require(static_cast<bool>(timing), "cannot create timing log");
            timing << "index,window,count,due_ms,dispatch_ms,done_ms\n" << std::fixed << std::setprecision(6);
            bool active = false;
            Clock::time_point origin;
            std::size_t released = 0;
            double decision_due = 0;
            bool observed_window = false;
            for (std::size_t position = 0; position < trace.size(); ++position) {
                const auto& op = trace[position];
                if (op.op == "WINDOW" && op.window == q.experiment_window - 3) {
                    origin = Clock::now(); active = true;
                    std::cout << std::fixed << std::setprecision(6) << "schedule_origin_ms=" << Ms(program_started) << "\n";
                }
                const double due = q.experiment_rate > 0 ? released * 1000.0 / q.experiment_rate : 0;
                if (active && q.experiment_rate > 0 && op.window < q.experiment_window + 3) {
                    std::this_thread::sleep_until(origin + std::chrono::duration<double, std::milli>(due));
                }
                const auto started = Clock::now();
                const double dispatch = active ? Ms(origin) : 0;
                auto stamp = [&](std::size_t count, double done) {
                    if (active) {
                        timing << op.index << ',' << op.window << ',' << count << ',' << due << ',' << dispatch << ',' << done << '\n';
                        released += count;
                    }
                };
                if (op.op == "GET" && q.read_batch_size > 1) {
                    std::vector<std::uint64_t> keys;
                    for (auto i = position; i < trace.size() && keys.size() < q.read_batch_size &&
                         trace[i].op == "GET" && trace[i].window == op.window; ++i) keys.push_back(trace[i].key);
                    const auto reads = cluster.GetMany(keys, q.coalesce_reads);
                    const auto batch_elapsed = Ms(started);
                    stamp(keys.size(), active ? Ms(origin) : 0);
                    std::map<std::uint64_t, std::size_t> representatives;
                    ++read_batches; max_read_batch = std::max(max_read_batch, keys.size());
                    for (std::size_t i = 0; i < keys.size(); ++i) {
                        const auto& source = trace[position + i]; const auto& value = reads[i];
                        const auto found = oracle.find(source.key);
                        const auto expected = found == oracle.end() ? KvStatus::NotFound : KvStatus::Ok;
                        Require(value.status == expected, "batched GET returned wrong status at row " + std::to_string(source.index));
                        std::uint32_t checksum = 0;
                        if (value.status == KvStatus::Ok) {
                            Require(value.record.value == found->second, "batched GET differs from byte-exact oracle");
                            checksum = KvChecksum(value.record.value); ++verified;
                        }
                        ++app_ops; ++recent_gets[static_cast<std::uint32_t>(source.key % q.buckets)];
                        ++logical_gets; backend_gets += value.backend_read;
                        ++logical_bucket_gets[source.key % q.buckets];
                        if (!q.physical_load || value.backend_read) {
                            ++offered_gets[source.key % q.buckets]; ++node_reads[value.node];
                            ++bucket_node_reads[source.key % q.buckets][value.node];
                        }
                        const auto representative = representatives.emplace(source.key, source.index).first->second;
                        operations << source.index << ',' << source.window << ",GET," << source.key << ','
                                   << static_cast<unsigned>(value.status) << ',' << value.node << ',' << value.replica
                                   << ',' << value.record.version << ',' << checksum << ',' << batch_elapsed << ','
                                   << value.backend_read << ',' << op.index << ','
                                   << (q.coalesce_reads ? representative : source.index) << '\n';
                    }
                    position += keys.size() - 1;
                    continue;
                }
                KvStatus status = KvStatus::Ok;
                std::size_t node = (op.key % q.buckets) % q.nodes;
                bool replica = false; std::uint64_t version = 0; std::uint32_t checksum = 0;
                if (op.op == "WINDOW") {
                    cluster.AdvanceWindow(op.window);
                    if (op.window == q.experiment_window) {
                        decision_due = due;
                        if (q.experiment_copy) {
                            const auto began = Clock::now();
                            const auto bytes = cluster.Replicate(q.experiment_bucket, q.experiment_target, 3);
                            events << op.window << ',' << q.experiment_bucket << ',' << q.experiment_target << ',' << bytes << ',' << Ms(began) << '\n';
                            ++copies;
                        }
                    }
                    if (q.policy == "plan") {
                        const auto planned = plan.find(op.window);
                        if (planned != plan.end()) {
                            for (const auto& copy : planned->second) {
                                const auto copy_started = Clock::now();
                                const auto bytes = cluster.Replicate(copy.first, copy.second, q.plan_ttl);
                                events << op.window << ',' << copy.first << ',' << copy.second << ',' << bytes << ',' << Ms(copy_started) << '\n';
                                ++copies;
                            }
                        }
                    }
                    const bool reactive = q.policy == "reactive-matched" && op.window >= q.first_decision
                        && op.window <= q.last_decision && observed_window;
                    if (reactive || (q.policy == "shared-forecast" && forecasts.count(op.window))) {
                        Require(observed_window, "forecast cannot precede observed history");
                        ForecastWindow forecast;
                        if (reactive) {
                            for (std::size_t b = 0; b < q.buckets; ++b) {
                                if (logical_bucket_gets[b] >= q.rule.threshold)
                                    forecast.predictions.push_back({b, logical_bucket_gets[b], 1.0});
                            }
                            std::stable_sort(forecast.predictions.begin(), forecast.predictions.end(),
                                [](const SharedForecast& a, const SharedForecast& b) { return a.gets > b.gets; });
                            if (forecast.predictions.size() > 2) forecast.predictions.resize(2);
                        } else {
                            forecast = forecasts.at(op.window);
                        }
                        auto& predictions = forecast.predictions;
                        if (q.physical_load) {
                            for (auto& prediction : predictions) {
                                const auto count = logical_bucket_gets[prediction.bucket];
                                prediction.gets *= count > 0 ? offered_gets[prediction.bucket] / count : 0;
                            }
                        }
                        std::vector<bool> replicated(q.buckets);
                        for (std::size_t bucket = 0; bucket < q.buckets; ++bucket) replicated[bucket] = cluster.HasReplica(static_cast<std::uint32_t>(bucket));
                        const auto projected_reads = q.route_aware_load
                            ? ReprojectReadLoads(offered_gets, bucket_node_reads, replicated, q.nodes) : node_reads;
                        const auto decision = ChooseSharedCopy(q.rule, predictions, offered_gets, offered_puts, projected_reads, node_writes, replicated, reactive);
                        prediction_charge_ms += forecast.prediction_ms;
                        if (decision.apply) {
                            const auto copy_started = Clock::now();
                            const auto bytes = cluster.Replicate(static_cast<std::uint32_t>(decision.bucket), decision.target, q.rule.horizon);
                            events << op.window << ',' << decision.bucket << ',' << decision.target << ',' << bytes << ',' << Ms(copy_started) << '\n';
                            ++copies;
                        }
                        decisions << op.window << ',' << decision.apply << ',' << decision.bucket << ',' << decision.target << ','
                                  << decision.predicted_gets << ',' << decision.confidence << ',' << decision.benefit_ms << ','
                                  << decision.copy_ms << ',' << decision.net_ms << ',' << forecast.prediction_ms << '\n';
                    }
                    if (q.policy == "reactive-copy" && !recent_gets.empty()) {
                        const auto hottest = std::max_element(recent_gets.begin(), recent_gets.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
                        if (hottest->second >= q.threshold) {
                            const auto target = (hottest->first % q.nodes + 1) % q.nodes;
                            const auto copy_started = Clock::now();
                            const auto bytes = cluster.Replicate(hottest->first, target, 2);
                            events << op.window << ',' << hottest->first << ',' << target << ',' << bytes << ',' << Ms(copy_started) << '\n';
                            ++copies;
                        }
                    }
                    recent_gets.clear();
                    std::fill(offered_gets.begin(), offered_gets.end(), 0); std::fill(offered_puts.begin(), offered_puts.end(), 0);
                    std::fill(logical_bucket_gets.begin(), logical_bucket_gets.end(), 0);
                    std::fill(node_reads.begin(), node_reads.end(), 0); std::fill(node_writes.begin(), node_writes.end(), 0);
                    for (auto& counts : bucket_node_reads) std::fill(counts.begin(), counts.end(), 0);
                    observed_window = true;
                } else {
                    ++app_ops;
                    const auto found = oracle.find(op.key);
                    const auto exists = found != oracle.end();
                    KvStatus expected = exists ? KvStatus::Ok : KvStatus::NotFound;
                    if (op.op == "CREATE") {
                        expected = exists ? KvStatus::Exists : KvStatus::Ok;
                        status = cluster.Create(op.key, op.value);
                        if (status == KvStatus::Ok) oracle[op.key] = op.value;
                    } else if (op.op == "UPDATE") {
                        status = cluster.Update(op.key, op.value);
                        if (status == KvStatus::Ok) oracle[op.key] = op.value;
                    } else if (op.op == "DELETE") {
                        status = cluster.Delete(op.key);
                        if (status == KvStatus::Ok) oracle.erase(op.key);
                    } else {
                        const auto result = cluster.Get(op.key);
                        status = result.status; node = result.node; replica = result.replica; version = result.record.version;
                        if (status == KvStatus::Ok) {
                            Require(exists && result.record.value == found->second, "GET differs from byte-exact oracle");
                            checksum = KvChecksum(result.record.value); ++verified;
                        }
                        ++recent_gets[static_cast<std::uint32_t>(op.key % q.buckets)];
                        ++logical_gets; ++backend_gets;
                    }
                    Require(status == expected, "CRUD returned wrong status at input row " + std::to_string(op.index));
                    if (observed_window) {
                        if (op.op == "GET") {
                            ++logical_bucket_gets[op.key % q.buckets];
                            ++offered_gets[op.key % q.buckets]; ++node_reads[node];
                            ++bucket_node_reads[op.key % q.buckets][node];
                        }
                        else { ++offered_puts[op.key % q.buckets]; ++node_writes[node]; }
                    }
                }
                stamp(op.op == "WINDOW" ? 0 : 1, active ? Ms(origin) : 0);
                if (op.op == "WINDOW" && op.window == q.experiment_window + 3) {
                    std::cout << "scheduled_count=" << released << "\nscheduled_span_ms=" << Ms(origin)
                              << "\ndecision_due_ms=" << decision_due << "\n";
                }
                operations << op.index << ',' << op.window << ',' << op.op << ',' << op.key << ',' << static_cast<unsigned>(status)
                           << ',' << node << ',' << replica << ',' << version << ',' << checksum << ',' << Ms(started)
                           << ',' << (op.op == "GET") << ',' << op.index << ',' << op.index << '\n';
            }
        }
        const auto batch_ms = Ms(batch_started);
        std::size_t calls = 0, sent = 0, received = 0, installs = 0, drops = 0, replica_gets = 0;
        for (const auto* peer : peers) { calls += peer->calls; sent += peer->sent; received += peer->received; installs += peer->installs; drops += peer->drops; replica_gets += peer->replica_gets; }
        std::cout << std::fixed << std::setprecision(6) << "mode=" << q.mode << "\npolicy=" << (q.mode == "verify" ? "verification" : q.policy) << "\nsetup_ms=" << setup_ms
                  << "\nbatch_elapsed_ms=" << batch_ms << "\nprogram_elapsed_ms=" << Ms(program_started)
                  << "\napplication_operations=" << app_ops << "\nverified_gets=" << verified << "\ncopies=" << copies
                  << "\nrpc_calls=" << calls << "\nrequest_bytes=" << sent << "\nresponse_bytes=" << received
                  << "\nreplica_installs=" << installs << "\nreplica_drops=" << drops << "\nreplica_gets=" << replica_gets
                  << "\nread_batch_size=" << q.read_batch_size << "\nparallel_read_batches=" << read_batches
                  << "\nmax_read_batch=" << max_read_batch
                  << "\nlogical_gets=" << logical_gets << "\nbackend_gets=" << backend_gets
                  << "\ncoalesced_gets=" << logical_gets - backend_gets
                  << "\nprediction_charge_ms=" << prediction_charge_ms
                  << "\naccounted_total_ms=" << batch_ms + prediction_charge_ms
                  << "\nfailures=0\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << "remote_kv_error=" << error.what() << '\n'; return 1; }
}
