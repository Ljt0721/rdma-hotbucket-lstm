#include "hotbucket/remote_kv.hpp"
#include "hotbucket/shared_forecast_rule.hpp"

#include <cstdlib>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

using namespace hotbucket;
namespace {
void Require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
std::vector<std::uint8_t> Bytes(const std::string& text) { return {text.begin(), text.end()}; }
KvMessage Request(KvOp op, std::uint64_t key = 4) {
    KvMessage q; q.op = op; q.key = key; q.bucket = static_cast<std::uint32_t>(key % 4); return q;
}
struct Endpoint : KvEndpoint {
    std::shared_ptr<KvMemoryStore> store;
    std::shared_ptr<bool> fail_drop;
    std::shared_ptr<std::atomic<std::size_t>> gets;
    Endpoint(std::shared_ptr<KvMemoryStore> s, std::shared_ptr<bool> f, std::shared_ptr<std::atomic<std::size_t>> g)
        : store(std::move(s)), fail_drop(std::move(f)), gets(std::move(g)) {}
    KvMessage Call(const KvMessage& q) override {
        if (q.op == KvOp::GetPrimary || q.op == KvOp::GetReplica) ++*gets;
        if (*fail_drop && q.op == KvOp::DropReplica) throw std::runtime_error("injected disconnection");
        return store->Execute(DecodeKvMessage(EncodeKvMessage(q)));
    }
};
struct Fixture {
    std::shared_ptr<KvMemoryStore> primary = std::make_shared<KvMemoryStore>(0, 2, 4);
    std::shared_ptr<KvMemoryStore> replica = std::make_shared<KvMemoryStore>(1, 2, 4);
    std::shared_ptr<bool> fail_drop = std::make_shared<bool>(false);
    std::shared_ptr<std::atomic<std::size_t>> gets = std::make_shared<std::atomic<std::size_t>>(0);
    std::unique_ptr<RemoteKvCluster> client;
    Fixture() {
        std::vector<std::unique_ptr<KvEndpoint>> peers;
        peers.push_back(std::make_unique<Endpoint>(primary, fail_drop, gets));
        peers.push_back(std::make_unique<Endpoint>(replica, fail_drop, gets));
        client = std::make_unique<RemoteKvCluster>(4, std::move(peers));
    }
};
void TestCodec() {
    auto q = Request(KvOp::Create); q.records.push_back({4, 17, Bytes("tank-state")});
    const auto encoded = EncodeKvMessage(q);
    auto decoded = DecodeKvMessage(encoded);
    Require(decoded.records.size() == 1 && decoded.records[0].value == Bytes("tank-state"), "KV codec round trip");
    for (std::size_t n = 0; n < encoded.size(); ++n) {
        bool rejected = false;
        try { DecodeKvMessage({encoded.begin(), encoded.begin() + static_cast<std::ptrdiff_t>(n)}); }
        catch (const std::invalid_argument&) { rejected = true; }
        Require(rejected, "all truncated KV frames must fail");
    }
    auto trailing = encoded; trailing.push_back(1);
    bool rejected = false;
    try { DecodeKvMessage(trailing); } catch (const std::invalid_argument&) { rejected = true; }
    Require(rejected, "trailing data must fail");
    auto changed = encoded; changed[0] ^= 1;
    Require(KvChecksum(changed) != KvChecksum(encoded), "changed payload checksum");
    q.records[0].value.resize(kKvMaxMessageBytes);
    rejected = false;
    try { EncodeKvMessage(q); } catch (const std::length_error&) { rejected = true; }
    Require(rejected, "oversized messages must fail before transport");
}
void TestCrudAndCoherence() {
    Fixture f;
    Require(f.client->Create(4, Bytes("old")) == KvStatus::Ok, "create primary");
    Require(f.client->Create(4, Bytes("duplicate")) == KvStatus::Exists, "duplicate create");
    const auto first_version = f.client->Get(4).record.version;
    f.client->Replicate(0, 1, 3);
    bool replica_read = false;
    for (int i = 0; i < 4; ++i) {
        const auto read = f.client->Get(4);
        replica_read |= read.replica;
        Require(read.record.value == Bytes("old"), "snapshot must contain actual bytes");
    }
    Require(replica_read && f.replica->replica_count() == 1, "GET must reach replica");
    for (int i = 0; i < 4; ++i) Require(f.client->Get(8).status == KvStatus::NotFound,
                                       "missing key in a valid replica is a normal miss");
    Require(f.client->Update(4, Bytes("new"), first_version) == KvStatus::Ok, "versioned update");
    Require(f.replica->replica_count() == 0 && f.replica->used_bytes() == 0, "write must physically invalidate replica");
    for (int i = 0; i < 4; ++i) {
        const auto read = f.client->Get(4);
        Require(!read.replica && read.record.value == Bytes("new"), "read-after-write must not return old replica");
    }
    Require(f.client->Update(4, Bytes("bad"), first_version) == KvStatus::Conflict, "stale expected version");
    f.client->Replicate(0, 1, 3);
    Require(f.client->Delete(4) == KvStatus::Ok, "delete");
    Require(f.client->Get(4).status == KvStatus::NotFound && f.replica->replica_count() == 0, "delete must clear replica");
    Require(f.client->Create(4, Bytes("reborn")) == KvStatus::Ok, "recreate");
    Require(f.client->Get(4).record.version > first_version, "recreation must not reset versions");
    Require(f.client->Delete(4, first_version) == KvStatus::Conflict, "ABA must not match old version");
    Require(f.client->Update(8, Bytes("missing")) == KvStatus::NotFound, "missing UPDATE cannot create key");
}
void TestExpiryAndRejectedSnapshot() {
    Fixture f;
    f.client->Create(4, Bytes("payload"));
    f.client->Replicate(0, 1, 2);
    f.client->AdvanceWindow(1);
    Require(f.replica->replica_count() == 1, "replica alive before TTL");
    auto stale = Request(KvOp::GetReplica); stale.generation = 999;
    Require(f.replica->Execute(stale).status == KvStatus::Conflict, "wrong replica generation");
    f.client->AdvanceWindow(2);
    Require(f.replica->replica_count() == 0 && f.replica->used_bytes() == 0, "physical expiry at TTL boundary");
    stale.generation = 1;
    Require(f.replica->Execute(stale).status == KvStatus::ReplicaUnavailable, "expired replica cannot serve GET");
    auto invalid = Request(KvOp::InstallReplica); invalid.generation = 1; invalid.expires_after = 10;
    invalid.records.push_back({4, 1, Bytes("stale")});
    Require(f.replica->Execute(invalid).status == KvStatus::Conflict, "expired generation cannot be reinstalled");
    invalid.generation = 2; invalid.records.push_back(invalid.records.front());
    Require(f.replica->Execute(invalid).status == KvStatus::Invalid && f.replica->used_bytes() == 0,
            "duplicate snapshot keys must be rejected atomically");
    f.client->Replicate(0, 1, 2);
    Require(f.replica->replica_count() == 1, "new generation can install after expiry");
}
void TestFailClosedAndCapacity() {
    Fixture f;
    f.client->Create(4, Bytes("old")); f.client->Replicate(0, 1, 3); *f.fail_drop = true;
    bool rejected = false;
    try { f.client->Update(4, Bytes("new")); } catch (const std::runtime_error&) { rejected = true; }
    Require(rejected && !f.client->healthy(), "invalidation failure must poison coordinator");
    Require(f.primary->Execute(Request(KvOp::GetPrimary)).records[0].value == Bytes("old"), "failed invalidation must precede primary mutation");
    rejected = false;
    try { f.client->Get(4); } catch (const std::runtime_error&) { rejected = true; }
    Require(rejected, "poisoned coordinator must refuse later reads");
    KvMemoryStore small(0, 2, 4, 3);
    auto create = Request(KvOp::Create); create.records.push_back({4, 0, Bytes("old")});
    Require(small.Execute(create).status == KvStatus::Ok, "bounded store create");
    auto update = create; update.op = KvOp::Update; update.records[0].value = Bytes("too-long");
    Require(small.Execute(update).status == KvStatus::TooLarge && small.used_bytes() == 3, "oversized UPDATE must be atomic");
}
struct ReadProbe {
    std::mutex mutex;
    std::condition_variable ready;
    std::size_t arrived{};
    std::atomic<int> active{0};
    bool enabled = false, fail_first = false;
};
struct ConcurrentEndpoint : KvEndpoint {
    KvMemoryStore store;
    std::shared_ptr<ReadProbe> probe;
    std::atomic<int> active{0};
    ConcurrentEndpoint(std::size_t node, std::shared_ptr<ReadProbe> p) : store(node, 2, 4), probe(std::move(p)) {}
    KvMessage Call(const KvMessage& q) override {
        Require(active.fetch_add(1) == 0, "persistent session was called concurrently");
        struct Exit { std::atomic<int>& n; ~Exit() { --n; } } exit{active};
        if (probe->enabled && (q.op == KvOp::GetPrimary || q.op == KvOp::GetReplica)) {
            ++probe->active;
            Exit shared_exit{probe->active};
            std::unique_lock<std::mutex> lock(probe->mutex);
            ++probe->arrived; probe->ready.notify_all();
            Require(probe->ready.wait_for(lock, std::chrono::seconds(3), [&] { return probe->arrived >= 2; }),
                    "different nodes did not overlap");
            if (probe->fail_first && q.key == 4) throw std::runtime_error("injected parallel read failure");
        }
        return store.Execute(q);
    }
};
void TestParallelReadsAndFailureBarrier() {
    const auto probe = std::make_shared<ReadProbe>();
    std::vector<std::unique_ptr<KvEndpoint>> peers;
    peers.push_back(std::make_unique<ConcurrentEndpoint>(0, probe));
    peers.push_back(std::make_unique<ConcurrentEndpoint>(1, probe));
    RemoteKvCluster cluster(4, std::move(peers));
    Require(cluster.Create(4, Bytes("tank")) == KvStatus::Ok && cluster.Create(1, Bytes("drone")) == KvStatus::Ok,
            "parallel fixture CREATE");
    probe->enabled = true;
    const auto values = cluster.GetMany({4, 1, 4, 1, 8});
    Require(values.size() == 5 && values[0].record.value == Bytes("tank") && values[1].record.value == Bytes("drone") &&
            values[2].record.key == 4 && values[3].record.key == 1 && values[4].status == KvStatus::NotFound,
            "parallel reads must retain input order, duplicate keys and misses");
    Require(probe->arrived == 5 && probe->active == 0, "all parallel workers must finish");
    Require(cluster.GetMany({}).empty(), "empty read batch");
    probe->enabled = false;
    cluster.Replicate(0, 1, 3);
    const auto replicas = cluster.GetMany({4, 4, 4, 4});
    std::size_t replica_reads = 0;
    for (const auto& read : replicas) { Require(read.record.value == Bytes("tank"), "parallel replica bytes"); replica_reads += read.replica; }
    Require(replica_reads == 2, "parallel round-robin must preserve read splitting");
    Require(cluster.Update(4, Bytes("updated")) == KvStatus::Ok, "write after completed read batch");
    for (const auto& read : cluster.GetMany({4, 4, 4})) {
        Require(!read.replica && read.record.value == Bytes("updated"), "post-write batch cannot read stale replica");
    }
    Require(cluster.Delete(4) == KvStatus::Ok, "delete after parallel reads");
    for (const auto& read : cluster.GetMany({4, 4})) Require(read.status == KvStatus::NotFound, "post-delete parallel miss");
    probe->arrived = 0; probe->enabled = true; probe->fail_first = true;
    bool failed = false;
    try { cluster.GetMany({4, 1}); } catch (const std::runtime_error&) { failed = true; }
    Require(failed && !cluster.healthy() && probe->active == 0, "failed batch must join all workers and poison coordinator");
    failed = false;
    try { cluster.GetMany({1}); } catch (const std::runtime_error&) { failed = true; }
    Require(failed, "poisoned parallel client must refuse reads");
}
struct InvalidGetEndpoint : KvEndpoint {
    KvMessage response;
    explicit InvalidGetEndpoint(KvMessage value) : response(std::move(value)) {}
    KvMessage Call(const KvMessage&) override { return response; }
};
void TestParallelResponseValidation() {
    for (int mode = 0; mode < 3; ++mode) {
        KvMessage response;
        if (mode == 1) response.records.push_back({999, 1, Bytes("wrong key")});
        if (mode == 2) { response.status = KvStatus::NotFound; response.records.push_back({4, 1, Bytes("unexpected")}); }
        std::vector<std::unique_ptr<KvEndpoint>> peers;
        peers.push_back(std::make_unique<InvalidGetEndpoint>(response));
        RemoteKvCluster cluster(4, std::move(peers));
        bool failed = false;
        try { cluster.GetMany({4}); } catch (const std::runtime_error&) { failed = true; }
        Require(failed && !cluster.healthy(), "malformed parallel result must poison coordinator");
    }
}
void TestCoalescedReads() {
    Fixture f;
    f.client->Create(4, Bytes("old")); f.client->Create(1, Bytes("drone"));
    const auto check = [&](const std::vector<std::uint64_t>& keys, std::size_t count) {
        const auto before = f.gets->load();
        const auto rows = f.client->GetMany(keys, true);
        std::size_t physical = 0;
        for (const auto& row : rows) physical += row.backend_read;
        Require(rows.size() == keys.size() && physical == count && *f.gets - before == count,
                "coalescing must perform exactly one backend GET per unique key");
        return rows;
    };
    const auto rows = check({4, 1, 4, 8, 8, 1}, 3);
    Require(rows[0].backend_read && rows[1].backend_read && !rows[2].backend_read &&
            rows[3].backend_read && !rows[4].backend_read && !rows[5].backend_read,
            "first occurrences alone must be marked as backend reads");
    Require(rows[2].record.value == Bytes("old") && rows[4].status == KvStatus::NotFound &&
            rows[5].record.value == Bytes("drone"), "shared values and misses preserve input order");
    check({4, 1, 8}, 3); check({}, 0);
    f.client->Replicate(0, 1, 3);
    bool used_replica = false;
    for (int i = 0; i < 4; ++i) {
        const auto reads = check({4, 4, 4}, 1);
        used_replica |= reads[0].replica;
        Require(reads[0].replica == reads[2].replica && reads[0].record.version == reads[2].record.version,
                "duplicate reads must share the actual route and version");
    }
    Require(used_replica, "coalescing must retain replica routing across batches");
    f.client->Update(4, Bytes("updated"));
    const auto updated = check({4, 4}, 1);
    Require(!updated[1].replica && updated[1].record.value == Bytes("updated"), "no shared old value after update");
    f.client->Delete(4);
    Require(check({4, 4}, 1)[1].status == KvStatus::NotFound, "no shared old value after delete");
    f.client->Create(4, Bytes("reborn"));
    Require(check({4, 4}, 1)[1].record.value == Bytes("reborn"), "no cached miss after recreate");
    f.client->Replicate(0, 1, 3); *f.fail_drop = true;
    try { f.client->Update(4, Bytes("bad")); } catch (const std::runtime_error&) {}
    bool rejected = false;
    try { f.client->GetMany({4, 4}, true); } catch (const std::runtime_error&) { rejected = true; }
    Require(rejected, "coalescing cannot bypass a poisoned client");
}
void TestSharedForecastRule() {
    SharedRuleConfig config; config.nodes = 2; config.read_ms = 1; config.write_ms = 1; config.copy_ms = 5;
    const std::vector<double> gets{40, 0}, puts{0, 0}, reads{40, 0}, writes{0, 0};
    const std::vector<bool> none{false, false};
    const auto chosen = ChooseSharedCopy(config, {{0, 40, 1}}, gets, puts, reads, writes, none);
    Require(chosen.apply && chosen.target == 1 && chosen.net_ms == 55, "shared rule fixed critical-path benefit");
    Require(!ChooseSharedCopy(config, {{0, 40, .49}}, gets, puts, reads, writes, none).apply, "shared confidence gate");
    Require(!ChooseSharedCopy(config, {{0, 19, 1}}, gets, puts, reads, writes, none).apply, "shared severe-demand gate");
    config.forecast_min_gets = 0;
    Require(ChooseSharedCopy(config, {{0, 19, 1}}, gets, puts, reads, writes, none).apply, "positive payoff may justify below-severe future demand");
    Require(!ChooseSharedCopy(config, {{0, 0, 1}}, gets, puts, reads, writes, none).apply, "zero forecast cannot repay copying");
    config.forecast_min_gets = -1;
    Require(!ChooseSharedCopy(config, {{0, 40, 1}}, gets, {1, 0}, reads, writes, none).apply, "shared write exclusion");
    Require(!ChooseSharedCopy(config, {{0, 40, 1}}, gets, puts, reads, writes, {true, false}).apply, "shared replica limit");
    Require(!ChooseSharedCopy(config, {{0, 40, 1}}, gets, puts, {40, 100}, writes, none).apply, "copy cannot move bottleneck to busy target");
    config.copy_ms = 1000;
    Require(!ChooseSharedCopy(config, {{0, 40, 1}}, gets, puts, reads, writes, none).apply, "shared cost gate");
    const auto reactive = ChooseSharedCopy(config, {{0, 40, 1}}, gets, puts, reads, writes, none, true);
    Require(reactive.apply && reactive.target == 1 && reactive.net_ms < 0, "reactive ignores the payback gate");
    Require(!ChooseSharedCopy(config, {{0, 40, 1}}, gets, {1, 0}, reads, writes, none, true).apply,
            "reactive respects write exclusion");

}
void TestReadLoadProjection() {
    SharedRuleConfig config; config.nodes = 2; config.copy_ms = 5;
    const std::vector<double> gets{50, 6}, puts(2), writes(2);
    const std::vector<std::vector<double>> bucket_node_reads{{25, 25}, {3, 3}};
    const std::vector<bool> live{false, true};
    const auto projected = ReprojectReadLoads(gets, bucket_node_reads, live, config.nodes);
    Require(projected == std::vector<double>{53, 3}, "expired reads return home, live reads keep their split");
    const std::vector<SharedForecast> forecasts{{0, 26, 1}};
    Require(!ChooseSharedCopy(config, forecasts, gets, puts, {28, 28}, writes, live).apply,
            "legacy phantom load blocks the copy");
    const auto chosen = ChooseSharedCopy(config, forecasts, gets, puts, projected, writes, live);
    Require(chosen.apply && chosen.bucket == 0 && chosen.target == 1 && chosen.net_ms == 34,
            "projected load restores positive copy payoff");

    const auto rejects = [](const std::vector<double>& offered, const std::vector<std::vector<double>>& routed,
                            const std::vector<bool>& replicated, std::size_t nodes) {
        try { ReprojectReadLoads(offered, routed, replicated, nodes); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("malformed read projection must be rejected");
    };
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();
    const auto max = std::numeric_limits<double>::max();
    rejects(gets, bucket_node_reads, live, 0);
    rejects(gets, {{25, 25}}, live, 2);
    rejects(gets, bucket_node_reads, {false}, 2);
    rejects(gets, {{50}, {3, 3}}, live, 2);
    rejects({-1}, {{0, 0}}, {false}, 2);
    rejects({inf}, {{0, 0}}, {true}, 2);
    rejects({50}, {{51, -1}}, {false}, 2);
    rejects({50}, {{50, nan}}, {true}, 2);
    rejects({49}, {{25, 25}}, {false}, 2);
    rejects({max, max}, {{max}, {max}}, {true, true}, 1);
}
}
int main() {
    try {
        TestCodec(); TestCrudAndCoherence(); TestExpiryAndRejectedSnapshot(); TestFailClosedAndCapacity();
        TestParallelReadsAndFailureBarrier();
        TestParallelResponseValidation();
        TestCoalescedReads();
        TestSharedForecastRule();
        TestReadLoadProjection();
        std::cout << "remote KV core tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return EXIT_FAILURE; }
}
