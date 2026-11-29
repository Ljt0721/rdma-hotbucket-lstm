#include "hotbucket/remote_kv.hpp"

#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

namespace hotbucket {
namespace {
constexpr std::uint32_t kMagic = 0x48424b56U;
constexpr std::size_t kHeaderBytes = 56;

void Append(std::vector<std::uint8_t>& out, std::uint64_t value, std::size_t bytes) {
    for (std::size_t n = bytes; n > 0; --n) {
        out.push_back(static_cast<std::uint8_t>(value >> ((n - 1) * 8)));
    }
}
struct Reader {
    const std::vector<std::uint8_t>& bytes;
    std::size_t offset{};
    std::uint64_t Read(std::size_t n) {
        if (n > bytes.size() - offset) throw std::invalid_argument("truncated KV message");
        std::uint64_t result = 0;
        for (std::size_t i = 0; i < n; ++i) result = (result << 8) | bytes[offset++];
        return result;
    }
};
bool Valid(KvOp op) {
    return op >= KvOp::Create && op <= KvOp::AdvanceWindow;
}
}

std::uint32_t KvChecksum(const std::vector<std::uint8_t>& bytes) {
    std::uint32_t value = 2166136261U;
    for (auto byte : bytes) { value ^= byte; value *= 16777619U; }
    return value;
}

std::vector<std::uint8_t> EncodeKvMessage(const KvMessage& m) {
    if (!Valid(m.op) || m.status > KvStatus::ReplicaUnavailable || m.records.size() > 100000) {
        throw std::invalid_argument("invalid KV message header");
    }
    std::size_t length = kHeaderBytes;
    for (const auto& record : m.records) {
        if (record.value.size() > kKvMaxMessageBytes - 24 ||
            length > kKvMaxMessageBytes - 24 - record.value.size()) {
            throw std::length_error("KV message exceeds wire capacity");
        }
        length += 24 + record.value.size();
    }
    std::vector<std::uint8_t> out;
    out.reserve(length);
    Append(out, kMagic, 4); Append(out, 1, 2); Append(out, static_cast<std::uint16_t>(m.op), 2);
    Append(out, static_cast<std::uint32_t>(m.status), 4); Append(out, m.bucket, 4);
    Append(out, m.key, 8); Append(out, m.generation, 8); Append(out, m.expires_after, 8);
    Append(out, m.window, 8); Append(out, m.records.size(), 4); Append(out, 0, 4);
    for (const auto& record : m.records) {
        Append(out, record.key, 8); Append(out, record.version, 8);
        Append(out, record.value.size(), 4); Append(out, 0, 4);
        out.insert(out.end(), record.value.begin(), record.value.end());
    }
    return out;
}

KvMessage DecodeKvMessage(const std::vector<std::uint8_t>& bytes) {
    if (bytes.size() < kHeaderBytes || bytes.size() > kKvMaxMessageBytes) {
        throw std::invalid_argument("invalid KV message length");
    }
    Reader in{bytes};
    if (in.Read(4) != kMagic || in.Read(2) != 1) throw std::invalid_argument("invalid KV protocol");
    KvMessage m;
    m.op = static_cast<KvOp>(in.Read(2)); m.status = static_cast<KvStatus>(in.Read(4));
    m.bucket = static_cast<std::uint32_t>(in.Read(4)); m.key = in.Read(8);
    m.generation = in.Read(8); m.expires_after = in.Read(8); m.window = in.Read(8);
    const auto count = in.Read(4);
    if (in.Read(4) != 0 || !Valid(m.op) || m.status > KvStatus::ReplicaUnavailable || count > 100000 ||
        count > (bytes.size() - kHeaderBytes) / 24) throw std::invalid_argument("invalid KV fields");
    m.records.reserve(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < count; ++i) {
        KvRecord record;
        record.key = in.Read(8); record.version = in.Read(8);
        const auto length = in.Read(4);
        if (in.Read(4) != 0 || length > bytes.size() - in.offset) throw std::invalid_argument("invalid KV record length");
        record.value.assign(bytes.begin() + static_cast<std::ptrdiff_t>(in.offset),
                            bytes.begin() + static_cast<std::ptrdiff_t>(in.offset + length));
        in.offset += static_cast<std::size_t>(length);
        m.records.push_back(std::move(record));
    }
    if (in.offset != bytes.size()) throw std::invalid_argument("trailing KV bytes");
    return m;
}

KvMemoryStore::KvMemoryStore(std::size_t node, std::size_t nodes, std::size_t buckets,
                             std::size_t capacity_bytes)
    : node_(node), nodes_(nodes), buckets_(buckets), capacity_bytes_(capacity_bytes) {
    if (!nodes || node >= nodes || !buckets || buckets > std::numeric_limits<std::uint32_t>::max() || !capacity_bytes) {
        throw std::invalid_argument("invalid KV store dimensions");
    }
}

KvMessage KvMemoryStore::Execute(const KvMessage& q) {
    KvMessage out = q;
    out.records.clear();
    const auto fail = [&](KvStatus status) { out.status = status; return out; };
    if (!Valid(q.op) || q.status != KvStatus::Ok || q.bucket >= buckets_) return fail(KvStatus::Invalid);
    if (q.op == KvOp::AdvanceWindow) {
        if (q.window < window_ || !q.records.empty()) return fail(KvStatus::Invalid);
        window_ = q.window;
        for (auto it = replicas_.begin(); it != replicas_.end();) {
            if (it->second.expires_after <= window_) {
                used_bytes_ -= it->second.bytes;
                it = replicas_.erase(it);
            } else ++it;
        }
        return out;
    }
    const bool replica_op = q.op == KvOp::InstallReplica || q.op == KvOp::GetReplica || q.op == KvOp::DropReplica;
    if ((q.bucket % nodes_ == node_) == replica_op) return fail(KvStatus::Invalid);
    if (q.op == KvOp::InstallReplica) {
        if (q.generation == 0 || q.generation <= replica_generation_floor_[q.bucket] ||
            q.expires_after <= window_ || q.records.empty()) return fail(KvStatus::Conflict);
        Replica candidate{q.generation, q.expires_after, {}, 0};
        for (const auto& record : q.records) {
            if (record.key % buckets_ != q.bucket || !record.version ||
                record.value.size() > capacity_bytes_ - candidate.bytes ||
                !candidate.records.emplace(record.key, record).second) return fail(KvStatus::Invalid);
            candidate.bytes += record.value.size();
        }
        const auto existing = replicas_.find(q.bucket);
        const auto old = existing == replicas_.end() ? 0 : existing->second.bytes;
        if (candidate.bytes > capacity_bytes_ - (used_bytes_ - old)) return fail(KvStatus::TooLarge);
        used_bytes_ = used_bytes_ - old + candidate.bytes;
        replicas_[q.bucket] = std::move(candidate);
        replica_generation_floor_[q.bucket] = q.generation;
        return out;
    }
    if (!q.records.empty() && q.op != KvOp::Create && q.op != KvOp::Update) return fail(KvStatus::Invalid);
    if (q.op == KvOp::DropReplica) {
        auto found = replicas_.find(q.bucket);
        if (found == replicas_.end()) return fail(KvStatus::NotFound);
        if (found->second.generation != q.generation) return fail(KvStatus::Conflict);
        used_bytes_ -= found->second.bytes;
        replicas_.erase(found);
        return out;
    }
    if (q.op == KvOp::SnapshotBucket) {
        for (auto it = primary_.lower_bound({q.bucket, 0});
             it != primary_.end() && it->first.first == q.bucket; ++it) {
            out.records.push_back(it->second);
        }
        return out;
    }
    if (q.key % buckets_ != q.bucket) return fail(KvStatus::Invalid);
    if (q.op == KvOp::GetReplica) {
        const auto replica = replicas_.find(q.bucket);
        if (replica == replicas_.end()) return fail(KvStatus::ReplicaUnavailable);
        if (replica->second.generation != q.generation) return fail(KvStatus::Conflict);
        const auto found = replica->second.records.find(q.key);
        if (found == replica->second.records.end()) return fail(KvStatus::NotFound);
        out.records.push_back(found->second);
        return out;
    }
    const auto found = primary_.find({q.bucket, q.key});
    if (q.op == KvOp::GetPrimary) {
        if (found == primary_.end()) return fail(KvStatus::NotFound);
        out.records.push_back(found->second);
        return out;
    }
    if (q.op == KvOp::Create || q.op == KvOp::Update) {
        if (q.records.size() != 1 || q.records[0].key != q.key) return fail(KvStatus::Invalid);
        if (q.op == KvOp::Create && found != primary_.end()) return fail(KvStatus::Exists);
        if (q.op == KvOp::Update && found == primary_.end()) return fail(KvStatus::NotFound);
        if (q.generation && (found == primary_.end() || q.generation != found->second.version)) return fail(KvStatus::Conflict);
        const auto old = found == primary_.end() ? 0 : found->second.value.size();
        if (q.records[0].value.size() > capacity_bytes_ - (used_bytes_ - old)) return fail(KvStatus::TooLarge);
        if (version_ == std::numeric_limits<std::uint64_t>::max()) return fail(KvStatus::Conflict);
        KvRecord value{q.key, ++version_, q.records[0].value};
        used_bytes_ = used_bytes_ - old + value.value.size();
        out.generation = value.version;
        primary_[{q.bucket, q.key}] = std::move(value);
        return out;
    }
    if (q.op == KvOp::Delete) {
        if (found == primary_.end()) return fail(KvStatus::NotFound);
        if (q.generation && found->second.version != q.generation) return fail(KvStatus::Conflict);
        used_bytes_ -= found->second.value.size();
        primary_.erase(found);
        return out;
    }
    return fail(KvStatus::Invalid);
}

RemoteKvCluster::RemoteKvCluster(std::size_t buckets, std::vector<std::unique_ptr<KvEndpoint>> endpoints)
    : buckets_(buckets), endpoints_(std::move(endpoints)) {
    if (!buckets || buckets > std::numeric_limits<std::uint32_t>::max() || endpoints_.empty() ||
        std::any_of(endpoints_.begin(), endpoints_.end(), [](const auto& p) { return !p; })) {
        throw std::invalid_argument("invalid remote KV cluster");
    }
}
KvMessage RemoteKvCluster::Call(std::size_t node, const KvMessage& q) {
    if (!healthy_) throw std::runtime_error("KV client poisoned by an earlier failure");
    try { return endpoints_.at(node)->Call(q); }
    catch (...) { healthy_ = false; routes_.clear(); throw; }
}
void RemoteKvCluster::Invalidate(std::uint32_t bucket) {
    const auto routes = routes_[bucket];
    routes_[bucket].clear();
    for (const auto& route : routes) {
        KvMessage q; q.op = KvOp::DropReplica; q.bucket = bucket; q.generation = route.generation;
        const auto result = Call(route.node, q);
        if (result.status != KvStatus::Ok && result.status != KvStatus::NotFound) {
            healthy_ = false;
            throw std::runtime_error("replica invalidation rejected; primary mutation not attempted");
        }
    }
}
KvStatus RemoteKvCluster::Mutate(KvOp op, std::uint64_t key, const std::vector<std::uint8_t>& value,
                                std::uint64_t expected_version) {
    const auto bucket = static_cast<std::uint32_t>(key % buckets_);
    Invalidate(bucket);
    KvMessage q; q.op = op; q.key = key; q.bucket = bucket; q.generation = expected_version;
    if (op != KvOp::Delete) q.records.push_back(KvRecord{key, 0, value});
    return Call(bucket % endpoints_.size(), q).status;
}
KvStatus RemoteKvCluster::Create(std::uint64_t key, const std::vector<std::uint8_t>& value) {
    return Mutate(KvOp::Create, key, value, 0);
}
KvStatus RemoteKvCluster::Update(std::uint64_t key, const std::vector<std::uint8_t>& value, std::uint64_t expected) {
    return Mutate(KvOp::Update, key, value, expected);
}
KvStatus RemoteKvCluster::Delete(std::uint64_t key, std::uint64_t expected) {
    return Mutate(KvOp::Delete, key, {}, expected);
}
RemoteKvCluster::PlannedRead RemoteKvCluster::PlanRead(std::uint64_t key) {
    if (!healthy_) throw std::runtime_error("KV client poisoned by an earlier failure");
    const auto bucket = static_cast<std::uint32_t>(key % buckets_);
    const auto& routes = routes_[bucket];
    const auto index = cursors_[bucket]++ % (routes.size() + 1);
    const auto node = index == 0 ? bucket % endpoints_.size() : routes[index - 1].node;
    KvMessage q; q.op = index == 0 ? KvOp::GetPrimary : KvOp::GetReplica;
    q.key = key; q.bucket = bucket;
    if (index) q.generation = routes[index - 1].generation;
    return PlannedRead{node, std::move(q)};
}
namespace {
KvReadResult DecodeReadResult(std::size_t node, const KvMessage& request, KvMessage result) {
    if (result.status == KvStatus::Ok && (result.records.size() != 1 || result.records[0].key != request.key)) {
        throw std::runtime_error("malformed remote GET response");
    }
    if (result.status == KvStatus::NotFound && !result.records.empty()) {
        throw std::runtime_error("remote GET miss unexpectedly contained a record");
    }
    if (result.status != KvStatus::Ok && result.status != KvStatus::NotFound) {
        throw std::runtime_error("published replica is unavailable; no stale fallback accepted");
    }
    return KvReadResult{result.status, result.records.empty() ? KvRecord{} : std::move(result.records[0]),
                        node, request.op == KvOp::GetReplica};
}
}
KvReadResult RemoteKvCluster::Get(std::uint64_t key) {
    const auto plan = PlanRead(key);
    try { return DecodeReadResult(plan.node, plan.request, Call(plan.node, plan.request)); }
    catch (...) { healthy_ = false; routes_.clear(); throw; }
}
std::vector<KvReadResult> RemoteKvCluster::GetMany(const std::vector<std::uint64_t>& keys, bool coalesce) {
    if (!healthy_) throw std::runtime_error("KV client poisoned by an earlier failure");
    if (coalesce) {
        // Scope is one mutation-free batch, never a cache across calls or writes.
        std::map<std::uint64_t, std::size_t> positions;
        std::vector<std::uint64_t> unique;
        std::vector<std::size_t> mapping;
        for (const auto key : keys) {
            const auto inserted = positions.emplace(key, unique.size());
            if (inserted.second) unique.push_back(key);
            mapping.push_back(inserted.first->second);
        }
        if (unique.size() == keys.size()) return GetMany(keys, false);
        const auto fetched = GetMany(unique, false);
        std::vector<bool> emitted(unique.size());
        std::vector<KvReadResult> expanded;
        expanded.reserve(keys.size());
        for (const auto index : mapping) {
            expanded.push_back(fetched[index]);
            expanded.back().backend_read = !emitted[index];
            emitted[index] = true;
        }
        return expanded;
    }
    std::vector<PlannedRead> plans;
    plans.reserve(keys.size());
    std::vector<std::vector<std::size_t>> work(endpoints_.size());
    for (const auto key : keys) {
        plans.push_back(PlanRead(key));
        work[plans.back().node].push_back(plans.size() - 1);
    }
    std::vector<KvReadResult> results(keys.size());
    std::vector<std::exception_ptr> failures(endpoints_.size());
    std::vector<std::thread> workers;
    workers.reserve(endpoints_.size());
    // Exactly one worker owns each persistent session. Routing and mutations stay
    // on the caller; all workers join before any later write or control operation.
    try {
        for (std::size_t node = 0; node < work.size(); ++node) {
            if (work[node].empty()) continue;
            workers.emplace_back([&, node] {
                try {
                    for (const auto index : work[node]) {
                        const auto& plan = plans[index];
                        results[index] = DecodeReadResult(node, plan.request, endpoints_[node]->Call(plan.request));
                    }
                } catch (...) { failures[node] = std::current_exception(); }
            });
        }
    } catch (...) {
        for (auto& worker : workers) worker.join();
        healthy_ = false; routes_.clear(); throw;
    }
    for (auto& worker : workers) worker.join();
    for (const auto& failure : failures) {
        if (failure) { healthy_ = false; routes_.clear(); std::rethrow_exception(failure); }
    }
    return results;
}
std::size_t RemoteKvCluster::Replicate(std::uint32_t bucket, std::size_t target, std::uint64_t ttl) {
    if (bucket >= buckets_ || target >= endpoints_.size() || target == bucket % endpoints_.size() || !ttl ||
        ttl > std::numeric_limits<std::uint64_t>::max() - window_) throw std::invalid_argument("invalid replica placement");
    if (generation_ == std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("replica generation overflow");
    KvMessage q; q.op = KvOp::SnapshotBucket; q.bucket = bucket;
    auto snapshot = Call(bucket % endpoints_.size(), q);
    if (snapshot.status != KvStatus::Ok || snapshot.records.empty()) throw std::runtime_error("primary bucket snapshot unavailable");
    snapshot.op = KvOp::InstallReplica; snapshot.generation = ++generation_;
    snapshot.expires_after = window_ + ttl;
    const auto length = EncodeKvMessage(snapshot).size();
    const auto result = Call(target, snapshot);
    if (result.status != KvStatus::Ok) throw std::runtime_error("replica installation rejected");
    auto& routes = routes_[bucket];
    routes.erase(std::remove_if(routes.begin(), routes.end(), [&](const auto& r) { return r.node == target; }), routes.end());
    routes.push_back(Route{target, snapshot.generation, snapshot.expires_after});
    return length;
}
bool RemoteKvCluster::HasReplica(std::uint32_t bucket) const {
    const auto found = routes_.find(bucket);
    return found != routes_.end() && !found->second.empty();
}
void RemoteKvCluster::AdvanceWindow(std::uint64_t window) {
    if (window < window_) throw std::invalid_argument("KV window cannot move backwards");
    for (std::size_t node = 0; node < endpoints_.size(); ++node) {
        KvMessage q; q.op = KvOp::AdvanceWindow; q.window = window;
        if (Call(node, q).status != KvStatus::Ok) {
            healthy_ = false;
            throw std::runtime_error("remote expiry rejected");
        }
    }
    window_ = window;
    for (auto& item : routes_) {
        auto& routes = item.second;
        routes.erase(std::remove_if(routes.begin(), routes.end(), [&](const auto& r) { return r.expires_after <= window; }), routes.end());
    }
}
}  // namespace hotbucket
