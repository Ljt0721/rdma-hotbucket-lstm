#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace hotbucket {

inline constexpr std::size_t kKvMaxMessageBytes = 8U * 1024U * 1024U;

enum class KvOp : std::uint16_t {
    Create = 1, GetPrimary, Update, Delete, SnapshotBucket,
    InstallReplica, GetReplica, DropReplica, AdvanceWindow,
};
enum class KvStatus : std::uint32_t {
    Ok = 0, NotFound, Exists, Invalid, Conflict, TooLarge, ReplicaUnavailable,
};
struct KvRecord {
    std::uint64_t key{};
    std::uint64_t version{};
    std::vector<std::uint8_t> value;
};
struct KvMessage {
    KvOp op{KvOp::GetPrimary};
    KvStatus status{KvStatus::Ok};
    std::uint32_t bucket{};
    std::uint64_t key{};
    std::uint64_t generation{};
    std::uint64_t expires_after{};
    std::uint64_t window{};
    std::vector<KvRecord> records;
};
std::vector<std::uint8_t> EncodeKvMessage(const KvMessage& message);
KvMessage DecodeKvMessage(const std::vector<std::uint8_t>& bytes);
std::uint32_t KvChecksum(const std::vector<std::uint8_t>& bytes);

// One server owns its primary keys and explicitly leased bucket snapshots.
class KvMemoryStore {
public:
    KvMemoryStore(std::size_t node, std::size_t nodes, std::size_t buckets,
                  std::size_t capacity_bytes = 256U * 1024U * 1024U);
    KvMessage Execute(const KvMessage& request);
    std::size_t primary_count() const { return primary_.size(); }
    std::size_t replica_count() const { return replicas_.size(); }
    std::size_t used_bytes() const { return used_bytes_; }
private:
    struct Replica {
        std::uint64_t generation{};
        std::uint64_t expires_after{};
        std::map<std::uint64_t, KvRecord> records;
        std::size_t bytes{};
    };
    std::size_t node_, nodes_, buckets_, capacity_bytes_, used_bytes_{};
    std::uint64_t window_{}, version_{};
    std::map<std::pair<std::uint32_t, std::uint64_t>, KvRecord> primary_;
    std::map<std::uint32_t, Replica> replicas_;
    std::map<std::uint32_t, std::uint64_t> replica_generation_floor_;
};

class KvEndpoint {
public:
    virtual ~KvEndpoint() = default;
    virtual KvMessage Call(const KvMessage& request) = 0;
};
struct KvReadResult {
    KvStatus status{KvStatus::NotFound};
    KvRecord record;
    std::size_t node{};
    bool replica{};
    bool backend_read{true};
};

// One caller/writer coordinator. GetMany joins node-local workers before returning;
// independent callers/writers and concurrent mutation are unsupported.
// Any ambiguous transport failure poisons the client instead of silently retrying.
class RemoteKvCluster {
public:
    RemoteKvCluster(std::size_t buckets, std::vector<std::unique_ptr<KvEndpoint>> endpoints);
    KvStatus Create(std::uint64_t key, const std::vector<std::uint8_t>& value);
    KvStatus Update(std::uint64_t key, const std::vector<std::uint8_t>& value,
                    std::uint64_t expected_version = 0);
    KvStatus Delete(std::uint64_t key, std::uint64_t expected_version = 0);
    KvReadResult Get(std::uint64_t key);
    std::vector<KvReadResult> GetMany(const std::vector<std::uint64_t>& keys, bool coalesce = false);
    std::size_t Replicate(std::uint32_t bucket, std::size_t target, std::uint64_t ttl);
    void AdvanceWindow(std::uint64_t window);
    bool HasReplica(std::uint32_t bucket) const;
    bool healthy() const { return healthy_; }
private:
    struct PlannedRead { std::size_t node; KvMessage request; };
    PlannedRead PlanRead(std::uint64_t key);
    struct Route { std::size_t node; std::uint64_t generation; std::uint64_t expires_after; };
    KvMessage Call(std::size_t node, const KvMessage& request);
    KvStatus Mutate(KvOp op, std::uint64_t key, const std::vector<std::uint8_t>& value,
                    std::uint64_t expected_version);
    void Invalidate(std::uint32_t bucket);
    std::size_t buckets_;
    std::vector<std::unique_ptr<KvEndpoint>> endpoints_;
    std::map<std::uint32_t, std::vector<Route>> routes_;
    std::map<std::uint32_t, std::size_t> cursors_;
    std::uint64_t window_{}, generation_{};
    bool healthy_{true};
};

}  // namespace hotbucket
