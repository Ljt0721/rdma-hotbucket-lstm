#pragma once

#include "hotbucket/entity_memory.hpp"
#include "hotbucket/types.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace hotbucket {

struct CrudReplayMetrics {
    std::size_t creates{};
    std::size_t gets{};
    std::size_t updates{};
    std::size_t deletes{};
    std::size_t copy_bytes{};
    std::size_t failures{};
    double operation_ms{};
    double copy_ms{};
};

class CrudReplayStore {
public:
    CrudReplayStore(std::size_t node_count, std::size_t bucket_count);

    void Load(const std::vector<BattlefieldEntity>& entities);
    bool Create(const BattlefieldEntity& entity);
    bool Get(std::uint64_t entity_id);
    bool Update(std::uint64_t entity_id);
    bool Delete(std::uint64_t entity_id);
    std::size_t ReplicateBucket(std::size_t bucket_id, std::size_t target_node);
    void RemoveReplica(std::size_t bucket_id, std::size_t target_node);
    std::size_t Size() const;

private:
    using Value = std::vector<std::uint8_t>;
    using Node = std::unordered_map<std::uint64_t, Value>;

    std::size_t HomeNode(std::uint64_t entity_id) const;
    std::size_t Bucket(std::uint64_t entity_id) const;
    std::vector<std::size_t> Locations(std::size_t bucket_id) const;

    std::size_t bucket_count_{};
    std::size_t primary_count_{};
    std::vector<Node> nodes_;
    std::vector<std::vector<std::size_t>> replicas_;
    std::vector<std::size_t> read_cursor_;
};

}  // namespace hotbucket
