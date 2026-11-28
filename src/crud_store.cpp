#include "hotbucket/crud_store.hpp"

#include <algorithm>
#include <stdexcept>

namespace hotbucket {

CrudReplayStore::CrudReplayStore(std::size_t node_count, std::size_t bucket_count)
    : bucket_count_(bucket_count),
      nodes_(node_count),
      replicas_(bucket_count),
      read_cursor_(bucket_count, 0) {
    if (node_count < 2 || bucket_count == 0) {
        throw std::invalid_argument("CRUD cluster needs at least two nodes and one bucket");
    }
}

void CrudReplayStore::Load(const std::vector<BattlefieldEntity>& entities) {
    for (auto& node : nodes_) {
        node.clear();
    }
    for (auto& replicas : replicas_) {
        replicas.clear();
    }
    std::fill(read_cursor_.begin(), read_cursor_.end(), 0);
    primary_count_ = 0;
    for (const auto& entity : entities) {
        if (!Create(entity)) {
            throw std::invalid_argument("duplicate entity in CRUD replay store");
        }
    }
}

bool CrudReplayStore::Create(const BattlefieldEntity& entity) {
    const auto home = HomeNode(entity.entity_id);
    if (nodes_[home].find(entity.entity_id) != nodes_[home].end()) {
        return false;
    }
    auto value = SerializeEntity(entity);
    nodes_[home].emplace(entity.entity_id, value);
    for (const auto replica : replicas_[Bucket(entity.entity_id)]) {
        nodes_[replica][entity.entity_id] = value;
    }
    ++primary_count_;
    return true;
}

bool CrudReplayStore::Get(std::uint64_t entity_id) {
    const auto bucket = Bucket(entity_id);
    const auto locations = Locations(bucket);
    const auto selected = locations[read_cursor_[bucket]++ % locations.size()];
    return nodes_[selected].find(entity_id) != nodes_[selected].end();
}

bool CrudReplayStore::Update(std::uint64_t entity_id) {
    const auto bucket = Bucket(entity_id);
    const auto home = HomeNode(entity_id);
    const auto primary = nodes_[home].find(entity_id);
    if (primary == nodes_[home].end()) {
        return false;
    }
    if (!primary->second.empty()) {
        primary->second.back() ^= 1U;
    }
    for (const auto replica : replicas_[bucket]) {
        const auto copy = nodes_[replica].find(entity_id);
        if (copy == nodes_[replica].end()) {
            return false;
        }
        copy->second = primary->second;
    }
    return true;
}

bool CrudReplayStore::Delete(std::uint64_t entity_id) {
    const auto bucket = Bucket(entity_id);
    const auto home = HomeNode(entity_id);
    if (nodes_[home].erase(entity_id) == 0) {
        return false;
    }
    for (const auto replica : replicas_[bucket]) {
        nodes_[replica].erase(entity_id);
    }
    --primary_count_;
    return true;
}

std::size_t CrudReplayStore::ReplicateBucket(std::size_t bucket_id,
                                             std::size_t target_node) {
    if (bucket_id >= bucket_count_ || target_node >= nodes_.size() ||
        target_node == bucket_id % nodes_.size()) {
        return 0;
    }
    auto& bucket_replicas = replicas_[bucket_id];
    if (std::find(bucket_replicas.begin(), bucket_replicas.end(), target_node) !=
        bucket_replicas.end()) {
        return 0;
    }

    std::size_t copied_bytes = 0;
    const auto home = bucket_id % nodes_.size();
    for (const auto& [entity_id, value] : nodes_[home]) {
        if (Bucket(entity_id) == bucket_id) {
            nodes_[target_node][entity_id] = value;
            copied_bytes += value.size();
        }
    }
    bucket_replicas.push_back(target_node);
    return copied_bytes;
}

void CrudReplayStore::RemoveReplica(std::size_t bucket_id, std::size_t target_node) {
    if (bucket_id >= bucket_count_ || target_node >= nodes_.size()) {
        return;
    }
    auto& bucket_replicas = replicas_[bucket_id];
    const auto found = std::find(bucket_replicas.begin(), bucket_replicas.end(), target_node);
    if (found == bucket_replicas.end()) {
        return;
    }
    auto& target = nodes_[target_node];
    for (auto entry = target.begin(); entry != target.end();) {
        if (Bucket(entry->first) == bucket_id && HomeNode(entry->first) != target_node) {
            entry = target.erase(entry);
        } else {
            ++entry;
        }
    }
    bucket_replicas.erase(found);
}

std::size_t CrudReplayStore::Size() const {
    return primary_count_;
}

std::size_t CrudReplayStore::HomeNode(std::uint64_t entity_id) const {
    return Bucket(entity_id) % nodes_.size();
}

std::size_t CrudReplayStore::Bucket(std::uint64_t entity_id) const {
    return static_cast<std::size_t>(entity_id % bucket_count_);
}

std::vector<std::size_t> CrudReplayStore::Locations(std::size_t bucket_id) const {
    std::vector<std::size_t> locations{bucket_id % nodes_.size()};
    locations.insert(locations.end(), replicas_[bucket_id].begin(), replicas_[bucket_id].end());
    return locations;
}

}  // namespace hotbucket
