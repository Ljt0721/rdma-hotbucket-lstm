#include "hotbucket/remote_kv.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace hotbucket;
namespace {
void Check(bool condition) { if (!condition) throw std::runtime_error("snapshot range/index mismatch"); }
KvMessage Query(KvOp op, std::uint64_t key, std::uint32_t buckets) {
    KvMessage q; q.op = op; q.key = key; q.bucket = static_cast<std::uint32_t>(key % buckets);
    if (op == KvOp::Create || op == KvOp::Update) q.records.push_back({key, 0, {static_cast<std::uint8_t>(key)}});
    return q;
}
}
int main() {
    try {
        constexpr std::uint32_t buckets = 64;
        KvMemoryStore store(0, 1, buckets);
        for (std::uint64_t key = 0; key < 4096; ++key) Check(store.Execute(Query(KvOp::Create, key, buckets)).status == KvStatus::Ok);
        Check(store.primary_count() == 4096);
        Check(store.Execute(Query(KvOp::Delete, 64, buckets)).status == KvStatus::Ok);
        auto update = Query(KvOp::Update, 128, buckets); update.records[0].value = {1, 2, 3};
        Check(store.Execute(update).status == KvStatus::Ok);
        for (std::uint32_t bucket = 0; bucket < buckets; ++bucket) {
            KvMessage q; q.op = KvOp::SnapshotBucket; q.bucket = bucket;
            const auto response = store.Execute(q);
            Check(response.status == KvStatus::Ok && response.records.size() == (bucket == 0 ? 63 : 64));
            std::uint64_t previous = 0;
            bool first = true;
            for (const auto& record : response.records) {
                Check(record.key % buckets == bucket && record.key != 64 && (first || record.key > previous));
                if (record.key == 128) Check(record.value == std::vector<std::uint8_t>({1, 2, 3}));
                previous = record.key; first = false;
            }
        }
        Check(store.Execute(Query(KvOp::Create, 64, buckets)).status == KvStatus::Ok);
        Check(store.primary_count() == 4096);
        KvMemoryStore empty(0, 1, buckets);
        auto q = Query(KvOp::SnapshotBucket, 63, buckets);
        Check(empty.Execute(q).records.empty());
        std::cout << "snapshot index tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return EXIT_FAILURE; }
}
