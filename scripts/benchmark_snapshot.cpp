#include "hotbucket/remote_kv.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace hotbucket;
using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) {
    try {
        const std::size_t entities = argc > 1 ? std::stoull(argv[1]) : 100000;
        const auto buckets = static_cast<std::uint32_t>(argc > 2 ? std::stoul(argv[2]) : 1024);
        const std::size_t repeats = argc > 3 ? std::stoull(argv[3]) : 1000;
        if (!entities || !buckets || !repeats) throw std::invalid_argument("positive sizes required");
        KvMemoryStore store(0, 1, buckets);
        const auto began = Clock::now();
        for (std::uint64_t key = 0; key < entities; ++key) {
            KvMessage q; q.op = KvOp::Create; q.key = key; q.bucket = static_cast<std::uint32_t>(key % buckets);
            q.records.push_back({key, 0, std::vector<std::uint8_t>(64, static_cast<std::uint8_t>(key))});
            if (store.Execute(q).status != KvStatus::Ok) throw std::runtime_error("CREATE failed");
        }
        const auto prepared = Clock::now();
        std::size_t records = 0;
        std::uint64_t key_sum = 0;
        for (std::size_t index = 0; index < repeats; ++index) {
            KvMessage q; q.op = KvOp::SnapshotBucket; q.bucket = static_cast<std::uint32_t>(index % buckets);
            const auto result = store.Execute(q);
            const auto expected = entities / buckets + (q.bucket < entities % buckets ? 1 : 0);
            if (result.records.size() != expected) throw std::runtime_error("snapshot count mismatch");
            for (const auto& record : result.records) {
                if (record.key % buckets != q.bucket || record.value.size() != 64 ||
                    record.value.front() != static_cast<std::uint8_t>(record.key)) throw std::runtime_error("snapshot bytes mismatch");
                key_sum += record.key;
            }
            records += result.records.size();
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - prepared).count();
        std::cout << "entities=" << entities << "\nbuckets=" << buckets << "\nsnapshots=" << repeats
                  << "\nrecords=" << records << "\nkey_sum=" << key_sum
                  << "\ncreate_ms=" << std::chrono::duration<double, std::milli>(prepared - began).count()
                  << "\nsnapshot_ms=" << elapsed << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return EXIT_FAILURE; }
}
