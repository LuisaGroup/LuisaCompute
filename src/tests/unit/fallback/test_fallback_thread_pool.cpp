#include "ut/ut.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <mutex>
#include <thread>

#include "fallback_thread_pool.h"

using namespace luisa::compute::fallback;
using namespace boost::ut;
using namespace boost::ut::literals;

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "parallel ranges execute exactly once on multiple persistent workers"_test = [] {
        constexpr auto item_count = 257u;
        std::array<std::atomic_uint32_t, item_count> visits{};
        std::mutex worker_ids_mutex;
        std::array<std::thread::id, 4u> worker_ids{};
        auto worker_id_count = uint32_t{0u};
        FallbackThreadPool pool{4u};
        pool.parallel_for(
            item_count, 1u,
            [&](uint64_t begin, uint64_t end) noexcept {
                {
                    std::scoped_lock lock{worker_ids_mutex};
                    auto id = std::this_thread::get_id();
                    auto found = false;
                    for (auto i = 0u; i < worker_id_count; i++) {
                        found |= worker_ids[i] == id;
                    }
                    if (!found && worker_id_count < worker_ids.size()) {
                        worker_ids[worker_id_count++] = id;
                    }
                }
                for (auto i = begin; i < end; i++) {
                    visits[i].fetch_add(1u, std::memory_order_relaxed);
                }
                std::this_thread::sleep_for(
                    std::chrono::microseconds{50});
            });

        expect(pool.worker_count() == 4u);
        expect(worker_id_count >= 2u)
            << "parallel work should engage multiple persistent workers";
        for (auto &visit : visits) {
            expect(visit.load(std::memory_order_relaxed) == 1u)
                << "every range element must execute exactly once";
        }
    };

    "serial and empty ranges preserve synchronous semantics"_test = [] {
        FallbackThreadPool pool{1u};
        auto caller = std::this_thread::get_id();
        auto executed = uint32_t{0u};
        auto executor = std::thread::id{};
        pool.parallel_for(
            19u, 4u,
            [&](uint64_t begin, uint64_t end) noexcept {
                expect(begin == 0u);
                expect(end == 19u);
                executed += static_cast<uint32_t>(end - begin);
                executor = std::this_thread::get_id();
            });
        expect(executed == 19u);
        expect(executor == caller)
            << "a one-worker pool should execute inline";

        auto empty_invocations = uint32_t{0u};
        pool.parallel_for(
            0u, 1u,
            [&](uint64_t, uint64_t) noexcept {
                empty_invocations++;
            });
        expect(empty_invocations == 0u);
    };

    "concurrent submissions are serialized without losing work"_test = [] {
        constexpr auto item_count = 193u;
        FallbackThreadPool pool{4u};
        std::array<std::atomic_uint32_t, item_count> first{};
        std::array<std::atomic_uint32_t, item_count> second{};
        auto submit = [&](auto &visits) noexcept {
            pool.parallel_for(
                item_count, 3u,
                [&](uint64_t begin, uint64_t end) noexcept {
                    for (auto i = begin; i < end; i++) {
                        visits[i].fetch_add(
                            1u, std::memory_order_relaxed);
                    }
                });
        };
        std::thread a{[&] { submit(first); }};
        std::thread b{[&] { submit(second); }};
        a.join();
        b.join();
        for (auto i = 0u; i < item_count; i++) {
            expect(first[i].load(std::memory_order_relaxed) == 1u);
            expect(second[i].load(std::memory_order_relaxed) == 1u);
        }
    };

    "balanced repeated ranges retain stable worker ownership"_test = [] {
        constexpr auto worker_count = uint32_t{4u};
        constexpr auto repeat_count = uint32_t{8u};
        FallbackThreadPool pool{worker_count};
        std::array<std::thread::id, worker_count> owners{};
        auto stable = true;
        for (auto repeat = uint32_t{0u}; repeat < repeat_count; repeat++) {
            std::barrier ready{static_cast<std::ptrdiff_t>(worker_count)};
            std::array<std::thread::id, worker_count> current{};
            std::atomic_bool unit_ranges{true};
            pool.parallel_for(
                worker_count, 1u,
                [&](uint64_t begin, uint64_t end) noexcept {
                    if (end != begin + 1u) {
                        unit_ranges.store(false, std::memory_order_relaxed);
                    }
                    current[begin] = std::this_thread::get_id();
                    ready.arrive_and_wait();
                });
            expect(unit_ranges.load(std::memory_order_relaxed));
            if (repeat == 0u) {
                owners = current;
            } else {
                stable &= owners == current;
            }
        }
        expect(stable)
            << "equal repeated ranges should keep the same worker owners";
    };

    "idle workers steal an unfinished owner's tail"_test = [] {
        constexpr auto worker_count = uint32_t{4u};
        FallbackThreadPool pool{worker_count};
        std::array<std::thread::id, worker_count * 2u> owners{};
        std::atomic_bool unit_ranges{true};
        pool.parallel_for(
            owners.size(), 1u,
            [&](uint64_t begin, uint64_t end) noexcept {
                if (end != begin + 1u) {
                    unit_ranges.store(false, std::memory_order_relaxed);
                }
                owners[begin] = std::this_thread::get_id();
                if (begin == 0u) {
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds{20});
                }
            });
        expect(unit_ranges.load(std::memory_order_relaxed));
        expect(owners[0u] != owners[worker_count])
            << "another worker should steal a blocked owner's next chunk";
    };
}
