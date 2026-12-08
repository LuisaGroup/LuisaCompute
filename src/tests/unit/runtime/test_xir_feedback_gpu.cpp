// Real-GPU differential regression test suite for DX12 (native XIR -> DXIL)
// and Vulkan (native XIR -> SPIR-V) defects reported in feedback.
//
// Run on both backends and compare against exact CPU ground truth:
//   test_xir_feedback_gpu dx
//   test_xir_feedback_gpu vk

#include "ut/ut.hpp"
#include "test_device.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <luisa/dsl/dispatch_indirect.h>
#include <luisa/dsl/sugar.h>
#include <luisa/luisa-compute.h>
#include <luisa/runtime/dispatch_buffer.h>

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;

struct GpuAtomicArrayStruct {
    uint32_t header;
    std::array<uint32_t, 4u> counters;
};
LUISA_STRUCT(GpuAtomicArrayStruct, header, counters) {};

struct GpuWorkItem {
    uint32_t key;
    uint32_t level;
    uint32_t payload;
    uint32_t pad;
};
LUISA_STRUCT(GpuWorkItem, key, level, payload, pad) {};

namespace {

void set_env_var(const char *name, const char *value) noexcept {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

[[nodiscard]] uint32_t cpu_hash32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

}// namespace

int main(int argc, char *argv[]) {
    auto backend = luisa::test::backend_name_from_ut(argc, argv);
    if (!backend) { return 0; }

    if (*backend == "vk") {
        set_env_var("LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV", "1");
    }

    Context context{luisa::test::safe_argv0()};
    Device device = context.create_device(*backend);
    luisa::test::log_test_backend(backend->c_str(), device);
    Stream stream = device.create_stream(StreamTag::COMPUTE);

    "gpu_bug1_signed_vector_abs_and_negate"_test = [&] {
        constexpr uint32_t N = 256u;
        auto in_i4 = device.create_buffer<int4>(N);
        auto in_i3 = device.create_buffer<int3>(N);
        auto in_f3 = device.create_buffer<float3>(N);
        auto out_i4 = device.create_buffer<int4>(N);
        auto out_i3 = device.create_buffer<int3>(N);
        auto out_f3 = device.create_buffer<float3>(N);

        std::vector<int4> h_in_i4(N);
        std::vector<int3> h_in_i3(N);
        std::vector<float3> h_in_f3(N);
        for (uint32_t i = 0u; i < N; ++i) {
            int s = (i & 1u) ? -1 : 1;
            int v = static_cast<int>(i + 1u);
            h_in_i4[i] = make_int4(s * v, -s * (v * 2), -v * 3, v * 4);
            h_in_i3[i] = make_int3(-s * v, s * (v + 7), -v - 13);
            h_in_f3[i] = make_float3(static_cast<float>(s * v), -static_cast<float>(v) * 0.5f, 3.25f);
        }

        auto shader = device.compile<1>([](BufferInt4 bi4, BufferInt3 bi3, BufferFloat3 bf3,
                                           BufferInt4 oi4, BufferInt3 oi3, BufferFloat3 of3) noexcept {
            auto idx = dispatch_x();
            auto v4 = bi4.read(idx);
            auto v3 = bi3.read(idx);
            auto f3 = bf3.read(idx);
            oi4.write(idx, abs(v4) * 2 + (-v4));
            oi3.write(idx, abs(v3) + (-v3));
            of3.write(idx, -f3);
        });

        std::vector<int4> h_out_i4(N);
        std::vector<int3> h_out_i3(N);
        std::vector<float3> h_out_f3(N);
        stream << in_i4.copy_from(h_in_i4.data())
               << in_i3.copy_from(h_in_i3.data())
               << in_f3.copy_from(h_in_f3.data())
               << shader(in_i4, in_i3, in_f3, out_i4, out_i3, out_f3).dispatch(N)
               << out_i4.copy_to(h_out_i4.data())
               << out_i3.copy_to(h_out_i3.data())
               << out_f3.copy_to(h_out_f3.data())
               << synchronize();

        for (uint32_t i = 0u; i < N; ++i) {
            auto exp_i4 = abs(h_in_i4[i]) * 2 + (-h_in_i4[i]);
            auto exp_i3 = abs(h_in_i3[i]) + (-h_in_i3[i]);
            auto exp_f3 = -h_in_f3[i];
            expect(all(h_out_i4[i] == exp_i4));
            expect(all(h_out_i3[i] == exp_i3));
            expect(all(h_out_f3[i] == exp_f3));
        }
    };

    "gpu_bug2_dynamic_subelement_buffer_atomics"_test = [&] {
        static constexpr uint32_t kSlots = 64u;
        constexpr uint32_t kThreads = 4096u;
        auto buf_u4 = device.create_buffer<uint4>(kSlots);
        auto buf_st = device.create_buffer<GpuAtomicArrayStruct>(kSlots);
        std::vector<uint4> init_u4(kSlots, make_uint4(0u));
        std::vector<GpuAtomicArrayStruct> init_st(kSlots);
        for (auto &s : init_st) {
            s.header = 0u;
            s.counters = {0u, 0u, 0u, 0u};
        }

        auto shader = device.compile<1>([](BufferUInt4 bu4, BufferVar<GpuAtomicArrayStruct> bst) noexcept {
            auto tid = dispatch_x();
            auto slot = tid % kSlots;
            auto comp = (tid / kSlots) & 3u;
            bu4.atomic(slot)[comp].fetch_add(1u);
            bst.atomic(slot).counters[comp].fetch_add(tid & 7u);
        });

        std::vector<uint4> got_u4(kSlots);
        std::vector<GpuAtomicArrayStruct> got_st(kSlots);
        stream << buf_u4.copy_from(init_u4.data())
               << buf_st.copy_from(init_st.data())
               << shader(buf_u4, buf_st).dispatch(kThreads)
               << buf_u4.copy_to(got_u4.data())
               << buf_st.copy_to(got_st.data())
               << synchronize();

        std::vector<uint4> exp_u4(kSlots, make_uint4(0u));
        std::vector<std::array<uint32_t, 4u>> exp_st(kSlots, {0u, 0u, 0u, 0u});
        for (uint32_t tid = 0u; tid < kThreads; ++tid) {
            auto slot = tid % kSlots;
            auto comp = (tid / kSlots) & 3u;
            exp_u4[slot][comp] += 1u;
            exp_st[slot][comp] += (tid & 7u);
        }
        for (uint32_t s = 0u; s < kSlots; ++s) {
            expect(all(got_u4[s] == exp_u4[s]));
            for (uint32_t c = 0u; c < 4u; ++c) {
                expect(got_st[s].counters[c] == exp_st[s][c]);
            }
        }
    };

    "gpu_bug3_early_return_buffer_callable_before_warp_and_sync_block"_test = [&] {
        // Exercises pointer_legalization inlining a Buffer-taking Callable with a loop +
        // early $return into a kernel that subsequently runs warp_active_* and sync_block().
        static constexpr uint32_t kTableSize = 128u;
        constexpr uint32_t N = 1024u;
        std::vector<uint32_t> h_table_a(kTableSize, 0xffffffffu);
        std::vector<uint32_t> h_table_b(kTableSize, 0xffffffffu);
        for (uint32_t k = 0u; k < 48u; ++k) {
            h_table_a[(k * 3u) % kTableSize] = k * 2u;
            h_table_b[(k * 5u + 1u) % kTableSize] = k * 2u + 1u;
        }
        std::vector<uint32_t> h_keys(N);
        for (uint32_t i = 0u; i < N; ++i) {
            h_keys[i] = i % 110u;
        }

        auto d_table_a = device.create_buffer<uint32_t>(kTableSize);
        auto d_table_b = device.create_buffer<uint32_t>(kTableSize);
        auto d_keys = device.create_buffer<uint32_t>(N);
        auto d_out = device.create_buffer<uint32_t>(N);
        auto d_queue_count = device.create_buffer<uint32_t>(1u);

        Callable probe = [](BufferUInt table, UInt key) noexcept -> UInt {
            $for (step, 0u, 16u) {
                auto slot = (key + step) & (kTableSize - 1u);
                auto v = table.read(slot);
                $if (v == key) {
                    $return(slot);
                };
                $if (v == 0xffffffffu) {
                    $return(0xfffffffeu);
                };
            };
            return def(0xffffffffu);
        };

        auto shader = device.compile<1>([&probe](BufferUInt ta, BufferUInt tb,
                                                 BufferUInt keys, BufferUInt out,
                                                 BufferUInt qcount) noexcept {
            set_block_size(64u, 1u, 1u);
            Shared<uint32_t> sh{64u};
            auto gid = dispatch_x();
            auto lid = thread_x();
            auto key = keys.read(gid);
            auto ra = probe(ta, key);
            auto rb = probe(tb, key);
            auto found = (ra < kTableSize) | (rb < kTableSize);
            // Warp-aggregated queue allocation immediately after early-return callables!
            auto active_cnt = warp_active_count_bits(found);
            auto prefix = warp_prefix_count_bits(found);
            auto base = def(0u);
            $if (warp_is_first_active_lane()) {
                $if (active_cnt > 0u) {
                    base = qcount.atomic(0u).fetch_add(active_cnt);
                };
            };
            base = warp_read_first_active_lane(base);
            sh[lid] = ite(found, 1u, 0u);
            sync_block();
            auto block_sum = def(0u);
            $for (j, 0u, 64u) {
                block_sum += sh[j];
            };
            out.write(gid, (block_sum << 16u) | (active_cnt << 8u) | prefix);
        });

        uint32_t zero = 0u;
        std::vector<uint32_t> h_out(N, 0u);
        uint32_t h_qcount = 0u;
        stream << d_table_a.copy_from(h_table_a.data())
               << d_table_b.copy_from(h_table_b.data())
               << d_keys.copy_from(h_keys.data())
               << d_queue_count.copy_from(&zero)
               << shader(d_table_a, d_table_b, d_keys, d_out, d_queue_count).dispatch(N)
               << d_out.copy_to(h_out.data())
               << d_queue_count.copy_to(&h_qcount)
               << synchronize();

        auto cpu_probe = [](const std::vector<uint32_t> &tbl, uint32_t key) noexcept {
            for (uint32_t step = 0u; step < 16u; ++step) {
                auto slot = (key + step) & (kTableSize - 1u);
                auto v = tbl[slot];
                if (v == key) { return slot; }
                if (v == 0xffffffffu) { return 0xfffffffeu; }
            }
            return 0xffffffffu;
        };
        uint32_t exp_total = 0u;
        std::vector<uint32_t> exp_found(N, 0u);
        for (uint32_t i = 0u; i < N; ++i) {
            auto ra = cpu_probe(h_table_a, h_keys[i]);
            auto rb = cpu_probe(h_table_b, h_keys[i]);
            exp_found[i] = (ra < kTableSize || rb < kTableSize) ? 1u : 0u;
            exp_total += exp_found[i];
        }
        expect(h_qcount == exp_total);
        for (uint32_t blk = 0u; blk < N; blk += 64u) {
            uint32_t bsum = 0u;
            for (uint32_t j = 0u; j < 64u; ++j) { bsum += exp_found[blk + j]; }
            for (uint32_t j = 0u; j < 64u; ++j) {
                expect((h_out[blk + j] >> 16u) == bsum);
            }
        }
    };

    "gpu_bug3_sync_block_storage_buffer_visibility"_test = [&] {
        // Non-atomic, non-volatile storage buffer written by thread tid, followed by
        // sync_block(), read by neighbor thread (tid + 1) % 64 across 16 rounds.
        constexpr uint32_t kGroups = 64u;
        static constexpr uint32_t kGroupSize = 64u;
        constexpr uint32_t N = kGroups * kGroupSize;
        auto buf = device.create_buffer<uint4>(N);
        auto out = device.create_buffer<uint4>(N);
        std::vector<uint4> init(N);
        for (uint32_t i = 0u; i < N; ++i) {
            init[i] = make_uint4(i, i ^ 0x55aau, i * 3u + 1u, 1u);
        }

        auto shader = device.compile<1>([](BufferUInt4 scratch, BufferUInt4 result) noexcept {
            set_block_size(kGroupSize, 1u, 1u);
            auto tid = thread_x();
            auto base = block_x() * kGroupSize;
            auto cur = scratch.read(base + tid);
            $for (round, 0u, 16u) {
                auto next_val = make_uint4(
                    cur.x + round + 1u,
                    cur.y ^ (round * 17u + tid),
                    cur.z + cur.w,
                    cur.w + 1u);
                scratch.write(base + tid, next_val);
                sync_block();
                auto neighbor = scratch.read(base + ((tid + 1u) & (kGroupSize - 1u)));
                sync_block();
                cur = neighbor;
            };
            result.write(base + tid, cur);
        });

        std::vector<uint4> got(N);
        stream << buf.copy_from(init.data())
               << shader(buf, out).dispatch(N)
               << out.copy_to(got.data())
               << synchronize();

        // CPU simulation
        auto state = init;
        for (uint32_t g = 0u; g < kGroups; ++g) {
            uint32_t base = g * kGroupSize;
            std::vector<uint4> cur(state.begin() + base, state.begin() + base + kGroupSize);
            std::vector<uint4> scratch(kGroupSize);
            for (uint32_t round = 0u; round < 16u; ++round) {
                for (uint32_t tid = 0u; tid < kGroupSize; ++tid) {
                    scratch[tid] = make_uint4(
                        cur[tid].x + round + 1u,
                        cur[tid].y ^ (round * 17u + tid),
                        cur[tid].z + cur[tid].w,
                        cur[tid].w + 1u);
                }
                for (uint32_t tid = 0u; tid < kGroupSize; ++tid) {
                    cur[tid] = scratch[(tid + 1u) & (kGroupSize - 1u)];
                }
            }
            for (uint32_t tid = 0u; tid < kGroupSize; ++tid) {
                expect(all(got[base + tid] == cur[tid]));
            }
        }
    };

    "gpu_bug3_sparse_hash_table_work_queue_and_indirect_convergence"_test = [&] {
        // Simulates a hierarchical sparse-grid discovery & frontier expansion pipeline:
        //   - Open-addressing hash table (Buffer<uint> keys + Buffer<uint4> payloads)
        //   - CAS insert/probe Callable with loop + early $break/$return + retry counter
        //   - Warp-aggregated queue push + double-buffered work queues
        //   - IndirectDispatchBuffer driving subsequent frontier passes until convergence
        static constexpr uint32_t kTableCap = 4096u;
        constexpr uint32_t kQueueCap = 4096u;
        constexpr uint32_t kSeedCount = 32u;
        static constexpr uint32_t kMaxDepth = 4u;

        auto d_keys = device.create_buffer<uint32_t>(kTableCap);
        auto d_vals = device.create_buffer<uint4>(kTableCap);
        auto d_queue_a = device.create_buffer<GpuWorkItem>(kQueueCap);
        auto d_queue_b = device.create_buffer<GpuWorkItem>(kQueueCap);
        auto d_counts = device.create_buffer<uint32_t>(4u);// [0]=in_cnt, [1]=out_cnt, [2]=inserted, [3]=retries
        auto d_indirect = device.create_indirect_dispatch_buffer(1u);

        Callable hash32 = [](UInt x) noexcept -> UInt {
            x ^= x >> 16u;
            x *= 0x7feb352du;
            x ^= x >> 15u;
            x *= 0x846ca68bu;
            x ^= x >> 16u;
            return x;
        };

        // Insert key into open-addressing hash table; returns slot if newly inserted,
        // 0xfffffffeu if already present, 0xffffffffu on failure.
        Callable try_insert = [&hash32](BufferUInt keys, BufferUInt counts, UInt key) noexcept -> UInt {
            auto h = hash32(key) & (kTableCap - 1u);
            $for (probe, 0u, 64u) {
                auto slot = (h + probe) & (kTableCap - 1u);
                auto cur = keys.read(slot);
                $if (cur == key) {
                    $return(0xfffffffeu);
                };
                $if (cur == 0xffffffffu) {
                    auto prev = keys.atomic(slot).compare_exchange(0xffffffffu, key);
                    $if (prev == 0xffffffffu) {
                        $return(slot);
                    };
                    $if (prev == key) {
                        $return(0xfffffffeu);
                    };
                    counts.atomic(3u).fetch_add(1u);
                };
            };
            return def(0xffffffffu);
        };

        auto expand_shader = device.compile<1>(
            [&try_insert](BufferUInt keys, BufferUInt4 vals,
                          BufferVar<GpuWorkItem> q_in, BufferVar<GpuWorkItem> q_out,
                          BufferUInt counts) noexcept {
                set_block_size(64u, 1u, 1u);
                auto gid = dispatch_x();
                auto in_cnt = counts.read(0u);
                auto has_item = gid < in_cnt;
                auto item = def<GpuWorkItem>();
                auto emit_children = def(false);
                auto slot = def(0xffffffffu);
                $if (has_item) {
                    item = q_in.read(gid);
                    slot = try_insert(keys, counts, item.key);
                    $if (slot < kTableCap) {
                        vals.write(slot, make_uint4(item.key, item.level, item.payload, 1u));
                        counts.atomic(2u).fetch_add(1u);
                        emit_children = item.level + 1u < kMaxDepth;
                    };
                };

                // Each newly inserted non-leaf node emits 2 children via warp aggregation.
                auto child_count = ite(emit_children, 2u, 0u);
                auto warp_total = warp_active_sum(child_count);
                auto warp_offset = warp_prefix_sum(child_count);
                auto base_idx = def(0u);
                $if (warp_is_first_active_lane()) {
                    $if (warp_total > 0u) {
                        base_idx = counts.atomic(1u).fetch_add(warp_total);
                    };
                };
                base_idx = warp_read_first_active_lane(base_idx);

                $if (emit_children) {
                    auto dst = base_idx + warp_offset;
                    $for (c, 0u, 2u) {
                        auto child = def<GpuWorkItem>();
                        child.key = (item.key << 1u) + c + 1u;
                        child.level = item.level + 1u;
                        child.payload = item.payload * 3u + c;
                        child.pad = 0u;
                        q_out.write(dst + c, child);
                    };
                };
            });

        auto prep_indirect = device.compile<1>([](BufferUInt counts, IndirectDispatchBufferVar ind) noexcept {
            set_block_size(32u, 1u, 1u);
            $if (dispatch_x() == 0u) {
                auto next_cnt = counts.read(1u);
                counts.write(0u, next_cnt);
                counts.write(1u, 0u);
                ind.set_dispatch_count(ite(next_cnt > 0u, 1u, 0u));
                $if (next_cnt > 0u) {
                    ind.set_kernel(0u, make_uint3(64u, 1u, 1u), make_uint3(next_cnt, 1u, 1u), 0u);
                };
            };
        });

        // Initialize table to EMPTY and seed queue A with 32 roots (keys 1..32, level 0)
        // Binary tree of depth kMaxDepth=4 from 32 distinct roots? Use keys (root << 8) + 1 so subtrees are disjoint!
        std::vector<uint32_t> init_keys(kTableCap, 0xffffffffu);
        std::vector<uint4> init_vals(kTableCap, make_uint4(0u));
        std::vector<GpuWorkItem> init_q(kQueueCap);
        for (uint32_t i = 0u; i < kSeedCount; ++i) {
            init_q[i] = GpuWorkItem{.key = (i + 1u) << 8u, .level = 0u, .payload = i + 1u, .pad = 0u};
        }
        // Expected total nodes: 32 * (1 + 2 + 4 + 8) = 32 * 15 = 480 nodes!
        constexpr uint32_t kExpectedNodes = kSeedCount * ((1u << kMaxDepth) - 1u);
        std::array<uint32_t, 4u> init_counts{0u, kSeedCount, 0u, 0u};

        stream << d_keys.copy_from(init_keys.data())
               << d_vals.copy_from(init_vals.data())
               << d_queue_a.copy_from(init_q.data())
               << d_counts.copy_from(init_counts.data())
               << prep_indirect(d_counts, d_indirect).dispatch(1u);

        bool ping = true;
        uint32_t iterations_to_converge = 0u;
        std::array<uint32_t, 4u> host_counts{};
        for (uint32_t step = 0u; step < 8u; ++step) {
            if (ping) {
                stream << expand_shader(d_keys, d_vals, d_queue_a, d_queue_b, d_counts).dispatch(d_indirect);
            } else {
                stream << expand_shader(d_keys, d_vals, d_queue_b, d_queue_a, d_counts).dispatch(d_indirect);
            }
            stream << prep_indirect(d_counts, d_indirect).dispatch(1u)
                   << d_counts.copy_to(host_counts.data())
                   << synchronize();
            ping = !ping;
            iterations_to_converge = step + 1u;
            if (host_counts[0u] == 0u) { break; }
        }

        LUISA_INFO("[{}] sparse queue test: converged_iters={}, remaining={}, inserted={}/{}, retries={}",
                   *backend, iterations_to_converge, host_counts[0u],
                   host_counts[2u], kExpectedNodes, host_counts[3u]);
        expect(host_counts[0u] == 0u);
        expect(iterations_to_converge == kMaxDepth);
        expect(host_counts[2u] == kExpectedNodes);
        expect(host_counts[3u] < kExpectedNodes);

        // Verify every single inserted slot has matching key/val!
        std::vector<uint32_t> got_keys(kTableCap);
        std::vector<uint4> got_vals(kTableCap);
        stream << d_keys.copy_to(got_keys.data())
               << d_vals.copy_to(got_vals.data())
               << synchronize();
        uint32_t populated = 0u;
        for (uint32_t s = 0u; s < kTableCap; ++s) {
            if (got_keys[s] != 0xffffffffu) {
                ++populated;
                expect(got_vals[s].x == got_keys[s]);
                expect(got_vals[s].w == 1u);
            }
        }
        expect(populated == kExpectedNodes);
    };

    // Reduced `kernel_060b96249426367b` shape: an unconditional-latch loop whose
    // `pdom.immediate_postdom(header)` is loop-internal (`check_exit`). While
    // restructure_cfg collected the loop by forward dominance it swallowed the
    // whole post-loop subtree into OpLoopMerge, so the subgroup collectives
    // below ran before the lanes that left the loop reconverged, and Vulkan
    // native XIR -> SPIR-V diverged from the DX12 / CPU reference.
    "divergent_loop_internal_postdom_post_loop_warp_collectives"_test = [&] {
        constexpr uint32_t N = 32u;
        auto d_total = device.create_buffer<uint32_t>(N);
        auto d_lane0 = device.create_buffer<uint32_t>(N);
        auto d_lane31 = device.create_buffer<uint32_t>(N);
        auto d_acc = device.create_buffer<uint32_t>(N);
        auto shader = device.compile<1>([](BufferUInt total, BufferUInt lane0,
                                          BufferUInt lane31, BufferUInt acc_out) noexcept {
            set_block_size(32u, 1u, 1u);
            auto l = dispatch_x();
            auto acc = def(0u);
            auto cnt_a = def((l % 4u) + 1u);
            auto cnt_b = def(l % 3u);
            $loop {
                $if (cnt_a == 0u) {
                    $if (cnt_b == 0u) {
                        $break;
                    };
                    cnt_b -= 1u;
                } $else {
                    cnt_a -= 1u;
                };
                acc += (l + 1u);
            };
            auto warp_total = warp_active_sum(acc);
            auto first = warp_read_lane(acc, 0u);
            auto last = warp_read_lane(acc, 31u);
            total.write(l, warp_total);
            lane0.write(l, first);
            lane31.write(l, last);
            acc_out.write(l, acc);
        });

        std::vector<uint32_t> h_total(N);
        std::vector<uint32_t> h_lane0(N);
        std::vector<uint32_t> h_lane31(N);
        std::vector<uint32_t> h_acc(N);
        stream << shader(d_total, d_lane0, d_lane31, d_acc).dispatch(N)
               << d_total.copy_to(h_total.data())
               << d_lane0.copy_to(h_lane0.data())
               << d_lane31.copy_to(h_lane31.data())
               << d_acc.copy_to(h_acc.data())
               << synchronize();

        std::vector<uint32_t> exp_acc(N, 0u);
        uint32_t exp_total = 0u;
        for (uint32_t l = 0u; l < N; ++l) {
            exp_acc[l] = ((l % 4u) + 1u + (l % 3u)) * (l + 1u);
            exp_total += exp_acc[l];
        }
        for (uint32_t l = 0u; l < N; ++l) {
            expect(h_acc[l] == exp_acc[l]) << "lane " << l;
            expect(h_total[l] == exp_total) << "lane " << l;
            expect(h_lane0[l] == exp_acc.front()) << "lane " << l;
            expect(h_lane31[l] == exp_acc.back()) << "lane " << l;
        }
    };

    // A loop with an early `return` next to a normal `break`: `post_loop` does
    // not post-dominate the header, so a forward dominance collection in
    // restructure_cfg swallowed the post-loop block into the loop construct.
    // The early return is uniformly false at runtime, so the post-loop warp
    // collectives must see all 32 converged lanes. The flag is a runtime
    // argument (always 0), not a compile-time constant, so XIR constant
    // folding cannot erase the early-return exit before restructure_cfg.
    "divergent_loop_with_early_return_post_loop_warp_collectives"_test = [&] {
        constexpr uint32_t N = 32u;
        auto d_total = device.create_buffer<uint32_t>(N);
        auto d_lane0 = device.create_buffer<uint32_t>(N);
        auto d_acc = device.create_buffer<uint32_t>(N);
        auto shader = device.compile<1>([](BufferUInt total, BufferUInt lane0,
                                          BufferUInt acc_out, UInt early_ret_flag) noexcept {
            set_block_size(32u, 1u, 1u);
            auto l = dispatch_x();
            auto iter = def(0u);
            auto acc = def(0u);
            $loop {
                $if (early_ret_flag == 1u) {
                    $return();
                };
                $if (iter >= (l % 6u) + 1u) {
                    $break;
                };
                iter += 1u;
                acc += (l + 1u);
            };
            auto warp_total = warp_active_sum(acc);
            auto first = warp_read_lane(acc, 0u);
            total.write(l, warp_total);
            lane0.write(l, first);
            acc_out.write(l, acc);
        });

        std::vector<uint32_t> h_total(N);
        std::vector<uint32_t> h_lane0(N);
        std::vector<uint32_t> h_acc(N);
        stream << shader(d_total, d_lane0, d_acc, 0u).dispatch(N)
               << d_total.copy_to(h_total.data())
               << d_lane0.copy_to(h_lane0.data())
               << d_acc.copy_to(h_acc.data())
               << synchronize();

        std::vector<uint32_t> exp_acc(N, 0u);
        uint32_t exp_total = 0u;
        for (uint32_t l = 0u; l < N; ++l) {
            exp_acc[l] = ((l % 6u) + 1u) * (l + 1u);
            exp_total += exp_acc[l];
        }
        for (uint32_t l = 0u; l < N; ++l) {
            expect(h_acc[l] == exp_acc[l]) << "lane " << l;
            expect(h_total[l] == exp_total) << "lane " << l;
            expect(h_lane0[l] == exp_acc.front()) << "lane " << l;
        }
    };

    return 0;
}
