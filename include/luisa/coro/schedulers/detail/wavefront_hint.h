#pragma once

#include <algorithm>
#include <limits>
#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/coro_graph.h>
#include <luisa/coro/radix_sort.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/device.h>

namespace luisa::compute::coro::detail {

// The queue fixes the continuation, hence the physical key column. All
// queues share scratch, even when they select different columns. Neither
// scheduling nor budgeting treats a diagnostic field name as a binding.
struct WavefrontHintPlan {
    using Sort = radix_sort::instance<Buffer<uint>, ByteBuffer, uint, uint, uint>;
    luisa::vector<size_t> fields;
    luisa::vector<size_t> sort_by_node;
    luisa::vector<luisa::string> names;
    uint key_range{};

    [[nodiscard]] bool enabled() const noexcept { return !fields.empty(); }
    [[nodiscard]] bool at(size_t node) const noexcept {
        return node < sort_by_node.size() && sort_by_node[node] < fields.size();
    }

    template<typename Config>
    [[nodiscard]] static WavefrontHintPlan resolve(
        const CoroGraph &graph, const CoroFrameDesc &frame,
        size_t node_count, const Config &config, uint warp_size,
        bool exact_queue_counts = true) noexcept {
        WavefrontHintPlan plan;
        if (config.hint_fields.empty()) { return plan; }
        if (!exact_queue_counts) {
            LUISA_WARNING("Wavefront hint sort requires exact per-queue counts.");
            return plan;
        }
        plan.sort_by_node.resize(node_count, static_cast<size_t>(-1));
        for (auto &&name : config.hint_fields) {
            auto matched = false;
            auto added = false;
            for (auto *node : graph.nodes_by_name(name)) {
                if (node->domain_id != 0u || node->index == 0u || node->index >= node_count) {
                    continue;
                }
                matched = true;
                if (plan.at(node->index)) { continue; }
                auto field = graph.exported_field(node->index, "coro_hint", Type::of<uint>());
                if (!field || *field >= frame.frame_field_count() ||
                    frame.frame_field_type(*field) != Type::of<uint>()) {
                    LUISA_WARNING("Continuation '{}' at node {} requires a uint 'coro_hint' "
                                  "export on every incoming suspension.", name, node->index);
                    continue;
                }
                auto found = std::find(plan.fields.begin(), plan.fields.end(), *field);
                plan.sort_by_node[node->index] = static_cast<size_t>(found - plan.fields.begin());
                if (found == plan.fields.end()) { plan.fields.emplace_back(*field); }
                added = true;
            }
            if (added) { plan.names.emplace_back(name); }
            if (!matched) { LUISA_WARNING("Missing root hint continuation '{}'.", name); }
        }
        if (!plan.enabled()) { return {}; }
        LUISA_ASSERT(config.hint_range > 0u, "Wavefront hint range must be positive.");
        auto size = config.hint_partition_size;
        auto partitions = size == 0u ? 1u :
                                       config.thread_count / size + uint(config.thread_count % size != 0u);
        auto range = static_cast<uint64_t>(config.hint_range) * partitions;
        LUISA_ASSERT(range > 0u && range <= std::numeric_limits<uint>::max(),
                     "Invalid wavefront hint key range {}.", range);
        // The small-range bucket pass is subgroup independent.
        if (range > radix_sort::hist_block_size && warp_size != radix_sort::warp_size) {
            LUISA_WARNING("Radix hint sort needs {}-lane subgroups, got {}.",
                          radix_sort::warp_size, warp_size);
            return {};
        }
        plan.key_range = static_cast<uint>(range);
        return plan;
    }

    template<typename Config>
    [[nodiscard]] auto compile(
        Device &device, const CoroFrameStorageLayout &layout, const Config &config,
        radix_sort::temp_storage &scratch, luisa::string_view label) const noexcept {
        luisa::vector<Sort> sorts;
        sorts.reserve(fields.size());
        using Read = Callable<uint(uint, Buffer<uint>, ByteBuffer, uint, uint, uint)>;
        Read keep_index = [](UInt index, BufferUInt values, ByteBufferVar, UInt, UInt, UInt) noexcept {
            return values.read(index);
        };
        auto small = key_range <= radix_sort::hist_block_size;
        for (auto field : fields) {
            Read get_hint = [layout, soa = config.global_memory_soa, field](
                                UInt index, BufferUInt values, ByteBufferVar frame,
                                UInt capacity, UInt range, UInt partition_size) noexcept {
                auto slot = values.read(index);
                auto hint = coro_frame_read_field<uint>(frame, slot, capacity,
                                                        layout, soa, static_cast<uint>(field));
                auto partition = def(0u);
                $if (partition_size != 0u) { partition = slot / partition_size; };
                return hint + partition * range;
            };
            auto high_bit = 31u;
            if (!small) {
                while ((key_range >> high_bit) == 0u) { --high_bit; }
            }
            sorts.emplace_back(device, config.thread_count, scratch, &get_hint, &keep_index,
                               &get_hint, small ? 1u : 0u,
                               std::min<uint>(key_range, radix_sort::hist_block_size),
                               0u, high_bit, label, true, config.shader_option);
        }
        return sorts;
    }
};

}// namespace luisa::compute::coro::detail
