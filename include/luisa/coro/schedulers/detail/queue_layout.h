#pragma once

#include <bit>
#include <cstdint>
#include <limits>

#include <luisa/core/logging.h>

namespace luisa::compute::coro::detail {

// Queue tickets are monotonically increasing uint32_t counters. A ring
// length that divides 2^32 makes the physical index continuous across
// wrap. Logical capacity stays exact, including non-power-of-two pools.
// A dispatch that consumes and refills the same queue must keep both
// generations addressable until even its last workgroup has read its slot.
[[nodiscard]] inline uint32_t coro_ring_slots(uint32_t capacity,
                                              bool self_enqueue) noexcept {
    auto slots = std::bit_ceil(uint64_t{capacity} * (self_enqueue ? 2u : 1u));
    LUISA_ASSERT(capacity != 0u && slots <= std::numeric_limits<uint32_t>::max(),
                 "Invalid coroutine ring size for {} slots (self enqueue: {}).",
                 capacity, self_enqueue);
    return static_cast<uint32_t>(slots);
}

// Device queue descriptors use 32-bit offsets into flat buffers.
[[nodiscard]] inline uint32_t coro_reserve_slots(uint32_t &offset,
                                                uint64_t count) noexcept {
    LUISA_ASSERT(count <= std::numeric_limits<uint32_t>::max() - offset,
                 "Coroutine buffer offset overflow: {} + {}.", offset, count);
    auto begin = offset;
    offset += static_cast<uint32_t>(count);
    return begin;
}

}// namespace luisa::compute::coro::detail
