#pragma once

#include <luisa/core/basic_types.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace luisa::compute::coro {

/// A proven upper bound on the number of auxiliary work items emitted by one
/// invocation of a named main-coroutine continuation. The scheduler uses
/// these bounds for admission control; they are semantic contracts rather
/// than measured estimates.
struct WavefrontCoroAuxiliaryProducer {
    luisa::string continuation;
    uint max_emitted_per_invocation{0u};
};

/// Returns whether a queue with occupancy `queued` can run every invocation
/// of a producer without exceeding `capacity`, assuming the producer obeys
/// its per-invocation emission bound. Both factors of the product are 32-bit,
/// so the 64-bit multiplication is exact and cannot overflow.
[[nodiscard]] constexpr bool wavefront_auxiliary_queue_can_admit(
    uint capacity, uint queued, uint producer_invocations,
    uint max_emitted_per_invocation) noexcept {
    return queued <= capacity &&
           static_cast<uint64_t>(producer_invocations) *
                   max_emitted_per_invocation <=
               static_cast<uint64_t>(capacity - queued);
}

/// A scheduler-visible side work queue fed by coroutine continuations.
///
/// The producer-side storage and publication operation are deliberately left
/// typed and owned by the client. This interface only exposes the host-side
/// queue protocol needed to co-schedule that work with coroutine
/// continuations. Implementations must obey the following temporal contract:
///
///  1. reset() makes the device and host counts zero before producers run;
///  2. enqueue_count_readback() appends a device-to-host count copy;
///  3. host_count() is read only after the stream has synchronized that copy;
///  4. host_count() is the TOTAL number of live items sharing this capacity;
///     it equals the sum of stage_host_count() over all stages;
///  5. dispatch_stage() consumes exactly the selected stage's observed count.
///     An item may terminate or move to another stage (including itself), but
///     may not duplicate itself. All transitions and count changes precede
///     the next readback on the same stream;
///  6. prepare_for_producer() may reorder storage, without changing live work,
///     to make the admitted number of free slots available to the producer.
///  7. before admission, prepare_for_admission() may reclaim/reorder storage
///     without changing capacity, items, or any stage count. Afterwards,
///     host_available_slots() reports materializable producer storage A,
///     with 0 <= A <= capacity() - host_count(). This need not include dead
///     holes which the client's allocator deliberately leaves unreclaimed.
///
/// Stage indices are stable for the lifetime of the registration. Each stage
/// competes separately with main continuations by cardinality. If a main
/// producer is blocked by total occupancy, admission_stage() supplies a
/// non-empty stage to advance toward releasing capacity. The default chooses
/// the first non-empty stage, so registration order expresses drain priority.
/// Stage transitions need no additional admission: they retain the same slot.
///
/// Every producer must enforce its declared emission bound independently of
/// scheduling. Given the invariant q <= C, admission requires n * b <= C - q;
/// and also n * b <= A for the prepared materializable storage. Therefore the
/// next occupancy q' <= q + n * b <= C. The scheduler checks
/// this predicate before every producer dispatch and validates observed queue
/// counts after every synchronization.
/// An empty queue must materialize its full capacity during admission
/// preparation, preserving the existing bounded-producer progress guarantee.
/// Both preparation hooks enqueue work on the same stream as the producer;
/// they must not execute semantic stages or change observed queue populations.
/// Defaults retain the original fully reclaimable C - q contract.
///
/// The default stage methods preserve the original single-stage protocol:
/// dispatch() consumes all items and leaves device and host counts zero.
/// Multi-stage implementations override dispatch_stage(); their dispatch()
/// is not called by the scheduler. Storage and payload types remain client
/// owned and independent of any renderer-specific state.
template<typename... Args>
class WavefrontCoroAuxiliaryWork {

public:
    virtual ~WavefrontCoroAuxiliaryWork() noexcept = default;

    [[nodiscard]] virtual luisa::string_view name() const noexcept = 0;
    [[nodiscard]] virtual uint capacity() const noexcept = 0;
    [[nodiscard]] virtual luisa::span<const WavefrontCoroAuxiliaryProducer>
    producers() const noexcept = 0;

    virtual void reset(Stream &stream) noexcept = 0;
    virtual void enqueue_count_readback(Stream &stream) noexcept = 0;
    virtual void encode_reset(Stream &stream, CommandList &commands) noexcept {
        if (!commands.empty()) { stream << commands.commit(); }
        reset(stream);
    }
    virtual void encode_count_readback(Stream &stream, CommandList &commands) noexcept {
        if (!commands.empty()) { stream << commands.commit(); }
        enqueue_count_readback(stream);
    }
    [[nodiscard]] virtual uint host_count() const noexcept = 0;
    [[nodiscard]] virtual uint stage_count() const noexcept { return 1u; }
    [[nodiscard]] virtual luisa::string_view stage_name(uint stage) const noexcept {
        LUISA_ASSERT(stage == 0u, "Invalid single-stage auxiliary index {}.", stage);
        return name();
    }
    [[nodiscard]] virtual uint stage_host_count(uint stage) const noexcept {
        LUISA_ASSERT(stage == 0u, "Invalid single-stage auxiliary index {}.", stage);
        return host_count();
    }
    [[nodiscard]] virtual uint admission_stage() const noexcept {
        for (auto i = 0u; i < stage_count(); ++i) {
            if (stage_host_count(i) != 0u) { return i; }
        }
        return stage_count();
    }
    // A continuation may read a result published by this auxiliary queue.
    // Drain its live work before admitting the named consumer.
    [[nodiscard]] virtual bool drain_before(luisa::string_view) const noexcept { return false; }
    virtual void prepare_for_admission(Stream &) noexcept {}
    virtual void encode_prepare_for_admission(Stream &stream, CommandList &commands) noexcept {
        if (!commands.empty()) { stream << commands.commit(); }
        prepare_for_admission(stream);
    }
    [[nodiscard]] virtual uint host_available_slots() const noexcept {
        return capacity() - host_count();
    }
    [[nodiscard]] virtual bool try_predict_stage_transition(uint) noexcept {
        return false;
    }
    [[nodiscard]] virtual bool stage_blocks_async_domain(
        uint /*stage*/, luisa::string_view /*domain*/) const noexcept {
        return false;
    }
    virtual void prepare_for_producer(Stream &, uint) noexcept {}
    virtual void encode_prepare_for_producer(Stream &stream, CommandList &commands, uint required) noexcept {
        if (!commands.empty()) { stream << commands.commit(); }
        prepare_for_producer(stream, required);
    }
    virtual void dispatch_stage(
        uint stage, Stream &stream,
        luisa::compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept {
        LUISA_ASSERT(stage == 0u, "Invalid single-stage auxiliary index {}.", stage);
        dispatch(stream, args...);
    }
    virtual void encode_dispatch_stage(
        uint stage, Stream &stream, CommandList &commands,
        luisa::compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept {
        if (!commands.empty()) { stream << commands.commit(); }
        dispatch_stage(stage, stream, args...);
    }
    virtual void dispatch(
        Stream &stream,
        luisa::compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept = 0;
};

}// namespace luisa::compute::coro
