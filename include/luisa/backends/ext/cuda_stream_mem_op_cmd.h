#pragma once

// CUDA-only batched stream memory operations (CustomCommandUUID::CUDA_STREAM_MEM_OP).
//
// Encodes a batch of `cuStreamBatchMemOp` operations on one stream:
//   - WRITE_VALUE_32 / WRITE_VALUE_64        (cuStreamWriteValue32/64 equivalents)
//   - WAIT_VALUE_32_GEQ / WAIT_VALUE_32_EQ   (cuStreamWaitValue32 equivalents)
//   - FLUSH_REMOTE_WRITES                    (CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES)
//   - ATOMIC_REDUCTION_ADD/OR/AND_32/64      (CUDA 13.5 `CU_STREAM_MEM_OP_ATOMIC_REDUCTION`)
//
// Every entry names a buffer handle of the recording device plus a byte offset;
// the target address is resolved by the CUDA command encoder at encode time.
// Atomic reductions require CUDA 13.5 headers, driver >= 13.5 and the
// `CU_DEVICE_ATTRIBUTE_ATOMIC_REDUCTION_SUPPORTED` device attribute; the encoder
// fails closed (LUISA_ERROR_WITH_LOCATION) when a requested op is unsupported.
// Non-CUDA backends reject the command UUID as unsupported.

#include <cstdint>
#include <cstddef>
#include <utility>

#include <luisa/ast/usage.h>
#include <luisa/backends/ext/registry.h>
#include <luisa/core/basic_types.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/command.h>

namespace luisa::compute {

class CUDAStreamMemOpCommand final : public CustomDispatchCommand,
                                     public vstd::IOperatorNewBase {

public:
    enum struct Op : uint32_t {
        WRITE_VALUE_32,
        WRITE_VALUE_64,
        WAIT_VALUE_32_GEQ,
        WAIT_VALUE_32_EQ,
        FLUSH_REMOTE_WRITES,
        ATOMIC_REDUCTION_ADD_32,
        ATOMIC_REDUCTION_OR_32,
        ATOMIC_REDUCTION_AND_32,
        ATOMIC_REDUCTION_ADD_64,
        ATOMIC_REDUCTION_OR_64,
        ATOMIC_REDUCTION_AND_64,
    };

    struct Entry {
        Op op{Op::WRITE_VALUE_32};
        /// Buffer handle of the recording device (`invalid_resource_handle`
        /// only for FLUSH_REMOTE_WRITES, which names no buffer).
        uint64_t buffer_handle{invalid_resource_handle};
        /// Byte offset inside the target buffer.
        size_t byte_offset{0u};
        /// Value written / waited for / reduced with.
        uint64_t value{0u};
        /// Extra driver flags for the operation (0 by default; for waits this
        /// is OR-ed with the op's own GEQ/EQ flag, e.g. CU_STREAM_WAIT_VALUE_FLUSH).
        uint32_t flags{0u};
    };

private:
    luisa::vector<Entry> _entries;

    [[nodiscard]] static constexpr size_t op_access_bytes(Op op) noexcept {
        switch (op) {
            case Op::WRITE_VALUE_64:
            case Op::ATOMIC_REDUCTION_ADD_64:
            case Op::ATOMIC_REDUCTION_OR_64:
            case Op::ATOMIC_REDUCTION_AND_64: return 8u;
            default: return 4u;
        }
    }

    template<typename Visitor>
    void _traverse(Visitor &visitor) const noexcept {
        for (auto &&entry : _entries) {
            if (entry.op == Op::FLUSH_REMOTE_WRITES) { continue; }
            if (entry.buffer_handle == invalid_resource_handle) { continue; }
            Argument::Buffer buffer{
                .handle = entry.buffer_handle,
                .offset = entry.byte_offset,
                .size = op_access_bytes(entry.op)};
            // Writes and atomic reductions are read-modify-write accesses; a
            // wait is conservatively treated the same way so command reorder
            // never moves a writer across a wait.
            visitor.visit(buffer, Usage::READ_WRITE);
        }
    }

public:
    explicit CUDAStreamMemOpCommand(luisa::vector<Entry> entries) noexcept
        : _entries{std::move(entries)} {}

    ~CUDAStreamMemOpCommand() noexcept override = default;

    [[nodiscard]] StreamTag stream_tag() const noexcept override { return StreamTag::COPY; }

    [[nodiscard]] uint64_t custom_cmd_uuid() const noexcept override {
        return luisa::to_underlying(CustomCommandUUID::CUDA_STREAM_MEM_OP);
    }

    [[nodiscard]] uint3 max_dispatch_size() const noexcept override {
        return uint3{1u, 1u, 1u};
    }

    [[nodiscard]] luisa::span<const Entry> entries() const noexcept { return luisa::span{_entries}; }
    [[nodiscard]] bool empty() const noexcept { return _entries.empty(); }

    using CustomDispatchCommand::traverse_arguments;

    void traverse_arguments(MutableArgumentVisitor &visitor) noexcept override {
        _traverse(visitor);
    }

    void traverse_arguments(ArgumentVisitor &visitor) const noexcept override {
        _traverse(visitor);
    }
};

}// namespace luisa::compute
