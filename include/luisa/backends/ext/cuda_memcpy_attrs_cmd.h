#pragma once

// CUDA-only attributed asynchronous memcpy (CustomCommandUUID::CUDA_MEMCPY_WITH_ATTRS).
//
// Wraps CUDA 13.5's `cuMemcpyWithAttributesAsync` / `CUmemcpyAttributes`:
//   - direction: HOST_TO_BUFFER, BUFFER_TO_HOST, BUFFER_TO_BUFFER
//   - prefer_overlap_with_compute -> CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE
//   - src_access_order -> CUmemcpySrcAccessOrder (DEFAULT maps to STREAM)
//
// Requires CUDA 13.5 headers and driver >= 13.5; the encoder fails closed
// (LUISA_ERROR_WITH_LOCATION) on older drivers. Non-CUDA backends reject the
// command UUID as unsupported.

#include <cstddef>
#include <cstdint>
#include <utility>

#include <luisa/ast/usage.h>
#include <luisa/backends/ext/registry.h>
#include <luisa/core/basic_types.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/rhi/command.h>

namespace luisa::compute {

class CUDAMemcpyWithAttrsCommand final : public CustomDispatchCommand,
                                        public vstd::IOperatorNewBase {

public:
    enum struct Direction : uint32_t {
        HOST_TO_BUFFER,
        BUFFER_TO_HOST,
        BUFFER_TO_BUFFER,
    };

    enum struct SrcAccessOrder : uint32_t {
        /// Stream-ordered source access (maps to CU_MEMCPY_SRC_ACCESS_ORDER_STREAM).
        DEFAULT,
        STREAM,
        DURING_API_CALL,
        ANY,
    };

private:
    Direction _direction{Direction::HOST_TO_BUFFER};
    uint64_t _dst_buffer{invalid_resource_handle};
    size_t _dst_offset{0u};
    uint64_t _src_buffer{invalid_resource_handle};
    size_t _src_offset{0u};
    void *_host_ptr{nullptr};
    size_t _size{0u};
    bool _prefer_overlap_with_compute{true};
    SrcAccessOrder _src_access_order{SrcAccessOrder::DEFAULT};

public:
    CUDAMemcpyWithAttrsCommand(Direction direction,
                               uint64_t dst_buffer, size_t dst_offset,
                               uint64_t src_buffer, size_t src_offset,
                               void *host_ptr, size_t size,
                               bool prefer_overlap_with_compute = true,
                               SrcAccessOrder src_access_order = SrcAccessOrder::DEFAULT) noexcept
        : _direction{direction},
          _dst_buffer{dst_buffer},
          _dst_offset{dst_offset},
          _src_buffer{src_buffer},
          _src_offset{src_offset},
          _host_ptr{host_ptr},
          _size{size},
          _prefer_overlap_with_compute{prefer_overlap_with_compute},
          _src_access_order{src_access_order} {}

    /// Host memory -> device buffer.
    [[nodiscard]] static CUDAMemcpyWithAttrsCommand host_to_buffer(
        uint64_t dst_buffer, size_t dst_offset, const void *src_host, size_t size,
        bool prefer_overlap_with_compute = true,
        SrcAccessOrder src_access_order = SrcAccessOrder::DEFAULT) noexcept {
        return CUDAMemcpyWithAttrsCommand{
            Direction::HOST_TO_BUFFER, dst_buffer, dst_offset,
            invalid_resource_handle, 0u,
            const_cast<void *>(src_host), size,
            prefer_overlap_with_compute, src_access_order};
    }

    /// Device buffer -> host memory.
    [[nodiscard]] static CUDAMemcpyWithAttrsCommand buffer_to_host(
        uint64_t src_buffer, size_t src_offset, void *dst_host, size_t size,
        bool prefer_overlap_with_compute = true,
        SrcAccessOrder src_access_order = SrcAccessOrder::DEFAULT) noexcept {
        return CUDAMemcpyWithAttrsCommand{
            Direction::BUFFER_TO_HOST, invalid_resource_handle, 0u,
            src_buffer, src_offset,
            dst_host, size,
            prefer_overlap_with_compute, src_access_order};
    }

    /// Device buffer -> device buffer.
    [[nodiscard]] static CUDAMemcpyWithAttrsCommand buffer_to_buffer(
        uint64_t dst_buffer, size_t dst_offset,
        uint64_t src_buffer, size_t src_offset, size_t size,
        bool prefer_overlap_with_compute = true,
        SrcAccessOrder src_access_order = SrcAccessOrder::DEFAULT) noexcept {
        return CUDAMemcpyWithAttrsCommand{
            Direction::BUFFER_TO_BUFFER, dst_buffer, dst_offset,
            src_buffer, src_offset,
            nullptr, size,
            prefer_overlap_with_compute, src_access_order};
    }

    ~CUDAMemcpyWithAttrsCommand() noexcept override = default;

    [[nodiscard]] StreamTag stream_tag() const noexcept override { return StreamTag::COPY; }

    [[nodiscard]] uint64_t custom_cmd_uuid() const noexcept override {
        return luisa::to_underlying(CustomCommandUUID::CUDA_MEMCPY_WITH_ATTRS);
    }

    [[nodiscard]] uint3 max_dispatch_size() const noexcept override {
        return uint3{1u, 1u, 1u};
    }

    [[nodiscard]] Direction direction() const noexcept { return _direction; }
    [[nodiscard]] uint64_t dst_buffer() const noexcept { return _dst_buffer; }
    [[nodiscard]] size_t dst_offset() const noexcept { return _dst_offset; }
    [[nodiscard]] uint64_t src_buffer() const noexcept { return _src_buffer; }
    [[nodiscard]] size_t src_offset() const noexcept { return _src_offset; }
    [[nodiscard]] const void *src_host() const noexcept { return _host_ptr; }
    [[nodiscard]] void *dst_host() const noexcept { return _host_ptr; }
    [[nodiscard]] void *host_pointer() const noexcept { return _host_ptr; }
    [[nodiscard]] size_t size() const noexcept { return _size; }
    [[nodiscard]] bool prefer_overlap_with_compute() const noexcept { return _prefer_overlap_with_compute; }
    [[nodiscard]] SrcAccessOrder src_access_order() const noexcept { return _src_access_order; }

    using CustomDispatchCommand::traverse_arguments;

    void traverse_arguments(MutableArgumentVisitor &visitor) noexcept override {
        _traverse(visitor);
    }

    void traverse_arguments(ArgumentVisitor &visitor) const noexcept override {
        _traverse(visitor);
    }

private:
    template<typename Visitor>
    void _traverse(Visitor &visitor) const noexcept {
        // `MutableArgumentVisitor::visit` takes a non-const lvalue, so build
        // named locals instead of passing temporaries.
        switch (_direction) {
            case Direction::HOST_TO_BUFFER: {
                Argument::Buffer dst{
                    .handle = _dst_buffer, .offset = _dst_offset, .size = _size};
                visitor.visit(dst, Usage::WRITE);
                break;
            }
            case Direction::BUFFER_TO_HOST: {
                Argument::Buffer src{
                    .handle = _src_buffer, .offset = _src_offset, .size = _size};
                visitor.visit(src, Usage::READ);
                break;
            }
            case Direction::BUFFER_TO_BUFFER: {
                Argument::Buffer src{
                    .handle = _src_buffer, .offset = _src_offset, .size = _size};
                Argument::Buffer dst{
                    .handle = _dst_buffer, .offset = _dst_offset, .size = _size};
                visitor.visit(src, Usage::READ);
                visitor.visit(dst, Usage::WRITE);
                break;
            }
        }
    }
};

}// namespace luisa::compute
