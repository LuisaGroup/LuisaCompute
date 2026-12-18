#pragma once

#include <algorithm>
#include <limits>
#include <optional>
#include <luisa/backends/ext/batch_copy_cmd.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/command_list.h>

namespace luisa::compute::transfer {

// A row of blocks is a row of texels for uncompressed formats. All fields
// except rows, image_rows and dst_y are in bytes.
struct CopyLayout {
    uint64_t row_bytes;
    uint64_t row_pitch;
    uint64_t rows;
    uint64_t image_rows;
    uint64_t dst_x_bytes;
    uint64_t dst_y;
    uint64_t span_bytes;
};

[[nodiscard]] inline std::optional<CopyLayout> checked_layout(
    PixelStorage storage, const BufferToTextureCopyRegion &r, uint3 mip_size,
    uint64_t range_offset, uint64_t range_size) noexcept {
    const auto unit = checked_pixel_storage_size(storage, make_uint3(1u));
    if (unit.status != PixelStorageSizeStatus::SUCCESS || unit.size == 0u) { return {}; }
    const auto block = pixel_storage_block_size(storage);
    const auto p = r.texture_offset;
    const auto e = r.texture_extent;
    const auto length = r.buffer_row_length;
    const auto height = r.buffer_image_height;
    if (any(e == 0u) || any(p > mip_size) || any(e > mip_size - p) ||
        p.x % block.x || p.y % block.y ||
        (e.x % block.x && p.x + e.x != mip_size.x) ||
        (e.y % block.y && p.y + e.y != mip_size.y) ||
        (length && (length < e.x || length % block.x)) ||
        (height && (height < e.y || height % block.y)) ||
        r.buffer_offset % unit.size || r.buffer_offset < range_offset ||
        r.buffer_offset - range_offset > range_size ||
        range_size > UINT64_MAX - range_offset) { return {}; }
    auto blocks = [](uint64_t n, uint32_t b) noexcept { return (n + b - 1u) / b; };
    const auto bytes = blocks(e.x, block.x) * unit.size;
    const auto pitch = length ? blocks(length, block.x) * unit.size : bytes;
    const auto rows = blocks(e.y, block.y);
    const auto image_rows = height ? blocks(height, block.y) : rows;
    // Only the final row's live bytes need to be inside the tracked range.
    // Rows per slice and depth are both at most UINT32_MAX, so their
    // product fits in uint64_t. Check the pitch product before multiplying.
    const auto last_row = (e.z - 1ull) * image_rows + rows - 1u;
    const auto available = range_size - (r.buffer_offset - range_offset);
    if (bytes > available || last_row > (available - bytes) / pitch) { return {}; }
    return CopyLayout{bytes, pitch, rows, image_rows, p.x / block.x * unit.size,
                      p.y / block.y, last_row * pitch + bytes};
}

inline void validate_batch(const BatchBufferToTextureCopyCommand &cmd,
                           size_t buffer_size, size_t levels, PixelStorage storage) noexcept {
    LUISA_ASSERT(cmd.storage() == storage && cmd.max_mip_level() < levels,
                 "Invalid batch texture copy storage or mip level.");
    LUISA_ASSERT(cmd.buffer_range_offset() <= buffer_size &&
                     cmd.buffer_range_size() <= buffer_size - cmd.buffer_range_offset(),
                 "Batch texture copy range exceeds source buffer.");
}

[[nodiscard]] inline uint3 mip_extent(uint3 size, uint level) noexcept {
    const auto mip = size >> level;
    return make_uint3(std::max(mip.x, 1u), std::max(mip.y, 1u), std::max(mip.z, 1u));
}

[[nodiscard]] inline CopyLayout layout(const BatchBufferToTextureCopyCommand &cmd,
                                      const BufferToTextureCopyRegion &r, uint3 size) noexcept {
    const auto mip_size = mip_extent(size, r.mip_level);
    auto result = checked_layout(cmd.storage(), r, mip_size,
                                 cmd.buffer_range_offset(), cmd.buffer_range_size());
    LUISA_ASSERT(result.has_value(), "Invalid buffer-to-texture copy region at mip {}.", r.mip_level);
    return *result;
}

// Single-region uploads and batches use the same coordinates, physical
// block units and mip bounds. Keep the one-region path allocation-free.
template<typename Visitor>
inline void visit_upload(const BatchBufferToTextureCopyCommand &cmd, size_t bytes,
                         size_t levels, PixelStorage storage, uint3 size,
                         Visitor &&visit) noexcept {
    if (cmd.regions().empty()) { return; }
    validate_batch(cmd, bytes, levels, storage);
    for (auto const &r : cmd.regions()) { visit(r, layout(cmd, r, size)); }
}

template<typename Visitor>
inline void visit_upload(const BufferToTextureCopyCommand &cmd, size_t bytes,
                         size_t levels, PixelStorage storage, uint3 size,
                         Visitor &&visit) noexcept {
    LUISA_ASSERT(cmd.storage() == storage && cmd.level() < levels,
                 "Invalid buffer upload storage or mip level.");
    const auto dims = mip_extent(size, cmd.level());
    BufferToTextureCopyRegion r{cmd.buffer_offset(), 0u, 0u, cmd.level(),
                                cmd.texture_offset(), cmd.size()};
    auto copy = checked_layout(storage, r, dims, 0u, bytes);
    LUISA_ASSERT(copy.has_value(), "Invalid buffer upload at mip {}.", cmd.level());
    visit(r, *copy);
}

struct Signal {
    uint64_t handle;
    uint64_t value;
};

// A stream signal always refers to the whole submission, even if it occurs
// before the last copy or the backend splits the submission into chunks.
// Avoid allocations and command moves on the normal path with no signals.
[[nodiscard]] inline auto take_signals(CommandList::CommandContainer &commands) noexcept {
    luisa::fixed_vector<Signal, 4u> signals;
    auto end = std::remove_if(commands.begin(), commands.end(), [&](auto const &c) noexcept {
        if (c->tag() != Command::Tag::ECustomCommand) { return false; }
        auto custom = static_cast<const CustomCommand *>(c.get());
        if (custom->custom_cmd_uuid() != to_underlying(CustomCommandUUID::STREAM_SIGNAL_EVENT)) {
            return false;
        }
        auto signal = static_cast<const StreamSignalEventCommand *>(custom);
        if (signal->event_handle() != 0u) {
            signals.emplace_back(Signal{signal->event_handle(), signal->fence_value()});
        }
        return true;
    });
    commands.erase(end, commands.end());
    return signals;
}

}// namespace luisa::compute::transfer
