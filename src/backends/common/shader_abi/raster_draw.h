#pragma once

#include "raster_plan.h"
#include "../raster_pipeline_state.h"
#include <algorithm>
#include <luisa/backends/ext/raster_cmd.h>
#include <luisa/core/logging.h>

namespace lc::raster {

[[nodiscard]] inline bool read_only_depth(const RasterState &state) noexcept {
    if (state.depth_state.enable_depth && state.depth_state.write) { return false; }
    auto &s = state.stencil_state;
    auto keep = [](const StencilFaceOp &face) noexcept {
        return face.stencil_fail_op == StencilOp::Keep && face.depth_fail_op == StencilOp::Keep &&
               face.pass_op == StencilOp::Keep;
    };
    return !s.enable_stencil || !s.write_mask || (keep(s.front_face_op) && keep(s.back_face_op));
}

// A sampled view can reach any mip from its base. Bindless membership
// must be checked against the encoded table, not a future pending update.
template<typename Captures, typename Overlaps>
[[nodiscard]] inline bool reads_attachment(const DrawRasterSceneCommand &draw, Captures captures,
                                           Argument::Texture target, Overlaps overlaps) noexcept {
    auto reads = [&](const Argument &arg) noexcept {
        return ((arg.tag == Argument::Tag::TEXTURE && arg.texture.level <= target.level) ||
                arg.tag == Argument::Tag::BINDLESS_ARRAY) && overlaps(arg, target.handle);
    };
    return std::ranges::any_of(captures, reads) || std::ranges::any_of(draw.arguments(), reads);
}

[[nodiscard]] inline const DrawRasterSceneCommand *as_draw(const Command &cmd) noexcept {
    if (cmd.tag() != Command::Tag::ECustomCommand ||
        static_cast<const CustomCommand &>(cmd).custom_cmd_uuid() != luisa::to_underlying(CustomCommandUUID::RASTER_DRAW_SCENE)) {
        return nullptr;
    }
    auto draw = static_cast<const DrawRasterSceneCommand *>(&cmd);
    return draw->is_native_shader() ? nullptr : draw;
}

struct DrawRange {
    uint32_t count{};
    uint64_t handle{invalid_resource_handle};
    uint64_t offset{};
    [[nodiscard]] bool indexed() const noexcept { return handle != invalid_resource_handle; }
    [[nodiscard]] uint64_t size_bytes() const noexcept { return count * sizeof(uint32_t); }
};

[[nodiscard]] inline DrawRange draw_range(const RasterMesh &mesh) noexcept {
    return luisa::visit([]<typename T>(const T &index) noexcept -> DrawRange {
        if constexpr (std::is_same_v<T, uint32_t>) {
            return {.count = index};
        } else {
            using Element = buffer_element_t<T>;
            LUISA_ASSERT(index && index.stride() == sizeof(Element) && index.size() <= UINT32_MAX,
                         "Raster index view requires tightly packed 32-bit indices and a valid count.");
            return {static_cast<uint32_t>(index.size()), index.handle(), index.offset_bytes()};
        }
    }, mesh.index());
}

[[nodiscard]] inline bool has_primitives(const DrawRasterSceneCommand &draw) noexcept {
    for (auto &mesh : draw.scene()) {
        if (mesh.instance_count() && draw_range(mesh).count) { return true; }
    }
    return false;
}

[[nodiscard]] inline MeshLayout draw_mesh_layout(const MeshLayout &shader, const MeshFormat &format) noexcept {
    if (!shader.deferred()) {
        LUISA_ASSERT(shader.matches(format), "Draw-time MeshFormat does not match the raster shader.");
        return shader;
    }
    MeshLayout mesh{};
    auto error = make_mesh_layout(format, mesh);
    LUISA_ASSERT(error.empty(), "Invalid draw-time MeshFormat: {}", error);
    LUISA_ASSERT(shader.accepts(mesh), "Draw-time MeshFormat is missing a required semantic or its numeric class differs.");
    return mesh;
}

struct Attachments {
    uint32_t width{};
    uint32_t height{};
    DepthFormat depth{DepthFormat::None};

    void add(uint32_t w, uint32_t h) noexcept {
        LUISA_ASSERT(w && h && (!width || (width == w && height == h)),
                     "Raster attachments must have identical nonzero mip dimensions.");
        width = w;
        height = h;
    }

    static void validate_blend(uint32_t count, auto &&blendable) noexcept {
        for (auto i = 0u; i < count; ++i) {
            LUISA_ASSERT(blendable(i), "Raster color target {} does not support blending.", i);
        }
    }

    static void validate_color(const Interface &layout, uint32_t index, PixelFormat format) noexcept {
        if (index >= layout.color_count) { return; }// Attachment count is diagnosed by validate().
        LUISA_ASSERT(layout.colors[index] == color_class(format_element(format)), "Raster color output {} numeric class does not match the attachment format.", index);
    }
    void validate(const Interface &layout, const DrawRasterSceneCommand &draw) const noexcept {
        LUISA_ASSERT(!draw.is_native_shader(), "Expected an XIR raster draw.");
        LUISA_ASSERT(draw.rtv_texs().size() == layout.color_count,
                     "Raster shader returns {} color targets, draw binds {}.",
                     layout.color_count, draw.rtv_texs().size());
        LUISA_ASSERT(layout.color_count || depth != DepthFormat::None,
                     "A raster draw without color outputs requires a depth/stencil attachment.");
        auto &state = draw.raster_state();
        auto triangles = state.topology == TopologyType::Triangle;
        LUISA_ASSERT(state.topology != TopologyType::Point || state.fill_mode == FillMode::Solid,
                     "Wireframe fill requires triangle or line topology.");
        LUISA_ASSERT(!state.conservative || (triangles && state.fill_mode == FillMode::Solid),
                     "Conservative rasterization requires solid triangles.");
        LUISA_ASSERT(!state.depth_state.enable_depth || depth != DepthFormat::None,
                     "Depth testing requires a depth attachment.");
        LUISA_ASSERT(!state.stencil_state.enable_stencil ||
                         depth == DepthFormat::D24S8 || depth == DepthFormat::D32S8A24,
                     "Stencil testing requires a stencil-bearing depth attachment.");
        auto v = draw.viewport();
        LUISA_ASSERT(width && height, "Raster draw has no render target.");
        LUISA_ASSERT(v.size.x && v.size.y && v.start.x < width && v.start.y < height &&
                         v.size.x <= width - v.start.x && v.size.y <= height - v.start.y,
                     "Raster viewport must be nonempty and inside the render target.");
    }
};

template<typename BufferSize>
inline void validate_mesh(const MeshLayout &layout, const RasterMesh &mesh, BufferSize &&buffer_size) noexcept {
    auto streams = mesh.vertex_buffers();
    LUISA_ASSERT(streams.size() == layout.stream_count, "Raster vertex stream count mismatch.");
    for (auto input : layout.inputs()) {
        auto &stream = streams[input.stream];
        auto align = input.alignment();
        LUISA_ASSERT(stream.offset() % align == 0u && stream.stride() % align == 0u,
                     "Raster vertex stream {} offset and stride must be aligned to {} bytes.", input.stream, align);
    }
    auto range = draw_range(mesh);
    if (!range.indexed()) {
        LUISA_ASSERT(mesh.vertex_offset() >= 0, "Non-indexed raster draw has a negative vertex offset.");
    } else {
        auto size = buffer_size(range.handle);
        LUISA_ASSERT(range.offset <= size && range.size_bytes() <= size - range.offset &&
                         range.offset % sizeof(uint32_t) == 0u,
                     "Raster index buffer view is out of bounds or misaligned.");
    }
    for (auto i = 0u; i < streams.size(); ++i) {
        auto &view = streams[i];
        auto required = layout.strides[i];
        LUISA_ASSERT(view.stride() >= required && view.size() >= required,
                     "Raster vertex stream {} requires at least {} bytes per vertex.", i, required);
        auto size = buffer_size(view.handle());
        LUISA_ASSERT(view.offset() <= size && view.size() <= size - view.offset(),
                     "Raster vertex buffer view {} is out of bounds.", i);
        if (!range.indexed() && range.count) {
            auto available = (view.size() - required) / view.stride() + 1u;
            auto first = static_cast<uint32_t>(mesh.vertex_offset());
            LUISA_ASSERT(first < available && range.count <= available - first,
                         "Non-indexed raster draw exceeds vertex stream {}.", i);
        }
    }
}

}// namespace lc::raster
