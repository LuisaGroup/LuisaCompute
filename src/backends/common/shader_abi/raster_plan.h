#pragma once

#include <array>
#include <luisa/ast/function.h>
#include <luisa/dsl/raster/raster_interpolation.h>
#include <luisa/runtime/raster/raster_state.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/vstl/common.h>
#include <luisa/vstl/md5.h>

namespace lc::raster {
using namespace luisa::compute;

enum class Stage : uint8_t { vertex,
                             fragment };
enum class Depth : uint8_t { none,
                             any,
                             greater_equal,
                             less_equal };

inline constexpr uint32_t kPrintCapacity = 1024u * 1024u;

// Stable, padding-free representation for pipeline keys and shader archives.
// Attributes keep stream-major order. Offsets are byte offsets in packed streams.
struct AttributeLayout {
    VertexAttributeType semantic{};
    uint8_t storage{};
    uint8_t stream{};
    uint8_t offset{};
    [[nodiscard]] PixelFormat format() const noexcept { return static_cast<PixelFormat>(storage); }
    // The input assembler requires at most DWORD alignment, even for
    // four-component formats. Keep the packed offsets supplied by MeshFormat.
    [[nodiscard]] size_t alignment() const noexcept {
        auto align = pixel_format_align(format());
        return align > 4u ? 4u : align;
    }
    [[nodiscard]] uint32_t channels() const noexcept { return pixel_format_channel_count(format()); }
    [[nodiscard]] const Type *element() const noexcept;
    [[nodiscard]] bool operator==(const AttributeLayout &) const noexcept = default;
};

struct MeshLayout {
    // An AOT signature uses the same on-disk record as a fixed layout. The
    // reserved stream count denotes a list of semantic/numeric-class pairs
    // with no physical offsets or strides.
    static constexpr uint8_t kDeferredStreams = UINT8_MAX;
    std::array<AttributeLayout, kVertexAttributeCount> attributes{};
    std::array<uint8_t, 4u> strides{};
    uint8_t stream_count{};
    uint8_t attribute_count{};
    [[nodiscard]] bool operator==(const MeshLayout &) const noexcept = default;
    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] bool matches(const MeshFormat &mesh) const noexcept;
    [[nodiscard]] bool deferred() const noexcept { return stream_count == kDeferredStreams; }
    [[nodiscard]] bool accepts(const MeshLayout &draw) const noexcept;
    [[nodiscard]] bool consumes(VertexAttributeType semantic) const noexcept;
    [[nodiscard]] auto inputs() const noexcept {
        return luisa::span{attributes}.first(attribute_count);
    }
};
static_assert(sizeof(MeshLayout) == 38u);

// Build a packed, physical layout. Empty formats describe draws with no
// vertex buffers and are legal only when the deferred signature requires none.
[[nodiscard]] luisa::string make_mesh_layout(const MeshFormat &mesh, MeshLayout &layout) noexcept;

// Compile-time mapping only. The runtime pipeline and the serialized mesh
// layout retain their original semantic locations and packed stream offsets.
struct VertexInputs {
    bool explicit_fields{};
    std::array<uint32_t, kVertexAttributeCount> fields{};
    uint32_t vertex_id{5u};
    uint32_t instance_id{6u};
    [[nodiscard]] luisa::string_view map(const MeshLayout &mesh, const Type *type) noexcept;
    [[nodiscard]] MeshLayout deferred_layout(const Type *type) const noexcept;
};

enum class ColorClass : uint8_t { floating,
                                  sint,
                                  uint };
[[nodiscard]] inline ColorClass color_class(const Type *type) noexcept {
    if (type->is_vector()) { type = type->element(); }
    return type->is_uint32() ? ColorClass::uint : type->is_int32() ? ColorClass::sint :
                                                                     ColorClass::floating;
}
[[nodiscard]] const Type *format_element(PixelFormat format) noexcept;

struct Interface {
    MeshLayout mesh;
    uint8_t color_count{};
    Depth depth{};
    std::array<ColorClass, 8u> colors{};
    uint16_t varying_locations{};
    uint16_t varying_components{};
    uint32_t fragment_storage_resources{};
    [[nodiscard]] bool valid() const noexcept {
        for (auto i = 0u; i < colors.size(); ++i) {
            if (colors[i] > ColorClass::uint || (i >= color_count && colors[i] != ColorClass::floating)) { return false; }
        }
        return varying_components >= varying_locations && varying_components <= 4u * varying_locations && mesh.valid() && color_count <= 8u && depth <= Depth::less_equal;
    }
};
static_assert(sizeof(Interface) == 56u);

struct Root {
    const Type *type;
    uint32_t index;// index in the owning XIR stage, including payload at zero
    Stage stage;
    Usage usage;
};

struct Varying {
    const Type *type;
    RasterInterpolation interpolation;
    [[nodiscard]] bool operator==(const Varying &) const noexcept = default;
};

struct PlanDiagnostic {
    Stage stage{};
    luisa::string message;
};

// Both APIs bind captures first, then the dynamic arguments of vertex and
// fragment stages, in that order. AST uids and XIR argument indices are local
// to a stage. Never use a uid as an index into the combined descriptor layout.
struct Plan {
    MeshLayout mesh;
    Function vertex;
    Function fragment;
    luisa::vector<Root> roots;
    vstd::vector<Argument> bindings;
    luisa::vector<Varying> varyings;// excludes position
    luisa::fixed_vector<const Type *, 8u> colors;
    vstd::MD5 type_hash;
    Stage diagnostic_stage{};
    luisa::string diagnostic;
    [[nodiscard]] Interface interface_layout(Depth depth, uint32_t storage_resources = 0u) const noexcept {
        Interface result{mesh, static_cast<uint8_t>(colors.size()), depth};
        for (auto i = 0u; i < colors.size(); ++i) { result.colors[i] = color_class(colors[i]); }
        for (auto v : varyings) {
            ++result.varying_locations;
            result.varying_components += v.type->is_vector() ? v.type->dimension() : 1u;
        }
        result.fragment_storage_resources = storage_resources;
        return result;
    }
    // The compiler can be called with different options than the planner.
    [[nodiscard]] PlanDiagnostic validate(const ShaderOption &option) const noexcept;
    [[nodiscard]] Function function(Stage stage) const noexcept {
        return stage == Stage::vertex ? vertex : fragment;
    }
    [[nodiscard]] uint64_t hash(const ShaderOption &option) const noexcept;
};

[[nodiscard]] Plan make_plan(const MeshFormat &mesh, Function vertex, Function fragment,
                             const ShaderOption &option) noexcept;
[[nodiscard]] vstd::MD5 type_hash(luisa::span<const Type *const> types) noexcept;

}// namespace lc::raster
