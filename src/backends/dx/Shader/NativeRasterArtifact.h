#pragma once

#include <Shader/ShaderSerializer.h>
#include <raster_plan.h>

namespace lc::dx {

inline constexpr uint64_t kRasterDxilMagic = 0x313058445258434cull;// LCXRDX01

inline constexpr uint32_t kRasterCodegenRevision = 17u;

struct RasterHeaderDXIL {
    uint64_t checksum{};
    uint64_t magic{kRasterDxilMagic};
    uint64_t key{};
    uint64_t features{};
    uint64_t root_bytes{};
    uint64_t vertex_bytes{};
    uint64_t fragment_bytes{};
    vstd::MD5 types{};
    raster::Interface layout{};
    uint32_t abi{};
    uint32_t shader_model{};
    uint32_t properties{};
    uint32_t arguments{};
    uint32_t printers{};
    uint32_t bindless{};
    uint32_t validation{};
    uint32_t captures{};
    uint32_t barycentrics{};
    uint32_t revision{kRasterCodegenRevision};
};
static_assert(sizeof(RasterHeaderDXIL) == 168u && std::is_trivially_copyable_v<RasterHeaderDXIL>);

struct RasterArtifactDXIL {
    RasterHeaderDXIL header;
    vstd::vector<shader_abi::Property> properties;
    vstd::vector<SavedArgument> arguments;
    vstd::vector<std::pair<vstd::string, Type const *>> printers;
    vstd::span<const std::byte> root;
    luisa::vector<std::byte> vertex;
    luisa::vector<std::byte> fragment;
};

[[nodiscard]] vstd::vector<std::byte> encode_raster_dxil(const RasterArtifactDXIL &artifact) noexcept;

// Only the root signature is borrowed and is consumed during shader creation.
[[nodiscard]] bool decode_raster_dxil(vstd::span<const std::byte> bytes,
                                      luisa::span<const Type *const> types, size_t captures,
                                      luisa::optional<uint64_t> key, uint32_t model, uint64_t features,
                                      RasterArtifactDXIL &out) noexcept;

}// namespace lc::dx
