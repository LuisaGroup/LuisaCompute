#include "LCDevice.h"
#include "../../common/tile_xir_kernel.h"
#ifndef LUISA_ENABLE_XIR
#include "../../common/hlsl/tile_codegen.h"
#endif

namespace lc::dx {

ShaderCreationInfo LCDevice::create_tile_kernel(const ShaderOption &option, const tile::Function &kernel,
                                                const tile::CompileOptions &tile_options,
                                                tile::KernelMetadata &metadata) noexcept {
    auto warp_size = static_cast<uint32_t>(compute_warp_size());
#ifdef LUISA_ENABLE_XIR
    // Native profile: TileIR -> XIR -> AST -> native DXIL. The HLSL shortcut for
    // bounded native MMA programs (`hlsl::create_tile_kernel_via_hlsl`) does not
    // exist here, so every Tile program takes the AST route and reports it through
    // the `XIR/DXIL` realization label.
    auto config = backend_detail::GPUTileTargetConfig{
        .warp_size = warp_size,
        .max_block_size = 1024u,
        .max_local_bytes = 64u * 1024u,
        .backend_label = "XIR/DXIL"};
    return backend_detail::create_tile_kernel_via_ast(this, option, kernel, tile_options, metadata, config);
#else
    auto native_selected = false;
    auto info = hlsl::create_tile_kernel_via_hlsl(
        this, option, kernel, tile_options, metadata,
        {.warp_size = warp_size, .max_block_size = 1024u, .max_shared_memory = 32u * 1024u, .backend_label = "HLSL/DXIL"},
        native_selected);
    if (native_selected) { return info; }
    auto config = backend_detail::GPUTileTargetConfig{
        .warp_size = warp_size,
        .max_block_size = 1024u,
        .max_local_bytes = 64u * 1024u,
        .backend_label = "HLSL/DXIL"};
    return backend_detail::create_tile_kernel_via_ast(this, option, kernel, tile_options, metadata, config);
#endif
}

}// namespace lc::dx