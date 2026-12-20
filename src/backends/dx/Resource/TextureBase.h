#pragma once
#include <Resource/Resource.h>
#include <Resource/GpuAllocator.h>
#include <luisa/runtime/rhi/pixel.h>
namespace lc::dx {
using namespace luisa::compute;
class TextureBase : public Resource {
protected:
    uint width;
    uint height;
    GFXFormat format;
    TextureDimension dimension;
    uint depth;
    uint mip;
    bool allowUAV;
#ifdef LUISA_ENABLE_XIR
    // One bit per uninitialized placed RTV/DSV mip. Fits in the padding
    // before initState. A submitted clear or copy must survive the first draw.
    mutable std::atomic<uint16_t> _pending_raster_mips{};
#endif
    mutable std::atomic<D3D12_RESOURCE_STATES> initState;
    //	vstd::unique_ptr<std::atomic<D3D12_BARRIER_LAYOUT>> layouts;
    D3D12_UNORDERED_ACCESS_VIEW_DESC GetColorUavDescBase(uint targetMipLevel) const;
    D3D12_RENDER_TARGET_VIEW_DESC GetRenderTargetDescBase(uint mipOffset) const;
    D3D12_SHADER_RESOURCE_VIEW_DESC GetColorSrvDescBase(uint mipOffset) const;
    uint GetGlobalSRVIndexBase(uint mipOffset, std::mutex &allocMtx, vstd::unordered_map<uint, uint> &srvIdcs) const;
    uint GetGlobalUAVIndexBase(uint mipLevel, std::mutex &allocMtx, vstd::unordered_map<uint, uint> &uavIdcs) const;
    D3D12_RESOURCE_DESC GetResourceDescBase(bool allowUav, bool allowSimul, bool allowRaster, bool reserved) const;
    D3D12_RESOURCE_DESC GetResourceDescBase(uint3 size, uint mip, bool allowUav, bool allowSimul, bool allowRaster, bool reserved) const;

public:
    //	vstd::span<std::atomic<D3D12_BARRIER_LAYOUT>> Layouts() const;
    static GFXFormat ToGFXFormat(PixelFormat format);
    static PixelFormat ToPixelFormat(GFXFormat format);
    uint Width() const { return width; }
    uint Height() const { return height; }
    GFXFormat Format() const { return format; }
    TextureDimension Dimension() const { return dimension; }
    uint Depth() const { return depth; }
    uint Mip() const { return mip; }
    [[nodiscard]] bool is_array() const noexcept {
        return dimension == TextureDimension::Tex2DArray || dimension == TextureDimension::Cubemap;
    }
    [[nodiscard]] uint3 mip_extent(uint level) const noexcept;
    [[nodiscard]] bool is_full_mip(uint level, uint3 offset, uint3 size) const noexcept;
#ifdef LUISA_ENABLE_XIR
    bool claim_raster_mip(uint level) const noexcept {
        static_assert(D3D12_REQ_MIP_LEVELS <= 16u);
        if (level >= D3D12_REQ_MIP_LEVELS) [[unlikely]] { return false; }
        auto bit = static_cast<uint16_t>(1u << level);
        if (!(_pending_raster_mips.load(std::memory_order_relaxed) & bit)) { return false; }
        return (_pending_raster_mips.fetch_and(static_cast<uint16_t>(~bit), std::memory_order_relaxed) & bit) != 0u;
    }
#endif
    virtual uint GetGlobalSRVIndex(uint mipOffset = 0) const;
    virtual uint GetGlobalUAVIndex(uint mipLevel) const;
    virtual bool AllowSimulAccess() const { return false; }
    virtual D3D12_SHADER_RESOURCE_VIEW_DESC GetColorSrvDesc(uint mipOffset = 0) const;
    virtual D3D12_UNORDERED_ACCESS_VIEW_DESC GetColorUavDesc(uint targetMipLevel) const;
    virtual D3D12_DEPTH_STENCIL_VIEW_DESC GetDepthDesc() const;
    virtual D3D12_RENDER_TARGET_VIEW_DESC GetRenderTargetDesc(uint mipOffset = 0) const;
    TextureBase(
        Device *device,
        uint width,
        uint height,
        GFXFormat format,
        TextureDimension dimension,
        uint depth,
        uint mip,
        D3D12_RESOURCE_STATES initState,
        bool allowUAV);
    virtual ~TextureBase() override;
    virtual bool AllowUAV() const {
        return allowUAV && !(format == GFXFormat_R8G8B8A8_UNorm_SRGB || format == GFXFormat_BC7_UNorm_SRGB);
    }
    TextureBase(TextureBase &&) = delete;
    KILL_COPY_CONSTRUCT(TextureBase)
};
}// namespace lc::dx
