#include <Resource/ExternalDepth.h>
#include <Resource/DepthBuffer.h>
#include <Resource/DescriptorHeap.h>
#include <luisa/core/logging.h>
namespace lc::dx {
ExternalDepth::ExternalDepth(
    ID3D12Resource *res,
    Device *device,
    uint width,
    uint height,
    luisa::compute::DepthFormat format,
    D3D12_RESOURCE_STATES initState)
    : TextureBase{
          device, width, height,
          DepthBuffer::GetDepthFormat(format),
          TextureDimension::Tex2D, 1, 1, initState, false},
      resource{res} {
}
D3D12_DEPTH_STENCIL_VIEW_DESC ExternalDepth::GetDepthDesc() const {
    D3D12_DEPTH_STENCIL_VIEW_DESC dsv;
    dsv.Format = static_cast<DXGI_FORMAT>(format);
    dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    dsv.Flags = D3D12_DSV_FLAG_NONE;
    dsv.Texture2D.MipSlice = 0;
    return dsv;
}
uint ExternalDepth::GetGlobalSRVIndex(uint mipOffset) const {
    std::lock_guard lck(allocMtx);
    if (srvIdx != ~0u) return srvIdx;
    srvIdx = device->global_heap->AllocateIndex();
    device->global_heap->CreateSRV(
        GetResource(),
        GetColorSrvDesc(),
        srvIdx);
    return srvIdx;
}
D3D12_SHADER_RESOURCE_VIEW_DESC ExternalDepth::GetColorSrvDesc(uint mipOffset) const {
    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc;
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    switch (format) {
        case GFXFormat_D16_UNorm:
            srvDesc.Format = DXGI_FORMAT_R16_UNORM;
            break;
        case GFXFormat_D24_UNorm_S8_UInt:
            srvDesc.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
            break;
        case GFXFormat_D32_Float:
            srvDesc.Format = DXGI_FORMAT_R32_FLOAT;
            break;
        case GFXFormat_D32_Float_S8X24_UInt:
            srvDesc.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
            break;
        default: LUISA_DEBUG_ASSERT(false, "Unknown depth format."); break;
    }
    srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srvDesc.Texture2D.MostDetailedMip = 0;
    srvDesc.Texture2D.MipLevels = 1;
    srvDesc.Texture2D.PlaneSlice = 0;
    srvDesc.Texture2D.ResourceMinLODClamp = 0.0f;
    return srvDesc;
}
ExternalDepth::~ExternalDepth() {
    if (srvIdx != ~0u) device->global_heap->ReturnIndex(srvIdx);
}
}// namespace lc::dx
