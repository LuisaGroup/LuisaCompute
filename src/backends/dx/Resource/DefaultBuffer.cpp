#include <Resource/DefaultBuffer.h>
namespace lc::dx {
DefaultBuffer::DefaultBuffer(
    Device *device,
    uint64 byteSize,
    GpuAllocator *allocator,
    D3D12_RESOURCE_STATES initState,
    bool shared_adaptor,
    char const *name)
    : Buffer(device),
      allocHandle(allocator),
      byteSize(byteSize),
      initState(initState) {
    auto heap_flags = shared_adaptor ? D3D12_HEAP_FLAG_SHARED : D3D12_HEAP_FLAG_NONE;
    ID3D12Heap *heap = nullptr;
    uint64 offset = 0u;
    if (allocator) {
        allocHandle.allocateHandle = allocHandle.allocator->AllocateBufferHeap(
            device, name ? name : "default buffer", byteSize, D3D12_HEAP_TYPE_DEFAULT, &heap, &offset, heap_flags);
        _is_heap_resource = true;
    }
    auto prop = CD3DX12_HEAP_PROPERTIES(D3D12_HEAP_TYPE_DEFAULT);
    constexpr auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (initState == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE && device->feature_check.enhanced_barriers_supported()) {
        // The legacy creation APIs strip the AS flag required by enhanced barriers.
        DxPtr<ID3D12Device10> device10;
        ThrowIfFailed(device->device->QueryInterface(IID_PPV_ARGS(device10.GetAddressOf())));
        auto desc = CD3DX12_RESOURCE_DESC1::Buffer(byteSize, uav | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE);
        if (allocator) {
            ThrowIfFailed(device10->CreatePlacedResource2(
                heap, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0u, nullptr,
                IID_PPV_ARGS(&allocHandle.resource)));
        } else {
            ThrowIfFailed(device10->CreateCommittedResource3(
                &prop, heap_flags, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0u, nullptr,
                IID_PPV_ARGS(&allocHandle.resource)));
        }
    } else {
        auto desc = CD3DX12_RESOURCE_DESC::Buffer(byteSize, uav);
        if (allocator) {
            ThrowIfFailed(device->device->CreatePlacedResource(
                heap, offset, &desc, initState, nullptr, IID_PPV_ARGS(&allocHandle.resource)));
        } else {
            ThrowIfFailed(device->device->CreateCommittedResource(
                &prop, heap_flags, &desc, initState, nullptr, IID_PPV_ARGS(&allocHandle.resource)));
        }
    }
}
DefaultBuffer::DefaultBuffer(
    Device *device,
    uint64 byteSize,
    ID3D12Resource *resource,
    D3D12_RESOURCE_STATES initState)
    : Buffer(device),
      allocHandle(nullptr),
      byteSize(byteSize),
      initState(initState) {
    allocHandle.resource = resource;
}
vstd::optional<D3D12_SHADER_RESOURCE_VIEW_DESC> DefaultBuffer::GetColorSrvDesc(bool isRaw) const {
    return GetColorSrvDesc(0, byteSize, isRaw);
}
vstd::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> DefaultBuffer::GetColorUavDesc(bool isRaw) const {
    return GetColorUavDesc(0, byteSize, isRaw);
}
vstd::optional<D3D12_SHADER_RESOURCE_VIEW_DESC> DefaultBuffer::GetColorSrvDesc(uint64 offset, uint64 byteSize, bool isRaw) const {
    return GetColorSrvDescBase(offset, byteSize, isRaw);
}
vstd::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> DefaultBuffer::GetColorUavDesc(uint64 offset, uint64 byteSize, bool isRaw) const {
    return GetColorUavDescBase(offset, byteSize, isRaw);
}
DefaultBuffer::~DefaultBuffer() {
}
}// namespace lc::dx
