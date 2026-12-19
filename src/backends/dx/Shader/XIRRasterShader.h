#pragma once

#include <Shader/Shader.h>
#include <raster_plan.h>
#include <condition_variable>
#include <mutex>

namespace lc::dx {

struct RasterArtifactDXIL;

class XIRRasterShader final : public Shader {
public:
    struct PipelineKey {
        std::array<DXGI_FORMAT, 8u> colors{};
        DXGI_FORMAT depth{};
        RasterState state{};
        raster::MeshLayout mesh{};
        [[nodiscard]] bool operator==(const PipelineKey &other) const noexcept;
        [[nodiscard]] uint64_t hash() const noexcept;
    };

private:
    Device *_device;
    raster::Interface _layout;
    uint64_t _key;
    bool _cache;
    luisa::vector<std::byte> _vertex;
    luisa::vector<std::byte> _fragment;
    vstd::vector<Argument> _bindings;
    std::mutex _mutex;
    std::condition_variable _pipeline_ready;
    luisa::unordered_map<PipelineKey, ComPtr<ID3D12PipelineState>> _pipelines;

    [[nodiscard]] ComPtr<ID3D12PipelineState> _create_pipeline(const PipelineKey &key) const noexcept;

public:
    XIRRasterShader(Device *device, RasterArtifactDXIL &&artifact, ComPtr<ID3D12RootSignature> root,
                    vstd::vector<Argument> &&bindings, bool cache) noexcept;
    [[nodiscard]] Tag get_tag() const noexcept override { return Tag::RasterShader; }
    [[nodiscard]] auto &layout() const noexcept { return _layout; }
    [[nodiscard]] luisa::span<const Argument> bindings() const noexcept { return _bindings; }
    [[nodiscard]] ID3D12PipelineState *pipeline(const PipelineKey &key) noexcept;
};

}// namespace lc::dx
