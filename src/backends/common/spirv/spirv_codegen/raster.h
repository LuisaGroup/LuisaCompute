#pragma once

#include "entry.h"
#include "kernel_argument_layout.h"
#include "../../xir/raster_stage.h"

namespace lc::spirv {

struct SpirvRasterDiagnostic {
    raster::Stage stage{};
    luisa::string phase;
    luisa::string message;
};

struct SpirvRasterStage {
    luisa::optional<SpirvRasterDiagnostic> error;
    raster::StageInfo info;
    SpirvKernelArgumentLayoutPlan layout;
    struct Range {
        size_t begin{};
        size_t end{};
    };
    luisa::vector<Range> resources;
    luisa::vector<uint32_t> metadata_indices;
    luisa::unordered_map<const xir::Value *, spv::Id> projections;
    luisa::fixed_vector<spv::Id, 8u> outputs;
    spv::Id depth{};
    spv::Id primitive{};
    spv::Id front{};
    spv::Id helper{};
    spv::Id barycentrics{};
    uint32_t printer_offset{};
    bool writes{};
    SpirvRasterFeatureMask required_features{};
};

// Only the compiler can populate the immutable validated modules. The
// artifact writer can consume these exact bytes without validating a third
// copy. Bytes read from disk always go through the independent decoder.
struct SpirvRasterResult {
private:
    friend class SpirvCodegenEntry;
    SpirvResult _vertex;
    SpirvResult _fragment;
    SpirvRasterFeatureMask _required_features{};

    luisa::vector<SpirvRasterDiagnostic> _diagnostics;
    raster::Depth _depth{};
    uint32_t _fragment_storage_resources{};

public:
    [[nodiscard]] uint32_t fragment_storage_resources() const noexcept { return _fragment_storage_resources; }
    [[nodiscard]] raster::Depth depth() const noexcept { return _depth; }
    [[nodiscard]] luisa::span<const SpirvRasterDiagnostic> diagnostics() const noexcept { return _diagnostics; }
    [[nodiscard]] bool succeeded() const noexcept {
        return _diagnostics.empty() && !_vertex.spv_bin.empty() && !_fragment.spv_bin.empty();
    }
    [[nodiscard]] const SpirvResult &vertex() const noexcept { return _vertex; }
    [[nodiscard]] const SpirvResult &fragment() const noexcept { return _fragment; }
    [[nodiscard]] SpirvRasterFeatureMask required_raster_features() const noexcept { return _required_features; }
    [[nodiscard]] auto take_printers() && noexcept { return std::move(_vertex.printers); }
};

}// namespace lc::spirv
