#pragma once

#include <luisa/runtime/rtx/procedural_primitive.h>

#include "fallback_primitive.h"

namespace luisa::compute::fallback {

// Embree invokes these callbacks for both direct traversal and ray queries.
// Direct traversal rejects user geometry; an active Fallback query scan records a
// stable procedural candidate and resumes the ordinary generated CFG handler.
void fallback_procedural_intersect(
    const RTCIntersectFunctionNArguments *arguments) noexcept;
void fallback_procedural_occluded(
    const RTCOccludedFunctionNArguments *arguments) noexcept;

class FallbackProceduralPrimitive final : public FallbackPrimitive {

private:
    RTCScene _scene{nullptr};
    RTCGeometry _geometry{nullptr};
    AccelMotionOption _motion{};

public:
    FallbackProceduralPrimitive(
        RTCDevice device, const AccelOption &option) noexcept;
    ~FallbackProceduralPrimitive() noexcept;

    void build(const ProceduralPrimitiveBuildCommand &command) noexcept;
    [[nodiscard]] RTCScene handle() const noexcept override { return _scene; }
};

}// namespace luisa::compute::fallback
