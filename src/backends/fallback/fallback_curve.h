#pragma once

#include <luisa/runtime/rtx/curve.h>

#include "fallback_primitive.h"

namespace luisa::compute::fallback {

class FallbackCurve final : public FallbackPrimitive {

private:
    RTCScene _scene{nullptr};
    RTCGeometry _geometry{nullptr};
    AccelMotionOption _motion{};
    CurveBasis _basis{};

public:
    FallbackCurve(RTCDevice device, const AccelOption &option) noexcept;
    ~FallbackCurve() noexcept;

    void build(const CurveBuildCommand &command) noexcept;
    [[nodiscard]] RTCScene handle() const noexcept override { return _scene; }
};

}// namespace luisa::compute::fallback
