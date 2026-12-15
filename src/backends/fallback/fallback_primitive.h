#pragma once

#include "fallback_embree.h"

namespace luisa::compute::fallback {

class FallbackPrimitive {

public:
    enum class Kind : uint8_t {
        mesh,
        curve,
        procedural,
        motion_instance,
    };

private:
    Kind _kind;

protected:
    explicit FallbackPrimitive(Kind kind) noexcept : _kind{kind} {}

public:
    virtual ~FallbackPrimitive() noexcept = default;
    [[nodiscard]] auto kind() const noexcept { return _kind; }
    [[nodiscard]] virtual RTCScene handle() const noexcept = 0;
};

}// namespace luisa::compute::fallback
