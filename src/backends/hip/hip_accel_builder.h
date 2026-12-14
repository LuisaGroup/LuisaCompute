#pragma once

#include "../../runtime/rtx/accel_build_interface.h"
#include <hiprt/hiprt.h>

namespace luisa::compute::hip {

class HIPDevice;
class HIPAccel;
class HIPStream;

class HIPAccelBuilder final : public AccelBuildInterface {
private:
    HIPDevice *_device;
    [[nodiscard]] StaticAccelSizes _sizes(hiprtContext ctx, uint32_t count) const noexcept;
    [[nodiscard]] StaticAccelBuild _build(hiprtContext ctx, HIPStream &stream, HIPAccel &accel,
                                          std::span<const Accel::Modification> instances, uint64_t local_cap) const noexcept;

public:
    explicit HIPAccelBuilder(HIPDevice *device) noexcept : _device{device} {}
    [[nodiscard]] StaticAccelSizes query_sizes(uint32_t count) noexcept override;
    [[nodiscard]] StaticAccelBuild build(
        uint64_t stream, uint64_t accel, std::span<const Accel::Modification> instances,
        uint64_t local_cap) noexcept override;
};

}// namespace luisa::compute::hip
