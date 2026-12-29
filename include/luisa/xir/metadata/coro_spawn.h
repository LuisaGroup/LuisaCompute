#pragma once

#include <cstdint>

#include <luisa/core/stl/string.h>
#include <luisa/xir/metadata.h>

namespace luisa::compute::xir {

enum struct CoroSpawnRole : uint8_t {
    SITE = 0u,
    JOB = 1u,
};

struct CoroSpawnDescriptor {
    CoroSpawnRole role{CoroSpawnRole::SITE};
    uint32_t job_index{0u};
    luisa::string name;
};

[[nodiscard]] inline bool is_valid_coro_spawn_descriptor(
    const CoroSpawnDescriptor &descriptor) noexcept {
    switch (descriptor.role) {
        case CoroSpawnRole::SITE:
            return descriptor.job_index == 0u && descriptor.name.empty();
        case CoroSpawnRole::JOB:
            return !descriptor.name.empty();
    }
    return false;
}

// Marks coroutine $spawn outlining helper callables directly inside XIR so
// the module stays self-contained across verification, serialization, and
// multi-domain coroutine lowering without symbol-name conventions or external
// side tables.
class LUISA_XIR_API CoroSpawnMD final
    : public DerivedMetadata<CoroSpawnMD, DerivedMetadataTag::CORO_SPAWN> {
public:
    CoroSpawnDescriptor descriptor;
    CoroSpawnMD() noexcept = default;
    explicit CoroSpawnMD(CoroSpawnDescriptor value) noexcept;
    [[nodiscard]] ManagedPtr<Metadata> clone() const noexcept override;
};

}// namespace luisa::compute::xir
