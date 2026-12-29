#include <luisa/core/logging.h>
#include <luisa/xir/metadata/name.h>
#include <luisa/xir/metadata/location.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/metadata/curve_basis.h>
#include <luisa/xir/metadata/signature_constraint.h>
#include <luisa/xir/metadata/reg2mem_spill.h>
#include <luisa/xir/metadata/no_inline.h>
#include <luisa/xir/metadata/strided_mma.h>
#include <luisa/xir/metadata/contiguous_copy.h>
#include <luisa/xir/metadata/coro_spawn.h>
#include <luisa/xir/metadata.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>

namespace luisa::compute::xir {

ContiguousCopyMD::ContiguousCopyMD(ContiguousCopyDescriptor value) noexcept
    : descriptor{value} {}

ManagedPtr<Metadata> ContiguousCopyMD::clone() const noexcept {
    return luisa::make_managed<ContiguousCopyMD>(descriptor);
}

CoroSpawnMD::CoroSpawnMD(CoroSpawnDescriptor value) noexcept
    : descriptor{std::move(value)} {}

ManagedPtr<Metadata> CoroSpawnMD::clone() const noexcept {
    return luisa::make_managed<CoroSpawnMD>(descriptor);
}

StridedMmaMD::StridedMmaMD(StridedMmaDescriptor value) noexcept
    : descriptor{std::move(value)} {}

ManagedPtr<Metadata> StridedMmaMD::clone() const noexcept {
    return luisa::make_managed<StridedMmaMD>(descriptor);
}

}// namespace luisa::compute::xir

namespace luisa::compute::xir::detail {

Metadata *luisa_xir_metadata_list_mixin_find_metadata(MetadataList &list, DerivedMetadataTag tag) noexcept {
    for (auto m : list) {
        if (m->derived_metadata_tag() == tag) { return m; }
    }
    return nullptr;
}

Metadata *luisa_xir_metadata_list_mixin_create_metadata(MetadataList &list, DerivedMetadataTag tag) noexcept {
    switch (tag) {
#define LUISA_XIR_MAKE_METADATA_CREATE_CASE(type)                \
    case type##MD::static_derived_metadata_tag(): {              \
        return list.push_front(luisa::make_managed<type##MD>()); \
    }

        LUISA_XIR_MAKE_METADATA_CREATE_CASE(Name)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(Location)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(Comment)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(CurveBasis)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(SignatureConstraint)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(Reg2MemSpill)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(NoInline)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(StridedMma)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(ContiguousCopy)
        LUISA_XIR_MAKE_METADATA_CREATE_CASE(CoroSpawn)
#undef LUISA_XIR_MAKE_METADATA_CREATE_CASE
    }
    LUISA_ERROR_WITH_LOCATION("Unknown derived metadata tag 0x{:x}.",
                              static_cast<uint32_t>(tag));
}

Metadata *luisa_xir_metadata_list_mixin_find_or_create_metadata(MetadataList &list, DerivedMetadataTag tag) noexcept {
    if (auto m = luisa_xir_metadata_list_mixin_find_metadata(list, tag)) { return m; }
    return luisa_xir_metadata_list_mixin_create_metadata(list, tag);
}

void luisa_xir_metadata_list_mixin_set_name(MetadataList &list, luisa::string_view name) noexcept {
    auto m = luisa_xir_metadata_list_mixin_find_or_create_metadata(list, DerivedMetadataTag::NAME);
    LUISA_DEBUG_ASSERT(m->isa<NameMD>(), "Invalid metadata type.");
    static_cast<NameMD *>(m)->set_name(name);
}

void luisa_xir_metadata_list_mixin_set_location(MetadataList &list, const luisa::filesystem::path &file, int line) noexcept {
    auto m = luisa_xir_metadata_list_mixin_find_or_create_metadata(list, DerivedMetadataTag::LOCATION);
    LUISA_DEBUG_ASSERT(m->isa<LocationMD>(), "Invalid metadata type.");
    static_cast<LocationMD *>(m)->set_location(file, line);
}

void luisa_xir_metadata_list_mixin_add_comment(MetadataList &list, luisa::string_view comment) noexcept {
    auto m = luisa_xir_metadata_list_mixin_create_metadata(list, DerivedMetadataTag::COMMENT);
    LUISA_DEBUG_ASSERT(m->isa<CommentMD>(), "Invalid metadata type.");
    static_cast<CommentMD *>(m)->set_comment(comment);
}

luisa::optional<luisa::string_view> luisa_xir_metadata_list_mixin_get_name(const MetadataList &list) noexcept {
    auto m = const_cast<const Metadata *>(luisa_xir_metadata_list_mixin_find_metadata(const_cast<MetadataList &>(list), DerivedMetadataTag::NAME));
    LUISA_DEBUG_ASSERT(m == nullptr || m->isa<NameMD>(), "Invalid metadata type.");
    if (m == nullptr) { return luisa::nullopt; }
    return luisa::string_view{static_cast<const NameMD *>(m)->name()};
}

}// namespace luisa::compute::xir::detail
