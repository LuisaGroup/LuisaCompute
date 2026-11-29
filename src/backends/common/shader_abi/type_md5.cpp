#include "type_md5.h"

namespace lc::shader_abi {

namespace {

/// Strip `member_attributes()` from buffer/texture types before hashing: they
/// change the emitted access code, but not the artifact identity the pipeline
/// cache keys on.
[[nodiscard]] uint64_t type_hash(Type const *type) noexcept {
    if ((type->is_buffer() || type->is_texture()) && !type->member_attributes().empty()) {
        if (type->is_buffer()) {
            return Type::buffer(type->element())->hash();
        }
        return Type::texture(type->element(), type->dimension())->hash();
    }
    return type->hash();
}

[[nodiscard]] vstd::MD5 hash_type_descs(vstd::vector<uint64_t> const &type_descs) noexcept {
    return {vstd::span<uint8_t const>(
        reinterpret_cast<uint8_t const *>(type_descs.data()),
        luisa::size_bytes(type_descs))};
}

}// namespace

vstd::MD5 get_type_md5(vstd::span<Type const *const> types) {
    vstd::vector<uint64_t> typeDescs;
    typeDescs.reserve(types.size());
    for (auto &&i : types) {
        typeDescs.emplace_back(type_hash(i));
    }
    return hash_type_descs(typeDescs);
}

vstd::MD5 get_type_md5(std::initializer_list<vstd::IRange<Variable> *> f) {
    vstd::vector<uint64_t> typeDescs;
    for (auto &&rg : f) {
        for (auto &&i : *rg) {
            typeDescs.emplace_back(type_hash(i.type()));
        }
    }
    return hash_type_descs(typeDescs);
}

vstd::MD5 get_type_md5(Function func) {
    vstd::vector<uint64_t> typeDescs;
    auto args = func.arguments();
    typeDescs.reserve(args.size());
    for (auto &&i : args) {
        typeDescs.emplace_back(type_hash(i.type()));
    }
    return hash_type_descs(typeDescs);
}

}// namespace lc::shader_abi