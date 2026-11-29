#pragma once
#include <initializer_list>
#include <luisa/core/basic_traits.h>
#include <luisa/vstl/common.h>
#include <luisa/vstl/md5.h>
#include <luisa/vstl/ranges.h>
#include <luisa/ast/type.h>
#include <luisa/ast/variable.h>
#include <luisa/ast/function.h>

// Target-neutral "type identity" of a shader interface.
//
// The hash covers only what affects the generated code and the binding layout:
// the argument types, in declaration order.  `member_attributes()` (relaxed
// precision, `soa` layout, ...) is deliberately stripped from buffer/texture
// types so that two kernels differing only in those attributes still share one
// compiled artifact / pipeline cache entry.
namespace lc::shader_abi {
using namespace luisa::compute;

/// Hash of an explicit type list, in order.
[[nodiscard]] vstd::MD5 get_type_md5(vstd::span<luisa::compute::Type const *const> types);

/// Hash of the types of every variable produced by the given ranges, in order.
[[nodiscard]] vstd::MD5 get_type_md5(std::initializer_list<vstd::IRange<luisa::compute::Variable> *> f);

/// Hash of a kernel's argument types, in declaration order.
[[nodiscard]] vstd::MD5 get_type_md5(luisa::compute::Function func);

}// namespace lc::shader_abi