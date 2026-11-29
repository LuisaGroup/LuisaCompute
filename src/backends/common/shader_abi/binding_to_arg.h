#pragma once
#include <luisa/vstl/common.h>
#include <luisa/ast/function.h>
#include <luisa/runtime/rhi/argument.h>

// Translate the neutral `Function::Binding` list of a kernel into the runtime
// `Argument` list the device dispatch ABI expects.  This is pure AST ->
// runtime-argument conversion: it is shared by every code generator and needs
// neither HLSL nor a shader compiler.
namespace lc::shader_abi {
using namespace luisa::compute;
[[nodiscard]] vstd::vector<Argument> binding_to_arg(vstd::span<const Function::Binding> bindings);
}// namespace lc::shader_abi