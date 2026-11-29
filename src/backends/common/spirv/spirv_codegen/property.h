#pragma once
// The property/binding metadata is target-neutral: it lives in `common/shader_abi`
// and is shared with the HLSL codegen and the DX root-signature layout, so this
// native code generator never includes (or links) `common/hlsl`.
#include "../../shader_abi/shader_property.h"

namespace lc::spirv {
using ShaderVariableType = shader_abi::ShaderVariableType;
using Property = shader_abi::Property;
}// namespace lc::spirv