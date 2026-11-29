#pragma once
// The binding metadata is target-neutral and now lives in `common/shader_abi`.
// The legacy `lc::hlsl` names below are kept as aliases (not copies!) so that
// both namespaces denote the very same types and there is a single source of
// truth.
#include "../shader_abi/shader_property.h"

namespace lc::hlsl {
using namespace luisa;// kept from the original header
using ShaderVariableType = lc::shader_abi::ShaderVariableType;
using Property = lc::shader_abi::Property;
}// namespace lc::hlsl