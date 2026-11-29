#pragma once
// `binding_to_arg` is target-neutral and now lives in `common/shader_abi`; the
// legacy `lc::hlsl::binding_to_arg` name is a using-declaration of the one
// definition, so there is exactly one symbol and no duplicated code.
#include "../shader_abi/binding_to_arg.h"

namespace lc::hlsl {
using lc::shader_abi::binding_to_arg;
}// namespace lc::hlsl