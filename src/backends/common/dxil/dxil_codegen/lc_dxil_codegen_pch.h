#pragma once

// Private precompiled header of luisa-dxil-codegen.
//
// Only the public DXIL builder facade and public LuisaCompute headers are
// allowed here (plans 05 §2.5 and 08 §1): no `common/hlsl/*`, no
// `dxil_builder/vendor/*`, no LLVM header, no Win32/D3D12 header and no DXC SDK
// header may be reached from any translation unit of this module.

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

// Public facade only: it transitively provides ShaderModel/WaveSize/OptLevel and
// the BuildResult/ValidationResult/DisassembleResult contracts.
#include <dxil_builder/dxil_builder.h>

#include <luisa/core/basic_traits.h>
#include <luisa/core/basic_types.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include <luisa/vstl/common.h>
#include <luisa/vstl/md5.h>
#include <luisa/vstl/vector.h>

#include <luisa/ast/function.h>
#include <luisa/ast/type.h>
#include <luisa/ast/usage.h>
#include <luisa/ast/variable.h>

#include <luisa/runtime/rhi/argument.h>
#include <luisa/runtime/rhi/resource.h>

#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/module.h>

// Target-neutral shader metadata (Property/binding/type identity). The HLSL
// codegen owns the legacy copies of these types; this module must never include
// them, otherwise the native DXIL target keeps an HLSL build dependency.
#include "../../shader_abi/binding_to_arg.h"
#include "../../shader_abi/shader_property.h"
#include "../../shader_abi/type_md5.h"

#include "entry.h"
#include "target.h"