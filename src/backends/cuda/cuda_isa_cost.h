#pragma once

#include <cstdint>

#include <cuda.h>
#include <luisa/core/basic_types.h>
#include <luisa/core/stl/string.h>

#include "../common/shader_cost/shader_cost_types.h"

namespace luisa::compute::cuda {

// Tier-1.5: assemble the PTX with the toolkit's ptxas (or nvPTXCompiler when
// LUISA_CUDA_RELOCATABLE_PTX is enabled), parse the reported register/spill/
// shared-memory statistics, and optionally disassemble the produced CUBIN with
// nvdisasm to fill the ISA opcode histogram.  Strictly observational: any
// missing tool, failed invocation, or unmarshalable output leaves `out`
// untouched and never fails shader compilation.
void analyze_ptx_hardware_isa_offline(
    luisa::string_view ptx,
    uint32_t cuda_arch,
    uint32_t max_registers,
    lc::cost::HardwareIsaStats &out) noexcept;

// Tier-2: query the live driver's CUfunction attributes and occupancy for a
// created shader.  Fills fields missing from the offline analysis and sets
// `out.source` when falling back to driver statistics.
void record_cuda_live_function_stats(
    CUfunction func,
    uint3 block_size,
    uint32_t cuda_arch,
    lc::cost::HardwareIsaStats &out) noexcept;

}// namespace luisa::compute::cuda
