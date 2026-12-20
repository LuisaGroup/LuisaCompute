#pragma once

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/function.h>
#include <luisa/xir/value.h>

namespace luisa::compute::xir {

class Module;

// Dynamic uniformity scope for a value.
//
// `WORKGROUP` proves the value is identical for every invocation of the
// workgroup. This is the scope required by SPIR-V NonUniformEXT descriptor
// indexing decisions and workgroup-wide synchronization reasoning.
//
// `SUBGROUP` proves the value is identical across the active lanes of one
// subgroup (warp/wavefront). Every workgroup-uniform value is also
// subgroup-uniform, but subgroup-uniform values (e.g. wave reductions or
// broadcasts) are not necessarily workgroup-uniform when a workgroup contains
// more than one subgroup.
enum class UniformityScope : uint8_t {
    WORKGROUP,
    SUBGROUP,
};

// Uniformity analysis for XIR.
//
// Proves whether a value is dynamically uniform at the requested scope. The
// query is a one-way proof:
//   - is_uniform(v, scope) == true  => v is provably uniform at `scope`
//   - is_uniform(v, scope) == false => unknown/non-uniform; callers must assume
//                                      divergence
//
// A false "uniform" classification is a miscompile (it breaks SPIR-V
// NonUniformEXT and wave/barrier semantics), so propagation is intentionally
// sound and conservative: any divergent seed or unsupported instruction
// propagates divergence.
//
// `analyze(function)` / `analyze(function, blocks)` are intraprocedural and
// clear all previous facts. Callable arguments and CallInst results are
// non-uniform in intraprocedural mode (preserving the original contract).
//
// `analyze_module(module)` is interprocedural: it iterates call-graph
// summaries over every function in `module` so `is_uniform(value, scope)` can
// answer for values in any function of the module (including uniform callable
// arguments, return values and call results when every reachable call site is
// uniform and under uniform control flow).
class LUISA_XIR_API UniformityAnalysis {
public:
    UniformityAnalysis() noexcept = default;
    void analyze(const Function *function) noexcept;
    void analyze(const Function *function,
                 luisa::span<const BasicBlock *const> blocks) noexcept;
    void analyze_module(const Module *module) noexcept;
    [[nodiscard]] bool is_uniform(const Value *value) const noexcept;
    [[nodiscard]] bool is_uniform(const Value *value, UniformityScope scope) const noexcept;
    [[nodiscard]] bool is_divergent(
        const Value *value,
        UniformityScope scope = UniformityScope::WORKGROUP) const noexcept {
        return !is_uniform(value, scope);
    }
    // Special registers are shared between entry points. Supply the use site
    // to distinguish draw-uniform IDs from fragment PrimitiveID.
    [[nodiscard]] bool is_uniform_in(const Function *function, const Value *value, UniformityScope scope = UniformityScope::WORKGROUP) const noexcept;
    void clear() noexcept;

private:
    luisa::unordered_map<const Value *, bool> _workgroup_uniform;
    luisa::unordered_map<const Value *, bool> _subgroup_uniform;
    const Function *_function{nullptr};
    luisa::unordered_map<const Function *, bool> _kernel_id_by_function;
    bool _kernel_id_uniform{true};
};

}// namespace luisa::compute::xir
