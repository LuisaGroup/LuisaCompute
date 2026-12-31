#pragma once

#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/functional.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/target_transform_info.h>
#include <luisa/xir/passes/wave_atomic_optimizer.h>
#include <luisa/xir/passes/loop_unroll.h>

namespace luisa::compute::xir {

class LUISA_XIR_API PassReport {

public:
    struct Entry {
        luisa::string key;
        uint64_t value{0u};
    };

private:
    luisa::vector<Entry> _entries;

public:
    void set(luisa::string_view key, uint64_t value) noexcept;
    [[nodiscard]] luisa::span<const Entry> entries() const noexcept { return _entries; }
    [[nodiscard]] bool empty() const noexcept { return _entries.empty(); }
    void clear() noexcept { _entries.clear(); }
    void merge_max(const PassReport &other) noexcept;
    void merge_sum(const PassReport &other) noexcept;
};

class LUISA_XIR_API PassPipeline {

public:
    struct Stats {
        struct Record {
            luisa::string name;
            uint32_t invocations{0u};
            double elapsed_ms{0.0};
            bool changed{false};
            // Leaf passes are trivially converged. A fixed-point group is
            // converged only after observing one complete unchanged round.
            bool converged{true};
            bool iteration_limit_reached{false};
            PassReport report;
            luisa::vector<Record> children;

            [[nodiscard]] bool succeeded() const noexcept {
                if (!converged || iteration_limit_reached) { return false; }
                for (auto &child : children) {
                    if (!child.succeeded()) { return false; }
                }
                return true;
            }
        };
        luisa::vector<Record> records;
        double total_ms{0.0};

        LUISA_XIR_API void log(luisa::string_view pipeline_name = {}) const noexcept;
        [[nodiscard]] bool succeeded() const noexcept {
            for (auto &record : records) {
                if (!record.succeeded()) { return false; }
            }
            return true;
        }
    };

public:
    struct Observer {
        luisa::function<void(luisa::string_view pass_name, const Module *module)> before_pass;
        luisa::function<void(luisa::string_view pass_name, const Module *module,
                             double elapsed_ms, bool changed)> after_pass;
    };

private:
    struct Entry {
        luisa::string name;
        luisa::move_only_function<bool(Module *, PassReport &)> run;
        uint32_t max_iterations{1u};
        bool is_group{false};
        bool requires_convergence{false};
        luisa::vector<Entry> children;
    };

    luisa::vector<Entry> _entries;

    static void _merge_record(Stats::Record &record,
                              const Stats::Record &other) noexcept;
    [[nodiscard]] static Stats::Record _run_entry(const Entry &entry,
                                                  Module *module,
                                                  const Observer *observer) noexcept;
    static void _run_entries(luisa::span<const Entry> entries,
                             Module *module, Stats &stats,
                             const Observer *observer) noexcept;

public:
    PassPipeline() noexcept = default;
    ~PassPipeline() noexcept = default;
    PassPipeline(PassPipeline &&) noexcept = default;
    PassPipeline &operator=(PassPipeline &&) noexcept = default;

    PassPipeline &add(luisa::string name,
                      luisa::move_only_function<bool(Module *, PassReport &)> pass) noexcept;

    PassPipeline &add_fixed_point(luisa::string name,
                                  PassPipeline sub,
                                  uint32_t max_iterations = 64u) noexcept;

    // Adds a named one-shot sequence. Unlike a fixed point with a limit of
    // one, child changes do not mean that the group exhausted a convergence
    // budget.
    PassPipeline &add_sequence(luisa::string name,
                               PassPipeline sub) noexcept;

    [[nodiscard]] Stats run(Module *module, const Observer *observer = nullptr) const noexcept;
    [[nodiscard]] bool empty() const noexcept { return _entries.empty(); }
    [[nodiscard]] size_t size() const noexcept { return _entries.size(); }
};

struct OptimizationPipelineOptions {
    bool enable_fast_math{false};
    // Enables FMA contraction in inst-combine when enable_fast_math is also
    // true. Strict math never contracts regardless of this flag.
    bool contract_fma{true};
    bool enable_loop_rotation{true};
    bool enable_loop_unswitch{true};
    bool enable_loop_sink{true};
    bool enable_loop_predication{true};
    bool enable_loop_idiom{true};
    bool enable_loop_flatten{true};
    bool enable_loop_versioning_licm{false};
    bool enable_loop_interchange{false};
    bool enable_loop_unroll_and_jam{false};
    bool enable_loop_distribute{false};
    bool enable_loop_unroll{true};
    LoopUnrollOptions loop_unroll_options{
        .enable_full_unroll = true,
        .enable_partial_unroll = true,
        .enable_profitability_heuristic = true};
    bool enable_loop_strength_reduce{true};
    bool enable_speculative_execution{true};
    bool enable_if_conversion{true};
    bool enable_vector_fusion{true};
    // Opt-in loop vectorization (plain CFG loops). Off by default on GPU
    // pipelines; CPU SIMD presets may enable it together with a
    // `prefer_vector_fp32_alu` target policy.
    bool enable_loop_vectorization{false};
    TargetTransformPolicy target_policy{};
    // Opt-in conservative code hoisting (GVNHoist). Off by default because
    // hoisting computations out of branch arms can stretch GPU register live
    // ranges across the branch.
    bool enable_gvn_hoist{false};
    // Uniformity-aware jump threading (plain CFG). Enabled by default now that
    // the upgraded UniformityAnalysis (PHIs, loop IVs, SUBGROUP scope) is in
    // place; pass-level callers can still disable it for comparative runs.
    bool enable_jump_threading{true};
    bool preserve_convergence{false};
    // Opt-in wave-aggregated atomic optimization (Plan 11). Off by default;
    // backend pipelines enable it only when the target supports the required
    // subgroup collectives.
    bool enable_wave_atomic_optimizer{false};
    WaveAtomicOptimizerOptions wave_atomic_options{};
    // Plan 12 interprocedural passes wired into the SSA optimization pipeline.
    bool enable_ipsccp{true};
    bool enable_func_specialization{true};
    // true for targets with a strong downstream LLVM optimizer (CUDA/HIP/Metal4),
    // false for SPIR-V/DXIL XIR-level work.
    bool target_has_downstream_llvm_opt{false};
    // Plan 14: ASSUME normalization/cleanup and difference-constraint
    // elimination. `assume_simplify` decomposes conjunctions before the SSA
    // core and strips consumed ephemeral assumes before backend handoff on
    // targets without a downstream LLVM optimizer.
      bool enable_assume_simplify{true};
      // Keep runtime-dependent AssumeInst hints at backend handoff for targets
      // that lower them to a native assume instruction (SPIR-V / LLVM).
      bool retain_assume_inst{false};
      bool enable_constraint_elimination{true};
};

[[nodiscard]] LUISA_XIR_API PassPipeline
create_basic_optimization_pipeline(OptimizationPipelineOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API PassPipeline
create_post_inline_cleanup_pipeline(OptimizationPipelineOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API PassPipeline
create_ssa_optimization_pipeline(OptimizationPipelineOptions options = {}) noexcept;

[[nodiscard]] LUISA_XIR_API PassPipeline
create_post_restructure_cleanup_pipeline(OptimizationPipelineOptions options = {}) noexcept;

}// namespace luisa::compute::xir
