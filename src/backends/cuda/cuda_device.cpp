#include <luisa/runtime/rhi/device_execution_info.h>
#include <luisa/runtime/rhi/device_memory_info.h>
#ifdef _WIN32
#include "../common/device_memory_info_win32.h"
#elif defined(__linux__)
#include "../common/device_memory_info_linux.h"
#endif
#include <luisa/runtime/rhi/cuda_capabilities.h>
#include "cuda_ptx_version.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <future>
#include <thread>
#include <cstdlib>

#include <luisa/core/clock.h>
#include <luisa/core/binary_io.h>
#include <luisa/core/string_scratch.h>
#include <luisa/core/logging.h>
#include <luisa/core/host_profiler.h>
#include <luisa/core/stl/hash.h>
#include <luisa/runtime/rhi/sampler.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/ast/function_builder.h>
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
#include <luisa/backends/ext/cuda/cuda_config_ext.h>
#endif

#ifdef LUISA_ENABLE_XIR

#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2ast.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/debug_printer.h>
#include <luisa/xir/instructions/print.h>
#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/local_store_forward.h>
#include <luisa/xir/passes/local_load_elimination.h>
#include <luisa/xir/passes/mem2reg.h>
#include <luisa/xir/passes/promote_ref_arg.h>
#include <luisa/xir/passes/lower_ray_query_to_pipeline.h>
#include <luisa/xir/passes/reconstruct_ray_query_loop.h>
#include <luisa/xir/passes/destructure_cfg.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/fast_math_simplify.h>
#include <luisa/xir/passes/early_return_elimination.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/fuse_consecutive_buffer_reads.h>
#include <luisa/xir/passes/load_store_vectorizer.h>
#include <luisa/xir/passes/select_factor.h>
#include <luisa/xir/passes/autodiff.h>
#include <luisa/xir/passes/inline.h>
#include <luisa/xir/passes/unused_callable_removal.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/metadata/no_inline.h>
#include <luisa/xir/verifier.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/xir/passes/cost_model.h>
#include "../common/shader_cost/shader_cost_types.h"
#include "../common/shader_cost/cost_report_serializer.h"
#include "../common/shader_cost/ptx_cost_analyzer.h"
#include "../common/shader_cost/xir_cost_bridge.h"
#include "cuda_isa_cost.h"

#include "optix_error.h"
#include "native_shader_ext.h"
#include "../common/env_flag.h"
#include "../common/xir_autodiff.h"

namespace luisa::compute::cuda {
namespace {
namespace cuda_device_detail {
[[nodiscard]] bool _xir_pass_enabled(const char *name, bool default_value) noexcept {
    if (auto env = getenv(name)) { return luisa::string_view{env} == "1"; }
    return default_value;
}
[[nodiscard]] bool xir_optimization_disabled() noexcept {
    if (auto env = getenv("LUISA_XIR_DISABLE_OPTIMIZATION")) {
        return luisa::string_view{env} == "1";
    }
    return false;
}
// VK/DXIL-inspired CUDA XIR selective legalization + NoInlineMD policy:
//   0 = legacy, 1 = keep, 2 = strip_before_ptx, 3 = post_opt_inline (default).
// By default applies to compute kernels (!requires_raytracing) with post-O2
// threshold 40, keeping OptiX modules fully inlined. Override via:
//   LUISA_CUDA_LLVM_NOINLINE_MODE=legacy|keep|strip_before_ptx|post_opt_inline
//   LUISA_CUDA_LLVM_NOINLINE_SCOPE=compute|all
//   LUISA_CUDA_LLVM_POST_INLINE_THRESHOLD=<N|default>
[[nodiscard]] uint8_t cuda_llvm_noinline_mode_env() noexcept {
    static const uint8_t mode = []() noexcept -> uint8_t {
        if (auto env = std::getenv("LUISA_CUDA_LLVM_NOINLINE_MODE")) {
            const luisa::string_view v{env};
            if (v == "legacy" || v == "0" || v == "off") { return 0u; }
            if (v == "keep") { return 1u; }
            if (v == "strip_before_ptx" || v == "strip") { return 2u; }
            if (v == "post_opt_inline" || v == "post_inline") { return 3u; }
        }
        return 3u;
    }();
    return mode;
}
[[nodiscard]] int32_t cuda_llvm_post_inline_threshold_env() noexcept {
    static const int32_t threshold = []() noexcept -> int32_t {
        if (auto env = std::getenv("LUISA_CUDA_LLVM_POST_INLINE_THRESHOLD")) {
            const luisa::string_view v{env};
            if (v == "default" || v == "0") { return 0; }
            char *end = nullptr;
            const auto parsed = std::strtol(env, &end, 10);
            if (end != env && *end == '\0') { return static_cast<int32_t>(parsed); }
        }
        return 40;
    }();
    return threshold;
}
[[nodiscard]] bool cuda_llvm_log_ptx_stats_env() noexcept {
    static const bool enabled = []() noexcept -> bool {
        if (auto env = std::getenv("LUISA_CUDA_LOG_PTX_STATS")) {
            return luisa::string_view{env} == "1";
        }
        return false;
    }();
    return enabled;
}
[[nodiscard]] bool cuda_llvm_noinline_scope_all_env() noexcept {
    static const bool all = []() noexcept -> bool {
        if (auto env = std::getenv("LUISA_CUDA_LLVM_NOINLINE_SCOPE")) {
            return luisa::string_view{env} == "all";
        }
        return false; // default: compute-only (!requires_raytracing) so OptiX moduleCreate keeps full inline
    }();
    return all;
}
[[nodiscard]] uint8_t cuda_llvm_effective_noinline_mode(bool requires_raytracing) noexcept {
    const auto mode = cuda_llvm_noinline_mode_env();
    if (mode == 0u) { return 0u; }
    if (requires_raytracing && !cuda_llvm_noinline_scope_all_env()) { return 0u; }
    return mode;
}
[[nodiscard]] bool cuda_xir_mark_single_use_noinline_env() noexcept {
    static const bool enabled = []() noexcept -> bool {
        if (auto env = std::getenv("LUISA_CUDA_XIR_MARK_SINGLE_NOINLINE")) {
            return luisa::string_view{env} == "1";
        }
        return false;
    }();
    return enabled;
}
// LLVM consumes plain CFG and PHIs directly after shared ray-query lowering.
const bool LUISA_XIR_NORMALIZE_CFG = _xir_pass_enabled("LUISA_XIR_NORMALIZE_CFG", true);
const bool LUISA_XIR_ELIMINATE_EARLY_RETURN = _xir_pass_enabled("LUISA_XIR_ELIMINATE_EARLY_RETURN", false);
}  // namespace cuda_device_detail
}// namespace
}// namespace luisa::compute::cuda

#ifdef LUISA_COMPUTE_ENABLE_LLVM
#include <llvm/Config/llvm-config.h>
#include "llvm_codegen/cuda_codegen_llvm.h"
#include "llvm_codegen/cuda_codegen_llvm_device_bitcode.h"
#endif

namespace luisa::compute::cuda {

namespace {
namespace cuda_device_detail {

const bool LUISA_SHOULD_DUMP_XIR = [] {
    if (auto env = getenv("LUISA_DUMP_XIR")) {
        return luisa::string_view{env} == "1";
    }
    return false;
}();

void verify_xir_or_error(const xir::Module *module, luisa::string_view stage,
                         const xir::XIRVerificationOptions &options = {}) noexcept {
    auto verification = xir::xir_verify_module(module, options);
    if (!verification.succeeded()) {
        if (LUISA_SHOULD_DUMP_XIR) {
            auto module_name = module->name().value_or("unnamed");
            auto dump_dir = getenv("LUISA_DUMP_XIR_DIR");
            // LUISA_DUMP_XIR_DIR is a narrow (ANSI code page) environment value and
            // the dump file names are built from the module name: decode both with
            // path_from_narrow() instead of letting path's implicit narrow
            // conversion throw - this function is noexcept.
            auto narrow_path = [](luisa::string_view text) noexcept {
                luisa::filesystem::path result;
                static_cast<void>(luisa::path_from_narrow(text, result));
                return result;
            };
            luisa::filesystem::path dump_path;
            if (!luisa::path_from_narrow(dump_dir == nullptr ? luisa::string_view{"."} : luisa::string_view{dump_dir}, dump_path)) [[unlikely]] {
                LUISA_WARNING_WITH_LOCATION(
                    "XIR dump directory '{}' cannot be represented in the ANSI code page.",
                    dump_dir);
                return;
            }
            auto stem = luisa::format("{}.invalid", module_name);
            {
                std::ofstream f{dump_path / narrow_path(luisa::format("{}.errors.txt", stem))};
                f << "stage: " << stage << '\n';
                for (size_t i = 0u; i < verification.errors.size(); i++) {
                    auto &&error = verification.errors[i];
                    f << '[' << i << "] " << error.message << '\n';
                    if (error.instruction != nullptr) {
                        luisa::string instruction;
                        xir::XIRDebugPrinter::global().reset();
                        xir::XIRDebugPrinter::global().emit_instruction(
                            instruction, error.instruction);
                        f << instruction << '\n';
                    }
                }
                f.flush();
            }
            {
                                  std::ofstream f{dump_path / narrow_path(luisa::format("{}.xir", stem))};
                f << xir::xir_to_text_translate(module, true);
                f.flush();
            }
        }
        LUISA_ERROR_WITH_LOCATION(
            "Invalid XIR at CUDA {}: {} ({} error(s) total).",
            stage, verification.errors.front().message, verification.errors.size());
    }
}

[[nodiscard]] auto luisa_cuda_backend_translate_ast_to_xir(
    Function kernel, const ShaderOption &option,
    lc::cost::KernelStatsReport *stats_out = nullptr) noexcept {
    Clock translate_clk;
    auto xir_module = xir::ast_to_xir_translate(kernel, {});
    xir_module->set_name(luisa::format("kernel_{:016x}", kernel.hash()));
    if (!option.name.empty()) { xir_module->set_location(option.name); }
    verify_xir_or_error(xir_module.get(), "AST translation");
    LUISA_VERBOSE("AST to XIR translation done in {} ms.", translate_clk.toc());
    const bool collect_stats = stats_out != nullptr;
    xir::PassPipeline::Observer pass_observer;
    const xir::PassPipeline::Observer *observer = nullptr;
    if (collect_stats) {
        stats_out->stages.emplace_back(lc::cost::make_xir_stage_report(
            "xir_initial", xir_module.get(), stats_out->profile,
            option.enable_fast_math));
        pass_observer = lc::cost::make_xir_pass_observer(
            stats_out->pass_trace, stats_out->profile,
            option.enable_fast_math);
        observer = &pass_observer;
    }

    auto inline_ray_query_info =
        xir::reconstruct_ray_query_loop_pass_run_on_module(
            xir_module.get());
    if (!inline_ray_query_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "CUDA XIR rejected {} malformed explicit ray-query loop(s).",
            inline_ray_query_info.error_count);
    }
    verify_xir_or_error(xir_module.get(), "explicit ray-query reconstruction");

    if (kernel.requires_autodiff()) {
        auto inline_info = xir::inline_all_pass_run_on_module(xir_module.get());
        auto autodiff_info = xir::autodiff_pass_run_on_module(xir_module.get());
        LUISA_VERBOSE(
            "CUDA XIR AutoDiff lowering: inlined {} call(s), transformed {} "
            "scope(s), removed {} instruction(s).",
            inline_info.inlined_call_count,
            autodiff_info.transformed_scope_count,
            autodiff_info.removed_instruction_count);
        verify_xir_or_error(xir_module.get(), "AutoDiff lowering");
    }

    // dump for debugging
    if (LUISA_SHOULD_DUMP_XIR) {
        auto filename = luisa::format("kernel.{:016x}.xir", kernel.hash());
        std::ofstream f{filename.c_str()};
        f << xir::xir_to_text_translate(xir_module.get(), true);
    }

    xir::PassPipeline pipeline;
    pipeline.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("local-store-forward", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    pipeline.add("local-load-elimination", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    pipeline.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("promote-ref-arg", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::promote_ref_arg_pass_run_on_module(m, &r);
        return i.promoted_ref_arg_count > 0u;
    });
    if (LUISA_XIR_ELIMINATE_EARLY_RETURN) {
        pipeline.add("early-return-elimination", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::early_return_elimination_pass_run_on_module(m, &r);
            return i.removed_return_count > 0u;
        });
    }
    pipeline.add("mem2reg", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::mem2reg_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    auto pre_cfg_stats = pipeline.run(xir_module.get(), observer);
    verify_xir_or_error(xir_module.get(), "pre-CFG optimization");
    pre_cfg_stats.log("CUDA backend pre-CFG optimization");
    if (LUISA_SHOULD_DUMP_XIR) {
        auto filename = luisa::format("kernel.{:016x}.opt.xir", kernel.hash());
        std::ofstream f{filename.c_str()};
        f << xir::xir_to_text_translate(xir_module.get(), true);
    }
    xir::PassPipeline cfg;
    auto normalize_ray_queries = [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::lower_ray_query_to_pipeline_pass_run_on_module(
            m, &r, {.coalesce_query_storage = true});
        if (!i.succeeded()) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDA XIR ray-query lowering rejected {} loop(s).",
                i.error_count);
        }
        if (i.lowered_loop_count > 0u) { return true; }
        for (auto &&entry : r.entries()) {
            if (entry.key == "coalesced_query_alloca" && entry.value != 0u) { return true; }
        }
        return false;
    };
    cfg.add("lower-ray-query-to-pipeline", normalize_ray_queries);
    if (LUISA_XIR_NORMALIZE_CFG) {
        cfg.add("destructure-cfg", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::destructure_cfg_pass_run_on_module(m, &r);
            if (!i.succeeded()) {
                LUISA_ERROR_WITH_LOCATION(
                    "CUDA XIR destructuring failed (errors={}, leaked_blocks={}).",
                    i.error_count, i.leaked_block_count);
            }
            return i.changed();
        });
        cfg.add("simplify-cfg", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::simplify_cfg_pass_run_on_module(m, &r);
            return i.changed();
        });
        if (!cuda_device_detail::xir_optimization_disabled()) {
            // Lightweight cleanup after CFG normalization: block merging exposes
            // adjacent byte-buffer accesses and same-block duplicates, and select
            // factoring gives the downstream LLVM O3 optimizer simpler value trees
            // without duplicating its heavy scalar passes.
            cfg.add("load-store-vectorizer", [](xir::Module *m, xir::PassReport &r) {
                auto i = xir::load_store_vectorizer_pass_run_on_module(m, {}, &r);
                return i.changed();
            });
            cfg.add("fuse-consecutive-buffer-reads", [](xir::Module *m, xir::PassReport &r) {
                auto i = xir::fuse_consecutive_buffer_reads_pass_run_on_module(m, &r);
                return i.changed();
            });
            cfg.add("early-cse", [](xir::Module *m, xir::PassReport &r) {
                auto i = xir::early_cse_pass_run_on_module(m, &r);
                return i.eliminated_inst_count > 0u;
            });
            cfg.add("select-factor", [](xir::Module *m, xir::PassReport &r) {
                auto i = xir::select_factor_pass_run_on_module(m, &r);
                return i.factored_select_count > 0u;
            });
            cfg.add("wave-atomic-optimizer",
                    [fast_math = option.enable_fast_math](
                        xir::Module *m, xir::PassReport &r) {
                        auto wave_options = xir::WaveAtomicOptimizerOptions{
                            .enable_fast_math = fast_math,
                            .allow_float_atomic_add = fast_math,
                            // CUDA LLVM codegen packs 64-bit values into i32
                            // shuffle vectors for every wave collective.
                            .allow_int64_atomics = true};
                        auto i = xir::wave_atomic_optimizer_pass_run_on_module(
                            m, wave_options, &r);
                        return i.changed();
                    });
        }
        // CFG simplification can expose sequential query lifetimes in one
        // block. Reuse the shared normalization pass's idempotent storage proof.
        cfg.add("compact-ray-query-state", normalize_ray_queries);
        if (cuda_device_detail::cuda_llvm_effective_noinline_mode(kernel.requires_raytracing()) != 0u) {
            // Selective VK/DXIL-inspired CUDA callable legalization: force-inline
            // (override_noinline=true) ONLY callables that directly or transitively
            // use ray-tracing/ray-query ops or RayQuery types, then run ordinary
            // cost-bounded XIR inlining and preserve/mark costly multi-call legal
            // callables with NoInlineMD for downstream LLVM O2 passes.
            cfg.add("cuda-legalize-and-mark-noinline",
                    [log_stats = cuda_device_detail::cuda_llvm_log_ptx_stats_env(),
                     mark_single = cuda_device_detail::cuda_xir_mark_single_use_noinline_env(),
                     kernel_name = option.name](xir::Module *m, xir::PassReport &r) {
                        auto collect_must_inline = [](xir::Module *mod,
                                                      luisa::unordered_set<const xir::Function *> &must_inline,
                                                      luisa::unordered_set<const xir::Function *> &rq_handlers) {
                            must_inline.clear();
                            rq_handlers.clear();
                            for (auto *f : mod->function_list()) {
                                auto *def = f->definition();
                                if (def == nullptr) { continue; }
                                for (auto *block : def->basic_blocks()) {
                                    for (auto *inst : block->instructions()) {
                                        const auto tag = inst->derived_instruction_tag();
                                        if (tag == xir::DerivedInstructionTag::RAY_QUERY_PIPELINE) {
                                            auto *rq = static_cast<const xir::RayQueryPipelineInst *>(inst);
                                            if (auto *s = rq->on_surface_function()) { rq_handlers.emplace(s); }
                                            if (auto *p = rq->on_procedural_function()) { rq_handlers.emplace(p); }
                                            if (f->isa<xir::CallableFunction>()) { must_inline.emplace(f); }
                                        } else if (tag == xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ ||
                                                   tag == xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE ||
                                                   tag == xir::DerivedInstructionTag::RAY_QUERY_LOOP ||
                                                   tag == xir::DerivedInstructionTag::RAY_QUERY_DISPATCH) {
                                            if (f->isa<xir::CallableFunction>()) { must_inline.emplace(f); }
                                        } else if (tag == xir::DerivedInstructionTag::RESOURCE_QUERY) {
                                            switch (static_cast<const xir::ResourceQueryInst *>(inst)->op()) {
                                                case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
                                                case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY:
                                                case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
                                                case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY:
                                                case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR:
                                                case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
                                                case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
                                                case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
                                                    if (f->isa<xir::CallableFunction>()) { must_inline.emplace(f); }
                                                    break;
                                                default: break;
                                            }
                                        }
                                    }
                                }
                                if (f->isa<xir::CallableFunction>()) {
                                    for (auto *arg : f->arguments()) {
                                        if (arg->type() != nullptr && arg->type()->is_custom() &&
                                            arg->type()->description().find("RayQuery") != luisa::string_view::npos) {
                                            must_inline.emplace(f);
                                            break;
                                        }
                                    }
                                }
                            }
                            bool changed = true;
                            while (changed) {
                                changed = false;
                                for (auto *f : mod->function_list()) {
                                    if (!f->isa<xir::CallableFunction>() || must_inline.contains(f)) { continue; }
                                    auto *def = f->definition();
                                    if (def == nullptr) { continue; }
                                    for (auto *block : def->basic_blocks()) {
                                        for (auto *inst : block->instructions()) {
                                            if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::CALL) {
                                                auto *callee = static_cast<const xir::CallInst *>(inst)->callee();
                                                if (must_inline.contains(callee)) {
                                                    must_inline.emplace(f);
                                                    changed = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (must_inline.contains(f)) { break; }
                                    }
                                }
                            }
                        };
                        bool any_changed = false;
                        size_t legalize_inlined = 0u;
                        luisa::unordered_set<const xir::Function *> must_inline;
                        luisa::unordered_set<const xir::Function *> rq_handlers;
                        for (size_t round = 0u; round < 16u; ++round) {
                            collect_must_inline(m, must_inline, rq_handlers);
                            luisa::vector<xir::CallInst *> sites;
                            for (auto *f : m->function_list()) {
                                auto *def = f->definition();
                                if (def == nullptr) { continue; }
                                def->traverse_instructions([&](xir::Instruction *inst) noexcept {
                                    if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::CALL) {
                                        auto *call = static_cast<xir::CallInst *>(inst);
                                        if (must_inline.contains(call->callee())) {
                                            sites.emplace_back(call);
                                        }
                                    }
                                });
                            }
                            if (sites.empty()) { break; }
                            auto info = xir::inline_call_sites_pass_run_on_module(
                                m, luisa::span<xir::CallInst *const>{sites.data(), sites.size()},
                                {.consume_call_site_diagnostic_metadata = true,
                                 .override_noinline = true},
                                &r);
                            legalize_inlined += info.inlined_call_count;
                            if (info.inlined_call_count == 0u) { break; }
                            any_changed = true;
                        }
                        auto ord = xir::inline_pass_run_on_module(m, {}, &r);
                        any_changed |= ord.changed();
                        auto pruned = xir::unused_callable_removal_pass_run_on_module(m, &r);
                        any_changed |= pruned.removed_callable_count > 0u;
                        collect_must_inline(m, must_inline, rq_handlers);
                        size_t surviving = 0u;
                        size_t explicit_noinline = 0u;
                        size_t auto_noinline = 0u;
                        for (auto *f : m->function_list()) {
                            if (!f->isa<xir::CallableFunction>() || f->definition() == nullptr) { continue; }
                            if (must_inline.contains(f) || rq_handlers.contains(f)) { continue; }
                            ++surviving;
                            if (f->find_metadata<xir::NoInlineMD>() != nullptr) {
                                ++explicit_noinline;
                                continue;
                            }
                            size_t call_count = 0u;
                            for (auto *u : f->use_list()) {
                                if (u->user() != nullptr && u->user()->isa<xir::CallInst>()) {
                                    ++call_count;
                                }
                            }
                            size_t inst_count = 0u;
                            size_t block_count = 0u;
                            for (auto *block : f->definition()->basic_blocks()) {
                                ++block_count;
                                for ([[maybe_unused]] auto *inst : block->instructions()) {
                                    ++inst_count;
                                }
                            }
                            const bool costly_multi_call =
                                call_count >= 2u && inst_count >= 25u &&
                                (block_count > 1u || static_cast<uint64_t>(call_count) * inst_count >= 512u);
                            const bool costly_single_use =
                                mark_single && call_count == 1u && inst_count >= 256u;
                            if (costly_multi_call || costly_single_use) {
                                static_cast<void>(f->find_or_create_metadata<xir::NoInlineMD>());
                                ++auto_noinline;
                                any_changed = true;
                            }
                        }
                        if (log_stats && (legalize_inlined > 0u || ord.inlined_call_count > 0u || surviving > 0u)) {
                            LUISA_INFO("CUDA XIR legalize+noinline ({}): legalize_inlined={} xir_inlined={} surviving={} explicit_noinline={} auto_noinline={}.",
                                       kernel_name, legalize_inlined, ord.inlined_call_count,
                                       surviving, explicit_noinline, auto_noinline);
                        }
                        return any_changed;
                    });
        }
    }
    cfg.add("fast-math-simplify", [fast_math = option.enable_fast_math](xir::Module *m, xir::PassReport &r) {
        auto info = xir::fast_math_simplify_pass_run_on_module(m, {.enable_fast_math = fast_math}, &r);
        return info.changed();
    });
    cfg.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    cfg.add("unused-callable-removal", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::unused_callable_removal_pass_run_on_module(m, &r);
        return i.removed_callable_count > 0u;
    });
    auto cfg_stats = cfg.run(xir_module.get(), observer);
    verify_xir_or_error(xir_module.get(), "codegen handoff");
    cfg_stats.log("CUDA backend CFG normalization");

    // dump for debugging
    if (LUISA_SHOULD_DUMP_XIR) {
        auto filename = luisa::format("kernel.{:016x}.opt.rq.xir", kernel.hash());
        std::ofstream f{filename.c_str()};
        f << xir::xir_to_text_translate(xir_module.get(), true);
    }
    if (collect_stats) {
        stats_out->stages.emplace_back(lc::cost::make_xir_stage_report(
            "xir_post_opt", xir_module.get(), stats_out->profile,
            option.enable_fast_math));
    }
    return xir_module;
}

[[nodiscard]] auto lower_inline_ray_query_to_ast(Function kernel, const ShaderOption &option) noexcept {
    auto xir_module = xir::ast_to_xir_translate(kernel, {});
    xir_module->set_name(luisa::format("kernel_{:016x}", kernel.hash()));
    if (!option.name.empty()) { xir_module->set_location(option.name); }
    verify_xir_or_error(xir_module.get(), "AST translation (inline ray query)");

    auto reconstruct_info = xir::reconstruct_ray_query_loop_pass_run_on_module(xir_module.get());
    if (!reconstruct_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "CUDA AST inline ray-query lowering rejected {} malformed ray-query loop(s).",
            reconstruct_info.error_count);
    }
    verify_xir_or_error(xir_module.get(), "inline ray-query reconstruction");

    xir::PassPipeline cleanup;
    cleanup.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    cleanup.add("local-store-forward", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    cleanup.add("local-load-elimination", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    cleanup.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    cleanup.add("promote-ref-arg", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::promote_ref_arg_pass_run_on_module(m, &r);
        return i.promoted_ref_arg_count > 0u;
    });
    cleanup.add("local-store-forward", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    cleanup.add("local-load-elimination", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    cleanup.add("mem2reg", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::mem2reg_pass_run_on_module(m, &r);
        return i.changed();
    });
    cleanup.add("dce", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    static_cast<void>(cleanup.run(xir_module.get()));
    verify_xir_or_error(xir_module.get(), "inline ray-query pre-pipeline cleanup");

    auto rq_lower_info = xir::lower_ray_query_to_pipeline_pass_run_on_module(xir_module.get());
    if (!rq_lower_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "CUDA AST inline ray-query pipeline lowering failed with {} error(s).",
            rq_lower_info.error_count);
    }
    verify_xir_or_error(xir_module.get(), "inline ray-query pipeline lowering");

    xir::xir_to_ast_normalize_module(xir_module.get());
    xir::XIR2ASTConfig config{
        .bound_arguments = kernel.bound_arguments(),
        .cache_transformed_functions = true};
    for (auto *function : xir_module->function_list()) {
        if (function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL) {
            return xir::xir_to_ast_translate(
                *static_cast<xir::FunctionDefinition *>(function), config);
        }
    }
    LUISA_ERROR_WITH_LOCATION("CUDA AST inline ray-query lowering did not produce a kernel definition.");
}

}  // namespace cuda_device_detail
}

}// namespace luisa::compute::cuda

#endif

#include "cuda_error.h"
#include "cuda_device.h"
#include "cuda_buffer.h"
#include "cuda_mesh.h"
#include "cuda_curve.h"
#include "cuda_procedural_primitive.h"
#include "cuda_motion_instance.h"
#include "cuda_accel.h"
#include "cuda_stream.h"
#include "cuda_event.h"
#if !defined(LUISA_COMPUTE_ENABLE_LLVM)
#include "cuda_codegen_ast.h"
#endif
#include "cuda_compiler.h"
#include "cuda_bindless_array.h"
#include "cuda_command_encoder.h"
#include "cuda_texture.h"
#include "cuda_shader_native.h"
#include "cuda_shader_optix.h"
#include "cuda_shader_metadata.h"
#include "cuda_kernel_entry.h"
#include "cuda_debug_capture.h"
#include "../common/shader_artifact_manifest.h"
#include "optix_api.h"
#include "cuda_swapchain.h"
#include "cuda_sparse_heap.h"

#include "cuda_builtin_embedded.hpp"
#ifdef LUISA_COMPUTE_ENABLE_CUDADEVRT
#include "cuda_devrt_embedded.h"
#endif

#include "extensions/cuda_dstorage.h"
#include "extensions/cuda_denoiser.h"
#include "extensions/cuda_pinned_memory.h"
#include "extensions/cuda_accel_archive_ext.h"
#include "extensions/cuda_graph_ext.h"
#include "extensions/cuda_pdl_stream.h"

#ifdef LUISA_COMPUTE_ENABLE_NVTT
#include "extensions/cuda_texture_compression.h"
#endif

#define LUISA_CUDA_KERNEL_DEBUG 1

#ifndef NDEBUG
#define LUISA_CUDA_DUMP_SOURCE 1
#else
// Deliberately not moved into a file-local `cuda_device_detail` namespace like
// its neighbours: in debug builds the same spelling is a macro (see above), so a
// qualified `cuda_device_detail::LUISA_CUDA_DUMP_SOURCE` would expand to the
// macro inside the qualified name.
static const bool LUISA_CUDA_DUMP_SOURCE = [] {
    // read env LUISA_DUMP_SOURCE
    auto env = std::getenv("LUISA_DUMP_SOURCE");
    if (env == nullptr) return false;
    return luisa::string_view{env} == "1";
}();
#endif

namespace cuda_device_detail_5 {
static const bool LUISA_CUDA_ENABLE_OPTIX_VALIDATION = [] {
    // read env LUISA_OPTIX_VALIDATION
    auto env = std::getenv("LUISA_OPTIX_VALIDATION");
    if (env == nullptr) return false;
    return luisa::string_view{env} == "1";
}();

}  // namespace cuda_device_detail_5
namespace luisa::compute::cuda {

// Experimental serializer: opt in separately from LLVM code generation.
namespace cuda_device_detail_3 {
static const bool cuda_llvm_optix_ir_requested = [] {
    auto value = std::getenv("LUISA_CUDA_LLVM_OPTIX_IR");
    return value != nullptr && luisa::string_view{value} == "1";
}();

}  // namespace cuda_device_detail_3
#if defined(LUISA_ENABLE_XIR) && defined(LUISA_COMPUTE_ENABLE_LLVM)
// Bump this when LLVM lowering, the XIR schedule, or the kernel ABI changes.
// Revision 32 expands CUDASurface to 32B and switches direct texture sampling to hardware tex.
// Revision 33 names compute entries `luisa_kernel_<hash16>` instead of `kernel_main`.
// Revision 34 adds the post-CFG byte-buffer/early-cse/select-factor cleanup.
// Revision 35 coalesces same-block activemask, reconverges single-leader warp branches via bar.warp.sync, and uses fns.b32 for sparse warp prefix scans.
// Revision 36 adds full 128-bit ballot mask handling for warp_ballot_find_msb and warp_ballot_bit_extract alongside subgroup Tier 1/2 lowering.
namespace cuda_device_detail_2 {
static constexpr uint64_t cuda_llvm_cache_revision = 36u;

[[nodiscard]] static uint64_t cuda_llvm_shader_hash(Function kernel, const ShaderOption &option,
                                                   uint32_t cuda_arch, uint32_t driver_version) noexcept {
    static const auto libdevice_hash = luisa::hash64(
        luisa_compute_cuda_libdevice_10,
        static_cast<size_t>(luisa_compute_cuda_libdevice_10_size),
        luisa::hash64_default_seed);
    auto texture_storage_hash = luisa::hash64_default_seed;
    for (auto i = 0u; i < kernel.bound_arguments().size(); i++) {
        if (auto binding = luisa::get_if<Function::TextureBinding>(&kernel.bound_arguments()[i])) {
            // LLVM specializes captured texture loads/stores for their storage
            // format. Runtime handles are not part of the compiled identity.
            auto storage = reinterpret_cast<const CUDATexture *>(binding->handle)->storage();
            texture_storage_hash = luisa::hash_combine(
                {i, static_cast<uint64_t>(storage)}, texture_storage_hash);
        }
    }
    return luisa::hash_combine({
        cuda_llvm_cache_revision,
        kernel.hash(),
        luisa::hash_value(luisa::string_view{LLVM_VERSION_STRING}),
        libdevice_hash,
        cuda_arch,
        driver_version,
        OPTIX_VERSION,
        option.enable_fast_math,
        option.enable_debug_info,
        std::clamp(option.max_registers, 0u, 255u),
        luisa::hash_value(option.name),
        cuda_device_detail::LUISA_XIR_NORMALIZE_CFG,
        cuda_device_detail::LUISA_XIR_ELIMINATE_EARLY_RETURN,
        texture_storage_hash});
}
}// namespace cuda_device_detail_2
#endif

namespace cuda_device_detail_2 {
[[nodiscard]] static auto cuda_array_format(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::R8SInt: return CU_AD_FORMAT_SIGNED_INT8;
        case PixelFormat::R8UInt: [[fallthrough]];
        case PixelFormat::R8UNorm: return CU_AD_FORMAT_UNSIGNED_INT8;
        case PixelFormat::RG8SInt: return CU_AD_FORMAT_SIGNED_INT8;
        case PixelFormat::RG8UInt: [[fallthrough]];
        case PixelFormat::RG8UNorm: return CU_AD_FORMAT_UNSIGNED_INT8;
        case PixelFormat::RGBA8SInt: return CU_AD_FORMAT_SIGNED_INT8;
        case PixelFormat::RGBA8UInt: [[fallthrough]];
        case PixelFormat::RGBA8UNorm: [[fallthrough]];
        case PixelFormat::RGBA8SRGB: return CU_AD_FORMAT_UNSIGNED_INT8;
        case PixelFormat::R16SInt: return CU_AD_FORMAT_SIGNED_INT16;
        case PixelFormat::R16UInt: [[fallthrough]];
        case PixelFormat::R16UNorm: return CU_AD_FORMAT_UNSIGNED_INT16;
        case PixelFormat::RG16SInt: return CU_AD_FORMAT_SIGNED_INT16;
        case PixelFormat::RG16UInt: [[fallthrough]];
        case PixelFormat::RG16UNorm: return CU_AD_FORMAT_UNSIGNED_INT16;
        case PixelFormat::RGBA16SInt: return CU_AD_FORMAT_SIGNED_INT16;
        case PixelFormat::RGBA16UInt: [[fallthrough]];
        case PixelFormat::RGBA16UNorm: return CU_AD_FORMAT_UNSIGNED_INT16;
        case PixelFormat::R32SInt: return CU_AD_FORMAT_SIGNED_INT32;
        case PixelFormat::R32UInt: return CU_AD_FORMAT_UNSIGNED_INT32;
        case PixelFormat::RG32SInt: return CU_AD_FORMAT_SIGNED_INT32;
        case PixelFormat::RG32UInt: return CU_AD_FORMAT_UNSIGNED_INT32;
        case PixelFormat::RGBA32SInt: return CU_AD_FORMAT_SIGNED_INT32;
        case PixelFormat::RGBA32UInt: return CU_AD_FORMAT_UNSIGNED_INT32;
        case PixelFormat::R16F: return CU_AD_FORMAT_HALF;
        case PixelFormat::RG16F: return CU_AD_FORMAT_HALF;
        case PixelFormat::RGBA16F: return CU_AD_FORMAT_HALF;
        case PixelFormat::R32F: return CU_AD_FORMAT_FLOAT;
        case PixelFormat::RG32F: return CU_AD_FORMAT_FLOAT;
        case PixelFormat::RGBA32F: return CU_AD_FORMAT_FLOAT;
        case PixelFormat::BC1UNorm: return CU_AD_FORMAT_BC1_UNORM;
        case PixelFormat::BC2UNorm: return CU_AD_FORMAT_BC2_UNORM;
        case PixelFormat::BC3UNorm: return CU_AD_FORMAT_BC3_UNORM;
        case PixelFormat::BC4UNorm: return CU_AD_FORMAT_BC4_UNORM;
        case PixelFormat::BC5UNorm: return CU_AD_FORMAT_BC5_UNORM;
        case PixelFormat::BC6HUF16: return CU_AD_FORMAT_BC6H_UF16;
        case PixelFormat::BC7UNorm: [[fallthrough]];
        case PixelFormat::BC7SRGB: return CU_AD_FORMAT_BC7_UNORM;
        default: break;
    }
    LUISA_ERROR_WITH_LOCATION("Invalid pixel format 0x{:02x}.",
                              luisa::to_underlying(format));
}

[[nodiscard]] static auto cuda_array_channels(PixelFormat format) noexcept {
    // CUDA arrays take the channel count of the *CUDA* format, which is not
    // always the logical LuisaCompute one: BC1 (CU_AD_FORMAT_BC1_UNORM) is a
    // 4-channel format in CUDA even though LuisaCompute describes it as RGB, so
    // its 3 logical channels widen to 4. BC6H is the opposite case: it is a
    // genuine 3-channel format ("3 channel unsigned half-float" in cuda.h) and
    // cuArray3DCreate/cuMipmappedArrayCreate reject a 4-channel descriptor
    // with CUDA_ERROR_INVALID_VALUE.
    if (format == PixelFormat::BC6HUF16) { return 3u; }
    auto channels = pixel_format_channel_count(format);
    return channels == 3u ? 4u : channels;
}

}  // namespace cuda_device_detail_2

namespace cuda_device_detail_pdl {

// The process-wide kill switch for the stream-form PDL path (see
// include/luisa/backends/ext/cuda/cuda_pdl_ext.h). Resolved once: it exists so a
// build can be profiled or CI-run without the feature.
[[nodiscard]] bool pdl_kill_switch() noexcept {
    static const auto disabled =
        luisa::compute::detail::env_flag("LUISA_DISABLE_PDL_STREAM");
    return disabled;
}

}// namespace cuda_device_detail_pdl

bool CUDADevice::use_relocatable_ptx(luisa::string_view ptx) const noexcept {
    auto config = static_cast<const CUDADeviceConfigExt *>(_device_config_ext.get());
    return config != nullptr && config->use_relocatable_ptx(ptx);
}

CUDADevice::CUDADevice(Context &&ctx, size_t device_id,
                       const BinaryIO *io, bool use_lmdb,
                       luisa::unique_ptr<DeviceConfigExt> device_config_ext,
                       bool headless) noexcept
    : DeviceInterface{std::move(ctx)},
      _handle{device_id}, _io{io},
      _device_config_ext{std::move(device_config_ext)} {
    if (_device_config_ext != nullptr) {
        // The config knob is the *codegen* half only: it makes every kernel of this
        // device carry the automatic wait-at-entry prologue. The launch policy keeps
        // its default (on), because relaxing a grid that waits for its programmatic
        // dependency is what this backend already did before the prologue existed;
        // turning that off would silently disable a working optimization for every
        // kernel that calls `grid_dependency_synchronize()` itself. Use
        // `CUDAPdlStreamExt::set_pdl_stream_enabled()` or
        // `LUISA_DISABLE_PDL_STREAM=1` to switch the policy off.
        _pdl_auto_prologue =
            static_cast<CUDADeviceConfigExt *>(_device_config_ext.get())
                ->enable_programmatic_stream_serialization() &&
            !cuda_device_detail_pdl::pdl_kill_switch();
    }
    // decide once whether ray tracing is answered by the software fallback:
    // the user may force it through the DeviceConfigExt, and a machine whose
    // OptiX runtime cannot be loaded has no hardware path at all.
    _use_fallback_rtx = [this] {
        if (_device_config_ext != nullptr) {
            if (static_cast<CUDADeviceConfigExt *>(_device_config_ext.get())
                    ->use_fallback_rtx()) {
                return true;
            }
        }
        // `LUISA_CUDA_FALLBACK_RTX=1` forces the fallback for testing (the
        // examples cannot hand a DeviceConfigExt to create_device()); the
        // supported surface stays `DeviceConfigExt::use_fallback_rtx()`.
        if (auto env = std::getenv("LUISA_CUDA_FALLBACK_RTX")) {
            return luisa::string_view{env} == "1";
        }
        return !optix::available();
    }();
    if (_use_fallback_rtx) {
        LUISA_INFO("CUDA ray tracing uses the software fallback "
                   "(OptiX is not initialised).");
    }
    // Plan 1B (#11): optional green-context / locality-domain preference. The
    // probe is best effort: an unsupported device, an older driver (< 12.4) or a
    // failed SM partition warns and falls back to the default primary context.
    if (_device_config_ext != nullptr) {
        auto *config = static_cast<CUDADeviceConfigExt *>(_device_config_ext.get());
        auto prefer_green = config->prefer_green_context();
        auto prefer_locality = config->prefer_locality_domain();
        if (prefer_green || prefer_locality) {
            auto requested_sm_count = config->green_context_sm_count();
            auto driver_version = _handle.driver_version();
            with_handle([&] {
                auto device = _handle.device();
#if CUDA_VERSION >= 12040
                if (driver_version < 12040u) {
                    LUISA_WARNING_WITH_LOCATION(
                        "CUDA green context / locality domain requested by "
                        "CUDADeviceConfigExt but requires driver >= 12.4 (driver is {}); "
                        "falling back to the default CUDA context.",
                        driver_version);
                    return;
                }
                CUdevResource sm_resource{};
                if (cuDeviceGetDevResource(device, &sm_resource, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS ||
                    sm_resource.type != CU_DEV_RESOURCE_TYPE_SM) {
                    LUISA_WARNING_WITH_LOCATION(
                        "CUDA green context / locality domain requested by "
                        "CUDADeviceConfigExt but cuDeviceGetDevResource failed; "
                        "falling back to the default CUDA context.");
                    return;
                }
                if (prefer_locality) {
                    int locality_domains = 0;
#if CUDA_VERSION >= 13050
                    if (driver_version >= 13050u &&
                        cuDeviceGetAttribute(&locality_domains,
                                             CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT,
                                             device) == CUDA_SUCCESS &&
                        locality_domains > 0) {
                        LUISA_INFO("CUDA locality domains available: {} (device reports {} SMs).",
                                   locality_domains, sm_resource.sm.smCount);
                    } else
#endif
                    {
                        LUISA_WARNING_WITH_LOCATION(
                            "CUDA locality-domain allocation requested by CUDADeviceConfigExt "
                            "but the device/driver does not report locality domains; "
                            "falling back to the default device-wide allocation.");
                    }
                }
                if (prefer_green) {
                    auto available = sm_resource.sm.smCount;
                    auto min_count = requested_sm_count == 0u ? 1u :
                                     std::min(requested_sm_count, available);
                    CUdevResource group{};
                    CUdevResource remainder{};
                    unsigned int nb_groups = 1u;
                    auto split_ok =
                        cuDevSmResourceSplitByCount(&group, &nb_groups, &sm_resource,
                                                    &remainder, 0u, min_count) == CUDA_SUCCESS &&
                        nb_groups == 1u && group.type == CU_DEV_RESOURCE_TYPE_SM;
                    CUdevResourceDesc desc{};
                    if (split_ok) {
                        split_ok = cuDevResourceGenerateDesc(&desc, &group, 1u) == CUDA_SUCCESS;
                    }
                    CUgreenCtx green_ctx{};
                    if (split_ok) {
                        split_ok = cuGreenCtxCreate(&green_ctx, desc, device,
                                                    CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                                  green_ctx != nullptr;
                    }
                    if (!split_ok) {
                        LUISA_WARNING_WITH_LOCATION(
                            "CUDA green context requested by CUDADeviceConfigExt "
                            "(sm_count={}) could not be created; "
                            "falling back to the default CUDA context.",
                            requested_sm_count);
                        return;
                    }
                    // The probe succeeded. Release the probe context and keep
                    // the default primary context; the caller's streams still
                    // run on it, so device creation cannot be broken by a
                    // platform that exposes the APIs but cannot schedule work
                    // on the partition.
                    LUISA_INFO("CUDA green context probe succeeded (requested_sm_count={}, "
                               "available_sm_count={}); using the default primary context.",
                               requested_sm_count, available);
                    static_cast<void>(cuGreenCtxDestroy(green_ctx));
                }
#else
                static_cast<void>(device);
                LUISA_WARNING_WITH_LOCATION(
                    "CUDA green context / locality domain requires CUDA >= 12.4 headers "
                    "(toolkit is {}); falling back to the default CUDA context.",
                    CUDA_VERSION);
#endif
            });
        }
    }
    // provide a default binary IO
    if (_io == nullptr) {
        _default_io = luisa::make_unique<DefaultBinaryIO>(context(), false, use_lmdb);
        _io = _default_io.get();
    }
    if (headless) { return; }
#if !defined(LUISA_COMPUTE_ENABLE_LLVM)
    _compiler = luisa::make_unique<CUDACompiler>(this);
#endif
    // Load pre-compiled low-SM PTX for built-in update kernels directly without
    // invoking NVRTC at device initialization.
    luisa::vector<std::byte> builtin_kernel_ptx;
    {
        auto raw_ptr = reinterpret_cast<const std::byte *>(luisa_compute_cuda_builtin_kernels);
        auto raw_size = static_cast<size_t>(luisa_compute_cuda_builtin_kernels_size);
        builtin_kernel_ptx.assign(raw_ptr, raw_ptr + raw_size);
        if (builtin_kernel_ptx.empty() || builtin_kernel_ptx.back() != std::byte{0}) {
            builtin_kernel_ptx.emplace_back(std::byte{0});
        }
    }
    with_handle([&] {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_id;
        LUISA_CHECK_CUDA(cuMemGetAllocationGranularity(&_sparse_granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    });
    // prepare default shaders
    with_handle([&] {
        auto error = cuModuleLoadData(&_builtin_kernel_module, builtin_kernel_ptx.data());
        auto retry_with_ptx_version_patched = [this](auto error, auto &builtin_kernel_ptx) noexcept -> CUresult {
            const char *error_string = nullptr;
            cuGetErrorString(error, &error_string);
            LUISA_WARNING_WITH_LOCATION(
                "Failed to load built-in kernels: {} "
                "Re-trying with patched PTX version...",
                error_string ? error_string : "Unknown error");
            CUDAShader::_patch_ptx_version(builtin_kernel_ptx);
            return cuModuleLoadData(&_builtin_kernel_module, builtin_kernel_ptx.data());
        };
        if (error == CUDA_ERROR_UNSUPPORTED_PTX_VERSION) {
            error = retry_with_ptx_version_patched(error, builtin_kernel_ptx);
        }
        LUISA_CHECK_CUDA(error);
        LUISA_CHECK_CUDA(cuModuleGetFunction(
            &_accel_update_function, _builtin_kernel_module,
            "update_accel"));
        LUISA_CHECK_CUDA(cuModuleGetFunction(
            &_bindless_array_update_function, _builtin_kernel_module,
            "update_bindless_array"));
        LUISA_CHECK_CUDA(cuModuleGetFunction(
            &_instance_handle_update_function, _builtin_kernel_module,
            "update_accel_instance_handles"));
    });

    // check cudadevrt
#if defined(LUISA_COMPUTE_ENABLE_CUDADEVRT) && !defined(LUISA_COMPUTE_ENABLE_LLVM)
    if (_device_config_ext != nullptr &&
        !static_cast<CUDADeviceConfigExt *>(_device_config_ext.get())->use_cudadevrt()) { return; }
    _cudadevrt_library = luisa::string_view{reinterpret_cast<const char *>(luisa_compute_cudadevrt), luisa_compute_cudadevrt_size};
    {
        auto sm_option = luisa::format("-arch=compute_{}", handle().compute_capability());
        std::array options{sm_option.c_str(),
                           "--std=c++17",
                           "--use_fast_math",
                           "-default-device",
                           "-restrict",
                           "-extra-device-vectorization",
                           "-dw",
                           "-w",
                           "-ewp"};
        // TODO: this check can consume hundreds of milliseconds! Is there a better way?
        // generate some non-sense kernel source with dynamic parallelism
        auto dummy_kernel_src = R"(__global__ void a() {} __global__ void b() { a<<<1024,32>>>(); })";
        auto dummy_ptx = _compiler->compile(dummy_kernel_src, "dummy_devrt_check.cu", options);
        void *output_cubin = nullptr;
        size_t output_cubin_size = 0u;
        with_handle([&] {
            CUlinkState link_state{};
            LUISA_CHECK_CUDA(cuLinkCreate(0u, nullptr, nullptr, &link_state));
            auto report_failure_and_clear_library = [&](auto phase) {
                LUISA_WARNING_WITH_LOCATION(
                    "Found CUDA device runtime library but the driver does not "
                    "recognize it when {}. Indirect kernel dispatch will not be available.",
                    phase);
                _cudadevrt_library = {};
            };
            if (cuLinkAddData(link_state, CU_JIT_INPUT_PTX,
                              dummy_ptx.data(), dummy_ptx.size(),
                              "dummy_kernel", 0u, nullptr, nullptr) != CUDA_SUCCESS) {
                report_failure_and_clear_library("adding the kernel PTX");
            } else if (cuLinkAddData(link_state, CU_JIT_INPUT_LIBRARY,
                                     const_cast<char *>(_cudadevrt_library.data()), _cudadevrt_library.size(),
                                     "cudadevrt", 0u, nullptr, nullptr) != CUDA_SUCCESS) {
                report_failure_and_clear_library("adding the device runtime library");
            } else if (cuLinkComplete(link_state, &output_cubin, &output_cubin_size) != CUDA_SUCCESS) {
                report_failure_and_clear_library("completing linking");
            }
            LUISA_CHECK_CUDA(cuLinkDestroy(link_state));
        });
    }
#endif
}

CUDADevice::~CUDADevice() noexcept {
    with_handle([this] {
        LUISA_CHECK_CUDA(cuCtxSynchronize());
        {
            std::scoped_lock lock{_sampler_table_mutex};
            for (auto chunk : _sampler_table_chunks) {
                LUISA_CHECK_CUDA(cuMemFree(chunk));
            }
            _sampler_table_chunks.clear();
            _sampler_table_free_list.clear();
        }
        if (_builtin_kernel_module)
            LUISA_CHECK_CUDA(cuModuleUnload(_builtin_kernel_module));
    });
}

CUdeviceptr CUDADevice::allocate_sampler_table() noexcept {
    std::scoped_lock lock{_sampler_table_mutex};
    if (_sampler_table_free_list.empty()) {
        constexpr size_t table_stride = 16u * sizeof(uint64_t);
        constexpr size_t tables_per_chunk = 512u;
        constexpr size_t chunk_bytes = table_stride * tables_per_chunk;
        CUdeviceptr chunk{};
        with_handle([&] {
            LUISA_CHECK_CUDA(cuMemAlloc(&chunk, chunk_bytes));
            LUISA_CHECK_CUDA(cuMemsetD8(chunk, 0u, chunk_bytes));
        });
        _sampler_table_chunks.emplace_back(chunk);
        _sampler_table_free_list.reserve(_sampler_table_free_list.size() + tables_per_chunk);
        for (auto i = tables_per_chunk; i > 0u; --i) {
            _sampler_table_free_list.emplace_back(chunk + (i - 1u) * table_stride);
        }
    }
    auto ptr = _sampler_table_free_list.back();
    _sampler_table_free_list.pop_back();
    return ptr;
}

void CUDADevice::deallocate_sampler_table(CUdeviceptr ptr) noexcept {
    if (ptr == 0ull) { return; }
    std::scoped_lock lock{_sampler_table_mutex};
    _sampler_table_free_list.emplace_back(ptr);
}

lc::fallback_rtx::FallbackRtxDevice *CUDADevice::fallback_rtx() noexcept {
    if (!_use_fallback_rtx) { return nullptr; }
    std::scoped_lock lock{_fallback_rtx_mutex};
    if (_fallback_rtx == nullptr) { _fallback_rtx = luisa::make_unique<lc::fallback_rtx::FallbackRtxDevice>(this); }
    return _fallback_rtx.get();
}

CUDAEventManager *CUDADevice::event_manager() const noexcept {
    std::scoped_lock lock{_event_manager_mutex};
    if (_event_manager == nullptr) [[unlikely]] {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
        VkDevice device{};
        VkPhysicalDevice physical_device{};
        if (_device_config_ext) {
            auto ext_device = static_cast<CUDADeviceConfigExt *>(_device_config_ext.get())->get_external_vk_device();
            device = ext_device.device;
            physical_device = ext_device.physical_device;
        }
        _event_manager = luisa::make_unique<CUDAEventManager>(handle().handle_uuid(), physical_device, device);
#else
        _event_manager = luisa::make_unique<CUDAEventManager>(handle().handle_uuid());
#endif
    }
    return _event_manager.get();
}

bool CUDADevice::pdl_stream_enabled() const noexcept {
    // See cuda_device_detail_pdl::pdl_kill_switch(): the switch is resolved once
    // and gates the runtime policy as well as the creation-time prologue.
    return !cuda_device_detail_pdl::pdl_kill_switch() &&
           _pdl_stream_enabled.load(std::memory_order_relaxed);
}

CUDADevice::PdlLaunchStats CUDADevice::pdl_launch_stats() const noexcept {
    return PdlLaunchStats{
        .relaxed_launches = _pdl_relaxed_launches.load(std::memory_order_relaxed),
        .strict_launches = _pdl_strict_launches.load(std::memory_order_relaxed),
        .driver_fallbacks = _pdl_driver_fallbacks.load(std::memory_order_relaxed)};
}

void CUDADevice::reset_pdl_launch_stats() noexcept {
    _pdl_relaxed_launches.store(0u, std::memory_order_relaxed);
    _pdl_strict_launches.store(0u, std::memory_order_relaxed);
    _pdl_driver_fallbacks.store(0u, std::memory_order_relaxed);
}

void CUDADevice::note_pdl_launch(bool relaxed) noexcept {
    if (relaxed) {
        _pdl_relaxed_launches.fetch_add(1u, std::memory_order_relaxed);
    } else {
        _pdl_strict_launches.fetch_add(1u, std::memory_order_relaxed);
    }
}

void CUDADevice::note_pdl_driver_fallback() noexcept {
    _pdl_driver_fallbacks.fetch_add(1u, std::memory_order_relaxed);
}

BufferCreationInfo CUDADevice::create_buffer(const Type *element,
                                             size_t elem_count,
                                             void *external_memory) noexcept {
    BufferCreationInfo info{};
    elem_count = std::max<size_t>(elem_count, 1u);
    if (element == Type::of<IndirectKernelDispatch>()) {
        LUISA_ASSERT(external_memory == nullptr,
                     "Indirect dispatch buffer cannot "
                     "be created from external memory.");
        auto buffer = with_handle([elem_count] {
            return new_with_allocator<CUDAIndirectDispatchBuffer>(elem_count);
        });
        info.handle = reinterpret_cast<uint64_t>(buffer);
        info.native_handle = reinterpret_cast<void *>(buffer->device_address());
        info.element_stride = sizeof(CUDAIndirectDispatchBuffer::Dispatch);
        info.total_size_bytes = buffer->size_bytes();
    } else if (element == Type::of<void>()) {
        info.element_stride = 1;
        info.total_size_bytes = elem_count;
        auto buffer = with_handle([size = info.total_size_bytes, em = external_memory] {
            return em ? new_with_allocator<CUDABuffer>(reinterpret_cast<CUdeviceptr>(em), size) :
                        new_with_allocator<CUDABuffer>(size);
        });
        info.handle = reinterpret_cast<uint64_t>(buffer);
        info.native_handle = reinterpret_cast<void *>(buffer->device_address());
    } else {
        info.element_stride = CUDACompiler::type_size(element);
        info.total_size_bytes = info.element_stride * elem_count;
        auto buffer = with_handle([size = info.total_size_bytes, em = external_memory] {
            return em ? new_with_allocator<CUDABuffer>(reinterpret_cast<CUdeviceptr>(em), size) :
                        new_with_allocator<CUDABuffer>(size);
        });
        info.handle = reinterpret_cast<uint64_t>(buffer);
        info.native_handle = reinterpret_cast<void *>(buffer->device_address());
    }
    return info;
}

void CUDADevice::destroy_buffer(uint64_t handle) noexcept {
    with_handle([buffer = reinterpret_cast<CUDABufferBase *>(handle)] {
        delete_with_allocator(buffer);
    });
}

ResourceCreationInfo CUDADevice::create_texture(PixelFormat format, uint dimension,
                                                uint width, uint height, uint depth, uint mipmap_levels,
                                                void *external_native_handle, bool simultaneous_access,
                                                bool allow_raster_target) noexcept {
    LUISA_ASSERT(external_native_handle == nullptr, "Not implemented.");
    auto p = with_handle([=] {
        auto array_format = cuda_device_detail_2::cuda_array_format(format);
        auto channels = cuda_device_detail_2::cuda_array_channels(format);
        CUDA_ARRAY3D_DESCRIPTOR array_desc{};
        array_desc.Width = width;
        array_desc.Height = height;
        array_desc.Depth = dimension == 2u ? 0u : depth;
        array_desc.Format = array_format;
        array_desc.NumChannels = channels;
        if (!is_block_compressed(format)) {
            array_desc.Flags = CUDA_ARRAY3D_SURFACE_LDST;
        }
        auto array_handle = [&] {
            if (mipmap_levels == 1u) {
                CUarray handle{nullptr};
                LUISA_CHECK_CUDA(cuArray3DCreate(&handle, &array_desc));
                return reinterpret_cast<uint64_t>(handle);
            }
            CUmipmappedArray handle{nullptr};
            LUISA_CHECK_CUDA(cuMipmappedArrayCreate(&handle, &array_desc, mipmap_levels));
            return reinterpret_cast<uint64_t>(handle);
        }();
        return new_with_allocator<CUDATexture>(
            this, array_handle, make_uint3(width, height, depth),
            format, mipmap_levels);
    });
    return {.handle = reinterpret_cast<uint64_t>(p),
            .native_handle = reinterpret_cast<void *>(p->handle())};
}

void CUDADevice::destroy_texture(uint64_t handle) noexcept {
    with_handle([array = reinterpret_cast<CUDATexture *>(handle)] {
        delete_with_allocator(array);
    });
}

ResourceCreationInfo CUDADevice::create_bindless_array(size_t size, BindlessSlotType type) noexcept {
    LUISA_ASSERT(type == BindlessSlotType::MULTIPLE);
    auto p = with_handle([this, size] { return new_with_allocator<CUDABindlessArray>(this, size); });
    return {.handle = reinterpret_cast<uint64_t>(p),
            .native_handle = reinterpret_cast<void *>(p->handle())};
}

void CUDADevice::destroy_bindless_array(uint64_t handle) noexcept {
    with_handle([array = reinterpret_cast<CUDABindlessArray *>(handle)] {
        delete_with_allocator(array);
    });
}

ResourceCreationInfo CUDADevice::create_stream(StreamTag stream_tag) noexcept {
#ifndef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    if (stream_tag == StreamTag::GRAPHICS) {
        LUISA_WARNING_WITH_LOCATION("Swapchains are not enabled on CUDA backend, "
                                    "Graphics streams might not work properly.");
    }
#endif
    auto p = with_handle([&] { return new_with_allocator<CUDAStream>(this); });
    return {.handle = reinterpret_cast<uint64_t>(p),
            .native_handle = p->handle()};
}

void CUDADevice::destroy_stream(uint64_t handle) noexcept {
    with_handle([stream = reinterpret_cast<CUDAStream *>(handle)] {
        delete_with_allocator(stream);
    });
}

void CUDADevice::synchronize_stream(uint64_t stream_handle) noexcept {
    with_handle([stream = reinterpret_cast<CUDAStream *>(stream_handle)] {
        stream->synchronize();
    });
}

void CUDADevice::set_stream_log_callback(uint64_t stream_handle, const StreamLogCallback &callback) noexcept {
    reinterpret_cast<CUDAStream *>(stream_handle)->set_log_callback(callback);
}

void CUDADevice::dispatch(uint64_t stream_handle, CommandList &&list) noexcept {
    auto _hp = host_profiler::zone("luisa.cuda.device.dispatch");
    if (!list.empty()) {
        with_handle([stream = reinterpret_cast<CUDAStream *>(stream_handle),
                     list = std::move(list)]() mutable noexcept {
            stream->dispatch(std::move(list));
        });
    }
}

SwapchainCreationInfo CUDADevice::create_swapchain(const SwapchainOption &option, uint64_t stream_handle) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    auto chain = with_handle([&] {
        return new_with_allocator<CUDASwapchain>(this, option);
    });
    SwapchainCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(chain);
    info.native_handle = chain->native_handle();
    info.storage = chain->pixel_storage();
    return info;
#else
    LUISA_ERROR_WITH_LOCATION("Swapchains are not enabled on the CUDA backend. "
                              "You need to enable the GUI module and install "
                              "the Vulkan SDK (>= 1.1) to enable it.");
#endif
}

void CUDADevice::destroy_swapchain(uint64_t handle) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    with_handle([chain = reinterpret_cast<CUDASwapchain *>(handle)] {
        delete_with_allocator(chain);
    });
#else
    LUISA_ERROR_WITH_LOCATION("Swapchains are not enabled on the CUDA backend. "
                              "You need to enable the GUI module and install "
                              "the Vulkan SDK (>= 1.1) to enable it.");
#endif
}

void CUDADevice::present_display_in_stream(uint64_t stream_handle, uint64_t swapchain_handle, uint64_t image_handle) noexcept {
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
    with_handle([stream = reinterpret_cast<CUDAStream *>(stream_handle),
                 chain = reinterpret_cast<CUDASwapchain *>(swapchain_handle),
                 image = reinterpret_cast<CUDATexture *>(image_handle)] {
        chain->present(stream, image);
    });
#else
    LUISA_ERROR_WITH_LOCATION("Swapchains are not enabled on the CUDA backend. "
                              "You need to enable the GUI module and install "
                              "the Vulkan SDK (>= 1.1) to enable it.");
#endif
}

[[nodiscard]] inline luisa::optional<CUDAShaderMetadata>
parse_shader_metadata(luisa::string_view data,
                      luisa::string_view name) noexcept {
    if (data.empty()) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to parse shader metadata for '{}': "
            "PTX source is empty.",
            name);
        return luisa::nullopt;
    }
    constexpr luisa::string_view metadata_prefix = "// METADATA: ";
    if (!data.starts_with(metadata_prefix)) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to parse shader metadata for '{}': "
            "Sidecar does not start with metadata prefix.",
            name);
        return luisa::nullopt;
    }
    auto m = data.substr(metadata_prefix.size());
    auto metadata = deserialize_cuda_shader_metadata(m);
    if (!metadata) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to parse shader metadata for '{}': "
            "invalid metadata string '{}'.",
            name, m);
        return luisa::nullopt;
    }
    return metadata;
}

template<bool allow_update_expected_metadata>
[[nodiscard]] inline luisa::vector<std::byte> load_shader_code(
    BinaryStream *metadata_stream,
    BinaryStream *ptx_stream,
    luisa::string_view name,
    bool warn_not_found,
    CUDAShaderMetadata &expected_metadata) noexcept {

    // check if the stream is valid
    if (ptx_stream == nullptr || ptx_stream->length() == 0u ||
        metadata_stream == nullptr || metadata_stream->length() == 0u) {
        if (warn_not_found) {
            LUISA_WARNING_WITH_LOCATION(
                "Shader '{}' is not found in cache. "
                "This may be caused by a mismatch between the shader source and the cached binary. "
                "The shader will be recompiled.",
                name);
        } else {
            LUISA_VERBOSE("Shader '{}' is not found in cache. "
                          "The shader will be recompiled.",
                          name);
        }
        return {};
    }
    // read metadata string from stream
    luisa::string meta_data;
    meta_data.resize(metadata_stream->length());
    metadata_stream->read(luisa::span{
        reinterpret_cast<std::byte *>(meta_data.data()),
        meta_data.size() * sizeof(char)});

    // read ptx
    luisa::vector<std::byte> ptx_data;
    ptx_data.resize(ptx_stream->length());
    ptx_stream->read(luisa::span{
        reinterpret_cast<std::byte *>(ptx_data.data()),
        ptx_data.size() * sizeof(char)});

    // parse metadata
    auto metadata = parse_shader_metadata(meta_data, name);
    if (!metadata) {
        LUISA_WARNING_WITH_LOCATION(
            "Shader '{}' is found in cache, but its metadata is invalid. "
            "This may be caused by a mismatch between the shader source and the cached binary. "
            "The shader will be recompiled.",
            name);
        return {};
    }
    if (!cuda_shader_code_matches_format(ptx_data, metadata->code_format)) {
        LUISA_WARNING_WITH_LOCATION("Shader '{}' has a code format that does not match its metadata.", name);
        return {};
    }
    // update the empty fields in metadata
    if constexpr (allow_update_expected_metadata) {
        if (expected_metadata.checksum == 0u) { expected_metadata.checksum = metadata->checksum; }
        if (expected_metadata.curve_bases.none()) { expected_metadata.curve_bases = metadata->curve_bases; }
        if (expected_metadata.kind == CUDAShaderMetadata::Kind::UNKNOWN) { expected_metadata.kind = metadata->kind; }
        expected_metadata.code_format = metadata->code_format;
        expected_metadata.enable_debug = metadata->enable_debug;
        expected_metadata.requires_trace_closest = metadata->requires_trace_closest;
        expected_metadata.requires_trace_any = metadata->requires_trace_any;
        expected_metadata.requires_ray_query = metadata->requires_ray_query;
        expected_metadata.requires_procedural_ray_query = metadata->requires_procedural_ray_query;
        expected_metadata.ray_query_payload_count = metadata->ray_query_payload_count;
        expected_metadata.ray_query_payload_rw_mask = metadata->ray_query_payload_rw_mask;
        expected_metadata.requires_printing = metadata->requires_printing;
        expected_metadata.requires_grid_dependency_synchronize = metadata->requires_grid_dependency_synchronize;
        expected_metadata.requires_motion_blur = metadata->requires_motion_blur;
        if (expected_metadata.max_register_count == 0u) { expected_metadata.max_register_count = metadata->max_register_count; }
        if (all(expected_metadata.block_size == 0u)) { expected_metadata.block_size = metadata->block_size; }
        if (expected_metadata.argument_types.empty()) { expected_metadata.argument_types = metadata->argument_types; }
        if (expected_metadata.argument_usages.empty()) { expected_metadata.argument_usages = metadata->argument_usages; }
        if (expected_metadata.texture_sampler_masks.empty()) { expected_metadata.texture_sampler_masks = metadata->texture_sampler_masks; }
        if (expected_metadata.format_types.empty()) { expected_metadata.format_types = metadata->format_types; }
        if (expected_metadata.entry_name.empty()) { expected_metadata.entry_name = metadata->entry_name; }
    }
    // Lazy LLVM codegen cannot know the optimized payload capacity yet.
    // Adopt it only after all other cached fields have matched; a rejected
    // cache entry must leave the unknown sentinel intact for generation.
    auto candidate_metadata = expected_metadata;
    if (candidate_metadata.ray_query_payload_count == 0u) {
        candidate_metadata.ray_query_payload_count = metadata->ray_query_payload_count;
        candidate_metadata.ray_query_payload_rw_mask = metadata->ray_query_payload_rw_mask;
        candidate_metadata.requires_procedural_ray_query = metadata->requires_procedural_ray_query;
    }
    // examine the metadata
    if (*metadata != candidate_metadata) {
        LUISA_WARNING_WITH_LOCATION(
            "Shader '{}' is found in cache, but its metadata '{}' do not match the expected '{}'. "
            "This may be caused by a mismatch between the shader source and the cached binary. "
            "The shader will be recompiled.",
            name, serialize_cuda_shader_metadata(*metadata),
            serialize_cuda_shader_metadata(candidate_metadata));
        return {};
    }
    expected_metadata.ray_query_payload_count = metadata->ray_query_payload_count;
    expected_metadata.ray_query_payload_rw_mask = metadata->ray_query_payload_rw_mask;
    expected_metadata.requires_procedural_ray_query = metadata->requires_procedural_ray_query;
    // return the ptx string
    return ptx_data;
}

ShaderCreationInfo CUDADevice::_load_or_compile_shader(luisa::string name,
                                                       const string &source, const ShaderOption &option,
                                                       luisa::span<const char *const> nvrtc_options,
                                                       CUDAShaderMetadata expected_metadata,
                                                       luisa::vector<ShaderDispatchCommand::Argument> bound_arguments,
                                                       luisa::function<luisa::string(CUDAShaderMetadata &)> generate_ptx,
                                                       lc::cost::KernelStatsReport *cost_report,
                                                       luisa::string ast_kernel_name,
                                                       uint64_t kernel_hash,
                                                       luisa::string_view codegen_route) noexcept {
    Clock manifest_compile_clock;
    const bool collect_stats = cost_report != nullptr;
    const auto cuda_arch = _handle.compute_capability();
    // Binary OptiX IR has a separate cache namespace and sidecar format.
    auto optix_ir = expected_metadata.code_format == CUDAShaderMetadata::CodeFormat::OPTIX_IR;
    auto extension = optix_ir ? ".optixir"sv : ".ptx"sv;
    auto uses_user_path = !name.empty();
    if (!uses_user_path) {
        name = generate_ptx ?
                   luisa::format("kernel_{:016x}.llvm-v21{}", expected_metadata.checksum, extension) :
                   luisa::format("kernel_{:016x}.ptx", expected_metadata.checksum);
    }
    if (!name.ends_with(".ptx") && !name.ends_with(".PTX") &&
        !name.ends_with(".optixir") && !name.ends_with(".OPTIXIR")) { name.append(extension); }
    auto metadata_name = luisa::format("{}.metadata", name);

    // try disk cache (bypassed when cost statistics were requested so the
    // report is emitted for a warm cache too)
    auto ptx = [&] {
        auto _hp_cache = host_profiler::zone("luisa.cuda.shader_cache_lookup");
        if (collect_stats) { return luisa::vector<std::byte>{}; }
        luisa::unique_ptr<BinaryStream> ptx_stream;
        luisa::unique_ptr<BinaryStream> metadata_stream;
        if (uses_user_path) {
            ptx_stream = _io->read_shader_bytecode(name);
            metadata_stream = _io->read_shader_bytecode(metadata_name);
        } else if (option.enable_cache) {
            ptx_stream = _io->read_shader_cache(name);
            metadata_stream = _io->read_shader_cache(metadata_name);
        }
        return load_shader_code<false>(
            metadata_stream.get(), ptx_stream.get(),
            name, false, expected_metadata);
    }();

    const auto write_cache = [&](luisa::span<const std::byte> ptx_data) {
        auto metadata = luisa::format(
            "// METADATA: {}\n\n",
            serialize_cuda_shader_metadata(expected_metadata));
        luisa::span metadata_data{
            reinterpret_cast<const std::byte *>(metadata.data()),
            metadata.size()};
        if (uses_user_path) {
            static_cast<void>(_io->write_shader_bytecode(name, ptx_data));
            static_cast<void>(
                _io->write_shader_bytecode(metadata_name, metadata_data));
        } else if (option.enable_cache) {
            static_cast<void>(_io->write_shader_cache(name, ptx_data));
            static_cast<void>(
                _io->write_shader_cache(metadata_name, metadata_data));
        }
    };

    // LLVM codegen is deliberately lazy: cached code must be checked before
    // translating AST to XIR and running the LLVM optimization pipeline.
    if (ptx.empty() && generate_ptx) {
        auto _hp_codegen = host_profiler::zone("luisa.cuda.shader_codegen");
        luisa::string generated = generate_ptx(expected_metadata);
        LUISA_ASSERT(expected_metadata.ray_query_payload_count >= 2u &&
                         expected_metadata.ray_query_payload_count <= 32u,
                     "CUDA LLVM code generation did not resolve its ray-query payload count.");
        if (generated.empty()) {
            LUISA_ERROR_WITH_LOCATION("CUDA LLVM code generation returned empty code for '{}'.", name);
        }
        ptx.assign(
            reinterpret_cast<const std::byte *>(generated.data()),
            reinterpret_cast<const std::byte *>(generated.data()) +
                generated.size() + (optix_ir ? 0u : 1u));
        LUISA_ASSERT(cuda_shader_code_matches_format(ptx, expected_metadata.code_format),
                     "CUDA LLVM code format does not match the requested shader format.");
        write_cache(luisa::span{ptx.data(), ptx.size()});
    }

    // compile if not found in cache
    luisa::filesystem::path src_dump_path;
#if !defined(LUISA_COMPUTE_ENABLE_LLVM)
    if (ptx.empty()) {
        if (option.enable_debug_info || LUISA_CUDA_DUMP_SOURCE) {
            luisa::span src_data{reinterpret_cast<const std::byte *>(source.data()), source.size()};
            auto src_name = luisa::format("{}.cu", name);
            if (uses_user_path) {
                src_dump_path = _io->write_shader_bytecode(src_name, src_data);
            } else {
                src_dump_path = _io->write_shader_source(src_name, src_data);
            }
        }
        luisa::string src_filename{luisa::to_string(src_dump_path)};
        {
            auto _hp_compile = host_profiler::zone("luisa.cuda.shader_compile");
            ptx = _compiler->compile(source, src_filename, nvrtc_options, &expected_metadata);
        }
        if (!ptx.empty()) {
            luisa::span ptx_data{
                reinterpret_cast<const std::byte *>(ptx.data()), ptx.size()};
            write_cache(ptx_data);
        }
    }
#else
    static_cast<void>(source);
    static_cast<void>(nvrtc_options);
#endif

    if (collect_stats &&
        expected_metadata.code_format == CUDAShaderMetadata::CodeFormat::PTX &&
        !ptx.empty()) {
        auto ptx_view = luisa::string_view{
            reinterpret_cast<const char *>(ptx.data()), ptx.size()};
        if (!ptx_view.empty() && ptx_view.back() == '\0') {
            ptx_view.remove_suffix(1u);
        }
        lc::cost::PtxCostAnalyzeOptions ptx_options{};
        ptx_options.profile = lc::cost::profile_from_cuda_arch(cuda_arch);
        ptx_options.enable_fast_math = option.enable_fast_math;
        ptx_options.stage_name = "ptx";
        cost_report->stages.emplace_back(
            lc::cost::analyze_ptx_cost(ptx_view, ptx_options));
        analyze_ptx_hardware_isa_offline(
            ptx_view, cuda_arch, expected_metadata.max_register_count,
            cost_report->hw_isa);
    }

    if (luisa::compute::detail::shader_manifest_enabled() && !ptx.empty()) {
        auto manifest_symbol = expected_metadata.entry_name.empty() ?
                                   luisa::string{expected_metadata.kind == CUDAShaderMetadata::Kind::RAY_TRACING ?
                                                     "__raygen__main" :
                                                     "kernel_main"} :
                                   expected_metadata.entry_name;
        auto ptx_size = ptx.size();
        if (expected_metadata.code_format == CUDAShaderMetadata::CodeFormat::PTX &&
            ptx_size != 0u && ptx.back() == std::byte{0}) {
            --ptx_size;
        }
        auto artifact_path = luisa::compute::detail::shader_manifest_write_bytes(
            luisa::format("{}{}", manifest_symbol,
                          optix_ir ? ".optixir" : ".ptx"),
            luisa::span<const std::byte>{ptx.data(), ptx_size});
        luisa::compute::detail::ShaderArtifactRecord manifest_record{};
        manifest_record.backend = "cuda";
        manifest_record.ast_kernel_name = std::move(ast_kernel_name);
        manifest_record.kernel_hash = luisa::format("{:016x}", kernel_hash);
        manifest_record.shader_name = luisa::string{option.name};
        manifest_record.symbol = manifest_symbol;
        manifest_record.block_size = expected_metadata.block_size;
        manifest_record.codegen_route = codegen_route.empty() ?
                                            luisa::string{"cuda_nvrtc_ptx"} :
                                            luisa::string{codegen_route};
        manifest_record.artifact_path = artifact_path;
        manifest_record.artifact_format = optix_ir ? "optixir" : "ptx";
        manifest_record.source_path = src_dump_path.empty() ?
                                          luisa::string{} :
                                          luisa::compute::detail::dump_detail::describe_path(src_dump_path);

        manifest_record.stats_path = luisa::string{option.stats_file_path};
        manifest_record.compile_ms = manifest_compile_clock.toc();
        luisa::compute::detail::shader_manifest_append(manifest_record);
    }
    if (option.compile_only) {// no shader object should be created
        if (collect_stats) {
            static_cast<void>(lc::cost::write_kernel_stats_report_to_file(
                *cost_report, option.stats_file_path));
        }
        return ShaderCreationInfo::make_invalid();
    }

    // create the shader object
    CUDAShader *p = nullptr;
    {
        auto _hp_module = host_profiler::zone("luisa.cuda.shader_module_load");
        p = with_handle([&]() noexcept -> CUDAShader * {
        if (expected_metadata.kind == CUDAShaderMetadata::Kind::RAY_TRACING) {
            return new_with_allocator<CUDAShaderOptiX>(
                handle().optix_context(), std::move(ptx),
                "__raygen__main", expected_metadata, std::move(bound_arguments));
        }
        CUDAShaderLaunchAttributes launch_attributes{
            .cluster_dim = option.cluster_dim,
            .portable_cluster_size_mode = option.portable_cluster_size_mode,
            .shared_memory_mode = option.shared_memory_mode,
            .dynamic_shared_memory_bytes = option.dynamic_shared_memory_bytes};
        return new_with_allocator<CUDAShaderNative>(
            this, std::move(ptx),
            expected_metadata.entry_name.empty() ? "kernel_main" :
                                                   expected_metadata.entry_name.c_str(),
            expected_metadata, std::move(bound_arguments),
                  option.enable_cache || uses_user_path,
                  launch_attributes);
        });
    }
    if (collect_stats) {
        if (p != nullptr && p->is_native()) {
            record_cuda_live_function_stats(
                static_cast<CUfunction>(p->handle()),
                expected_metadata.block_size, cuda_arch,
                cost_report->hw_isa);
        }
        static_cast<void>(lc::cost::write_kernel_stats_report_to_file(
            *cost_report, option.stats_file_path));
    }
    p->set_name(expected_metadata.entry_name.empty() ?
                    luisa::string{} :
                    luisa::string{expected_metadata.entry_name});
    ShaderCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(p);
    info.native_handle = p->handle();
    info.block_size = expected_metadata.block_size;
    return info;
}

ShaderCreationInfo CUDADevice::create_shader(const ShaderOption &option, Function kernel) noexcept {
    auto _hp = host_profiler::zone("luisa.cuda.create_shader");
    {
        auto config = kernel.subgroup_config();
        auto block_size = kernel.block_size();
        auto block_threads = static_cast<uint64_t>(block_size.x) *
                             static_cast<uint64_t>(block_size.y) *
                             static_cast<uint64_t>(block_size.z);
        if (config.mode == SubgroupSizeMode::Required) {
            if (config.is_range()) {
                  if (32u < config.min_lanes || 32u > config.max_lanes) [[unlikely]] {
                      LUISA_ERROR_WITH_LOCATION(
                          "CUDA backend only supports a fixed subgroup size of 32, but "
                          "the kernel requires a subgroup size in [{}, {}].",
                          static_cast<uint32_t>(config.min_lanes),
                          static_cast<uint32_t>(config.max_lanes));
                  }
              } else if ((config.min_lanes != 0u && config.min_lanes != 32u) ||
                         (config.max_lanes != 0u && config.max_lanes != 32u) ||
                         (config.preferred_lanes != 0u && config.preferred_lanes != 32u)) [[unlikely]] {
                  LUISA_ERROR_WITH_LOCATION(
                      "CUDA backend only supports a fixed subgroup size of 32, but "
                      "the kernel requires a subgroup size of {} (min={}, max={}, "
                      "preferred={}).",
                      static_cast<uint32_t>(config.min_lanes != 0u ? config.min_lanes : config.max_lanes),
                      static_cast<uint32_t>(config.min_lanes),
                      static_cast<uint32_t>(config.max_lanes),
                      static_cast<uint32_t>(config.preferred_lanes));
              }
        } else if (config.mode == SubgroupSizeMode::Hint) {
            auto fits_32 = [&config]() noexcept {
                if (config.is_range()) {
                    return 32u >= config.min_lanes && 32u <= config.max_lanes;
                }
                return (config.min_lanes == 0u || config.min_lanes == 32u) &&
                       (config.max_lanes == 0u || config.max_lanes == 32u) &&
                       (config.preferred_lanes == 0u || config.preferred_lanes == 32u);
            }();
            if (config.has_size_request() && !fits_32) [[unlikely]] {
                  LUISA_WARNING_WITH_LOCATION(
                      "CUDA backend only supports a fixed subgroup size of 32; the "
                      "kernel's requested subgroup configuration (min={}, max={}, "
                      "preferred={}) is treated as a hint and runs at 32.",
                      static_cast<uint32_t>(config.min_lanes),
                      static_cast<uint32_t>(config.max_lanes),
                      static_cast<uint32_t>(config.preferred_lanes));
            }
        }
        if (config.require_full_subgroups && (block_threads % 32u) != 0u) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "Kernel requires full subgroups, but its block size ({}, {}, {}) "
                "is not a multiple of the CUDA warp size 32.",
                block_size.x, block_size.y, block_size.z);
        }
    }
    // CUDA-only launch attributes: validate the device/driver tier before any
    // codegen or cache lookup so an unsupported request fails closed early and
    // loudly (a cached module would otherwise be launched with dropped
    // attributes).
    {
        auto cc = _handle.compute_capability();
        auto driver_version = _handle.driver_version();
        auto has_cluster = option.cluster_dim.x != 0u ||
                           option.cluster_dim.y != 0u ||
                           option.cluster_dim.z != 0u;
        if (has_cluster) {
            if (option.cluster_dim.x == 0u || option.cluster_dim.y == 0u ||
                option.cluster_dim.z == 0u) {
                LUISA_ERROR_WITH_LOCATION(
                    "ShaderOption::cluster_dim ({}, {}, {}) is invalid: all components "
                    "must be positive, or all zero to disable cluster launch.",
                    option.cluster_dim.x, option.cluster_dim.y, option.cluster_dim.z);
            }
            if (cc < 90u) {
                LUISA_ERROR_WITH_LOCATION(
                    "ShaderOption::cluster_dim is CUDA-only and requires compute "
                    "capability 9.0+ (this device reports sm_{}).", cc);
            }
            if (driver_version < 12000u) {
                LUISA_ERROR_WITH_LOCATION(
                    "ShaderOption::cluster_dim requires a CUDA driver >= 12.0 "
                    "(driver is {}).", driver_version);
            }
        }
        if (option.portable_cluster_size_mode > 2u) {
            LUISA_ERROR_WITH_LOCATION(
                "ShaderOption::portable_cluster_size_mode has invalid value {} "
                "(expected 0, 1 = portable, or 2 = non-portable).",
                static_cast<uint32_t>(option.portable_cluster_size_mode));
        }
        if (option.portable_cluster_size_mode != 0u) {
            if (cc < 90u) {
                LUISA_ERROR_WITH_LOCATION(
                    "ShaderOption::portable_cluster_size_mode is CUDA-only and requires "
                    "compute capability 9.0+ (this device reports sm_{}).", cc);
            }
            if (driver_version < 13050u) {
                LUISA_ERROR_WITH_LOCATION(
                    "ShaderOption::portable_cluster_size_mode is CUDA-only and requires "
                    "a CUDA driver >= 13.5 (driver is {}).", driver_version);
            }
#if CUDA_VERSION < 13050
            LUISA_ERROR_WITH_LOCATION(
                "ShaderOption::portable_cluster_size_mode requires CUDA >= 13.5 headers "
                "(toolkit is {}).", CUDA_VERSION);
#endif
        }
        if (option.shared_memory_mode > 2u) {
            LUISA_ERROR_WITH_LOCATION(
                "ShaderOption::shared_memory_mode has invalid value {} "
                "(expected 0, 1 = default/normal, or 2 = oversized/prefer-shared).",
                static_cast<uint32_t>(option.shared_memory_mode));
        }
        if (option.shared_memory_mode != 0u) {
            if (driver_version < 13050u) {
                LUISA_ERROR_WITH_LOCATION(
                    "ShaderOption::shared_memory_mode is CUDA-only and requires a "
                    "CUDA driver >= 13.5 (driver is {}).", driver_version);
            }
#if CUDA_VERSION < 13050
            LUISA_ERROR_WITH_LOCATION(
                "ShaderOption::shared_memory_mode requires CUDA >= 13.5 headers "
                "(toolkit is {}).", CUDA_VERSION);
#endif
            if (option.shared_memory_mode == 2u) {
                LUISA_WARNING_WITH_LOCATION(
                    "ShaderOption::shared_memory_mode = 2 requests oversized shared "
                    "memory; the L1 cache is limited to 8 KiB in this mode.");
            }
        }
    }
    // Unique entry symbol for compute kernels so ncu/nsys/NVTX can identify
    // kernels inside one process (see cuda_kernel_entry.h).
    const auto kernel_entry_name = make_cuda_kernel_entry_name(kernel.hash(), option.name);
    // codegen
    StringScratch scratch;
    luisa::function<luisa::string(CUDAShaderMetadata &)> generate_ptx;
    bool uses_cuda_printf = false;
    auto code_format = CUDAShaderMetadata::CodeFormat::PTX;
    bool use_llvm_codegen = false;
#if defined(LUISA_ENABLE_XIR) && defined(LUISA_COMPUTE_ENABLE_LLVM)
    use_llvm_codegen = true;
#endif
#if !defined(LUISA_COMPUTE_ENABLE_LLVM)
    if (kernel.requires_autodiff() && !use_llvm_codegen) {
#ifdef LUISA_ENABLE_XIR
        auto lowered = luisa::compute::backend_detail::lower_autodiff_to_ast(kernel, true);
        return create_shader(option, lowered->function());
#else
        LUISA_ERROR_WITH_LOCATION("CUDA AutoDiff requires XIR support.");
#endif
    }
    if (!use_llvm_codegen && !_use_fallback_rtx &&
        kernel.propagated_builtin_callables().test(CallOp::RAY_QUERY_PROCEED)) {
#ifdef LUISA_ENABLE_XIR
        auto lowered = cuda_device_detail::lower_inline_ray_query_to_ast(kernel, option);
        LUISA_ASSERT(!lowered->function().propagated_builtin_callables().test(CallOp::RAY_QUERY_PROCEED),
                     "CUDA AST inline ray-query lowering left RAY_QUERY_PROCEED unlowered.");
        return create_shader(option, lowered->function());
#else
        LUISA_ERROR_WITH_LOCATION("CUDA inline ray queries require XIR support.");
#endif
    }
#endif
    auto texture_sampler_masks = analyze_cuda_texture_sampler_masks(kernel);
    const bool collect_stats = !option.stats_file_path.empty();
    const auto cuda_arch = _handle.compute_capability();
    lc::cost::KernelStatsReport cost_report;
    if (collect_stats) {
        cost_report.kernel_name = kernel.name();
        cost_report.kernel_hash = kernel.hash();
        cost_report.block_size = kernel.block_size();
        cost_report.enable_fast_math = option.enable_fast_math;
        cost_report.enable_debug_info = option.enable_debug_info;
        cost_report.profile = lc::cost::profile_from_cuda_arch(cuda_arch);
        cost_report.target_desc = luisa::format("sm_{}", cuda_arch);
        cost_report.backend = use_llvm_codegen ? "cuda_ptx" : "nvrtc_ptx";
        cost_report.route = use_llvm_codegen ? "cuda_llvm_xir" : "cuda_nvrtc_ast";
        if (!use_llvm_codegen) {
#ifdef LUISA_ENABLE_XIR
            // Diagnostic-only XIR body for CUDA's default NVRTC AST route.
            // This route bypasses the shared XIR optimization pipeline, so we
            // report the pre-optimization XIR translation as `xir_initial`
            // (cost-only, only when stats were requested) and never fabricate
            // an `xir_post_opt` stage that did not run.
            auto xir_module = xir::ast_to_xir_translate(kernel, {});
            cost_report.stages.emplace_back(lc::cost::make_xir_stage_report(
                "xir_initial", xir_module.get(), cost_report.profile,
                option.enable_fast_math));
#endif
        }
    }
#if defined(LUISA_ENABLE_XIR) && defined(LUISA_COMPUTE_ENABLE_LLVM)
    if (use_llvm_codegen) {
        // LLVM lowers PrintInst to CUDA's device-side vprintf ABI. It neither
        // emits CUDA source nor adds the legacy LCPrintBuffer argument.
        uses_cuda_printf = true;
        if (_use_fallback_rtx && kernel.requires_raytracing()) {
            LUISA_ERROR_WITH_LOCATION(
                "CUDA LLVM code generation does not support software ray tracing. "
                "Disable the CUDA fallback (DeviceConfigExt::use_fallback_rtx()).");
        }
        if (!option.native_include.empty()) {
            LUISA_ERROR_WITH_LOCATION("CUDA LLVM code generation does not support native_include CUDA source.");
        }
        if (cuda_device_detail_3::cuda_llvm_optix_ir_requested && kernel.requires_raytracing()) {
#if defined(LUISA_COMPUTE_ENABLE_CUDA_OPTIX_IR)
            code_format = CUDAShaderMetadata::CodeFormat::OPTIX_IR;
#else
            LUISA_ERROR_WITH_LOCATION("LUISA_CUDA_LLVM_OPTIX_IR=1 requires configuring LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_OPTIX_IR=ON.");
#endif
        }
        generate_ptx = [this, &kernel, &option, code_format, &texture_sampler_masks,
                        &kernel_entry_name, &cost_report, collect_stats](CUDAShaderMetadata &generated_metadata) {
            auto xir_module = cuda_device_detail::luisa_cuda_backend_translate_ast_to_xir(
                kernel, option, collect_stats ? &cost_report : nullptr);
            CUDACodegenLLVMConfig config{
                .source_file = option.name,
                .kernel_entry_name = kernel_entry_name,
                .bindings = kernel.bound_arguments(),
                .texture_sampler_masks = texture_sampler_masks,
                .block_size = {
                    kernel.block_size().x,
                    kernel.block_size().y,
                    kernel.block_size().z},
                .cuda_arch = _handle.compute_capability(),
                .cuda_driver_version = static_cast<uint32_t>(_handle.driver_version()),
                .enable_fast_math = option.enable_fast_math,
                .enable_debug_info = option.enable_debug_info,
                .requires_ray_tracing = kernel.requires_raytracing(),
                .requires_ray_query = kernel.propagated_builtin_callables().uses_ray_query(),
                .output_format = code_format == CUDAShaderMetadata::CodeFormat::OPTIX_IR ? CUDACodegenLLVMConfig::OutputFormat::OPTIX_IR : CUDACodegenLLVMConfig::OutputFormat::PTX,
                .collect_cost_metrics = collect_stats,
                .noinline_policy = static_cast<CUDACodegenLLVMConfig::NoInlinePolicy>(
                    cuda_device_detail::cuda_llvm_effective_noinline_mode(kernel.requires_raytracing())),
                .post_opt_inline_threshold = cuda_device_detail::cuda_llvm_post_inline_threshold_env(),
                .log_ptx_stats = cuda_device_detail::cuda_llvm_log_ptx_stats_env(),
            };
            auto result = luisa_compute_cuda_codegen_llvm(*xir_module, config);
            generated_metadata.ray_query_payload_count = result.ray_query_payload_count;
            generated_metadata.ray_query_payload_rw_mask = result.ray_query_payload_rw_mask;
            generated_metadata.requires_procedural_ray_query = result.requires_procedural_ray_query;
            if (collect_stats) {
                if (result.llvm_pre_opt_cost.has_value()) {
                    cost_report.stages.emplace_back(
                        std::move(*result.llvm_pre_opt_cost));
                }
                if (result.llvm_post_opt_cost.has_value()) {
                    cost_report.stages.emplace_back(
                        std::move(*result.llvm_post_opt_cost));
                }
            }
            return std::move(result.code);
        };
    }
#endif
    // The prologue is emitted by the AST/NVRTC code generator only, for the
    // compute entry only. An OptiX raygen module has no `kernel_main` and is not
    // launched through CUDAShaderNative; the LLVM route does not go through
    // CUDACodegenAST. Both must therefore report "no wait" to the launch policy.
    auto pdl_prologue = _pdl_auto_prologue && !generate_ptx &&
                        !(kernel.requires_raytracing() && !_use_fallback_rtx);
    bool ast_requires_procedural_rq = false;
    uint32_t ast_rq_payload_count = 2u;
    uint32_t ast_rq_payload_rw_mask = 0u;
    luisa::vector<std::pair<luisa::string, const Type *>> print_formats;
#if !defined(LUISA_COMPUTE_ENABLE_LLVM)
    print_formats = [&]() -> luisa::vector<std::pair<luisa::string, const Type *>> {
        if (generate_ptx) { return {}; }
        // Software traversal is part of the AST/NVRTC device library only.
        luisa::string fallback_device_lib;
        auto device_lib = _compiler->device_library();
        if (_use_fallback_rtx) {
            fallback_device_lib.append(device_lib);
            fallback_device_lib.append(_compiler->fallback_rtx_device_library());
            device_lib = fallback_device_lib;
        }
        Clock clk;
        CUDACodegenAST codegen{scratch, !_cudadevrt_library.empty(), _use_fallback_rtx, pdl_prologue, option.enable_fast_math};
        codegen.emit(kernel, device_lib, option.native_include, kernel_entry_name);
        ast_requires_procedural_rq = codegen.requires_procedural_ray_query();
        ast_rq_payload_count = codegen.ray_query_payload_count();
        ast_rq_payload_rw_mask = codegen.ray_query_payload_rw_mask();
        LUISA_VERBOSE("Generated CUDA source in {} ms.", clk.toc());
        // cluster barriers expand to SM 90+ PTX, and warpgroup register
        // reallocation (setmaxnreg) is likewise an SM 90+ instruction. NVRTC
        // happily emits PTX for an older target, and the driver then fails
        // the module load with an opaque CUDA_ERROR_INVALID_PTX; name the
        // requirement here instead.
        if (auto feature = codegen.cluster_feature();
            !feature.empty() && _handle.compute_capability() < 90u) {
            auto name = kernel.name();
            if (name.empty()) { name = "<unnamed>"; }
            LUISA_ERROR_WITH_LOCATION(
                "'{}' (kernel '{}') lowers to SM 90+ PTX: cluster launch "
                "control, shared-memory mbarriers, cluster barriers and "
                "warpgroup register reallocation (setmaxnreg) are "
                "Hopper/Blackwell instructions. The device reports compute "
                "capability {}.{}.",
                feature, name,
                _handle.compute_capability() / 10u,
                _handle.compute_capability() % 10u);
        }
        return std::move(codegen).move_print_formats();
    }();
#endif

    // process bound arguments
    luisa::vector<ShaderDispatchCommand::Argument> bound_arguments;
    bound_arguments.reserve(kernel.bound_arguments().size());
    for (auto &&arg : kernel.bound_arguments()) {
        luisa::visit(
            [&bound_arguments]<typename T>(T binding) noexcept {
                ShaderDispatchCommand::Argument argument{};
                if constexpr (std::is_same_v<T, Function::BufferBinding>) {
                    argument.tag = ShaderDispatchCommand::Argument::Tag::BUFFER;
                    argument.buffer.handle = binding.handle;
                    argument.buffer.offset = binding.offset;
                    argument.buffer.size = binding.size;
                } else if constexpr (std::is_same_v<T, Function::TextureBinding>) {
                    argument.tag = ShaderDispatchCommand::Argument::Tag::TEXTURE;
                    argument.texture.handle = binding.handle;
                    argument.texture.level = binding.level;
                } else if constexpr (std::is_same_v<T, Function::BindlessArrayBinding>) {
                    argument.tag = ShaderDispatchCommand::Argument::Tag::BINDLESS_ARRAY;
                    argument.bindless_array.handle = binding.handle;
                } else if constexpr (std::is_same_v<T, Function::AccelBinding>) {
                    argument.tag = ShaderDispatchCommand::Argument::Tag::ACCEL;
                    argument.accel.handle = binding.handle;
                } else {
                    LUISA_ERROR_WITH_LOCATION("Unsupported binding type.");
                }
                bound_arguments.emplace_back(argument);
            },
            arg);
    }

    // NVRTC nvrtc_options
    luisa::vector<const char *> nvrtc_options;
#if !defined(LUISA_COMPUTE_ENABLE_LLVM)
    auto sm_option = luisa::format("-arch=compute_{}", _handle.compute_capability());
    auto nvrtc_version_option = luisa::format("-DLC_NVRTC_VERSION={}", _compiler->nvrtc_version());
    auto optix_version_option = luisa::format("-DLC_OPTIX_VERSION={}", OPTIX_VERSION);
    nvrtc_options = {
        sm_option.c_str(),
        nvrtc_version_option.c_str(),
        optix_version_option.c_str(),
        "--std=c++17",
        "-default-device",
        "-restrict",
        "-extra-device-vectorization",
        "-dw",
        "-w",
        "-ewp",
#if !defined(NDEBUG) && LUISA_CUDA_KERNEL_DEBUG
        "-DLUISA_DEBUG=1",
#endif
    };

    // Do not use NVRTC's -minimal mode for OptiX shaders. The always-prepended
    // device graph wrappers reference the declarations injected by -ewp, while
    // -minimal suppresses those declarations and makes every such shader fail
    // to compile (cudaGraphExec_t, cudaStream_t, cudaGraphDeviceNode_t, ...).

    luisa::string max_reg_opt;
    if (option.max_registers != 0u) {
        max_reg_opt = luisa::format(
            "-maxrregcount={}",
            std::clamp(option.max_registers, 0u, 255u));
        nvrtc_options.emplace_back(max_reg_opt.c_str());
    }

    // generate time trace for optimization the compilation time
    if (option.time_trace &&
        _compiler->nvrtc_version() >= 120100 &&
        _handle.driver_version() >= 12010) {
        nvrtc_options.emplace_back("-time=-");
    }

    if (option.enable_debug_info) {
        nvrtc_options.emplace_back("-lineinfo");
#if defined(NDEBUG) || !LUISA_CUDA_KERNEL_DEBUG
        nvrtc_options.emplace_back("-DLUISA_DEBUG=1");
#endif
    } else if (LUISA_CUDA_DUMP_SOURCE) {
        nvrtc_options.emplace_back("-lineinfo");
    }
    if (option.enable_fast_math) {
        nvrtc_options.emplace_back("-use_fast_math");
    }
#endif

    // LLVM identity is independent of CUDA source and can be checked before
    // AST-to-XIR translation. Only the NVRTC route hashes emitted CUDA source.
    auto src_hash = [&] {
#if defined(LUISA_ENABLE_XIR) && defined(LUISA_COMPUTE_ENABLE_LLVM)
        if (generate_ptx) {
            auto hash = cuda_device_detail_2::cuda_llvm_shader_hash(
                kernel, option, _handle.compute_capability(),
                static_cast<uint32_t>(_handle.driver_version()));
            const auto effective_noinline_mode =
                cuda_device_detail::cuda_llvm_effective_noinline_mode(kernel.requires_raytracing());
            if (effective_noinline_mode != 0u) {
                const auto post_thresh = static_cast<uint64_t>(
                    static_cast<uint32_t>(cuda_device_detail::cuda_llvm_post_inline_threshold_env()));
                const auto single_flag = cuda_device_detail::cuda_xir_mark_single_use_noinline_env() ? 1ull : 0ull;
                hash = luisa::hash_combine(
                    {0x4e4f494e4c494e45ull, static_cast<uint64_t>(effective_noinline_mode), post_thresh, single_flag},
                    hash);
            }
            // OptiX IR revision 18 emits O3 optimization and fast-math container scalars.
            return code_format == CUDAShaderMetadata::CodeFormat::OPTIX_IR ?
                       luisa::hash_combine({static_cast<uint64_t>(code_format), 18u}, hash) : hash;
        }
#endif
        return CUDACompiler::compute_hash(scratch.string(), nvrtc_options);
    }();

    // create metadata
    CUDAShaderMetadata metadata{
        .checksum = src_hash,
        .curve_bases = kernel.required_curve_bases(),
        // A raytracing kernel compiled in fallback mode is an ordinary compute
        // kernel: it is launched as `kernel_main` with the same argument buffer
        // and must not be handed to OptiX (CUDAShaderOptiX).
        .kind = kernel.requires_raytracing() && !_use_fallback_rtx ?
                    CUDAShaderMetadata::Kind::RAY_TRACING :
                    CUDAShaderMetadata::Kind::COMPUTE,
        .code_format = code_format,
        .enable_debug = option.enable_debug_info,
        .requires_trace_closest = kernel.propagated_builtin_callables().test(CallOp::RAY_TRACING_TRACE_CLOSEST) ||
                                  kernel.propagated_builtin_callables().test(CallOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR),
        .requires_trace_any = kernel.propagated_builtin_callables().test(CallOp::RAY_TRACING_TRACE_ANY) ||
                              kernel.propagated_builtin_callables().test(CallOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR),
        .requires_ray_query = kernel.propagated_builtin_callables().uses_ray_query(),
        .requires_procedural_ray_query = !generate_ptx && ast_requires_procedural_rq,
        .ray_query_payload_count = generate_ptx ?
                                       (kernel.propagated_builtin_callables().uses_ray_query() ? 0u : 2u) :
                                       ast_rq_payload_count,
        .ray_query_payload_rw_mask = generate_ptx ? 0u : ast_rq_payload_rw_mask,
        .requires_printing = kernel.requires_printing() && !uses_cuda_printf,
        // Read from the AST here because the launch path cannot: a shader-cache
        // hit returns before any codegen, so the only reliable moment to record
        // whether the kernel waits for its programmatic dependency is now.
        // ... or because the backend compiled the automatic PDL prologue into this
        // kernel (Phase 2). The launch policy cannot tell the two apart and does
        // not need to: both mean "this entry waits at the top".
        .requires_grid_dependency_synchronize = kernel.propagated_builtin_callables().test(CallOp::GRID_DEPENDENCY_SYNCHRONIZE) || pdl_prologue,
        .requires_motion_blur = kernel.requires_motion_blur(),
        .max_register_count = std::clamp(option.max_registers, 0u, 255u),
        .block_size = kernel.block_size(),
        .argument_types = [kernel] {
            luisa::vector<luisa::string> types;
            types.reserve(kernel.arguments().size());
            luisa::transform(kernel.arguments().begin(), kernel.arguments().end(), std::back_inserter(types),
                           [](auto &&arg) noexcept { return luisa::string{arg.type()->description()}; });
            return types; }(),
        .argument_usages = [kernel] {
            luisa::vector<Usage> usages;
            usages.reserve(kernel.arguments().size());
            luisa::transform(kernel.arguments().begin(), kernel.arguments().end(), std::back_inserter(usages),
                           [kernel](auto &&arg) noexcept { return kernel.variable_usage(arg.uid()); });
            return usages; }(),
        .texture_sampler_masks = std::move(texture_sampler_masks),
        .format_types = [&fmt = print_formats, uses_cuda_printf] {
              luisa::vector<std::pair<luisa::string, luisa::string>> t;
              if (uses_cuda_printf) { return t; }
              t.reserve(fmt.size());
              for (auto &&[name, type] : fmt) {
                  t.emplace_back(name, type->description());
              }
              return t; }(),
        .entry_name = (kernel.requires_raytracing() && !_use_fallback_rtx) ?
                          luisa::string{} :
                          kernel_entry_name,
    };
    return _load_or_compile_shader(option.name, scratch.string(),
                                   option, nvrtc_options,
                                   metadata, std::move(bound_arguments),
                                   std::move(generate_ptx),
                                   collect_stats ? &cost_report : nullptr,
                                   luisa::string{kernel.name()},
                                   kernel.hash(),
                                   use_llvm_codegen ? "cuda_llvm_ptx" : "cuda_nvrtc_ptx");
}

ShaderCreationInfo CUDADevice::load_shader(luisa::string_view name_in,
                                           luisa::span<const Type *const> arg_types) noexcept {

    luisa::string name{name_in};
    if (!name.ends_with(".ptx") && !name.ends_with(".PTX") &&
        !name.ends_with(".optixir") && !name.ends_with(".OPTIXIR")) {
        // Preserve legacy extensionless loads. Explicit extensions disambiguate
        // when both compiled artifacts exist under the same user-chosen name.
        auto ptx_name = luisa::format("{}.ptx", name);
        if (auto stream = _io->read_shader_bytecode(ptx_name); stream != nullptr) {
            name = std::move(ptx_name);
        } else {
            name.append(".optixir");
        }
    }
    auto metadata_name = luisa::format("{}.metadata", name);

    // prepare (incomplete) metadata
    CUDAShaderMetadata metadata{
        .checksum = 0u,
        .kind = CUDAShaderMetadata::Kind::UNKNOWN,
        .max_register_count = 0u,
        .block_size = make_uint3(0u),
        .argument_types = [arg_types] {
            luisa::vector<luisa::string> types;
            types.reserve(arg_types.size());
            luisa::transform(arg_types.begin(), arg_types.end(), std::back_inserter(types),
                           [](auto &&arg) noexcept { return luisa::string{arg->description()}; });
            return types; }(),
    };

    // load ptx
    auto ptx = [&] {
        auto metadata_stream = _io->read_shader_bytecode(metadata_name);
        auto ptx_stream = _io->read_shader_bytecode(name);
        return load_shader_code<true>(metadata_stream.get(), ptx_stream.get(), name, true, metadata);
    }();
    if (ptx.empty()) {
        LUISA_WARNING_WITH_LOCATION("Failed to load shader bytecode from {}.", name);
        return ShaderCreationInfo::make_invalid();
    }

    // Tile PTX artifacts use the same sidecar convention but are created and
    // owned by create_tile_kernel (a direct static cuLaunchKernel entry with
    // reordered buffer bindings). The generic loader has no Tile loader yet,
    // so a colliding name must fail closed instead of pretending it is a DSL
    // kernel_main module.
    if (metadata.kind == CUDAShaderMetadata::Kind::TILE) {
        LUISA_WARNING_WITH_LOCATION(
            "Shader '{}' is a Tile artifact; generic Tile bytecode loading is not implemented yet.",
            name);
        return ShaderCreationInfo::make_invalid();
    }

    // check argument count
    if (metadata.argument_types.size() != arg_types.size()) {
        LUISA_WARNING_WITH_LOCATION("Argument count mismatch when loading shader {}.", name);
        return ShaderCreationInfo::make_invalid();
    }

    // create shader
    auto p = with_handle([&]() noexcept -> CUDAShader * {
        if (metadata.kind == CUDAShaderMetadata::Kind::RAY_TRACING) {
            return new_with_allocator<CUDAShaderOptiX>(
                handle().optix_context(), std::move(ptx),
                "__raygen__main", metadata);
        }
        return new_with_allocator<CUDAShaderNative>(
            this, std::move(ptx),
            metadata.entry_name.empty() ? "kernel_main" :
                                          metadata.entry_name.c_str(),
            metadata);
    });
    p->set_name(metadata.entry_name.empty() ?
                    std::move(name) :
                    luisa::string{metadata.entry_name});
    ShaderCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(p);
    info.native_handle = p->handle();
    info.block_size = metadata.block_size;
    return info;
}

Usage CUDADevice::shader_argument_usage(uint64_t handle, size_t index) noexcept {
    return reinterpret_cast<const CUDAShader *>(handle)->argument_usage(index);
}

void CUDADevice::destroy_shader(uint64_t handle) noexcept {
    with_handle([shader = reinterpret_cast<CUDAShader *>(handle)] {
        delete_with_allocator(shader);
    });
}

ResourceCreationInfo CUDADevice::create_event() noexcept {
    auto event_handle = with_handle([m = this->event_manager()] {
        return m->create();
    });
    return {.handle = reinterpret_cast<uint64_t>(event_handle),
            .native_handle = event_handle->handle()};
}

void CUDADevice::destroy_event(uint64_t handle) noexcept {
    with_handle([m = this->event_manager(), handle] {
        auto event = reinterpret_cast<CUDAEvent *>(handle);
        m->destroy(event);
    });
}

void CUDADevice::signal_event(uint64_t handle, uint64_t stream_handle, uint64_t value) noexcept {
    with_handle([=] {
        auto event = reinterpret_cast<CUDAEvent *>(handle);
        auto stream = reinterpret_cast<CUDAStream *>(stream_handle);
        stream->signal(event, value);
    });
}

void CUDADevice::wait_event(uint64_t handle, uint64_t stream_handle, uint64_t value) noexcept {
    with_handle([=] {
        auto event = reinterpret_cast<CUDAEvent *>(handle);
        auto stream = reinterpret_cast<CUDAStream *>(stream_handle);
        stream->wait(event, value);
    });
}

bool CUDADevice::is_event_completed(uint64_t handle, uint64_t value) const noexcept {
    auto event = reinterpret_cast<CUDAEvent *>(handle);
    return event->is_completed(value);
}

void CUDADevice::synchronize_event(uint64_t handle, uint64_t value) noexcept {
    auto event = reinterpret_cast<CUDAEvent *>(handle);
    event->synchronize(value);
}

ResourceCreationInfo CUDADevice::create_mesh(const AccelOption &option) noexcept {
    if (_use_fallback_rtx) {
        // The fallback hands out the handle of its own bottom-level structure;
        // the backend adds nothing, so `destroy_mesh` / the instance
        // modifications carry the same value straight back to it.
        auto blas = fallback_rtx()->create_blas(option);
        return {.handle = blas, .native_handle = nullptr};
    }
    auto mesh_handle = with_handle([&option] {
        return new_with_allocator<CUDAMesh>(option);
    });
    return {.handle = reinterpret_cast<uint64_t>(mesh_handle),
            .native_handle = const_cast<OptixTraversableHandle *>(mesh_handle->pointer_to_handle())};
}

void CUDADevice::destroy_mesh(uint64_t handle) noexcept {
    if (_use_fallback_rtx) {
        fallback_rtx()->destroy_blas(handle);
        return;
    }
    with_handle([mesh = reinterpret_cast<CUDAMesh *>(handle)] {
        delete_with_allocator(mesh);
    });
}

ResourceCreationInfo CUDADevice::create_curve(const AccelOption &option) noexcept {
    if (_use_fallback_rtx) {
        LUISA_ERROR_WITH_LOCATION(
            "Curves are not supported by the CUDA software ray-tracing "
            "fallback (DeviceConfigExt::use_fallback_rtx()).");
    }
    auto curve_handle = with_handle([&option] {
        return new_with_allocator<CUDACurve>(option);
    });
    return {.handle = reinterpret_cast<uint64_t>(curve_handle),
            .native_handle = const_cast<OptixTraversableHandle *>(curve_handle->pointer_to_handle())};
}

void CUDADevice::destroy_curve(uint64_t handle) noexcept {
    with_handle([=] {
        auto curve = reinterpret_cast<CUDACurve *>(handle);
        delete_with_allocator(curve);
    });
}

ResourceCreationInfo CUDADevice::create_procedural_primitive(const AccelOption &option) noexcept {
    if (_use_fallback_rtx) {
        LUISA_ERROR_WITH_LOCATION(
            "Procedural primitives are not supported by the CUDA software "
            "ray-tracing fallback (DeviceConfigExt::use_fallback_rtx()).");
    }
    auto primitive_handle = with_handle([&option] {
        return new_with_allocator<CUDAProceduralPrimitive>(option);
    });
    return {.handle = reinterpret_cast<uint64_t>(primitive_handle),
            .native_handle = const_cast<OptixTraversableHandle *>(primitive_handle->pointer_to_handle())};
}

void CUDADevice::destroy_procedural_primitive(uint64_t handle) noexcept {
    with_handle([=] {
        auto primitive = reinterpret_cast<CUDAProceduralPrimitive *>(handle);
        delete_with_allocator(primitive);
    });
}

ResourceCreationInfo CUDADevice::create_motion_instance(const AccelMotionOption &option) noexcept {
    if (_use_fallback_rtx) {
        LUISA_ERROR_WITH_LOCATION(
            "Motion instances are not supported by the CUDA software "
            "ray-tracing fallback (DeviceConfigExt::use_fallback_rtx()).");
    }
    auto instance_handle = with_handle([this, &option] {
        return new_with_allocator<CUDAMotionInstance>(this, option);
    });
    return {.handle = reinterpret_cast<uint64_t>(instance_handle),
            .native_handle = const_cast<OptixTraversableHandle *>(instance_handle->pointer_to_handle())};
}

void CUDADevice::destroy_motion_instance(uint64_t handle) noexcept {
    with_handle([=] {
        auto instance = reinterpret_cast<CUDAMotionInstance *>(handle);
        delete_with_allocator(instance);
    });
}

ResourceCreationInfo CUDADevice::create_accel(const AccelOption &option) noexcept {
    if (_use_fallback_rtx) {
        auto accel = fallback_rtx()->create_accel(option);
        return {.handle = accel, .native_handle = nullptr};
    }
    auto accel_handle = with_handle([&option] {
        return new_with_allocator<CUDAAccel>(option);
    });
    return {.handle = reinterpret_cast<uint64_t>(accel_handle),
            .native_handle = const_cast<OptixTraversableHandle *>(accel_handle->pointer_to_handle())};
}

void CUDADevice::destroy_accel(uint64_t handle) noexcept {
    if (_use_fallback_rtx) {
        fallback_rtx()->destroy_accel(handle);
        return;
    }
    with_handle([accel = reinterpret_cast<CUDAAccel *>(handle)] {
        delete_with_allocator(accel);
    });
}

string CUDADevice::query(luisa::string_view property) noexcept {
    using Execution = luisa::compute::DeviceExecutionInfo;
    if (property == Execution::query_name) {
        return Execution{.model = Execution::Model::GPU,
                         .batch_copy_cmd = true,
                         .stream_signal_event_cmd = true}.encode();
    }
    if (property == "device_name") {
        return "cuda";
    }
    if (property == "shader_bfloat16") {
        // The embedded CUDA device library implements BF16 storage and
        // conversions directly and evaluates arithmetic in FP32, so no
        // native BF16 instruction set or toolkit headers are required.
        return "true";
    }
    if (property == DeviceMemoryInfo::query_name ||
        property == "total_memory" || property == "free_memory") {
        DeviceMemoryInfo info;
        with_handle([&] {
            size_t available{}, total{};
            if (cuMemGetInfo(&available, &total) == CUDA_SUCCESS && total && available <= total) {
                info.total_bytes = total;
                info.free_bytes = available;
            }
        });
        if (property != DeviceMemoryInfo::query_name) {
            auto bytes = property == "total_memory" ? info.total_bytes : info.free_bytes;
            return bytes ? luisa::format("{}", *bytes) : luisa::string{};
        }
        auto device = _handle.device();
        int mapping{}, integrated{};
        if (cuDeviceGetAttribute(&mapping, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, device) == CUDA_SUCCESS &&
            cuDeviceGetAttribute(&integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, device) == CUDA_SUCCESS) {
            info.discrete_host_mapping = mapping && !integrated;
        }
#ifdef _WIN32
        // CUDA ordinals need not match DXGI enumeration order.
        uint64_t luid{};
        unsigned mask{};
        if (cuDeviceGetLuid(reinterpret_cast<char *>(&luid), &mask, device) == CUDA_SUCCESS &&
            luid && mask <= 1u) {
            luisa::compute::detail::query_dxgi_memory(info, luid);
        }
#elif defined(__linux__)
        luisa::compute::detail::query_linux_memory(info, pinned_host_bytes());
#endif
        return info.encode();
    }
    if (property == "compute_capability") {
        return luisa::format("{}", _handle.compute_capability());
    }
    if (property == cuda_capabilities_query_name) {
        // Everything below is runtime-probed; the compile-time toolkit version
        // enters only through `cuda_version`, which `derive_cuda_capabilities`
        // min()s against the driver version.
        CudaCapabilityProbeInputs inputs{};
        inputs.compute_capability = _handle.compute_capability();
        inputs.driver_version = static_cast<int32_t>(_handle.driver_version());
        inputs.nvrtc_version = _compiler != nullptr ?
                                   static_cast<int32_t>(_compiler->nvrtc_version()) :
                                   int32_t{0};
        inputs.cuda_version = static_cast<int32_t>(CUDA_VERSION);
        auto driver_u = static_cast<uint32_t>(std::max(inputs.driver_version, 0));
        with_handle([&] {
            auto device = _handle.device();
            int value = 0;
#if CUDA_VERSION >= 13050
            if (driver_u >= 13050u) {
                if (cuDeviceGetAttribute(
                        &value, CU_DEVICE_ATTRIBUTE_ATOMIC_REDUCTION_SUPPORTED,
                        device) == CUDA_SUCCESS && value != 0) {
                    inputs.atomic_reduction_supported = true;
                }
                value = 0;
                if (cuDeviceGetAttribute(
                        &value, CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT,
                        device) == CUDA_SUCCESS && value > 0) {
                    inputs.locality_domain_count = static_cast<uint32_t>(value);
                }
                value = 0;
                if (cuDeviceGetAttribute(
                        &value, CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK,
                        device) == CUDA_SUCCESS && value > 0) {
                    inputs.max_oversized_shared_memory_per_block =
                        static_cast<uint32_t>(value);
                }
                value = 0;
                if (cuDeviceGetAttribute(
                        &value, CU_DEVICE_ATTRIBUTE_D3D12_CIG_STREAMS_SUPPORTED,
                        device) == CUDA_SUCCESS && value != 0) {
                    inputs.cig_d3d12_supported = true;
                }
                value = 0;
                if (cuDeviceGetAttribute(
                        &value, CU_DEVICE_ATTRIBUTE_VULKAN_CIG_STREAMS_SUPPORTED,
                        device) == CUDA_SUCCESS && value != 0) {
                    inputs.cig_vulkan_supported = true;
                }
            }
#endif
#if CUDA_VERSION >= 12040
            if (driver_u >= 12040u) {
                CUdevResource resource{};
                if (cuDeviceGetDevResource(device, &resource, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
                    resource.type == CU_DEV_RESOURCE_TYPE_SM) {
                    inputs.green_context_available = true;
                }
            }
#endif
        });
        return encode_cuda_capabilities(derive_cuda_capabilities(inputs));
    }
    if (property == "multi_processor_count") {
        // Execution-unit count of the device this DeviceInterface is bound to
        // (CUDA: streaming multiprocessors). It is the ONE quantity that turns a
        // kernel's block count into "blocks per SM" evidence, so it is answered
        // from the driver attribute instead of being guessed from the device
        // name, the tier or the compute capability. The driver query runs in this
        // device's context (with_handle), and a failure is an EMPTY answer, not a
        // warning: "this device cannot tell you" is a normal capability result and
        // must not be mistaken for an error (see also the other numeric keys
        // above, which answer an empty string the same way).
        return with_handle([this] {
            int count = 0;
            if (cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                     _handle.device()) == CUDA_SUCCESS &&
                count > 0) {
                return luisa::format("{}", count);
            }
            return luisa::string{};
        });
    }
    LUISA_WARNING_WITH_LOCATION("Unknown device property '{}'.", property);
    return {};
}

DeviceExtension *CUDADevice::extension(luisa::string_view name) noexcept {
    if (name == DebugCaptureExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_debug_capture_ext == nullptr) {
            _debug_capture_ext = luisa::make_unique<CUDADebugCaptureExt>(this);
        }
        return _debug_capture_ext.get();
    }

#define LUISA_COMPUTE_CREATE_CUDA_EXTENSION(ext, v)                         \
    if (name == ext##Ext::name) {                                           \
        std::scoped_lock lock{_ext_mutex};                                  \
        if (v == nullptr) { v = luisa::make_unique<CUDA##ext##Ext>(this); } \
        return v.get();                                                     \
    }
#if LUISA_BACKEND_ENABLE_OIDN
    LUISA_COMPUTE_CREATE_CUDA_EXTENSION(Denoiser, _denoiser_ext)
#endif
    LUISA_COMPUTE_CREATE_CUDA_EXTENSION(PinnedMemory, _pinned_memory_ext)
    LUISA_COMPUTE_CREATE_CUDA_EXTENSION(AccelArchive, _accel_archive_ext)
    if (name == CudaGraphExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_cuda_graph_ext == nullptr) { _cuda_graph_ext = luisa::make_unique<CudaGraphExtImpl>(this); }
        return _cuda_graph_ext.get();
    }
    if (name == CUDAExternalExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_external_ext == nullptr) { _external_ext = luisa::make_unique<CUDAExternalExtImpl>(this); }
        return _external_ext.get();
    }
    if (name == CUDAPdlStreamExt::name) {
        std::scoped_lock lock{_ext_mutex};
        if (_pdl_stream_ext == nullptr) { _pdl_stream_ext = luisa::make_unique<CUDAPdlStreamExtImpl>(this); }
        return _pdl_stream_ext.get();
    }
    LUISA_COMPUTE_CREATE_CUDA_EXTENSION(NativeShader, _native_shader_ext)
#ifdef LUISA_COMPUTE_ENABLE_NVTT
    LUISA_COMPUTE_CREATE_CUDA_EXTENSION(TexCompress, _tex_comp_ext)
#endif
#undef LUISA_COMPUTE_CREATE_CUDA_EXTENSION

    LUISA_WARNING_WITH_LOCATION("Unknown device extension '{}'.", name);
    return nullptr;
}

namespace detail {

static constexpr auto required_cuda_version_major = 11;
static constexpr auto required_cuda_version_minor = 7;
static constexpr auto required_cuda_version = required_cuda_version_major * 1000 + required_cuda_version_minor * 10;

static void initialize() {
    // global init
    static std::once_flag flag;
    std::call_once(flag, [] {
        // CUDA
        LUISA_CHECK_CUDA(cuInit(0));
        // check driver version
        auto driver_version = 0;
        LUISA_CHECK_CUDA(cuDriverGetVersion(&driver_version));
        auto driver_version_major = driver_version / 1000;
        auto driver_version_minor = (driver_version % 1000) / 10;
        LUISA_ASSERT(driver_version >= required_cuda_version,
                     "CUDA driver version {}.{} is too old (>= {}.{} required). "
                     "Please update your driver.",
                     driver_version_major, driver_version_minor,
                     required_cuda_version_major, required_cuda_version_minor);
        LUISA_VERBOSE("Successfully initialized CUDA "
                      "backend with driver version {}.{}.",
                      driver_version_major, driver_version_minor);
    });
}

}// namespace detail

CUDADevice::Handle::Handle(size_t index) noexcept {

    detail::initialize();

    // cuda
    auto driver_version = 0;
    LUISA_CHECK_CUDA(cuDriverGetVersion(&driver_version));
    _driver_version = driver_version;

    auto device_count = 0;
    LUISA_CHECK_CUDA(cuDeviceGetCount(&device_count));
    if (device_count == 0) {
        LUISA_ERROR_WITH_LOCATION("No available device found for CUDA backend.");
    }
    if (index == std::numeric_limits<size_t>::max()) { index = 0; }
    if (index >= device_count) {
        LUISA_WARNING_WITH_LOCATION(
            "Invalid device index {} (device count = {}). Limiting to {}.",
            index, device_count, device_count - 1);
        index = device_count - 1;
    }
    _device_index = index;
    LUISA_CHECK_CUDA(cuDeviceGet(&_device, index));
    auto compute_cap_major = 0;
    auto compute_cap_minor = 0;
    LUISA_CHECK_CUDA(cuDeviceGetUuid(&_uuid, _device));
    LUISA_CHECK_CUDA(cuDeviceGetAttribute(&compute_cap_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, _device));
    LUISA_CHECK_CUDA(cuDeviceGetAttribute(&compute_cap_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, _device));

    auto can_map_host_memory = 0;
    auto unified_addressing = 0;
    LUISA_CHECK_CUDA(cuDeviceGetAttribute(&can_map_host_memory, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, _device));
    LUISA_CHECK_CUDA(cuDeviceGetAttribute(&unified_addressing, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, _device));
    LUISA_VERBOSE("Device {} can map host memory: {}", index, can_map_host_memory != 0);
    LUISA_VERBOSE("Device {} supports unified addressing: {}", index, unified_addressing != 0);

    auto format_uuid = [](auto uuid) noexcept {
        luisa::string result;
        result.reserve(36u);
        auto count = 0u;
        for (auto c : uuid.bytes) {
            if (count == 4u || count == 6u || count == 8u || count == 10u) {
                result.append("-");
            }
            result.append(fmt::format("{:02x}", static_cast<uint>(c) & 0xffu));
            count++;
        }
        return result;
    };

    LUISA_INFO("Created CUDA device at index {}: {} "
               "(driver = {}, capability = {}.{}, uuid = {}).",
               index, name(), driver_version,
               compute_cap_major, compute_cap_minor,
               format_uuid(_uuid));
    _compute_capability = 10u * compute_cap_major + compute_cap_minor;
    if (!is_known_cuda_arch(_compute_capability)) {
        LUISA_WARNING_WITH_LOCATION(
            "Unknown CUDA compute capability sm_{}; the cost model and "
            "capability queries use the nearest architecture bucket ({}).",
            _compute_capability,
            cuda_arch_family_name(cuda_arch_family(_compute_capability)));
    }
    LUISA_CHECK_CUDA(cuDevicePrimaryCtxRetain(&_context, _device));
}

    CUDADevice::Handle::~Handle() noexcept {
        if (_optix_context) {
            LUISA_CHECK_OPTIX(optix::api().optixDeviceContextDestroy(_optix_context));
        }
        // ContextGuard leaves this context bound to the calling thread (that is
        // what keeps consecutive submissions from switching contexts), so drop it
        // here: releasing a context that is still bound would leave this thread
        // pointing at a deinitialized context.
        // Cached device blocks belong to this context's address space, so hand them
        // back while it is still alive; otherwise they would be leaked and, worse,
        // reused by a context that is re-created later on the same device.
        {
            ContextGuard guard{_context};
            cuda_buffer_detail::flush_cached_device_blocks();
        }
        CUcontext bound = nullptr;
        if (cuCtxGetCurrent(&bound) == CUDA_SUCCESS && bound == _context) {
            LUISA_CHECK_CUDA(cuCtxSetCurrent(nullptr));
        }
        LUISA_CHECK_CUDA(cuDevicePrimaryCtxRelease(_device));
        LUISA_VERBOSE("Destroyed CUDA device: {}.", name());
    }

luisa::string_view CUDADevice::Handle::name() const noexcept {
    static constexpr auto device_name_length = 1024u;
    static thread_local char device_name[device_name_length];
    LUISA_CHECK_CUDA(cuDeviceGetName(device_name, device_name_length, _device));
    return device_name;
}

OptixDeviceContext CUDADevice::Handle::optix_context() const noexcept {
    std::scoped_lock lock{_mutex};
    if (_optix_context == nullptr) [[unlikely]] {
        OptixDeviceContextOptions optix_options{};
        optix_options.logCallbackLevel = 4u;
        if (::cuda_device_detail_5::LUISA_CUDA_ENABLE_OPTIX_VALIDATION) {
            LUISA_WARNING("OptiX validation is enabled. This may cause significant performance degradation.");
            // Disable due to too much overhead
            optix_options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
        }
        optix_options.logCallbackFunction = [](uint level, const char *tag, const char *message, void *) noexcept {
            auto log = luisa::format("Logs from OptiX ({}): {}", tag, message);
            if (level >= 4) {
                LUISA_VERBOSE("{}", log);
            } else [[unlikely]] {
                LUISA_WARNING("{}", log);
            }
        };
        LUISA_CHECK_OPTIX(optix::api().optixDeviceContextCreate(
            _context, &optix_options, &_optix_context));
    }
    return _optix_context;
}

void CUDADevice::set_name(luisa::compute::Resource::Tag resource_tag,
                          uint64_t resource_handle,
                          luisa::string_view name) noexcept {
    with_handle([tag = resource_tag,
                 handle = resource_handle,
                 name = luisa::string{name}]() mutable noexcept {
        switch (tag) {
            case Resource::Tag::BUFFER:
                reinterpret_cast<CUDABufferBase *>(handle)->set_name(std::move(name));
                break;
            case Resource::Tag::TEXTURE:
                reinterpret_cast<CUDATexture *>(handle)->set_name(std::move(name));
                break;
            case Resource::Tag::BINDLESS_ARRAY:
                reinterpret_cast<CUDABindlessArray *>(handle)->set_name(std::move(name));
                break;
            case Resource::Tag::MESH: [[fallthrough]];
            case Resource::Tag::CURVE: [[fallthrough]];
            case Resource::Tag::PROCEDURAL_PRIMITIVE: [[fallthrough]];
            case Resource::Tag::MOTION_INSTANCE:
                reinterpret_cast<CUDAPrimitiveBase *>(handle)->set_name(std::move(name));
                break;
            case Resource::Tag::ACCEL:
                reinterpret_cast<CUDAAccel *>(handle)->set_name(std::move(name));
                break;
            case Resource::Tag::STREAM:
                reinterpret_cast<CUDAStream *>(handle)->set_name(std::move(name));
                break;
            case Resource::Tag::EVENT:
                break;
            case Resource::Tag::SHADER:
                reinterpret_cast<CUDAShader *>(handle)->set_name(std::move(name));
                break;
            case Resource::Tag::RASTER_SHADER: break;
            case Resource::Tag::SWAP_CHAIN:
#ifdef LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN
                reinterpret_cast<CUDASwapchain *>(handle)->set_name(std::move(name));
#endif
                break;
            case Resource::Tag::DEPTH_BUFFER: break;
            case Resource::Tag::DSTORAGE_FILE: break;
            case Resource::Tag::DSTORAGE_PINNED_MEMORY: break;
            case Resource::Tag::SPARSE_BUFFER: break;
            case Resource::Tag::SPARSE_TEXTURE: break;
            default: break;
        }
    });
}

SparseBufferCreationInfo CUDADevice::create_sparse_buffer(const Type *element, size_t elem_count) noexcept {
    SparseBufferCreationInfo info;
    with_handle([&]() {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = handle().index();
        info.tile_size_bytes = _sparse_granularity;
        info.element_stride = CUDACompiler::type_size(element);
        info.total_size_bytes = info.element_stride * elem_count;
        auto size_bytes = info.total_size_bytes;
        size_bytes = ((size_bytes - 1) / _sparse_granularity + 1) * _sparse_granularity;
        info.total_size_bytes = size_bytes;
        auto buffer = new_with_allocator<CUDABuffer>(
            size_bytes,
            CUDABufferBase::Location::RESERVED_MEMORY);
        info.handle = reinterpret_cast<uint64_t>(buffer);
        info.native_handle = reinterpret_cast<void *>(buffer->device_address());
    });
    return info;
}

ResourceCreationInfo CUDADevice::allocate_sparse_buffer_heap(size_t byte_size) noexcept {
    ResourceCreationInfo info;
    auto heap = with_handle([&]() {
        return new_with_allocator<CUDASparseHeap>(this, byte_size);
    });
    info.handle = reinterpret_cast<uint64_t>(heap);
    info.native_handle = reinterpret_cast<void *>(heap->handle());
    return info;
}
void CUDADevice::deallocate_sparse_buffer_heap(uint64_t handle) noexcept {
    with_handle([&]() {
        delete_with_allocator(reinterpret_cast<CUDASparseHeap *>(handle));
    });
}
void CUDADevice::update_sparse_resources(
    uint64_t stream_handle,
    luisa::vector<SparseUpdateTile> &&textures_update) noexcept {
    with_handle([&]() {
        for (auto &i : textures_update) {
            luisa::visit([&]<typename T>(T const &op) {
                if constexpr (std::is_same_v<SparseBufferMapOperation, T>) {
                    auto buffer = reinterpret_cast<CUDABuffer *>(i.handle);
                    auto heap = reinterpret_cast<CUDASparseHeap *>(op.allocated_heap);
                    auto byte_size = op.tile_count * _sparse_granularity;
                    auto byte_offset = op.start_tile * _sparse_granularity;
                    CUmemAccessDesc access_desc;
                    access_desc.location.id = handle().index();
                    access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    // cuMemMap's offset is into the physical allocation handle,
                    // not the destination reservation. Each heap represents one
                    // tile, so map that heap at the tile's VA with handle offset 0.
                    LUISA_CHECK_CUDA(cuMemMap(buffer->device_address() + byte_offset,
                                              byte_size, 0, heap->handle(), 0));
                    LUISA_CHECK_CUDA(cuMemSetAccess(buffer->device_address() + byte_offset, byte_size, &access_desc, 1));
                } else if constexpr (std::is_same_v<SparseBufferUnMapOperation, T>) {
                    auto buffer = reinterpret_cast<CUDABuffer *>(i.handle);
                    auto byte_size = op.tile_count * _sparse_granularity;
                    auto byte_offset = op.start_tile * _sparse_granularity;
                    LUISA_CHECK_CUDA(cuMemUnmap(buffer->device_address() + byte_offset, byte_size));
                } else {
                    LUISA_NOT_IMPLEMENTED("Sparse operations not implemented.");
                }
            },
                         i.operations);
        }
    });
}
void CUDADevice::destroy_sparse_buffer(uint64_t handle) noexcept {
    with_handle([&]() {
        delete_with_allocator(reinterpret_cast<CUDABuffer *>(handle));
    });
}

}// namespace luisa::compute::cuda

LUISA_EXPORT_API luisa::compute::DeviceInterface *create(luisa::compute::Context &&ctx,
                                                         const luisa::compute::DeviceConfig *config) noexcept {
    auto device_id = 0ull;
    auto binary_io = static_cast<const luisa::BinaryIO *>(nullptr);
    auto use_lmdb = false;
    auto headless = false;
    luisa::unique_ptr<luisa::compute::DeviceConfigExt> ext;
    if (config != nullptr) {
        device_id = config->device_index;
        binary_io = config->binary_io;
        use_lmdb = config->use_lmdb;
        headless = config->headless;
        ext = std::move(config->extension);
    }
    return luisa::new_with_allocator<luisa::compute::cuda::CUDADevice>(
        std::move(ctx), device_id, binary_io, use_lmdb, std::move(ext), headless);
}

LUISA_EXPORT_API void destroy(luisa::compute::DeviceInterface *device) noexcept {
    auto p = static_cast<luisa::compute::cuda::CUDADevice *>(device);
    // auto p = dynamic_cast<luisa::compute::cuda::CUDADevice *>(device);
    // LUISA_ASSERT(p != nullptr, "Deleting a null CUDA device.");
    luisa::delete_with_allocator(p);
}

LUISA_EXPORT_API void backend_device_names(luisa::vector<luisa::string> &names) noexcept {
    names.clear();
    auto device_count = 0;
    luisa::compute::cuda::detail::initialize();
    LUISA_CHECK_CUDA(cuDeviceGetCount(&device_count));
    if (device_count > 0) {
        names.reserve(device_count);
        for (auto i = 0; i < device_count; i++) {
            CUdevice device{};
            LUISA_CHECK_CUDA(cuDeviceGet(&device, i));
            static thread_local char name[1024];
            LUISA_CHECK_CUDA(cuDeviceGetName(name, 1024, device));
            names.emplace_back(name);
        }
    }
}

#include "../common/export_version.inl.h"
