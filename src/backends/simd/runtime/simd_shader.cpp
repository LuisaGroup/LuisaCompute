#include "simd_shader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string_view>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <luisa/core/binary_io.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/ast/type_registry.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>

#include "../../common/env_flag.h"
#include "../../common/indirect_dispatch_layout.h"
#include "../../common/shader_print_formatter.h"
#include "simd_bindless_array.h"
#include "simd_accel.h"
#include "simd_buffer.h"
#include "../../common/cpu_fp_control.h"
#include "../llvm/llvm_schedule_codegen.h"
#include "simd_thread_pool.h"
#include "simd_texture.h"

namespace luisa::compute::simd {

namespace {

[[nodiscard]] constexpr size_t align_up(
    size_t value, size_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

struct alignas(64) SIMDCooperativeThreadContext {
    alignas(64) std::array<
        std::byte, simd_max_cooperative_frame_bytes> frames{};
    alignas(64) std::array<
        std::byte, simd_max_shared_memory_bytes> shared{};
    size_t frame_offset{0u};
};

[[nodiscard]] SIMDCooperativeThreadContext &
cooperative_thread_context() noexcept {
    static thread_local std::unique_ptr<
        SIMDCooperativeThreadContext>
        context;
    if (context == nullptr) {
        context = std::make_unique<SIMDCooperativeThreadContext>();
    }
    return *context;
}

[[nodiscard]] void *simd_cooperative_block_begin(
    size_t shared_memory_size) noexcept {
    auto &context = cooperative_thread_context();
    LUISA_ASSERT(
        shared_memory_size <= context.shared.size(),
        "SIMD cooperative shared-memory request {} exceeds {} bytes.",
        shared_memory_size, context.shared.size());
    context.frame_offset = 0u;
    return context.shared.data();
}

[[nodiscard]] void *simd_cooperative_frame_alloc(
    size_t size) noexcept {
    auto &context = cooperative_thread_context();
    constexpr auto alignment = size_t{64u};
    auto aligned_size = align_up(size, alignment);
    auto offset = align_up(context.frame_offset, alignment);
    LUISA_ASSERT(
        offset <= context.frames.size() &&
            aligned_size <= context.frames.size() - offset,
        "SIMD cooperative coroutine frames exceed {} bytes.",
        context.frames.size());
    context.frame_offset = offset + aligned_size;
    return context.frames.data() + offset;
}

void simd_cooperative_frame_free(void *) noexcept {}

[[nodiscard]] void *private_thread_workspace(size_t size) noexcept {
    if (size == 0u) { return nullptr; }
    LUISA_ASSERT(size <= simd_max_private_workspace_bytes, "SIMD private workspace exceeds the runtime limit.");
    struct alignas(64) Chunk {
        std::byte bytes[64];
    };
    // Independent CPU threads never share these bytes. A packet completes
    // before its successor reuses the allocation; cooperative/handler paths
    // cannot opt into this storage policy. Growth happens once on first use.
    static thread_local std::vector<Chunk> workspace;
    auto chunks = (size + sizeof(Chunk) - 1u) / sizeof(Chunk);
    if (workspace.size() < chunks) { workspace.resize(chunks); }
    return workspace.data();
}

struct AssemblyStats {
    size_t instructions{0u};
    size_t vector_instructions{0u};
    size_t branches{0u};
    size_t calls{0u};
    size_t stack_references{0u};
    size_t stack_allocation_bytes{0u};
    size_t scalar_math_calls{0u};
};

struct SIMDPrintDispatchContext {
    const luisa::vector<std::unique_ptr<ShaderPrintFormatter>>
        *formatters{nullptr};
    const DeviceInterface::StreamLogCallback *log_callback{nullptr};
    const cpu::CPUFloatingPointState *host_fp_state{nullptr};
};

void simd_print_callback(
    void *opaque_context, uint64_t format_id,
    const void *arguments) noexcept {
    auto *context = static_cast<const SIMDPrintDispatchContext *>(
        opaque_context);
    LUISA_ASSERT(
        context != nullptr && context->formatters != nullptr &&
            format_id < context->formatters->size(),
        "SIMD print callback received invalid format metadata.");
    // Formatting and user callbacks are host work, not shader arithmetic.
    cpu::ScopedCPUFloatingPointEnvironment host_environment{context->host_fp_state};
    auto *formatter = (*context->formatters)[format_id].get();
    static thread_local luisa::string scratch;
    scratch.clear();
    auto payload = luisa::span<const std::byte>{
        static_cast<const std::byte *>(arguments),
        formatter->size()};
    LUISA_ASSERT(
        (*formatter)(scratch, payload),
        "SIMD print callback received a truncated argument pack.");
    if (context->log_callback != nullptr &&
        *context->log_callback) {
        (*context->log_callback)(scratch);
    } else {
        LUISA_INFO("[DEVICE] {}", scratch);
    }
}

void simd_assert_fail_callback(const char *message) noexcept {
    LUISA_ERROR_WITH_LOCATION(
        "SIMD device assertion failed: {}.",
        message == nullptr ? "" : message);
}

[[nodiscard]] AssemblyStats inspect_assembly(
    luisa::string_view assembly) noexcept {
    AssemblyStats stats;
    for (auto line_begin = size_t{0u}; line_begin < assembly.size();) {
        auto line_end = assembly.find('\n', line_begin);
        if (line_end == luisa::string_view::npos) {
            line_end = assembly.size();
        }
        auto line = assembly.substr(line_begin, line_end - line_begin);
        auto first = line.find_first_not_of(" \t");
        if (first != luisa::string_view::npos) {
            line.remove_prefix(first);
        }
        if (!line.empty() && line.front() != '.' &&
            line.front() != '#' && line.back() != ':') {
            auto mnemonic_end = line.find_first_of(" \t");
            auto mnemonic = line.substr(0u, mnemonic_end);
            stats.instructions++;
            stats.vector_instructions +=
                !mnemonic.empty() &&
                (mnemonic.front() == 'v' || mnemonic.front() == 'k');
            stats.branches +=
                (!mnemonic.empty() && mnemonic.front() == 'j') ||
                mnemonic.starts_with("loop");
            auto call = mnemonic.starts_with("call");
            stats.calls += call;
            stats.stack_references +=
                line.find("%rsp") != luisa::string_view::npos ||
                line.find("%rbp") != luisa::string_view::npos;
            if (call) {
                constexpr std::array scalar_math_symbols{
                    "sinf", "cosf", "tanf", "asinf", "acosf",
                    "atanf", "atan2f", "expf", "exp2f", "exp10f",
                    "logf", "log2f", "log10f", "powf"};
                stats.scalar_math_calls += std::any_of(
                    scalar_math_symbols.begin(),
                    scalar_math_symbols.end(),
                    [&](luisa::string_view symbol) noexcept {
                        return line.find(symbol) !=
                               luisa::string_view::npos;
                    });
            }
            if (mnemonic == "subq" &&
                line.find("%rsp") != luisa::string_view::npos) {
                auto dollar = line.find('$');
                auto comma = line.find(',', dollar);
                if (dollar != luisa::string_view::npos &&
                    comma != luisa::string_view::npos) {
                    auto immediate = line.substr(
                        dollar + 1u, comma - dollar - 1u);
                    auto bytes = size_t{0u};
                    auto [end, error] = std::from_chars(
                        immediate.data(),
                        immediate.data() + immediate.size(), bytes);
                    if (error == std::errc{} &&
                        end == immediate.data() + immediate.size()) {
                        stats.stack_allocation_bytes =
                            std::max(
                                stats.stack_allocation_bytes, bytes);
                    }
                }
            }
        }
        line_begin = line_end + (line_end < assembly.size() ? 1u : 0u);
    }
    return stats;
}

void dump_compilation_artifacts(
    luisa::string_view directory, luisa::string_view kernel_name,
    uint32_t width, luisa::string_view assembly,
    luisa::string_view object) noexcept {
    static std::atomic_uint64_t sequence{0u};
    std::error_code error;
    // `directory` comes from std::getenv(), i.e. ANSI-code-page bytes: decode it
    // with path_from_narrow() instead of path's implicit narrow conversion, which
    // throws on bytes the code page cannot represent (this code is noexcept).
    luisa::filesystem::path path;
    if (!luisa::path_from_narrow(directory, path)) [[unlikely]] {
        LUISA_WARNING(
            "SIMD assembly directory '{}' cannot be represented in the ANSI code page.",
            directory);
        return;
    }
    luisa::filesystem::create_directories(path, error);
    if (error) {
        LUISA_WARNING(
            "Failed to create SIMD assembly directory '{}': {}.",
            directory, error.message());
        return;
    }
    auto safe_name = std::string{kernel_name};
    for (auto &character : safe_name) {
        auto safe = (character >= 'a' && character <= 'z') ||
                    (character >= 'A' && character <= 'Z') ||
                    (character >= '0' && character <= '9') ||
                    character == '_' || character == '-';
        if (!safe) { character = '_'; }
    }
    auto timestamp = std::chrono::system_clock::now()
                         .time_since_epoch()
                         .count();
    auto process_id =
#ifdef _WIN32
        static_cast<uint64_t>(_getpid());
#else
        static_cast<uint64_t>(getpid());
#endif
    auto index = sequence.fetch_add(1u, std::memory_order_relaxed);
    path /= safe_name + "_w" + std::to_string(width) + "_" +
            std::to_string(process_id) + "_" +
            std::to_string(timestamp) + "_" +
            std::to_string(index);
    auto assembly_path = path;
    assembly_path += ".s";
    std::ofstream assembly_stream{assembly_path, std::ios::binary};
    assembly_stream.write(
        assembly.data(), static_cast<std::streamsize>(assembly.size()));
    if (!assembly_stream) {
        LUISA_WARNING(
            "Failed to write SIMD assembly '{}'.",
            assembly_path.string());
        return;
    }
    LUISA_INFO(
        "SIMD assembly written to '{}'.", assembly_path.string());
    if (object.empty()) {
        LUISA_WARNING(
            "SIMD JIT object capture was empty for '{}'.",
            assembly_path.string());
        return;
    }
    auto object_path = path;
    object_path += ".o";
    std::ofstream object_stream{object_path, std::ios::binary};
    object_stream.write(
        object.data(), static_cast<std::streamsize>(object.size()));
    if (!object_stream) {
        LUISA_WARNING(
            "Failed to write SIMD JIT object '{}'.",
            object_path.string());
        return;
    }
    LUISA_INFO(
        "SIMD JIT object written to '{}'.", object_path.string());
}

}// namespace

SIMDShader::SIMDShader(
    const ShaderOption &option, Function kernel,
    uint32_t warp_width, uint32_t dispatch_worker_count,
    const luisa::BinaryIO *binary_io) noexcept
      : _block_size{kernel.block_size()} {
      {
          auto subgroup_config = kernel.subgroup_config();
          auto requested_single_lanes = [&subgroup_config]() noexcept -> uint32_t {
              if (auto single = subgroup_config.single_lane_count(); single != 0u) {
                  return single;
              }
              if (subgroup_config.min_lanes != 0u) { return subgroup_config.min_lanes; }
              if (subgroup_config.max_lanes != 0u) { return subgroup_config.max_lanes; }
              return subgroup_config.preferred_lanes;
          };
          auto fits = [&]() noexcept {
              if (subgroup_config.is_range()) {
                  return warp_width >= subgroup_config.min_lanes &&
                         warp_width <= subgroup_config.max_lanes;
              }
              return (subgroup_config.min_lanes == 0u || subgroup_config.min_lanes == warp_width) &&
                     (subgroup_config.max_lanes == 0u || subgroup_config.max_lanes == warp_width) &&
                     (subgroup_config.preferred_lanes == 0u || subgroup_config.preferred_lanes == warp_width);
          }();
          if (subgroup_config.mode == SubgroupSizeMode::Required) {
              if (!fits) [[unlikely]] {
                  LUISA_ERROR_WITH_LOCATION(
                      "SIMD kernel requires a subgroup configuration (min={}, max={}, "
                      "preferred={}), but the device was created with warp width {}.",
                      static_cast<uint32_t>(subgroup_config.min_lanes),
                      static_cast<uint32_t>(subgroup_config.max_lanes),
                      static_cast<uint32_t>(subgroup_config.preferred_lanes),
                      warp_width);
              }
          } else if (subgroup_config.mode == SubgroupSizeMode::Hint &&
                     subgroup_config.has_size_request() && !fits) {
              LUISA_WARNING_WITH_LOCATION(
                  "SIMD kernel prefers warp width {} (range [{}, {}]), but the device "
                  "was created with warp width {}; running at the device warp width.",
                  requested_single_lanes(),
                  static_cast<uint32_t>(subgroup_config.min_lanes),
                  static_cast<uint32_t>(subgroup_config.max_lanes),
                  warp_width);
          }
      }
      auto block_threads = static_cast<uint64_t>(_block_size.x) *
                         _block_size.y * _block_size.z;
    LUISA_ASSERT(
        warp_width != 0u && block_threads % warp_width == 0u,
        "SIMD thread block size {} must be a multiple of warp width {}.",
        block_threads, warp_width);
    _enable_packet_batch_entry =
        block_threads > warp_width &&
        !detail::env_flag(
            "LUISA_SIMD_DISABLE_PACKET_BATCH_ENTRY");
    _enable_block_batch_entry =
        _enable_packet_batch_entry &&
        !detail::env_flag(
            "LUISA_SIMD_DISABLE_BLOCK_BATCH_ENTRY");
    _enable_predicated_acyclic_surface_filter =
        !detail::env_flag(
            "LUISA_SIMD_DISABLE_ACYCLIC_SURFACE_FILTER_PREDICATION");
    _enable_compact_surface_filter_state =
        !detail::env_flag(
            "LUISA_SIMD_DISABLE_COMPACT_SURFACE_FILTER_STATE");
    _enable_w16_sparse_empty_surface_filter_packet_narrowing =
        !detail::env_flag(
            "LUISA_SIMD_DISABLE_W16_SPARSE_EMPTY_SURFACE_FILTER_PACKET_NARROWING");
    _enable_w16_sparse_direct_output_surface_filter_packet_narrowing =
        !detail::env_flag(
            "LUISA_SIMD_DISABLE_W16_SPARSE_DIRECT_OUTPUT_SURFACE_FILTER_PACKET_NARROWING");
    auto *assembly_directory =
        std::getenv("LUISA_SIMD_DUMP_ASSEMBLY_DIR");
    auto capture_assembly =
        detail::env_flag("LUISA_SIMD_REPORT_ASSEMBLY") ||
        assembly_directory != nullptr;
    auto report_optimizations =
        detail::env_flag("LUISA_SIMD_REPORT_OPTIMIZATIONS");

    // Invalidate cached kernels predating wrap-safe predicated buffer reads.
    static constexpr uint32_t simd_shader_cache_abi = 28u;
    const auto cache_enabled =
        binary_io != nullptr &&
        option.enable_cache &&
        option.name.empty() &&
        !kernel.requires_printing() &&
        !capture_assembly &&
        !report_optimizations &&
        !detail::env_flag("LUISA_SIMD_DISABLE_SHADER_CACHE");

    const auto sparse_w1_max_lanes =
        warp_width > 1u ? simd_sparse_w1_outlined_max_lanes() : 0u;
    const char *w1_all_lanes_raw =
        warp_width > 1u ? std::getenv("LUISA_SIMD_W1_ALL_LANES_NAME") : nullptr;
    const luisa::string_view w1_all_lanes_name{
        w1_all_lanes_raw != nullptr ? w1_all_lanes_raw : ""};
    const uint64_t w1_all_lanes_hash = [&]() noexcept {
        uint64_t h = 14695981039346656037ull;
        for (const unsigned char ch : w1_all_lanes_name) {
            h ^= ch;
            h *= 1099511628211ull;
        }
        return h;
    }();
    const uint32_t opt_level_o2 =
        detail::env_flag("LUISA_SIMD_OPT_LEVEL_O2") ? 1u : 0u;

    const auto cache_stem = cache_enabled ?
                                luisa::format(
                                    "kernel.{:016x}.w{}.fm{}.sw1_{}.w1a{:016x}.o{}.simd",
                                    kernel.hash(), warp_width,
                                    option.enable_fast_math ? 1u : 0u,
                                    sparse_w1_max_lanes, w1_all_lanes_hash,
                                    opt_level_o2) :
                                luisa::string{};
    const auto cache_object_name =
        cache_enabled ? cache_stem + ".obj" : luisa::string{};
    const auto cache_meta_name =
        cache_enabled ? cache_stem + ".meta" : luisa::string{};
    auto build_cache_key = [&](std::string_view triple) {
        return luisa::format(
            "abi={}|hash={:016x}|w={}|workers={}|bs={}x{}x{}|fm={}|pb={}|bb={}|sw1={}|w1all={}|o2={}|triple={}",
            simd_shader_cache_abi, kernel.hash(), warp_width,
            dispatch_worker_count,
            _block_size.x, _block_size.y, _block_size.z,
            option.enable_fast_math ? 1u : 0u,
            _enable_packet_batch_entry ? 1u : 0u,
            _enable_block_batch_entry ? 1u : 0u,
            sparse_w1_max_lanes, w1_all_lanes_name, opt_level_o2,
            triple);
    };

    bool loaded_from_cache = false;
    if (cache_enabled) {
        Clock cache_clock;
        auto probe_jit = luisa::make_unique<LLVMJIT>(false, option.enable_fast_math);
        if (probe_jit->succeeded()) {
            const auto expected_key =
                build_cache_key(probe_jit->target_triple());
            auto meta_stream =
                binary_io->read_shader_cache(cache_meta_name);
            auto obj_stream =
                binary_io->read_shader_cache(cache_object_name);
            if (meta_stream != nullptr && meta_stream->length() != 0u &&
                obj_stream != nullptr && obj_stream->length() != 0u) {
                luisa::string meta_text;
                meta_text.resize(meta_stream->length());
                meta_stream->read(luisa::span{
                    reinterpret_cast<std::byte *>(meta_text.data()),
                    meta_text.size()});
                auto nl = meta_text.find('\n');
                if (nl != luisa::string::npos &&
                    luisa::string_view{meta_text.data(), nl} == expected_key) {
                    auto info = luisa::string_view{meta_text}.substr(nl + 1u);
                    // Format: kind|arg_bytes|priv_bytes|ray_queries|schedule_blocks|symbol
                    auto p1 = info.find('|');
                    auto p2 = p1 == luisa::string_view::npos ?
                                  luisa::string_view::npos :
                                  info.find('|', p1 + 1u);
                    auto p3 = p2 == luisa::string_view::npos ?
                                  luisa::string_view::npos :
                                  info.find('|', p2 + 1u);
                    auto p4 = p3 == luisa::string_view::npos ?
                                  luisa::string_view::npos :
                                  info.find('|', p3 + 1u);
                    auto p5 = p4 == luisa::string_view::npos ?
                                  luisa::string_view::npos :
                                  info.find('|', p4 + 1u);
                    uint32_t entry_kind = 99u;
                    size_t arg_bytes = 0u;
                    size_t priv_bytes = 0u;
                    size_t ray_queries = 0u;
                    size_t schedule_blocks = 0u;
                    if (p5 != luisa::string_view::npos &&
                        std::from_chars(
                            info.data(), info.data() + p1, entry_kind)
                                .ec == std::errc{} &&
                        std::from_chars(
                            info.data() + p1 + 1u, info.data() + p2, arg_bytes)
                                .ec == std::errc{} &&
                        std::from_chars(
                            info.data() + p2 + 1u, info.data() + p3, priv_bytes)
                                .ec == std::errc{} &&
                        std::from_chars(
                            info.data() + p3 + 1u, info.data() + p4, ray_queries)
                                .ec == std::errc{} &&
                        std::from_chars(
                            info.data() + p4 + 1u, info.data() + p5, schedule_blocks)
                                .ec == std::errc{}) {
                        auto sym = info.substr(p5 + 1u);
                        auto obj_bytes = obj_stream->read(obj_stream->length());
                        luisa::string_view obj_view{
                            reinterpret_cast<const char *>(obj_bytes.data()),
                            obj_bytes.size()};
                        if (!sym.empty() &&
                            probe_jit->add_object(obj_view, cache_object_name)) {
                            if (void *fn = probe_jit->lookup(sym);
                                fn != nullptr) {
                                _compiled.jit = std::move(probe_jit);
                                _compiled.warp_width = warp_width;
                                _compiled.enable_fast_math =
                                    option.enable_fast_math;
                                _compiled.argument_buffer_size = arg_bytes;
                                _compiled.private_workspace_size = priv_bytes;
                                _compiled.ray_query_count = ray_queries;
                                _compiled.schedule_block_count = schedule_blocks;
                                _compiled.target_triple =
                                    _compiled.jit->target_triple();
                                _compiled.entry_symbol.assign(
                                    sym.data(), sym.size());
                                if (entry_kind == 2u) {
                                    _compiled.block_batch_entry = fn;
                                } else if (entry_kind == 1u) {
                                    _compiled.packet_batch_entry = fn;
                                } else {
                                    _compiled.entry = fn;
                                }
                                loaded_from_cache = _compiled.succeeded();
                                if (loaded_from_cache) {
                                    LUISA_VERBOSE(
                                        "SIMD shader cache hit '{}' in {} ms.",
                                        cache_object_name, cache_clock.toc());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!loaded_from_cache) {
        _compiled = compile_simd_kernel(
            kernel, warp_width,
            kernel.name().empty() ? "simd_runtime_kernel" : kernel.name(),
            option.enable_fast_math, capture_assembly,
            dispatch_worker_count, _enable_packet_batch_entry,
            _enable_block_batch_entry, cache_enabled);
        if (!_compiled.succeeded()) {
            luisa::string diagnostics;
            for (auto &&message : _compiled.diagnostics) {
                if (!diagnostics.empty()) { diagnostics += '\n'; }
                diagnostics += message;
            }
            LUISA_ERROR_WITH_LOCATION(
                "Failed to compile SIMD kernel (warp width {}):\n{}",
                warp_width, diagnostics);
        }
        if (cache_enabled && _compiled.print_formats.empty() &&
            !_compiled.jit->object().empty() &&
            !_compiled.entry_symbol.empty()) {
            const auto &obj = _compiled.jit->object();
            const uint32_t entry_kind =
                _compiled.block_batch_entry != nullptr ? 2u :
                _compiled.packet_batch_entry != nullptr ? 1u :
                                                          0u;
            const auto meta = luisa::format(
                "{}\n{}|{}|{}|{}|{}|{}",
                build_cache_key(_compiled.target_triple),
                entry_kind,
                _compiled.argument_buffer_size,
                _compiled.private_workspace_size,
                _compiled.ray_query_count,
                _compiled.schedule_block_count,
                _compiled.entry_symbol);
            static_cast<void>(binary_io->write_shader_cache(
                cache_object_name,
                luisa::span<const std::byte>{
                    reinterpret_cast<const std::byte *>(obj.data()),
                    obj.size()}));
            static_cast<void>(binary_io->write_shader_cache(
                cache_meta_name,
                luisa::span<const std::byte>{
                    reinterpret_cast<const std::byte *>(meta.data()),
                    meta.size()}));
        }
    }
    _print_formatters.reserve(_compiled.print_formats.size());
    for (auto &&format : _compiled.print_formats) {
        auto *argument_pack_type = Type::structure(
            16u, luisa::span{format.argument_types});
        _print_formatters.emplace_back(
            std::make_unique<ShaderPrintFormatter>(
                format.format, argument_pack_type, false));
    }
    if (detail::env_flag(
            "LUISA_SIMD_REPORT_OPTIMIZATIONS")) {
        LUISA_INFO(
            "SIMD optimization report [{} W{}]: aggregate_allocas={}, "
            "aggregate_leaf_allocas={}, predicated_diamonds={}, "
            "predicated_refinement_rounds={}, predicated_forwarded_phis={}, "
            "predicated_forwarding_blocks={}, "
            "predicated_widened_update_diamonds={}, "
            "predicated_wide_select_ladder_diamonds={}, "
            "predicated_ray_query_filter_diamonds={}, "
            "buffer_read_latency_hidden_diamonds={}, "
            "buffer_read_latency_moved_instructions={}, "
            "buffer_read_latency_generated_selects={}, "
            "predicated_memory_diamonds={}, "
            "predicated_memory_instructions={}, "
            "local_predicated_diamonds={}, "
            "local_predicated_two_sided_diamonds={}, "
            "local_predicated_assignment_diamonds={}, "
            "local_predicated_blocks={}, "
            "local_predicated_instructions={}, "
            "nested_predicated_regions={}, "
            "nested_predicated_blocks={}, "
            "nested_predicated_instructions={}, "
            "chained_predicated_regions={}, "
            "chained_predicated_transitions={}, "
            "chained_predicated_blocks={}, "
            "chained_predicated_nested_tails={}, "
            "chained_predicated_terminal_blocks={}, "
            "chained_predicated_terminal_instructions={}, "
            "dispatch_workers={}, native_predicated_loop={}, "
            "predicated_loops={}, predicated_loop_blocks={}, "
            "predicated_loop_instructions={}, "
            "predicated_loop_batch_iterations={}, "
            "structured_early_exit_loops={}, "
            "structured_early_exit_loop_blocks={}, "
            "structured_early_exit_loop_instructions={}, "
            "structured_early_exit_loop_absorbed_blocks={}, "
            "cohort_uniform_loop_branches={}, "
            "factored_selects={}, unswitched_loops={}, "
            "guarded_unswitched_loops={}, cloned_blocks={}, "
            "cloned_instructions={}, merged_live_outs={}, "
            "coherent_mask_reuses={}, "
            "all_on_region_versions={}, "
            "all_on_region_blocks={}, "
            "all_on_region_instructions={}, "
            "convergence_token_guards={}, "
            "return_frame_guards={}, "
            "direct_divergent_children={}, "
            "unit_dimension_mask_elisions={}, "
            "linear_1d_thread_ids={}, "
            "linear_1d_packet_tail_narrowings={}, "
            "linear_1d_block_coalescings={}, "
            "direct_control_flow={}, "
            "predicated_acyclic_surface_filter_handlers={}, "
            "schedule_blocks={}, convergence_points={}, "
            "scalar_frame_metadata={}, "
            "state_slots={}, coalesced_state_slots={}, "
            "general_colored_state_slots={}, "
            "instruction_spills={}, cold_slots={}, "
            "stack_pinned_slots={}, "
            "ray_queries={}, direct_ray_query_pipelines={}, "
            "post_reconstruction_ray_query_pipelines={}, "
            "resident_ray_query_pipelines={}, "
            "surface_filter_ray_query_pipelines={}, "
            "ray_query_scratch_slots={}, "
            "ray_query_scratch_bytes={}, ray_query_status_slots={}, "
            "ray_query_state_handle_slots={}, "
            "compact_surface_filter_states={}, "
            "output_only_empty_surface_filter_states={}, "
            "direct_output_surface_filter_states={}, "
            "surface_exclusion_soa_states={}, "
            "interleaved_private_arrays={}, "
            "contiguous_private_reads={}, "
            "contiguous_private_writes={}, "
            "uniform_buffer_broadcasts={}, contiguous_buffer_reads={}, "
            "contiguous_buffer_writes={}, transposed_buffer_reads={}, "
            "transposed_buffer_writes={}, paired_leaf_gathers={}, "
            "biased_narrow_buffer_gathers={}, "
            "interleaved_scalar_buffer_read_groups={}, "
            "interleaved_scalar_buffer_reads={}, "
            "interleaved_scalar_buffer_read_alias_guards={}, "
            "guarded_native_texture_reads={}, "
            "guarded_gathered_native_texture_reads={}, "
            "guarded_byte4_texture_reads={}, "
            "guarded_int1_texture_reads={}, "
            "guarded_half4_texture_reads={}, "
            "guarded_native_texture_writes={}, "
            "guarded_byte4_texture_writes={}, "
            "guarded_int1_texture_writes={}, "
            "guarded_half4_texture_writes={}.",
            kernel.name().empty() ? "simd_runtime_kernel" : kernel.name(),
            warp_width, _compiled.decomposed_aggregate_alloca_count,
            _compiled.inserted_aggregate_leaf_alloca_count,
            _compiled.predicated_diamond_count,
            _compiled.predicated_refinement_round_count,
            _compiled.predicated_forwarded_phi_count,
            _compiled.predicated_forwarding_block_count,
            _compiled.predicated_widened_update_diamond_count,
            _compiled.predicated_wide_select_ladder_diamond_count,
            _compiled.predicated_ray_query_filter_diamond_count,
            _compiled.buffer_read_latency_hidden_diamond_count,
            _compiled.buffer_read_latency_moved_instruction_count,
            _compiled.buffer_read_latency_generated_select_count,
            _compiled.predicated_memory_diamond_count,
            _compiled.predicated_memory_instruction_count,
            _compiled.local_predicated_diamond_count,
            _compiled.local_predicated_two_sided_diamond_count,
            _compiled.local_predicated_assignment_diamond_count,
            _compiled.local_predicated_block_count,
            _compiled.local_predicated_instruction_count,
            _compiled.nested_predicated_region_count,
            _compiled.nested_predicated_block_count,
            _compiled.nested_predicated_instruction_count,
            _compiled.chained_predicated_region_count,
            _compiled.chained_predicated_transition_count,
            _compiled.chained_predicated_block_count,
            _compiled.chained_predicated_nested_tail_count,
            _compiled.chained_predicated_terminal_block_count,
            _compiled.chained_predicated_terminal_instruction_count,
            dispatch_worker_count,
            _compiled.native_predicated_loop,
            _compiled.predicated_loop_count,
            _compiled.predicated_loop_block_count,
            _compiled.predicated_loop_instruction_count,
            _compiled.predicated_loop_batch_iteration_count,
            _compiled.structured_early_exit_loop_count,
            _compiled.structured_early_exit_loop_block_count,
            _compiled.structured_early_exit_loop_instruction_count,
            _compiled.structured_early_exit_loop_absorbed_block_count,
            _compiled.cohort_uniform_loop_branch_count,
            _compiled.factored_select_count,
            _compiled.unswitched_loop_count,
            _compiled.guarded_unswitched_loop_count,
            _compiled.unswitched_cloned_block_count,
            _compiled.unswitched_cloned_instruction_count,
            _compiled.unswitched_live_out_count,
            _compiled.coherent_mask_reuse_count,
            _compiled.all_on_region_version_count,
            _compiled.all_on_region_block_count,
            _compiled.all_on_region_instruction_count,
            _compiled.convergence_token_guard_count,
            _compiled.return_frame_guard_count,
            _compiled.direct_divergent_child_count,
            _compiled.unit_dimension_mask_elision_count,
            _compiled.linear_1d_thread_id_count,
            _compiled.linear_1d_packet_tail_narrowing_count,
            _compiled.linear_1d_block_coalescing_count,
            _compiled.direct_control_flow,
            _compiled.predicated_acyclic_surface_filter_handler_count,
            _compiled.schedule_block_count,
            _compiled.convergence_point_count,
            _compiled.scalar_frame_metadata,
            _compiled.state_slot_count,
            _compiled.coalesced_state_slot_count,
            _compiled.general_colored_state_slot_count,
            _compiled.spilled_instruction_count,
            _compiled.cold_state_slot_count,
            _compiled.stack_pinned_state_slot_count,
            _compiled.ray_query_count,
            _compiled.direct_ray_query_pipeline_count,
            _compiled.post_reconstruction_ray_query_pipeline_count,
            _compiled.resident_ray_query_pipeline_count,
            _compiled.surface_filter_ray_query_pipeline_count,
            _compiled.ray_query_scratch_slot_count,
            _compiled.ray_query_scratch_bytes,
            _compiled.ray_query_status_slot_count,
            _compiled.ray_query_state_handle_slot_count,
            _compiled.compact_surface_filter_state_count,
            _compiled.output_only_empty_surface_filter_state_count,
            _compiled.direct_output_surface_filter_state_count,
            _compiled.surface_exclusion_soa_state_count,
            _compiled.interleaved_private_arrays,
            _compiled.contiguous_private_read_count,
            _compiled.contiguous_private_write_count,
            _compiled.uniform_buffer_broadcast_count,
            _compiled.contiguous_buffer_read_count,
            _compiled.contiguous_buffer_write_count,
            _compiled.transposed_buffer_read_count,
            _compiled.transposed_buffer_write_count,
            _compiled.paired_leaf_gather_count,
            _compiled.biased_narrow_buffer_gather_count,
            _compiled.interleaved_scalar_buffer_read_group_count,
            _compiled.interleaved_scalar_buffer_read_count,
            _compiled.interleaved_scalar_buffer_read_alias_guard_count,
            _compiled.guarded_native_texture_read_count,
            _compiled.guarded_gathered_native_texture_read_count,
            _compiled.guarded_byte4_texture_read_count,
            _compiled.guarded_int1_texture_read_count,
            _compiled.guarded_half4_texture_read_count,
            _compiled.guarded_native_texture_write_count,
            _compiled.guarded_byte4_texture_write_count,
            _compiled.guarded_int1_texture_write_count,
            _compiled.guarded_half4_texture_write_count);
    }
    if (capture_assembly) {
        auto stats = inspect_assembly(_compiled.assembly);
        LUISA_INFO(
            "SIMD assembly report [{} W{}]: bytes={}, instructions={}, "
            "vector_instructions={}, branches={}, calls={}, "
            "stack_references={}, stack_allocation_bytes={}, "
            "scalar_math_calls={}.",
            kernel.name().empty() ? "simd_runtime_kernel" : kernel.name(),
            warp_width, _compiled.assembly.size(), stats.instructions,
            stats.vector_instructions, stats.branches, stats.calls,
            stats.stack_references, stats.stack_allocation_bytes,
            stats.scalar_math_calls);
        if (assembly_directory != nullptr) {
            dump_compilation_artifacts(
                assembly_directory,
                kernel.name().empty() ? "simd_runtime_kernel" :
                                        kernel.name(),
                warp_width, _compiled.assembly,
                _compiled.jit->object());
        }
    }
    _entry = reinterpret_cast<Entry *>(_compiled.entry);
    _packet_batch_entry = reinterpret_cast<PacketBatchEntry *>(
        _compiled.packet_batch_entry);
    _block_batch_entry = reinterpret_cast<BlockBatchEntry *>(
        _compiled.block_batch_entry);
    // Codegen deliberately keeps scheduler-backed kernels on the established
    // block-local wrapper. Only a proven direct-CFG body exports the broader
    // block-range entry.
    _enable_block_batch_entry = _block_batch_entry != nullptr;
    _enable_packet_batch_entry = _packet_batch_entry != nullptr;
    if (_enable_block_batch_entry) {
        LUISA_ASSERT(
            _block_batch_entry != nullptr && _entry == nullptr &&
                _packet_batch_entry == nullptr,
            "SIMD runtime kernel did not produce an exclusive "
            "block-batch entry.");
    } else if (_enable_packet_batch_entry) {
        LUISA_ASSERT(
            _packet_batch_entry != nullptr && _entry == nullptr,
            "SIMD runtime kernel did not produce an exclusive "
            "packet-batch entry.");
    } else {
        LUISA_ASSERT(
            _entry != nullptr && _packet_batch_entry == nullptr,
            "SIMD runtime kernel did not produce a single-packet entry.");
    }
    if (detail::env_flag("LUISA_SIMD_REPORT_JIT_ADDRESS")) {
        LUISA_INFO(
            "SIMD JIT entry [{} W{}]: {}.",
            kernel.name().empty() ? "simd_runtime_kernel" :
                                    kernel.name(),
            warp_width,
            _enable_block_batch_entry ?
                _compiled.block_batch_entry :
            _enable_packet_batch_entry ?
                _compiled.packet_batch_entry :
                _compiled.entry);
    }
    _build_bound_arguments(kernel.bound_arguments());
    _argument_usages.reserve(kernel.arguments().size());
    for (auto argument : kernel.arguments()) {
        _argument_usages.emplace_back(
            kernel.variable_usage(argument.uid()));
    }
}

SIMDShader::~SIMDShader() noexcept = default;

SIMDShader::SIMDShader(SIMDCompiledKernel compiled, uint3 block_size,
                       luisa::vector<Usage> argument_usages, uint32_t blocks_per_task) noexcept
    : _compiled{std::move(compiled)}, _block_size{block_size},
      _blocks_per_task{blocks_per_task},
      _argument_usages{std::move(argument_usages)} {
    LUISA_ASSERT(_compiled.succeeded() && _compiled.print_formats.empty(), "Invalid precompiled SIMD Tile entry.");
    LUISA_ASSERT(static_cast<uint64_t>(block_size.x) * block_size.y * block_size.z % _compiled.warp_width == 0u,
                 "SIMD Tile block size must be a multiple of packet width.");
    _entry = reinterpret_cast<Entry *>(_compiled.entry);
    _packet_batch_entry = reinterpret_cast<PacketBatchEntry *>(_compiled.packet_batch_entry);
    _block_batch_entry = reinterpret_cast<BlockBatchEntry *>(_compiled.block_batch_entry);
    _enable_packet_batch_entry = _packet_batch_entry != nullptr;
    _enable_block_batch_entry = _block_batch_entry != nullptr;
    if (auto directory = std::getenv("LUISA_SIMD_DUMP_ASSEMBLY_DIR")) {
        dump_compilation_artifacts(directory, "tile_xir", _compiled.warp_width,
                                   _compiled.assembly, _compiled.jit->object());
    }
}

void SIMDShader::_build_bound_arguments(
    luisa::span<const Function::Binding> bindings) noexcept {
    _bound_arguments.reserve(bindings.size());
    for (auto &&binding : bindings) {
        luisa::visit(
            [&]<typename T>(T value) noexcept {
                ShaderDispatchCommand::Argument argument{};
                if constexpr (std::is_same_v<T, Function::BufferBinding>) {
                    argument.tag = Argument::Tag::BUFFER;
                    argument.buffer = value;
                } else if constexpr (
                    std::is_same_v<T, Function::TextureBinding>) {
                    argument.tag = Argument::Tag::TEXTURE;
                    argument.texture = value;
                } else if constexpr (
                    std::is_same_v<T, Function::BindlessArrayBinding>) {
                    argument.tag = Argument::Tag::BINDLESS_ARRAY;
                    argument.bindless_array = value;
                } else if constexpr (
                    std::is_same_v<T, Function::AccelBinding>) {
                    argument.tag = Argument::Tag::ACCEL;
                    argument.accel = value;
                } else {
                    LUISA_ERROR_WITH_LOCATION(
                        "Invalid bound SIMD shader argument.");
                }
                _bound_arguments.emplace_back(argument);
            },
            binding);
    }
}

void SIMDShader::_dispatch_once(
    SIMDThreadPool &thread_pool,
    const void *argument_buffer, uint3 dispatch_size,
    const DeviceInterface::StreamLogCallback &log_callback,
    uint32_t kernel_id) const noexcept {
    auto block_size = _block_size;
    LUISA_ASSERT(
        block_size.x != 0u && block_size.y != 0u && block_size.z != 0u,
        "SIMD kernel block size must be nonzero.");
    auto ceil_div = [](uint32_t n, uint32_t d) noexcept {
        return n / d + static_cast<uint32_t>(n % d != 0u);
    };
    auto grid_size = make_uint3(
        ceil_div(dispatch_size.x, block_size.x),
        ceil_div(dispatch_size.y, block_size.y),
        ceil_div(dispatch_size.z, block_size.z));
    auto threads_per_block =
        block_size.x * block_size.y * block_size.z;
    LUISA_ASSERT(
        threads_per_block % _compiled.warp_width == 0u,
        "SIMD thread block size {} must be a multiple of warp width {}.",
        threads_per_block, _compiled.warp_width);
    auto warps_per_block =
        threads_per_block / _compiled.warp_width;
    auto grid_xy = static_cast<uint64_t>(grid_size.x) * grid_size.y;
    auto grid_count = grid_xy * grid_size.z;
    constexpr auto target_chunks_per_worker = uint64_t{32u};
    auto target_chunks = static_cast<uint64_t>(
                             thread_pool.worker_count()) *
                         target_chunks_per_worker;
    auto grain_size = grid_count == 0u ?
                          uint64_t{1u} :
                          (grid_count - 1u) / target_chunks + 1u;
    if (_compiled.ray_query_count != 0u ||
        _compiled.schedule_block_count >= 16u) {
        auto worker_count = std::max<uint64_t>(
            static_cast<uint64_t>(thread_pool.worker_count()), 1u);
        auto balanced_grain = grid_count / (worker_count * 64ull);
        grain_size = std::clamp<uint64_t>(balanced_grain, 1ull, 8ull);
    }
    if (_blocks_per_task != 0u) { grain_size = _blocks_per_task; }
    thread_pool.parallel_for(
        grid_count, grain_size,
        [&](uint64_t begin, uint64_t end) noexcept {
            // This boundary covers both pool workers and the caller-thread
            // path, including packet/block batches and cooperative kernels.
            cpu::ScopedCPUFloatingPointEnvironment shader_environment{_compiled.enable_fast_math};
            SIMDPrintDispatchContext debug_context{
                .formatters = &_print_formatters,
                .log_callback = &log_callback,
                .host_fp_state = shader_environment.saved_state(),
            };
            SIMDPacketLaunchConfig config{};
            config.dispatch_size[0u] = dispatch_size.x;
            config.dispatch_size[1u] = dispatch_size.y;
            config.dispatch_size[2u] = dispatch_size.z;
            config.block_size[0u] = block_size.x;
            config.block_size[1u] = block_size.y;
            config.block_size[2u] = block_size.z;
            config.grid_size[0u] = grid_size.x;
            config.grid_size[1u] = grid_size.y;
            config.grid_size[2u] = grid_size.z;
            config.kernel_id = kernel_id;
            config.private_workspace = private_thread_workspace(_compiled.private_workspace_size);
            config.enable_predicated_acyclic_surface_filter =
                _enable_predicated_acyclic_surface_filter;
            if (_enable_compact_surface_filter_state) {
                config.reserved_runtime_flags |=
                    simd_packet_launch_flag_compact_surface_filter_state;
            }
            if (_enable_w16_sparse_empty_surface_filter_packet_narrowing) {
                config.reserved_runtime_flags |=
                    simd_packet_launch_flag_w16_sparse_empty_surface_filter_packet_narrowing;
            }
            if (_enable_predicated_acyclic_surface_filter &&
                _enable_w16_sparse_direct_output_surface_filter_packet_narrowing) {
                config.reserved_runtime_flags |=
                    simd_packet_launch_flag_w16_sparse_direct_output_surface_filter_packet_narrowing;
            }
            config.debug_context = &debug_context;
            config.print_callback = simd_print_callback;
            config.assert_fail_callback = simd_assert_fail_callback;
            config.cooperative_block_begin =
                simd_cooperative_block_begin;
            config.cooperative_frame_alloc =
                simd_cooperative_frame_alloc;
            config.cooperative_frame_free =
                simd_cooperative_frame_free;
            auto set_block_id = [&](uint64_t block) noexcept {
                config.block_id[0u] = static_cast<uint32_t>(
                    block % grid_size.x);
                config.block_id[1u] = static_cast<uint32_t>(
                    (block / grid_size.x) % grid_size.y);
                config.block_id[2u] = static_cast<uint32_t>(
                    block / grid_xy);
            };
            if (_enable_block_batch_entry) {
                constexpr auto max_batch =
                    std::numeric_limits<uint32_t>::max();
                while (begin < end) {
                    set_block_id(begin);
                    config.thread_index = 0u;
                    auto block_count = static_cast<uint32_t>(
                        std::min<uint64_t>(end - begin, max_batch));
                    _block_batch_entry(
                        argument_buffer, nullptr, &config,
                        block_count);
                    begin += block_count;
                }
                return;
            }
            for (auto block = begin; block < end; block++) {
                set_block_id(block);
                if (_enable_packet_batch_entry) {
                    config.thread_index = 0u;
                    _packet_batch_entry(
                        argument_buffer, nullptr, &config,
                        warps_per_block);
                } else {
                    for (auto warp = uint32_t{0u};
                         warp < warps_per_block; warp++) {
                        config.thread_index =
                            warp * _compiled.warp_width;
                        _entry(
                            argument_buffer, nullptr, &config,
                            _compiled.warp_width);
                    }
                }
            }
        });
}

void SIMDShader::dispatch(
    SIMDThreadPool &thread_pool,
    const DeviceInterface::StreamLogCallback &log_callback,
    std::unique_ptr<ShaderDispatchCommand> command) const noexcept {
    luisa::vector<std::byte> argument_buffer(
        _compiled.argument_buffer_size, std::byte{});
    auto offset = size_t{0u};
    auto allocate = [&](size_t size) noexcept {
        offset = align_up(offset, 16u);
        LUISA_ASSERT(
            offset <= argument_buffer.size() &&
                size <= argument_buffer.size() - offset,
            "SIMD shader argument buffer overflow.");
        auto *result = argument_buffer.data() + offset;
        offset = align_up(offset + size, 16u);
        return result;
    };
    size_t arg_index = 0u;
    auto encode = [&](const Argument &argument) noexcept {
        LUISA_ASSERT(
            arg_index < _argument_usages.size(),
            "SIMD shader argument index out of range.");
        const auto usage = _argument_usages[arg_index++];
        switch (argument.tag) {
            case Argument::Tag::BUFFER: {
                auto *buffer = reinterpret_cast<SIMDBuffer *>(
                    argument.buffer.handle);
                auto view = buffer->is_indirect_dispatch_buffer() ?
                                buffer->view(0u, buffer->size()) :
                                buffer->view(
                                    argument.buffer.offset,
                                    argument.buffer.size);
                if (buffer->is_indirect_dispatch_buffer()) {
                    LUISA_ASSERT(
                        argument.buffer.offset == 0u &&
                            argument.buffer.size ==
                                buffer->indirect_dispatch_capacity(),
                        "SIMD indirect-dispatch shader argument has an "
                        "invalid logical range.");
                }
                std::memcpy(
                    allocate(sizeof(view)), &view, sizeof(view));
                break;
            }
            case Argument::Tag::UNIFORM: {
                auto uniform = command->uniform(argument.uniform);
                std::memcpy(
                    allocate(uniform.size_bytes()), uniform.data(),
                    uniform.size_bytes());
                break;
            }
            case Argument::Tag::TEXTURE: {
                auto *texture = reinterpret_cast<SIMDTexture *>(
                    argument.texture.handle);
                auto view = texture->host_view(argument.texture.level);
                std::memcpy(
                    allocate(sizeof(view)), &view, sizeof(view));
                break;
            }
            case Argument::Tag::BINDLESS_ARRAY: {
                auto *array = reinterpret_cast<SIMDBindlessArray *>(
                    argument.bindless_array.handle);
                auto view = array->host_view();
                std::memcpy(
                    allocate(sizeof(view)), &view, sizeof(view));
                break;
            }
            case Argument::Tag::ACCEL: {
                auto *accel = reinterpret_cast<SIMDAccel *>(
                    argument.accel.handle);
                if ((luisa::to_underlying(usage) &
                     luisa::to_underlying(Usage::WRITE)) != 0u) {
                    accel->mark_shader_instance_write();
                }
                auto view = accel->host_view();
                std::memcpy(
                    allocate(sizeof(view)), &view, sizeof(view));
                break;
            }
        }
    };
    for (auto &&argument : _bound_arguments) { encode(argument); }
    for (auto &&argument : command->arguments()) { encode(argument); }
    LUISA_ASSERT(
        _bound_arguments.size() + command->arguments().size() ==
            _argument_usages.size(),
        "SIMD shader argument count mismatch.");

    auto *arguments = argument_buffer.empty() ? nullptr :
                                                argument_buffer.data();
    if (command->is_indirect()) {
        auto indirect = command->indirect_dispatch();
        LUISA_ASSERT(
            indirect.handle != 0u,
            "SIMD indirect dispatch has an invalid source handle.");
        auto *source = reinterpret_cast<SIMDBuffer *>(indirect.handle);
        LUISA_ASSERT(
            source->is_indirect_dispatch_buffer(),
            "SIMD indirect dispatch source is not a backend-owned "
            "IndirectDispatchBuffer.");
        auto plan = lc::plan_indirect_dispatch(
            source->indirect_dispatch_capacity(),
            indirect.offset, indirect.max_dispatch_size);
        LUISA_ASSERT(
            static_cast<bool>(plan),
            "Invalid SIMD indirect-dispatch range: capacity {}, offset {}, "
            "maximum count {}, planner error {}.",
            source->indirect_dispatch_capacity(), indirect.offset,
            indirect.max_dispatch_size,
            static_cast<uint32_t>(plan.error));
        size_t expected_size = 0u;
        LUISA_ASSERT(
            lc::IndirectDispatchLayout::try_total_size(
                source->indirect_dispatch_capacity(), expected_size) &&
                source->size() == expected_size,
            "SIMD indirect-dispatch buffer has an invalid physical layout: "
            "capacity {}, expected {} bytes, got {} bytes.",
            source->indirect_dispatch_capacity(), expected_size,
            source->size());
        auto load_word = [&](size_t word) noexcept {
            auto value = uint32_t{0u};
            auto byte_offset = word *
                               lc::IndirectDispatchLayout::word_size;
            LUISA_ASSERT(
                byte_offset <= source->size() &&
                    sizeof(value) <= source->size() - byte_offset,
                "SIMD indirect-dispatch record read is out of range.");
            std::memcpy(
                &value, source->data() + byte_offset,
                sizeof(value));
            return value;
        };
        auto command_count = std::min(
            plan.plan.command_count, load_word(0u));
        for (auto command_index = uint32_t{0u};
             command_index < command_count; command_index++) {
            auto source_index =
                plan.plan.source_record_offset + command_index;
            auto record = lc::IndirectDispatchLayout::record_word_offset(
                source_index);
            auto group_count = make_uint3(
                load_word(
                    record +
                    lc::IndirectDispatchLayout::group_count_word),
                load_word(
                    record +
                    lc::IndirectDispatchLayout::group_count_word + 1u),
                load_word(
                    record +
                    lc::IndirectDispatchLayout::group_count_word + 2u));
            if (any(group_count == 0u)) { continue; }
            auto dispatch_size = make_uint3(
                load_word(
                    record +
                    lc::IndirectDispatchLayout::logical_size_word),
                load_word(
                    record +
                    lc::IndirectDispatchLayout::logical_size_word + 1u),
                load_word(
                    record +
                    lc::IndirectDispatchLayout::logical_size_word + 2u));
            auto kernel_id = load_word(
                record + lc::IndirectDispatchLayout::kernel_id_word);
            _dispatch_once(
                thread_pool, arguments, dispatch_size,
                log_callback, kernel_id);
        }
        return;
    }
    if (command->is_multiple_dispatch()) {
        auto kernel_id = uint32_t{0u};
        for (auto dispatch_size : command->dispatch_sizes()) {
            _dispatch_once(
                thread_pool, arguments, dispatch_size,
                log_callback,
                kernel_id++);
        }
    } else {
        _dispatch_once(
            thread_pool, arguments, command->dispatch_size(),
            log_callback);
    }
}

Usage SIMDShader::argument_usage(size_t index) const noexcept {
    LUISA_ASSERT(
        index < _argument_usages.size(),
        "SIMD shader argument index out of range.");
    return _argument_usages[index];
}

}// namespace luisa::compute::simd
