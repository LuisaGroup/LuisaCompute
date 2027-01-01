local lc_enable_gui = has_config("lc_enable_gui")
local has_offline_spirv =
    has_config("lc_enable_spirv_codegen") and
    has_config("lc_enable_xir")
local use_vk_xir_spirv =
    has_config("lc_vk_backend") and
    has_config("lc_vk_backend_use_xir_spirv")
local use_vk_ast_llvm_spirv =
    has_config("lc_vk_backend") and
    has_config("lc_vk_backend_use_ast_llvm_spirv")
local has_spirv_codegen =
    has_offline_spirv or
    use_vk_xir_spirv or
    use_vk_ast_llvm_spirv
local has_glslang =
    has_config("lc_vk_backend") or
    has_offline_spirv
local has_volk =
    has_config("lc_vk_backend") or
    has_config("lc_cuda_backend") or
    has_config("lc_fallback_backend")

local function test_proj(name, source, gui_dep, callable, kind, cxx_standard)
    if gui_dep and not lc_enable_gui then
        return
    end
    target(name)
    add_deps("lc-backends-dummy", {inherit = false})
    _config_project({project_kind = kind or "binary", cxx_standard = cxx_standard})
    if type(source) == "table" then
        for _, file in ipairs(source) do
            add_files(file)
        end
    else
        add_files(source)
    end
    add_includedirs("./", "./common")
    add_deps("lc-runtime", "lc-dsl", "lc-vstl", "stb-image")
    if lc_enable_gui then
        add_deps("lc-gui")
    end
    if gui_dep then
        add_defines("LUISA_ENABLE_GUI")
    end
    if callable then
        callable()
    end
    target_end()
end

-- unit/core
if is_plat("macosx") then
    test_proj("test_metal_shared_ptr", "unit/ext/test_metal_shared_ptr.cpp")
end
test_proj("test_basic_traits", "unit/core/test_basic_traits.cpp")
test_proj("test_basic_types", "unit/core/test_basic_types.cpp")
test_proj("test_bfloat16", "unit/core/test_bfloat16.cpp")
test_proj("test_binary_file_stream", "unit/core/test_binary_file_stream.cpp")
test_proj("test_binary_io", "unit/core/test_binary_io.cpp")
test_proj("test_blob", "unit/core/test_blob.cpp")
test_proj("test_clock", "unit/core/test_clock.cpp")
test_proj("test_dynamic_module", "unit/core/test_dynamic_module.cpp")
test_proj("test_filesystem", "unit/core/test_filesystem.cpp")
test_proj("test_first_fit", "unit/core/test_first_fit.cpp")
test_proj("test_logging", "unit/core/test_logging.cpp")
test_proj("test_host_profiler", "unit/core/test_host_profiler.cpp")
test_proj("test_mathematics", "unit/core/test_mathematics.cpp")
test_proj("test_matrix", "unit/core/test_matrix.cpp")
test_proj("test_dsl_function_signature", "unit/dsl/test_dsl_function_signature.cpp")
test_proj("test_move_only_function", "unit/core/test_move_only_function.cpp")
test_proj("test_pool", "unit/core/test_pool.cpp")
test_proj("test_type", "unit/core/test_type.cpp")
test_proj("test_stl_containers", "unit/core/test_stl_containers.cpp")
test_proj("test_eastl_upstream", "unit/core/test_eastl_upstream.cpp")
test_proj("test_hash", "unit/core/test_hash.cpp")
test_proj("test_spin_mutex", "unit/core/test_spin_mutex.cpp")
test_proj("test_fiber", "unit/core/test_fiber.cpp")
test_proj("test_platform_utils", "unit/core/test_platform.cpp")
test_proj("test_sparse_buffer_tile_plan", "unit/core/test_sparse_buffer_tile_plan.cpp", false, function()
    add_includedirs("../runtime")
end)
test_proj("test_sparse_texture_tile_plan", "unit/core/test_sparse_texture_tile_plan.cpp", false, function()
    add_includedirs("../runtime")
end)
if has_config("lc_cuda_backend") then
    test_proj("test_cuda_shader_metadata", "unit/core/test_cuda_shader_metadata.cpp", false, function()
        add_includedirs("../backends/cuda")
        add_files("../backends/cuda/cuda_shader_metadata.cpp",
                  "../backends/cuda/llvm_codegen/cuda_codegen_llvm_optix_ir.cpp")
    end)
end
-- The stream-form PDL launch predicate lives in a dependency-free CUDA-backend
-- header, so this host-only matrix runs in every configuration, including ones
-- without the CUDA backend (no driver and no device are involved).
test_proj("test_cuda_pdl_launch_predicate", "unit/core/test_cuda_pdl_launch_predicate.cpp", false, function()
add_includedirs("../backends/cuda")
end)
test_proj("test_pixel_storage", "unit/core/test_pixel_storage.cpp")
test_proj("test_eastl_allocation", "unit/core/test_eastl_allocation.cpp")
if has_config("lc_enable_xir") then
    test_proj("test_raster_abi_plan", "unit/ext/test_raster_abi_plan.cpp", false, function()
        add_includedirs("../backends/common")
        add_deps("lc-shader-abi")
    end)
end
test_proj("test_argument_block_layout", "unit/ext/test_argument_block_layout.cpp", false, function()
    add_includedirs("../backends/common")
end)
test_proj("test_command_reorder_bindless", "unit/ext/test_command_reorder_bindless.cpp", false, function()
    add_includedirs("../backends/common")
end)
test_proj("test_command_reorder_ranges", "unit/ext/test_command_reorder_ranges.cpp", false, function()
    add_includedirs("../backends/common")
end)
-- Host-only contract test for the DStorage stream-direction foundation
-- (`DStorageStreamType`, `DStorageStreamOption::type`, the conservative
-- `DStorageCapabilities::supports_download` default): no device is created,
-- so it runs in every configuration.
test_proj("test_dstorage_stream_option", "unit/runtime/test_dstorage_stream_option.cpp")
-- Host-only contract test for the download-phase *public API slice*
-- (appended stream/file/host options, the shared file-growth control
-- block, append receipts, write command/descriptor semantics and device
-- views): again no device, no driver and no file, so it runs in every
-- configuration.
test_proj("test_dstorage_public_api", "unit/runtime/test_dstorage_public_api.cpp")
-- Host-only contract test for the write command/validation phase: the appended
-- write UUIDs, the checked size/layout planning shared by validation and backend
-- dispatch (buffer/texture/mip/sparse, fixed/grow/append destinations), the
-- ordered-versus-unordered destination overlap policy and the write batch
-- representation.  No device, driver or file.
test_proj("test_dstorage_write_plan", "unit/runtime/test_dstorage_write_plan.cpp")
-- Host-only regression test for the `DStorageStream::Delegate` contract: a pending
-- request/callback must be committed before a `synchronize()` or an explicit
-- `DStorageCommandListCommit`, in record order (mock device, no GPU/driver/file).
test_proj("test_dstorage_stream_delegate", "unit/runtime/test_dstorage_stream_delegate.cpp")
-- Host-only unit test for the shared CPU GDeflate 1.0 codec (checked bounds,
-- round trips, reusable GDeflateEncoder scratch stability, malformed inputs).
test_proj("test_dstorage_gdeflate_cpu", "unit/runtime/test_dstorage_gdeflate_cpu.cpp", false, function()
    add_includedirs("../backends/common")
    add_files("../backends/common/dstorage_gdeflate_cpu.cpp")
end)

test_proj("test_vk_cuda_launch_command", "unit/ext/test_vk_cuda_launch_command.cpp")
test_proj("test_vk_cuda_command_owns_blob", "unit/ext/test_vk_cuda_command_owns_blob.cpp")
if has_config("lc_vk_cuda_interop") and has_config("lc_cuda_backend") then
    test_proj("test_vk_cuda_kernel_launch", "integration/runtime/test_vk_cuda_kernel_launch.cpp")
end
-- Strict XIR closure (plans 06/08): an XIR build creates no `lc-hlsl-codegen`
-- target, so the HLSL source-generator tests below are only configured for the
-- legacy compatibility route.
if not has_config("lc_enable_xir") and
   (has_config("lc_vk_backend") or has_config("lc_dx_backend")) then
    test_proj("test_hlsl_validation_codegen", "unit/ext/test_hlsl_validation_codegen.cpp", false, function()
        add_includedirs("../backends/common/hlsl")
        add_deps("lc-hlsl-codegen", "spirv-tools")
    end)
    test_proj("test_hlsl_spirv_capabilities", "unit/ext/test_hlsl_spirv_capabilities.cpp", false, function()
        add_deps("lc-hlsl-codegen", "spirv-tools")
    end)
end

-- DX >64-DWORD root-signature descriptor-table spill. The layout and the spill
-- planner are header-only (`src/backends/dx/Shader/RootSigLayout.h`) and consume
-- the target-neutral `shader_abi` metadata, so every `RootSigLayout` case of this
-- test is a strict-XIR host test: no HLSL codegen and no DXC.
if has_config("lc_dx_backend") then
    test_proj("test_dx_root_sig_spill", "unit/ext/test_dx_root_sig_spill.cpp", false, function()
        add_includedirs("../backends/dx")
        add_deps("lc-shader-abi")
    end)
end
if has_config("lc_enable_dxil_builder") then
test_proj("test_dxil_builder", "unit/ext/test_dxil_builder.cpp", false, function()
          add_deps("lc-dxil-builder")
      end)
    if has_config("lc_enable_xir") then
        test_proj("test_dxil_xir_dialect", "unit/ext/test_dxil_xir_dialect.cpp", false, function()
            add_deps("lc-dxil-codegen")
        end)
        -- Native XIR -> DXIL compute code generator (plan 06 §2): a host-only test,
        -- so it compiles shaders without a D3D12 device, without DXC and without HLSL.
          test_proj("test_dxil_xir_raster", "unit/ext/test_dxil_xir_raster.cpp", false, function()
              add_deps("lc-dxil-codegen", "lc-dsl", "lc-runtime", "lc-shader-abi")
              add_cxxflags("/bigobj", {tools = "cl"})
          end)
          test_proj("test_dxil_xir_codegen_core", "unit/ext/test_dxil_xir_codegen_core.cpp", false, function()
              add_deps("lc-dxil-codegen", "lc-dsl", "lc-runtime", "lc-shader-abi")
              add_cxxflags("/bigobj", {tools = "cl"})
          end)
          -- Raw CFG, switch, native PHIs and outlined callables (M2a, plan 07 §4):
          -- M2b: recursive type/layout plans, local/thread-group memory, aggregate
          -- indexing, buffer chunking and the resource-size trailer (host only).
          test_proj("test_dxil_xir_layout_and_memory", "unit/ext/test_dxil_xir_layout_and_memory.cpp", false, function()
              add_deps("lc-dxil-codegen", "lc-dsl", "lc-runtime", "lc-shader-abi")
              add_cxxflags("/bigobj", {tools = "cl"})
          end)
          -- a host-only test, so it needs no D3D12 device, no DXC and no HLSL.
          test_proj("test_dxil_xir_codegen_cfg", "unit/ext/test_dxil_xir_codegen_cfg.cpp", false, function()
              add_deps("lc-dxil-codegen", "lc-dsl", "lc-runtime", "lc-shader-abi")
              add_cxxflags("/bigobj", {tools = "cl"})
          end)
            -- M2c: the complete math/rounding/transcendental, vector geometry,
            -- matrix and mixed/integer-dot surface (host only).
test_proj("test_dxil_xir_codegen_math", "unit/ext/test_dxil_xir_codegen_math.cpp", false, function()
                  add_deps("lc-dxil-codegen", "lc-dsl", "lc-runtime", "lc-shader-abi")
                  add_cxxflags("/bigobj", {tools = "cl"})
              end)
              -- M3a: direct textures, the 16-entry sampler heap, bindless arrays
              -- (mixed and typed slot tables) and the native `bindless_upload`
              -- internal builtin (host only, no D3D12 device, no DXC).
              test_proj("test_dxil_xir_codegen_resources", "unit/ext/test_dxil_xir_codegen_resources.cpp", false, function()
                  add_deps("lc-dxil-codegen", "lc-dsl", "lc-runtime", "lc-shader-abi")
                  add_cxxflags("/bigobj", {tools = "cl"})
              end)
              -- M3b: buffer/shared-memory atomics (32-bit, SM 6.6 64-bit, float bit
              -- proxies, CAS loops and masked sub-word updates), the complete wave
              -- surface + WARP_LANE_ID/WARP_SIZE + allowed_warp_size, barriers,
              -- clocks and quad derivatives (host only, no device, no DXC).
              test_proj("test_dxil_xir_codegen_advanced", "unit/ext/test_dxil_xir_codegen_advanced.cpp", false, function()
                  add_deps("lc-dxil-codegen", "lc-dsl", "lc-runtime", "lc-shader-abi")
                  add_cxxflags("/bigobj", {tools = "cl"})
              end)

        if has_config("lc_dx_backend") then
            test_proj("test_dxil_shader_artifact", "unit/ext/test_dxil_shader_artifact.cpp", false, function()
                add_includedirs("../backends/dx", "../backends/common/dxil")
                add_files("../backends/dx/Shader/NativeShaderArtifact.cpp")
                add_deps("lc-dxil-codegen", "lc-shader-abi")
                add_cxxflags("/bigobj", {tools = "cl"})
            end)
            test_proj("test_dx_xir_codegen_path", "unit/runtime/test_dx_xir_codegen_path.cpp", false, function()
                add_deps("lc-shader-abi")
            end)
            -- M2c: real-GPU host-oracle differential coverage of the math, matrix
            -- and mixed/integer-dot surface of the native XIR -> DXIL path.
            test_proj("test_dx_xir_math_oracle", "unit/runtime/test_dx_xir_math_oracle.cpp", false, function()
                add_deps("lc-shader-abi")
            end)
        end
    end
end

if has_glslang then
    test_proj("test_glslang_spirv", "unit/ext/test_glslang_spirv.cpp", false, function()
        add_deps("lc-glslang")
    end)
    test_proj("test_native_shader_reflection", "unit/ext/test_native_shader_reflection.cpp", false, function()
        add_includedirs("../backends/common")
        add_deps("lc-glslang")
    end)
end
test_proj("test_native_shader_command", "unit/ext/test_native_shader_command.cpp")
test_proj("test_native_shader_cuda_reflection", "unit/ext/test_native_shader_cuda_reflection.cpp", false, function()
    add_includedirs("../backends/cuda")
end)

if has_spirv_codegen then
    test_proj("test_spirv_constant_ubo_layout", "unit/ext/test_spirv_constant_ubo_layout.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_optimizer", "unit/ext/test_spirv_optimizer.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_opt_passes", "unit/ext/test_spirv_opt_passes.cpp", false, function()
        add_deps("lc-spirv")
        -- The pass-level harness builds an spvtools::opt::IRContext directly
        -- (source/opt/build_module.h) instead of going through a whole backend
        -- compile, so it needs the vendored SPIRV-Tools internal headers and
        -- their generated tables.
        add_includedirs("../ext/SPIRV-Tools/build_generated")
    end)
    test_proj("test_spirv_bitfield_peepholes", "unit/ext/test_spirv_bitfield_peepholes.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_float_atomics", "unit/ext/test_spirv_float_atomics.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_ray_culling", "unit/ext/test_spirv_ray_culling.cpp", false, function()
        add_deps("lc-spirv")
    end)
    if has_config("lc_enable_xir") then
        test_proj("test_spirv_xir_raster", "unit/ext/test_spirv_xir_raster.cpp", false, function()
            add_deps("lc-spirv", "lc-shader-abi")
        end)
    end
    test_proj("test_spirv_undefined",
              "unit/ext/test_spirv_undefined.cpp",
              false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_xir_dialect", "unit/ext/test_spirv_xir_dialect.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_handoff_boundaries", "unit/ext/test_spirv_handoff_boundaries.cpp", false, function()
        add_deps("lc-spirv")
    end)
 test_proj("test_spirv_buffer_layout", "unit/ext/test_spirv_buffer_layout.cpp", false, function()
 add_deps("lc-spirv")
 end)
    test_proj("test_spirv_volatile_buffers", "unit/ext/test_spirv_volatile_buffers.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_aggregate_indices", "unit/ext/test_spirv_aggregate_indices.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_pointer_legalization", "unit/ext/test_spirv_pointer_legalization.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_callable_reference_handoff", "unit/ext/test_spirv_callable_reference_handoff.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_instruction_layout", "unit/ext/test_spirv_instruction_layout.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_control_flow_plan", "unit/ext/test_spirv_control_flow_plan.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_xir_pass_loop_prepare_splitting", "unit/xir/test_xir_pass_loop_prepare_splitting.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_target_feature_mask", "unit/ext/test_spirv_target_feature_mask.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_target_feature_codegen", "unit/ext/test_spirv_target_feature_codegen.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_integer_dot", "unit/ext/test_spirv_integer_dot.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_runtime_target_plan", "unit/ext/test_spirv_runtime_target_plan.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_float_remainder", "unit/ext/test_spirv_float_remainder.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_raw_float_constants", "unit/ext/test_spirv_raw_float_constants.cpp", false, function()
        add_deps("lc-spirv")
    end)
    test_proj("test_spirv_integer_numeric_boundaries", "unit/ext/test_spirv_integer_numeric_boundaries.cpp", false, function()
        add_deps("lc-spirv")
    end)
    -- GPU benchmark + soundness-oracle suite for the SPIR-V optimization passes
    -- (opt_passes/BENCHMARK_PLAN.md §2, twelve cases). It is registered here, next
    -- to the other targets that link `lc-spirv`, because the optional static
    -- SPIR-V opcode census compiles each kernel's AST through
    -- lc::spirv::SpirvCodegenEntry::compile_spirv(). Without `lc-spirv` the same
    -- source still builds (see the fallback registration in the benchmark
    -- section): only the static inspection is compiled out.
    -- Run with `xmake run benchmark_spirv_opt_passes vk --samples 30 --batch 20`.
    test_proj("benchmark_spirv_opt_passes", "benchmark/benchmark_spirv_opt_passes.cpp", false, function()
        add_deps("lc-spirv", "lc-yyjson")
        add_defines("LUISA_BENCHMARK_HAS_SPIRV_CODEGEN=1")
    end)
    test_proj("test_spirv_bindless_xir_usage", "unit/ext/test_spirv_bindless_xir_usage.cpp", false, function()
        add_deps("lc-spirv")
    end)
    if has_config("lc_enable_dxil_builder") and has_config("lc_enable_xir") then
        test_proj("test_xir_feedback_regressions", "unit/ext/test_xir_feedback_regressions.cpp", false, function()
            add_deps("lc-dxil-codegen", "lc-spirv", "lc-dsl", "lc-runtime", "lc-shader-abi")
            add_cxxflags("/bigobj", {tools = "cl"})
        end)
    end
end
if has_config("lc_dx_backend") or has_config("lc_vk_backend") then
    test_proj("test_xir_feedback_gpu", "unit/runtime/test_xir_feedback_gpu.cpp", false, function()
        add_cxxflags("/bigobj", {tools = "cl"})
    end)
end
if has_config("lc_vk_backend") and
   has_config("lc_vk_backend_use_ast_llvm_spirv") then
    test_proj("test_spirv_llvm_facade", "unit/ext/test_spirv_llvm_facade.cpp", false, function()
        add_deps("lc-spirv-llvm", "spirv-tools")
    end)
end
-- Two fatal fail-closed probes (erf on dx and on the native vk SPIR-V route), each
-- in a child process and each needing a physical device: no CTest registration.
if has_config("lc_dx_backend") or has_config("lc_vk_backend") then
    test_proj("test_backend_fatal_rejections", "unit/runtime/test_backend_fatal_rejections.cpp", false, function()
        if has_config("lc_dx_backend") then
            add_defines("LUISA_TEST_HAS_DX=1")
        end
        if has_config("lc_vk_backend") then
            add_defines("LUISA_TEST_HAS_VK=1")
        end
    end)
end
if has_config("lc_vk_backend") then
    test_proj("test_spirv_motion_patch", "unit/ext/test_spirv_motion_patch.cpp", false, function()
        add_files("../backends/vk/spirv_motion_patch.cpp")
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_user_compute_codegen_route", "unit/ext/test_vk_user_compute_codegen_route.cpp", false, function()
        add_includedirs("../backends/vk")
    end)
    test_proj("test_vk_native_route_guard", "unit/runtime/test_vk_native_route_guard.cpp", false, function()
        if has_config('lc_vk_backend_use_xir_spirv') then
            add_defines("LUISA_TEST_VK_HAS_NATIVE_XIR_SPIRV=1")
        else
            add_defines("LUISA_TEST_VK_HAS_NATIVE_XIR_SPIRV=0")
        end
    end)
    test_proj("test_vk_sparse_residency_registry", "unit/ext/test_vk_sparse_residency_registry.cpp", false, function()
        add_includedirs("../backends/vk")
        add_files("../backends/vk/sparse_residency_registry.cpp")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_shader_binary_contract", "unit/ext/test_vk_shader_binary_contract.cpp", false, function()
        add_includedirs("../backends/vk")
        add_files("../backends/vk/shader_artifact_codec.cpp")
        add_deps("lc-volk")
        if has_config('lc_vk_backend_use_xir_spirv') then
            add_deps("lc-spirv")
            add_defines("LUISA_XIR_TO_SPIRV")
        elseif has_config('lc_vk_backend_use_ast_llvm_spirv') then
            add_deps("lc-spirv")
            add_defines("LUISA_AST_LLVM_TO_SPIRV")
        end
    end)
    test_proj("test_vk_saved_argument_contract", "unit/ext/test_vk_saved_argument_contract.cpp", false, function()
        add_includedirs("../backends/vk")
    end)
    test_proj("test_vk_indirect_dispatch", "unit/ext/test_vk_indirect_dispatch.cpp", false, function()
        add_includedirs("../backends/common")
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_resource_barrier_contract", "unit/ext/test_vk_resource_barrier_contract.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_extension_registry", "unit/ext/test_vk_extension_registry.cpp", false, function()
        add_includedirs("../backends/vk")
        add_files("../backends/vk/vk_extension_registry.cpp")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_ext_layouts", "unit/ext/test_vk_ext_layouts.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_ext_memory", "unit/ext/test_vk_ext_memory.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_ext_copy", "unit/ext/test_vk_ext_copy.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_ext_present", "unit/ext/test_vk_ext_present.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_ext_raster", "unit/ext/test_vk_ext_raster.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_ext_shader_caps", "unit/ext/test_vk_ext_shader_caps.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_opacity_micromap_plan", "unit/ext/test_opacity_micromap_plan.cpp")
test_proj("test_opacity_micromap", "unit/runtime/test_opacity_micromap.cpp")
test_proj("test_vk_ext_rt", "unit/ext/test_vk_ext_rt.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_ext_misc", "unit/ext/test_vk_ext_misc.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_result_contract", "unit/ext/test_vk_result_contract.cpp", false, function()
        add_includedirs("../backends/vk")
        add_files("../backends/vk/VulkanTools.cpp")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_cuda_interop_texture_plan", "unit/ext/test_vk_cuda_interop_texture_plan.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_android_plan", "unit/ext/test_vk_android_plan.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    -- P1.1: the structural Vulkan layout keys and the reference-counted
    -- interning table are device-independent, so the aliasing and
    -- reference-count contract is covered on the host: no Vulkan device and
    -- no shader generation are involved.
    test_proj("test_vk_layout_intern", "unit/ext/test_vk_layout_intern.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    -- P4: the replayable-recording admissibility policy is a pure function of
    -- command/argument facts, so the whole rejection matrix is covered on the host
    -- (no Vulkan device, no shader generation, no volk dependency).
    test_proj("test_vk_replay_plan", "unit/ext/test_vk_replay_plan.cpp", false, function()
        add_includedirs("../backends/vk")
    end)
    -- P1.2: the per-command-buffer bind-state tracker only compares Vulkan
    -- handles and never calls an entry point, so every transition rule (what may
    -- be skipped, what invalidates what) is covered on the host.
    test_proj("test_vk_bind_state", "unit/ext/test_vk_bind_state.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    -- P1.5: the configurable in-flight depth and its throttle fast path are pure
    -- integer planning (no Vulkan handle, no entry point), so the depth
    -- arithmetic - including the depth-2 compatibility envelope with the
    -- historical hard-coded rule - is covered on the host.
    test_proj("test_vk_in_flight_depth", "unit/ext/test_vk_in_flight_depth.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    test_proj("test_vk_sparse_runtime", "unit/runtime/test_vk_sparse_runtime.cpp", false, function()
        add_deps("lc-volk")
    end)
    -- P2.1: the legacy VkSubmitInfo -> VkSubmitInfo2 conversion (semaphore
    -- values, 64-bit stage masks, command-buffer order, pNext filtering) is a pure
    -- host function, so it is covered without a device and without calling a
    -- Vulkan entry point.
    test_proj("test_vk_queue_submit_plan", "unit/ext/test_vk_queue_submit_plan.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    -- P2.2: descriptor-update-template planning/packing plus the single update
    -- funnel, with recording stubs in volk's entry-point globals (no device).
    test_proj("test_vk_descriptor_update_template", "unit/ext/test_vk_descriptor_update_template.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    -- P2.3: the push-descriptor eligibility decision and its single recording
    -- funnel are device-independent (the entry point is a parameter), so both are
    -- covered on the host with a recording stub.
-- One of its tests is the counter contract of the submit profiler, which reads the
-- profiler's thread-local mirror; that single test is compiled only when the private
-- compile-time macro LUISA_VULKAN_PROFILE_SUBMIT is 1. Every functional test of this
-- target is unconditional, and no option/define is added for the macro here.
    test_proj("test_vk_push_descriptor", "unit/ext/test_vk_push_descriptor.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
    -- P6.1/P6.2: the core-limit mapping and the SM-count reporting contract are
    -- device-independent value logic (plain Vulkan aggregates, no entry point), so
    -- they are covered on the host - including the "unknown" answers and the 64-bit
    -- formatting this GPU cannot exercise because it has a value for every limit.
    test_proj("test_vk_device_capability", "unit/ext/test_vk_device_capability.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
-- P2.1: runtime coverage of the capability-adaptive submission. Needs a
-- physical Vulkan device; run it again with `--min-api 1.2` for the legacy
-- vkQueueSubmit branch. It asserts on the submit profiler's counters, so its body
-- is behind the same private compile-time macro as the profiler
-- (LUISA_VULKAN_PROFILE_SUBMIT, default 0) and a default build only reports that
-- requirement. That macro is deliberately not an xmake option/define: it is a
-- source/compiler opt-in, not a supported build configuration.
    test_proj("test_vk_queue_submit_runtime", "unit/runtime/test_vk_queue_submit_runtime.cpp", false, function()
        add_deps("lc-volk")
    end)
end
test_proj("test_normal_encoding", "unit/dsl/test_normal_encoding.cpp", true)

-- unit/ast
test_proj("test_ast", "unit/ast/test_ast.cpp")
test_proj("test_ast_basic", "unit/ast/test_ast_basic.cpp")
test_proj("test_ast_json_serde", "unit/ast/test_ast_json_serde.cpp")
test_proj("test_builtin_kernel", "unit/ast/test_builtin_kernel.cpp", false, function()
    add_includedirs("../runtime")
end)
test_proj("test_manual_ast", "unit/ast/test_manual_ast.cpp")
test_proj("test_cooperative_vector", "unit/ast/test_cooperative_vector.cpp")
test_proj("test_async_copy_ast", "unit/ast/test_async_copy_ast.cpp")
test_proj("test_bindless_write_usage", "unit/ast/test_bindless_write_usage.cpp")
if has_config("lc_enable_xir") then
    test_proj("test_builtin_call_propagation", "unit/ast/test_builtin_call_propagation.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
        add_deps("lc-coro")
    end)
end

-- unit/tile
test_proj("test_tile_layout", "unit/tile/test_tile_layout.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_ir", "unit/tile/test_tile_ir.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_collective_plan", "unit/tile/test_tile_collective_plan.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_cuda_collective_codegen", "unit/tile/test_tile_cuda_collective_codegen.cpp", false, function()
    add_files("../backends/cuda/tile/cuda_tile_codegen.cpp")
    add_files("../backends/cuda/tile/cuda_tile_partition_codegen.cpp")
    add_files("../backends/cuda/tile/cuda_tile_streaming_scan.cpp", "../backends/cuda/tile/cuda_tile_streaming_scan_codegen.cpp")
    add_includedirs("../backends/cuda/tile")
    add_deps("lc-tile")
end)
test_proj("test_tile_collective_partition", "unit/tile/test_tile_collective_partition.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_collective_prefix", "unit/tile/test_tile_collective_prefix.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_cuda_cub_scan_codegen", "unit/tile/test_tile_cuda_cub_scan_codegen.cpp", false, function()
    add_files("../backends/cuda/tile/cuda_tile_codegen.cpp", "../backends/cuda/tile/cuda_tile_cub_scan.cpp")
    add_includedirs("../backends/cuda/tile")
    add_deps("lc-tile")
end)
test_proj("test_tile_cuda_scan_cost", "unit/tile/test_tile_cuda_scan_cost.cpp", false, function()
    add_files("../backends/cuda/tile/cuda_tile_codegen.cpp", "../backends/cuda/tile/cuda_tile_cub_scan.cpp")
    add_includedirs("../backends/cuda/tile")
    add_deps("lc-tile")
end)
test_proj("test_tile_dsl", "unit/tile/test_tile_dsl.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_memory", "unit/tile/test_tile_memory.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_migrated", "unit/tile/test_tile_migrated.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_types", "unit/tile/test_tile_types.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("benchmark_tile_migrated", "benchmark/benchmark_tile_migrated.cpp", false, function()
    add_deps("lc-tile")
end)
-- A/B benchmark for the vk/dx command-reordering pass; run with
-- `xmake run benchmark_command_reorder vk` (or dx).
test_proj("benchmark_command_reorder", "benchmark/benchmark_command_reorder.cpp")
-- Transfer benchmark for direct storage: the ten upload patterns (large/small fragments,
-- ordered/unordered, disk/host -> GPU) that the archived pre-06 baselines cover, plus the
-- opt-in download workloads (`--direction download|both`) and the route/geometry metadata
-- CSV.  Run with `xmake run benchmark_dstorage <cuda|dx|vk>`; a default run writes the
-- historical 15-column CSV, e.g.
--   xmake run benchmark_dstorage dx --csv pre06_dx_upload.csv
--   xmake run benchmark_dstorage dx --direction both --machine LABEL --driver LABEL
--       --filesystem LABEL --route-label LABEL --csv dstorage_dl.csv
-- No GPU is required to *build* it, but every case needs one to run, so it stays out of CTest.
test_proj("benchmark_dstorage", "benchmark/benchmark_dstorage.cpp")
    local native_raster = has_config("lc_enable_xir") and (has_config("lc_dx_backend") or
        (has_config("lc_vk_backend") and has_config("lc_vk_backend_use_xir_spirv")))
    if native_raster then
        test_proj("benchmark_native_xir_raster", "benchmark/benchmark_native_xir_raster.cpp")
    end
-- Host-side counterpart measuring pure submission cost (GPU-idle kernels);
-- run with `xmake run benchmark_command_reorder_host vk` (or dx).
-- Plan P2.2: the host submission benchmark takes `--descriptor-update-template`
-- to A/B the descriptor-update paths, which makes it include
-- VulkanDeviceConfigExt - so it needs the vendored Vulkan headers from Volk.
-- Its descriptor-path A/B switches and the restore-cost report are behind the
-- backend's private compile-time macro LUISA_VULKAN_PROFILE_SUBMIT (default 0), so a
-- normal build gets the plain host submission benchmark. That macro is intentionally
-- not an xmake option/define: it is a private source/compiler opt-in for a
-- throw-away measurement build, not a supported build configuration.
  test_proj("benchmark_command_reorder_host", "benchmark/benchmark_command_reorder_host.cpp", false, function()
      if has_volk then
          add_deps("lc-volk")
      end
  end)
  -- Host/device synchronization benchmark: handoff, back-to-back submit and
  -- long-kernel waits, reported as wall time plus process CPU time so the
  -- timeline-semaphore spin budgets (LUISA_VK_WAIT_SPIN_US,
  -- LUISA_VK_SYNC_SPIN_US, LUISA_VK_RETIRE_SPIN_US) can be A/B measured.
  -- Run with `xmake run benchmark_sync_wait vk [mode] [iters] [rounds] [inner]`.
  test_proj("benchmark_sync_wait", "benchmark/benchmark_sync_wait.cpp")

-- Plan P5.1: cold/warm create benchmark for ordered parallel shader compilation;
-- run with `xmake run benchmark_vk_shader_compile vk --workers 4 --warm`.
-- The whole benchmark is gated by the same private compile-time macro
-- (LUISA_VULKAN_PROFILE_SUBMIT, default 0): without it the binary only reports that
-- it needs the macro. Omitting it from the build system is intentional - it is a
-- source/compiler opt-in of whoever measures, not a supported build configuration,
-- which is why there is no option/define for it here.
test_proj("benchmark_vk_shader_compile", "benchmark/benchmark_vk_shader_compile.cpp")
-- Fallback for the SPIR-V pass suite: when `lc-spirv` is unavailable (neither
-- offline SPIR-V codegen nor a Vulkan SPIR-V route is enabled), this
-- registration keeps the target buildable everywhere. The suite's static SPIR-V
-- census is then compiled out (no LUISA_BENCHMARK_HAS_SPIRV_CODEGEN) and only
-- the GPU benchmarks and the correctness oracles run; the `lc-spirv`
-- registration above is the full build.
-- Run with `xmake run benchmark_spirv_opt_passes vk --samples 30 --batch 20`.
if not has_spirv_codegen then
    test_proj("benchmark_spirv_opt_passes", "benchmark/benchmark_spirv_opt_passes.cpp", false, function()
        add_deps("lc-yyjson")
    end)
end
test_proj("test_bindless_buffer_benchmark", "unit/ext/test_bindless_buffer_benchmark.cpp", false, function()
    add_deps("lc-yyjson")
end)
-- Paired GPU benchmark + static SPIR-V / DXIL IR telemetry suite for Bindless
-- Buffer code generation; run with `xmake run benchmark_bindless_buffer_codegen <dx|vk>`.
test_proj("benchmark_bindless_buffer_codegen", "benchmark/benchmark_bindless_buffer_codegen.cpp", false, function()
    add_deps("lc-yyjson")
    if has_config("lc_enable_xir") then
        add_deps("lc-shader-abi")
        add_defines("LUISA_BENCHMARK_HAS_SHADER_ABI=1")
    end
    if has_spirv_codegen then
        add_deps("lc-spirv")
        add_defines("LUISA_BENCHMARK_HAS_SPIRV_CODEGEN=1")
    end
    if has_config("lc_enable_dxil_builder") and has_config("lc_enable_xir") then
        add_deps("lc-dxil-codegen", "lc-dxil-builder")
        add_defines("LUISA_BENCHMARK_HAS_DXIL_CODEGEN=1")
    end
    add_cxxflags("/bigobj", {tools = "cl"})
end)
-- `benchmark_procedural_ray_query <dx|cuda|vk> [--rounds N] [--width W] [--height H]
  --  [--workload zoo|many|shadow|bounce]` reports ms and Mray/s per workload.
  test_proj("benchmark_procedural_ray_query", "benchmark/benchmark_procedural_ray_query.cpp")
  -- Plan P5.1: ordered batch compilation of compute shaders through
-- VulkanShaderCompileExt (run with `xmake run test_vk_shader_compile_pool vk`).
test_proj("test_vk_shader_compile_pool", "unit/runtime/test_vk_shader_compile_pool.cpp")

    -- Reference-count block recycle bins (lock-free CAS pool vs spin_mutex pool);
    -- host only. Run with `xmake run benchmark_refcount_pool [threads...]`.
    test_proj("benchmark_refcount_pool", "benchmark/benchmark_refcount_pool.cpp")
    -- Platform-optimized BinaryFileStream reads vs stdio baseline (huge/fragmented/
    -- ordered/unordered/concurrent); host only. Run with `--help` for options.
    test_proj("benchmark_binary_file_stream", "benchmark/benchmark_binary_file_stream.cpp")
    -- Verification benchmark for the lc_optimize SKILL.md Part II claims
    -- (roofline, vectorization, cp.async pipelining, launch overhead); run with
    -- `xmake run benchmark_part2_verify <backend> [--csv out.csv]`.
    test_proj("benchmark_part2_verify", "benchmark/benchmark_part2_verify.cpp")
-- Common paired A/B optimization benchmark harness + self-tests:
-- `xmake run benchmark_ab_harness <backend> [--case all] [--json out.json]`.
test_proj("benchmark_ab_harness", "benchmark/benchmark_ab_harness.cpp")
-- Document-sourced optimization verification suite (11 paired A/B cases; see
-- .agents/skills/lc_optimize/doc_optimization_ab_reference.md); run with
-- `xmake run benchmark_doc_optimizations <backend> [--case NAME] [--json out.json]`.
test_proj("benchmark_doc_optimizations", {
    "benchmark/benchmark_doc_optimizations.cpp",
    "benchmark/doc_opt_memory.cpp",
    "benchmark/doc_opt_compute.cpp",
    "benchmark/doc_opt_control.cpp",
})
-- Subgroup Tier 1 / Tier 2 + EXPECT paired A/B suite (all 33 subgroup/warp
-- CallOps + EXPECT appended after line 733 of include/luisa/ast/op.h; see
-- .agents/skills/lc_optimize/subgroup_expect_ab_reference.md); run with
-- `xmake run -w . benchmark_subgroup_expect <backend> [--case NAME] [--quick]
-- [--json out.json] [--vk-expect-assume=0|1]`.
test_proj("benchmark_subgroup_expect", {
    "benchmark/benchmark_subgroup_expect.cpp",
    "benchmark/subgroup_expect_tier1.cpp",
    "benchmark/subgroup_expect_tier2.cpp",
    "benchmark/subgroup_expect_hint.cpp",
}, false, function()
    if has_volk then
        add_deps("lc-volk")
        add_defines("LUISA_BENCHMARK_HAS_VK_CONFIG_EXT=1")
    end
end)
-- cuda-backend dispatch vs. CUDA kernels launched through the Vulkan runtime
-- (VK_NV_cuda_kernel_launch) with the reorder pass on/off; run with
-- `xmake run benchmark_cuda_vs_vk_cuda_reorder vk`. It needs both the vk and the
-- cuda backend plus the vk-side CUDA interop, so it is only built when the
-- matching options are on.
if has_config("lc_vk_cuda_interop") and has_config("lc_cuda_backend") and has_config("lc_vk_backend") then
 test_proj("benchmark_cuda_vs_vk_cuda_reorder", "benchmark/benchmark_cuda_vs_vk_cuda_reorder.cpp")
end
-- Backend selection is explicit at runtime. xmake does not build the SIMD or
-- Metal4 plugins yet; no dependency on their CMake-only target names is added.
test_proj("test_tile_xir_ranking", "unit/tile/bridge/test_xir_ranking.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("benchmark_tile_xir", "benchmark/benchmark_tile_xir.cpp", false, function()
    add_deps("lc-tile")
end)
-- TileIR -> XIR -> AST -> create_shader fallback on DX/VK; run with
-- `xmake run test_tile_xir_runtime_gpu dx` (or vk).
test_proj("test_tile_xir", "unit/tile/bridge/test_xir.cpp", false, function()
    add_deps("lc-tile")
end)
test_proj("test_tile_xir_runtime_gpu", "unit/tile/bridge/test_xir_runtime_gpu.cpp", false, function()
    add_deps("lc-tile")
end)
-- GEMM benchmark through the same XIR->AST fallback on GPU backends; run with
-- `xmake run benchmark_tile_xir_gpu -- dx 1024 1024 1024 16 16 128`.
test_proj("benchmark_tile_xir_gpu", "benchmark/benchmark_tile_xir_gpu.cpp", false, function()
 add_deps("lc-tile")
end)
-- Native Tile HLSL on DX/VK versus explicit CUDA native/TIRx/DSL GEMM routes.
-- Example: xmake run benchmark_tile_hlsl_comparison dx 512 512 64 32 32 7 50 200 native
-- CUDA on toolchains without native Tile IR can use the explicit dsl baseline.
-- The whole comparison is native Tile HLSL on DX/VK, so it has no meaning in a
-- strict XIR build (and `lc-hlsl-codegen` does not even exist there).
if not has_config("lc_enable_xir") then
    test_proj("benchmark_tile_hlsl_comparison", "benchmark/benchmark_tile_hlsl_comparison.cpp", false, function()
     add_deps("lc-tile")
    end)
end
test_proj("benchmark_tile_workloads", "benchmark/benchmark_tile_workloads.cpp", false, function()
    add_deps("lc-tile")
    -- CUDA timing needs the CMake driver-linked build; otherwise CUDA
    -- measurement reports unsupported. SIMD retains host-wall timing.
end)
test_proj("test_tile_primitives", "unit/tile/test_tile_primitives.cpp", false, function()
    add_deps("lc-tile")
end)
for _, standard in ipairs({20, 23}) do
    test_proj("test_tile_values_cpp" .. standard, "unit/tile/test_tile_values.cpp", false, function()
        add_deps("lc-tile")
        add_includedirs("../../docs/source/tile")
        -- Keep the C++23 compatibility target opt-in on older toolchains.
        if standard == 23 then
            set_default(false)
        end
    end, nil, "cxx" .. standard)
end
if has_config("lc_metal_backend") and is_plat("macosx") then
    test_proj("test_tile_native_codegen", "unit/tile/test_tile_native_codegen.cpp", false, function()
        add_deps("lc-tile")
        add_files("../backends/metal/tile/metal_tile_codegen.cpp")
        add_includedirs("../backends/metal/tile")
    end)
    test_proj("test_tile_native_runtime", "unit/tile/test_tile_native_runtime.cpp", false, function()
        add_deps("lc-tile")
    end)
    test_proj("benchmark_tile_native", "benchmark/benchmark_tile_native.cpp", false, function()
        add_deps("lc-tile")
    end)
end
if has_config("lc_dx_backend") or has_config("lc_vk_backend") then
-- The HLSL Tile codegen is a compatibility-route translation unit.
if not has_config("lc_enable_xir") and
   (has_config("lc_dx_backend") or has_config("lc_vk_backend")) then
        test_proj("test_tile_native_codegen_hlsl", "unit/tile/test_tile_native_codegen.cpp", false, function()
            add_deps("lc-tile")
            add_files("../backends/common/hlsl/tile_codegen.cpp")
            add_includedirs("../backends/common/hlsl")
            add_defines("LUISA_TILE_TEST_HLSL=1")
        end)
end
end
if has_config("lc_dx_backend") or
        (has_config("lc_vk_backend") and has_config("lc_vk_backend_enable_dxc_compatibility")) then
    -- Native HLSL Tile runtime; select DX or VK explicitly at run time.
    test_proj("test_tile_native_runtime_hlsl", "unit/tile/test_tile_native_runtime.cpp", false, function()
        add_deps("lc-tile")
    end)
end

-- unit/dsl
test_proj("test_binding_group", "unit/dsl/test_binding_group.cpp")
test_proj("test_binding_group_template", "unit/dsl/test_binding_group_template.cpp")
test_proj("test_callable", "unit/dsl/test_callable.cpp")
test_proj("test_constant", "unit/dsl/test_constant.cpp")
test_proj("test_dsl", "unit/dsl/test_dsl.cpp")
test_proj("test_dsl_sugar", "unit/dsl/test_dsl_sugar.cpp")
test_proj("test_async_copy", "unit/dsl/test_async_copy.cpp")
test_proj("test_async_copy_cuda", "unit/runtime/test_async_copy_cuda.cpp")
test_proj("test_cluster_launch_control", "unit/runtime/test_cluster_launch_control.cpp")
test_proj("test_mbarrier_fence", "unit/runtime/test_mbarrier_fence.cpp")
test_proj("test_dsl_multithread", "unit/dsl/test_dsl_multithread.cpp")
test_proj("test_soa", "unit/dsl/test_soa.cpp")
test_proj("test_soa_subview", "unit/dsl/test_soa_subview.cpp")
test_proj("test_soa_simple", "unit/dsl/test_soa_simple.cpp")
test_proj("test_device_math", "unit/dsl/test_device_math.cpp")
test_proj("test_nested_callable", "unit/dsl/test_nested_callable.cpp")
test_proj("test_calc", "unit/dsl/test_calc.cpp")
test_proj("test_dsl_matrix", "unit/dsl/test_matrix.cpp")
test_proj("test_var", "unit/dsl/test_var.cpp")
test_proj("test_8bit", "unit/dsl/test_8bit.cpp")
test_proj("test_polymorphic", "unit/dsl/test_polymorphic.cpp")
test_proj("test_dsl_autodiff", "unit/dsl/test_autodiff.cpp")

-- unit/runtime
test_proj("test_accel_build_modes", "unit/runtime/test_accel_build_modes.cpp")
-- Archive export/import of a bottom-level acceleration structure through
-- `AccelArchiveExt` (the process re-spawns itself in export/import mode per
-- backend), so the archive content checksum kernel is exercised on the device.
test_proj("test_accel_archive", "integration/runtime/test_accel_archive.cpp")
  test_proj("test_accel_blas_lifetime", "unit/runtime/test_accel_blas_lifetime.cpp")
  test_proj("test_accel_tlas_instances", "unit/runtime/test_accel_tlas_instances.cpp")
  test_proj("test_accel_visibility", "unit/runtime/test_accel_visibility.cpp")
test_proj("test_atomic", "unit/runtime/test_atomic.cpp")
test_proj("test_counted_local_array", "unit/runtime/test_counted_local_array.cpp")
test_proj("test_atomic_float64", "unit/runtime/test_atomic_float64.cpp")
test_proj("test_atomic_queue", "unit/runtime/test_atomic_queue.cpp")
test_proj("test_byte_buffer", "unit/runtime/test_byte_buffer.cpp")
test_proj("test_context", "unit/runtime/test_context.cpp")
test_proj("test_copy", "unit/runtime/test_copy.cpp")
test_proj("test_cpu_callable", "unit/runtime/test_cpu_callable.cpp")
test_proj("test_hip_packed_pointer_effects", "unit/runtime/test_hip_packed_pointer_effects.cpp")
test_proj("test_decoupled_look_back", "unit/runtime/test_decoupled_look_back.cpp")
test_proj("test_complex_kernel", "unit/runtime/test_complex_kernel.cpp")
test_proj("test_bindless_mip", "unit/runtime/test_bindless_mip.cpp")
test_proj("test_direct_texture_sampling", "unit/runtime/test_direct_texture_sampling.cpp")
test_proj("test_metal_codegen_regressions", "unit/runtime/test_metal_codegen_regressions.cpp")
test_proj("test_mipmap", "unit/runtime/test_mipmap.cpp")
test_proj("test_motion_instance_keyframes", "unit/runtime/test_motion_instance_keyframes.cpp")
test_proj("test_multi_dispatch", "unit/runtime/test_multi_dispatch.cpp")
test_proj("test_pinned_mem", "unit/runtime/test_pinned_mem.cpp")
test_proj("test_printer", "unit/runtime/test_printer.cpp")
test_proj("test_printer_custom_callback", "unit/runtime/test_printer_custom_callback.cpp")
test_proj("test_sampler", "unit/runtime/test_sampler.cpp")
test_proj("test_shared_memory", "unit/runtime/test_shared_memory.cpp")
test_proj("test_softmax", "unit/runtime/test_softmax.cpp")
test_proj("test_texture_compress", "unit/runtime/test_texture_compress.cpp")
test_proj("test_pbrt_curve_parser", "unit/runtime/test_pbrt_curve_parser.cpp")
test_proj("test_texture_io", "unit/runtime/test_texture_io.cpp")
test_proj("test_batch_texture_copy", "unit/runtime/test_batch_texture_copy.cpp")
test_proj("test_timeline_event", "unit/runtime/test_timeline_event.cpp")
test_proj("test_warp", "unit/runtime/test_warp.cpp")
test_proj("test_warp_prefix_scan", "unit/runtime/test_warp_prefix_scan.cpp")
test_proj("test_warp_sparse_collectives", "unit/runtime/test_warp_sparse_collectives.cpp")
test_proj("test_subgroup_tier12", "unit/runtime/test_subgroup_tier12.cpp")
test_proj("test_raster_subgroup", "unit/runtime/test_raster_subgroup.cpp")
test_proj("test_hip_wave_size", "unit/runtime/test_hip_wave_size.cpp")
test_proj("test_mha_warp_reduction", "unit/runtime/test_mha_warp_reduction.cpp")
test_proj("test_ray_query_world_ray", "unit/runtime/test_ray_query_world_ray.cpp")
test_proj("test_opacity_micromap_header", "unit/runtime/test_opacity_micromap_header.cpp")
-- Host-only accel-archive codec/envelope test: needs the CUDA accel-archive
-- codec header and, when the pinned OptiX headers are checked out, the same
-- size/alignment asserts as the CMake target (src/tests/CMakeLists.txt).
test_proj("test_accel_archive_envelope", "unit/runtime/test_accel_archive_envelope.cpp", false, function()
    add_includedirs("../backends/cuda/extensions")
    if os.isfile(path.join(os.projectdir(), "src/ext/optix/include/optix_types.h")) then
        add_sysincludedirs("../ext/optix/include")
        add_defines("LUISA_TEST_HAS_PINNED_OPTIX_HEADERS=1")
    else
        add_defines("LUISA_TEST_HAS_PINNED_OPTIX_HEADERS=0")
    end
end)
test_proj("test_buffer_io", "unit/runtime/test_buffer_io.cpp")
test_proj("test_host_transfer_ordering", "unit/runtime/test_host_transfer_ordering.cpp")
test_proj("test_buffer", "unit/runtime/test_buffer.cpp")
test_proj("test_batch_readback", "unit/runtime/test_batch_readback.cpp")
test_proj("test_resource_ref_count", "unit/runtime/test_resource_ref_count.cpp")
if has_config("lc_fallback_backend") then
    test_proj("test_fallback_shader_cache", "unit/runtime/test_fallback_shader_cache.cpp")
    test_proj("test_fallback_coro_allocation", "unit/runtime/test_fallback_coro_allocation.cpp")
end
test_proj("test_out_of_range", "unit/runtime/test_out_of_range.cpp")
test_proj("test_buffer_view", "unit/runtime/test_buffer_view.cpp")
test_proj("test_device_test", "unit/runtime/test_device.cpp")
test_proj("test_external_buffer", "unit/runtime/test_external_buffer.cpp")
    test_proj("test_gemm", "unit/runtime/test_gemm.cpp")
    test_proj("test_block_size_bench", "unit/runtime/test_block_size_bench.cpp")
test_proj("benchmark_simd_gemm", "unit/simd/benchmark_simd_gemm.cpp")
test_proj("test_hip_codegen_arithmetic", "unit/runtime/test_hip_codegen_arithmetic.cpp")
test_proj("test_hip_fmod", "unit/runtime/test_hip_fmod.cpp")
test_proj("test_switch_case_group", "unit/dsl/test_switch_case_group.cpp")
-- Host GUI coverage of the native window event pump (no swapchain involved).
test_proj("test_native_window_events", "unit/runtime/test_native_window_events.cpp", true)
if has_config("lc_enable_xir") then
    -- Host-only coroutine DSL coverage still links lc-coro, which requires XIR.
    test_proj("test_minimal_coro", "unit/dsl/test_minimal_coro.cpp", false, function()
        add_deps("lc-coro")
    end)
    test_proj("test_switch_case_group_runtime", "unit/runtime/test_switch_case_group_runtime.cpp", false, function()
        add_deps("lc-coro")
        add_cxxflags("/bigobj", {tools = "cl"})
    end)
end
test_proj("test_xir_restructure_shared_switch", "unit/xir/test_xir_restructure_shared_switch.cpp")
test_proj("test_hip_curve_ray_query", "unit/runtime/test_hip_curve_ray_query.cpp")
test_proj("test_hip_motion_instance_matrix", "unit/runtime/test_hip_motion_instance_matrix.cpp")
test_proj("test_hip_motion_instance_device_ops", "unit/runtime/test_hip_motion_instance_device_ops.cpp")
test_proj("test_hip_motion_instance_srt", "unit/runtime/test_hip_motion_instance_srt.cpp")
test_proj("test_hip_motion_mesh", "unit/runtime/test_hip_motion_mesh.cpp")
test_proj("test_hip_motion_ray_query", "unit/runtime/test_hip_motion_ray_query.cpp")
test_proj("test_hip_static_motion_instance", "unit/runtime/test_hip_static_motion_instance.cpp")
test_proj("test_hip_motion_workgroup_rows", "unit/runtime/test_hip_motion_workgroup_rows.cpp")
test_proj("test_hip_ray_query_pipeline", "unit/runtime/test_hip_ray_query_pipeline.cpp")
test_proj("test_hip_signed_texture_io", "unit/runtime/test_hip_signed_texture_io.cpp")
test_proj("test_shared_mem", "unit/runtime/test_shared_mem.cpp")
test_proj("test_dsl_slp_vectorization", "unit/runtime/test_dsl_slp_vectorization.cpp")
test_proj("test_dsl_fuse_buffer_reads", "unit/runtime/test_dsl_fuse_buffer_reads.cpp")
test_proj("test_dsl_indvar_strength_reduce", "unit/runtime/test_dsl_indvar_strength_reduce.cpp")
test_proj("test_dsl_xir_optimize_vk", "unit/runtime/test_dsl_xir_optimize_vk.cpp")

-- unit/coro
test_proj("test_coro_scheduler_base", "unit/coro/test_coro_scheduler_base.cpp")
test_proj("test_coro_multisplit", "unit/coro/test_coro_multisplit.cpp")
test_proj("test_coro_compaction", "unit/coro/test_coro_compaction.cpp")
test_proj("test_coro_radix_sort", "unit/coro/test_coro_radix_sort.cpp")

-- unit/xir
if has_config("lc_enable_xir") then
    local function coro_xir_test_proj(name, source, needs_bigobj)
        test_proj(name, source, false, function()
            add_defines("LUISA_ENABLE_XIR")
            add_deps("lc-coro")
            if needs_bigobj then
                add_cxxflags("/bigobj", {tools = "cl"})
            end
        end)
    end
    test_proj("test_ast_xir_cache", "unit/xir/test_ast_xir_cache.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
        add_includedirs("../backends/common")
    end)
    test_proj("test_xir_cache_clone", "unit/xir/test_xir_cache_clone.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
        add_includedirs("../xir/translators")
        add_files("../xir/translators/ast_xir_cache_clone.cpp")
    end)
    coro_xir_test_proj("test_coro_xir_cache", "unit/coro/test_coro_xir_cache.cpp", true)
    test_proj("test_ast_to_xir", "unit/xir/test_ast_to_xir.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
test_proj("test_xir_passes", "unit/xir/test_xir_passes.cpp", false, function()
    add_includedirs("../backends/common")
    add_defines("LUISA_ENABLE_XIR")
end)
test_proj("test_assume_simplify", "unit/xir/test_assume_simplify.cpp", false, function()
    add_defines("LUISA_ENABLE_XIR")
end)
test_proj("test_cvp", "unit/xir/test_cvp.cpp", false, function()
    add_defines("LUISA_ENABLE_XIR")
end)
test_proj("test_constraint_elimination", "unit/xir/test_constraint_elimination.cpp", false, function()
    add_defines("LUISA_ENABLE_XIR")
end)
    test_proj("test_ipo_passes", "unit/xir/test_ipo_passes.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_inst_combine", "unit/xir/test_inst_combine.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_vector_combine", "unit/xir/test_vector_combine.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_bdce", "unit/xir/test_bdce.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_resource_origin", "unit/xir/test_xir_resource_origin.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_ast_callable_swizzle", "unit/xir/test_ast_callable_swizzle.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_ast_soa_bool_pack", "unit/xir/test_ast_soa_bool_pack.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_aggregate_field_bitmask", "unit/xir/test_xir_aggregate_field_bitmask.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_alias_analysis", "unit/xir/test_xir_pass_alias_analysis.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_memory_ssa", "unit/xir/test_memory_ssa.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_memory_opts", "unit/xir/test_memory_opts.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_core_analyses", "unit/xir/test_xir_pass_core_analyses.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_uniformity_analysis", "unit/xir/test_uniformity_analysis.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_pointer_usage", "unit/xir/test_xir_pass_pointer_usage.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_scalar_evolution", "unit/xir/test_xir_pass_scalar_evolution.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_loop_canonicalization", "unit/xir/test_loop_canonicalization.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_loop_unroll", "unit/xir/test_loop_unroll.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_advanced_loops", "unit/xir/test_advanced_loops.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_loop_strength_reduce", "unit/xir/test_loop_strength_reduce.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_unused_callable_removal", "unit/xir/test_xir_pass_unused_callable_removal.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_post_dom_tree", "unit/xir/test_xir_pass_post_dom_tree.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_autodiff_cfg", "unit/xir/test_xir_pass_autodiff_cfg.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    -- The autodiff rejections are fatal, so this suite re-executes itself with a
    -- child marker and scrapes the diagnostic; it needs no device at all.
    test_proj("test_xir_autodiff_rejections", "unit/xir/test_xir_autodiff_rejections.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_licm", "unit/xir/test_xir_pass_licm.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_indvar_simplify", "unit/xir/test_xir_pass_indvar_simplify.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_loop_deletion", "unit/xir/test_xir_pass_loop_deletion.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_hoist_constant_array", "unit/xir/test_xir_pass_hoist_constant_array.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_loop_rotation", "unit/xir/test_xir_pass_loop_rotation.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_loop_fusion", "unit/xir/test_xir_pass_loop_fusion.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_loop_vectorization", "unit/xir/test_xir_pass_loop_vectorization.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_sccp", "unit/xir/test_xir_pass_sccp.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_slp_vectorization", "unit/xir/test_xir_pass_slp_vectorization.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir2ast_translators", "unit/xir/test_xir2ast_translators.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_restructure_cfg_semantics", "unit/xir/test_xir_pass_restructure_cfg_semantics.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_restructure_cfg", "unit/xir/test_xir_pass_restructure_cfg.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_restructure_cfg_loop_scopes", "unit/xir/test_xir_pass_restructure_cfg_loop_scopes.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_restructure_cfg_owned_blocks", "unit/xir/test_xir_pass_restructure_cfg_owned_blocks.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_module", "unit/xir/test_xir_module.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_builder", "unit/xir/test_xir_builder.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_verifier", "unit/xir/test_xir_verifier.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_translators", "unit/xir/test_xir_translators.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
        -- the translator test exercises Coroutine/$suspend translation
        add_deps("lc-coro")
    end)
    test_proj("test_xir_interchange", "unit/xir/test_xir_interchange.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_lower_break_continue", "unit/xir/test_xir_pass_lower_break_continue.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_destructure_cfg", "unit/xir/test_xir_pass_destructure_cfg.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_simplify_cfg", "unit/xir/test_xir_pass_simplify_cfg.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_break_critical_edges", "unit/xir/test_break_critical_edges.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_adce", "unit/xir/test_adce.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_jump_threading", "unit/xir/test_jump_threading.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_early_cse", "unit/xir/test_xir_pass_early_cse.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_lower_ray_query_to_pipeline", "unit/xir/test_xir_pass_lower_ray_query_to_pipeline.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_reconstruct_ray_query_loop", "unit/xir/test_xir_pass_reconstruct_ray_query_loop.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
      test_proj("test_xir_pass_fuse_consecutive_buffer_reads", "unit/xir/test_xir_pass_fuse_consecutive_buffer_reads.cpp", false, function()
          add_defines("LUISA_ENABLE_XIR")
      end)
      test_proj("test_xir_integer_alignment", "unit/xir/test_xir_integer_alignment.cpp", false, function()
          add_defines("LUISA_ENABLE_XIR")
      end)
      test_proj("test_load_store_vectorizer", "unit/xir/test_load_store_vectorizer.cpp", false, function()
          add_defines("LUISA_ENABLE_XIR")
      end)
    test_proj("test_xir_pass_convergence_region", "unit/xir/test_xir_pass_convergence_region.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_early_return_elimination", "unit/xir/test_xir_pass_early_return_elimination.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_pipeline", "unit/xir/test_xir_pass_pipeline.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_wave_atomic_optimizer", "unit/xir/test_wave_atomic_optimizer.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_speculative_execution", "unit/xir/test_speculative_execution.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_mutation_safety", "unit/xir/test_xir_pass_mutation_safety.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_address_strength_reduction", "unit/xir/test_address_strength_reduction.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
    test_proj("test_xir_pass_remediation", "unit/xir/test_xir_pass_remediation.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)

    coro_xir_test_proj("test_coro_graph", "unit/coro/test_coro_graph.cpp")
    coro_xir_test_proj("test_coro_state_machine", "unit/coro/test_coro_state_machine.cpp")
    coro_xir_test_proj("test_coro_persistent", "unit/coro/test_coro_persistent.cpp")
    coro_xir_test_proj("test_coro_persistent_opt", "unit/coro/test_coro_persistent_opt.cpp")
    coro_xir_test_proj("test_coro_persistent_integration", "unit/coro/test_coro_persistent_integration.cpp")
    coro_xir_test_proj("test_coro_soa_layout", "unit/coro/test_coro_soa_layout.cpp", true)
    coro_xir_test_proj("test_coro_wavefront", "unit/coro/test_coro_wavefront.cpp", true)
    coro_xir_test_proj("test_coro_all_schedulers", "unit/coro/test_coro_all_schedulers.cpp", true)
    coro_xir_test_proj("test_coro_packed_word", "unit/coro/test_coro_packed_word.cpp", true)
    coro_xir_test_proj("test_coro_wavefront_integration", "unit/coro/test_coro_wavefront_integration.cpp", true)
    coro_xir_test_proj("test_coro_callable_rendering", "integration/runtime/test_coro_callable_rendering.cpp", true)
    coro_xir_test_proj("test_coro_shared_callable", "unit/coro/test_coro_shared_callable.cpp", true)
    coro_xir_test_proj("test_coro_pipeline_1suspend", "unit/coro/test_coro_pipeline_1suspend.cpp")
    coro_xir_test_proj("test_coro_pipeline_3suspend", "unit/coro/test_coro_pipeline_3suspend.cpp")
    coro_xir_test_proj("test_xir_coro_cfg_distill", "unit/xir/test_coro_cfg_distill.cpp")
    coro_xir_test_proj("test_xir_coro_cfg_dataflow", "unit/xir/test_coro_cfg_dataflow.cpp")
    coro_xir_test_proj("test_xir_pass_coro_alloca_scope", "unit/xir/test_xir_pass_coro_alloca_scope.cpp")
    coro_xir_test_proj("test_xir_pass_coro_discriminated_prefix", "unit/xir/test_xir_pass_coro_discriminated_prefix.cpp")
    coro_xir_test_proj("test_xir_coro_materialize", "unit/xir/test_coro_materialize.cpp")
    coro_xir_test_proj("test_coro_dead_field", "unit/xir/test_coro_dead_field.cpp")
    coro_xir_test_proj("test_coro_frame_size", "unit/xir/test_coro_frame_size.cpp")
    coro_xir_test_proj("test_xir_coro_reg2mem", "unit/xir/test_coro_reg2mem.cpp")
    coro_xir_test_proj("test_xir_coro_split", "unit/xir/test_coro_split.cpp")
    coro_xir_test_proj("test_coro_restructure_validation", "unit/xir/test_coro_restructure_validation.cpp")
    coro_xir_test_proj("test_xir_coro_xir2ast", "unit/xir/test_coro_xir2ast.cpp")
    coro_xir_test_proj("test_xir_coro_pipeline", "unit/xir/test_coro_pipeline.cpp")
    coro_xir_test_proj("test_coro_frame_desc", "unit/dsl/test_coro_frame_desc.cpp")
    coro_xir_test_proj("test_coro_frame_runtime", "unit/dsl/test_coro_frame_runtime.cpp")
    coro_xir_test_proj("test_coro_compile_trigger", "unit/dsl/test_coro_compile_trigger.cpp")
    coro_xir_test_proj("test_coro_func", "unit/dsl/test_coro_func.cpp")
    coro_xir_test_proj("test_coro_suspend", "unit/dsl/test_coro_suspend.cpp")
    coro_xir_test_proj("test_coro_replayable_merge_branch", "unit/coro/test_coro_replayable_merge_branch.cpp", true)
    test_proj("test_coro_spawn_lowering", "unit/coro/test_coro_spawn_lowering.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
        add_deps("lc-coro")
        add_includedirs("../coro")
        add_files("unit/coro/test_coro_spawn_desugar.cpp",
                  "unit/coro/test_coro_await_lvalues.cpp",
                  "unit/coro/test_coro_await_projections.cpp",
                  "unit/coro/test_coro_join_pressure.cpp",
                  "../coro/coro_spawn_analysis.cpp")
        add_cxxflags("/bigobj", {tools = "cl"})
    end)
    coro_xir_test_proj("test_coro_fused_scheduler", "unit/coro/test_coro_fused_scheduler.cpp", true)
end

-- integration/runtime
test_proj("test_metal4_switch_lookup", "integration/runtime/test_metal4_switch_lookup.cpp")
test_proj("test_aot", "integration/runtime/test_aot.cpp", true)
test_proj("test_device_debugger", "integration/runtime/test_device_debugger.cpp")
test_proj("test_function_debugger", "integration/runtime/test_function_debugger.cpp")
  test_proj("test_dstorage_decompression", "integration/runtime/test_dstorage_decompression.cpp", true)
  test_proj("test_dstorage", "integration/runtime/test_dstorage.cpp")
  test_proj("test_dstorage_download", "integration/runtime/test_dstorage_download.cpp")
test_proj("test_procedural_callable", "integration/runtime/test_procedural_callable.cpp")
  test_proj("test_procedural_sampling", "integration/runtime/test_procedural_sampling.cpp")
test_proj("test_rtx", "integration/runtime/test_rtx.cpp", false, function()
    -- `--fallback-rtx` forces the software BVH through the backend's
    -- DeviceConfigExt; the defines gate the matching config-ext includes.
    if has_config("lc_cuda_backend") then
        add_defines("LUISA_TEST_RTX_HAS_CUDA=1")
    end
    if has_config("lc_dx_backend") then
        add_defines("LUISA_TEST_RTX_HAS_DX=1")
        add_syslinks("dxgi", "d3d12")
    end
    if has_config("lc_vk_backend") then
        add_defines("LUISA_TEST_RTX_HAS_VK=1")
        add_deps("lc-volk")
    end
end)
-- Cluster (mega-geometry) availability is answered by Device::query on vk or dx.
-- DirectX configuration requests RaytracingPreview and optional WARP; unsupported devices skip.
test_proj("test_rtx_cluster", "integration/runtime/test_rtx_cluster.cpp", false, function()
    if is_plat("windows") then
        add_syslinks("D3D12", "dxgi")
    end
end)
if has_config("lc_dx_backend") then
-- The converter is native, but the test resolves its built-in payload through
-- `lc::hlsl::CodegenUtility::ReadInternalHLSLFile`, so it only exists in the
-- compatibility configuration that still builds the HLSL codegen module.
if has_config("lc_dx_backend") and not has_config("lc_enable_xir") then
        test_proj("test_dx_cluster_convert", "integration/runtime/test_dx_cluster_convert.cpp", false, function()
            add_deps("lc-hlsl-codegen")
            add_includedirs("../backends/common/hlsl")
    end)
    end
end
if not has_config("lc_dx_backend") and has_config("lc_vk_backend") then
    test_proj("test_imgui_raster_offline", "integration/runtime/test_imgui_raster_offline.cpp")
end
if native_raster then
    test_proj("test_native_xir_raster", "integration/runtime/test_native_xir_raster.cpp")
    test_proj("test_native_xir_raster_resources", "integration/runtime/test_native_xir_raster_resources.cpp")
    test_proj("test_native_xir_raster_states", "integration/runtime/test_native_xir_raster_states.cpp", false, function()
        if has_config("lc_vk_backend") then
            add_deps("lc-volk")
        end
    end)
    test_proj("test_native_xir_raster_rejections", "unit/runtime/test_native_xir_raster_rejections.cpp", false, function()
        if has_config("lc_reproc_use_xrepo") then
            add_packages("reproc")
        else
            add_deps("reproc")
        end
    end)
end
-- Native raster shader injection: the dx and vk backends implement the raster route,
-- every other backend inherits the fail-closed default, so the test decides at runtime
-- whether to draw or to check that default.
test_proj("test_native_shader_raster", "integration/runtime/test_native_shader_raster.cpp")
if has_config("lc_enable_osl") then
    test_proj("test_oso_parser", "integration/runtime/test_oso_parser.cpp", false, function()
        add_deps("lc-osl")
    end)
    if has_config("lc_enable_xir") then
        for _, name in ipairs({
            "test_osl_types_and_math",
            "test_osl_control_flow",
            "test_osl_strings_and_hooks",
            "test_osl_derivatives",
            "test_osl_shader_group_and_closures",
            "test_osl_dynamic_inputs",
            "test_osl_diagnostics_fail_closed",
        }) do
            test_proj(name, "unit/osl/" .. name .. ".cpp", false, function()
                add_defines("LUISA_ENABLE_XIR")
                add_deps("lc-osl")
            end)
        end
    end
end

test_proj("test_bindless", "integration/runtime/test_bindless.cpp", true)
test_proj("test_bindless_buffer", "integration/runtime/test_bindless_buffer.cpp", true)
test_proj("test_curve", "integration/runtime/test_curve.cpp", true)
test_proj("test_curve_pbrt", "integration/runtime/test_curve_pbrt.cpp", true)
test_proj("test_curve_pbrt_diffuse", "integration/runtime/test_curve_pbrt_diffuse.cpp", true)
test_proj("test_denoiser", "integration/runtime/test_denoiser.cpp", true)
test_proj("test_indirect", "integration/runtime/test_indirect.cpp", true)
test_proj("test_indirect_rtx", "integration/runtime/test_indirect_rtx.cpp", true)
test_proj("test_motion_blur", "integration/runtime/test_motion_blur.cpp", true)
test_proj("test_motion_blur_vk", "integration/runtime/test_motion_blur_vk.cpp", true)
if has_config("lc_vk_backend") and
   has_config("lc_vk_backend_use_xir_spirv") then
    test_proj("test_vk_shader_cache", "unit/runtime/test_vk_shader_cache.cpp")
      -- P0.3 tripwire for the counter-only submit profiler (plan §2/§4). Needs a
      -- physical Vulkan device, and its body exists only when the private
      -- compile-time macro LUISA_VULKAN_PROFILE_SUBMIT is 1 (default 0: the binary
      -- then just says what it needs). No xmake option/define is provided for that
      -- macro on purpose - leaving it out is intentional, because it is a private
      -- source/compiler opt-in for a measurement build, not a supported build
      -- configuration.
    test_proj("test_vk_submit_profile", "unit/runtime/test_vk_submit_profile.cpp", false, function()
            -- P1.2: one of the redundant-bind tests issues raw Vulkan
        -- (vkCmdFillBuffer) from a VKCustomCmd, which needs the vendored Vulkan
        -- headers and volk.
        add_deps("lc-volk")
    end)
    -- Includes VulkanDeviceConfigExt (a Vulkan-typed header), so it needs the
    -- vendored Vulkan headers from Volk like every other vk-config user.
    test_proj("test_vk_optional_extensions", "unit/runtime/test_vk_optional_extensions.cpp", false, function()
        add_deps("lc-volk")
    end)
    -- P6.2/P6.3: the numeric capability record. One process holds one Vulkan
    -- Device, so the configurations are separate runs: default (SM count unknown,
    -- descriptor heap on), --sm-count <n> (calibrated estimate), --sm-count <huge>
    -- (rejected) and --disable-descriptor-heap.
    test_proj("test_vk_capability_status", "unit/runtime/test_vk_capability_status.cpp", false, function()
        add_deps("lc-volk")
    end)
    test_proj("test_vk_spirv_codegen_path", "unit/runtime/test_vk_spirv_codegen_path.cpp", false, function()
        add_includedirs("../backends/vk")
        add_includedirs("../backends/common")
        add_deps("lc-spirv", "lc-volk")
        add_cxxflags("/bigobj", {tools = "cl"})
    end)
end
test_proj("test_mesh", "integration/runtime/motion_blur/test_mesh.cpp", true)
test_proj("test_mesh_2", "integration/runtime/motion_blur/test_mesh_2.cpp", true)
test_proj("test_mesh_3", "integration/runtime/motion_blur/test_mesh_3.cpp", true)
test_proj("test_mesh_4", "integration/runtime/motion_blur/test_mesh_4.cpp", true)
test_proj("test_native_include", "integration/runtime/test_native_include.cpp", true)
test_proj("test_native_shader", "integration/runtime/test_native_shader.cpp")
test_proj("test_present", "integration/runtime/test_present.cpp", true)
test_proj("test_runtime", "integration/runtime/test_runtime.cpp", true)
test_proj("test_select_device", "integration/runtime/test_select_device.cpp", true)
test_proj("test_texture3d", "integration/runtime/test_texture3d.cpp", true)
test_proj("test_transient_resource", "integration/runtime/test_transient_resource.cpp", true, function()
    add_files("integration/runtime/transient_resource_device/*.cpp")
end)

-- P4: the record/replay/update-refusal lifecycle on a real device, through the
-- public `VulkanReplayExt` only. Needs a physical Vulkan device, so it is not
-- auto-run.
if has_config("lc_vk_backend") then
    test_proj("test_vk_replay", "unit/runtime/test_vk_replay.cpp", false, function()
        -- One rejection case is a `VKCustomCmd`, and that public header is
        -- Vulkan-typed, so the test needs the vendored Vulkan headers.
        add_deps("lc-volk")
    end)
end

-- unit/tile/bridge: host-side TIRx bridge tests (mirror the
-- LUISA_COMPUTE_ENABLE_TILE_TIRX_BRIDGE block in src/tests/CMakeLists.txt).
-- The bridge is compiled into lc-tile; the tests only need to link lc-tile.
if has_config("lc_tile_tirx_bridge") then
    for _, name in ipairs({"test_tile_tirx_layout",
                           "test_tile_tirx_values",
                           "test_tile_tirx_execution",
                           "test_tile_tirx_cooperative",
                           "test_tile_tirx_memory",
                           "test_tile_tirx_pipeline",
                           "test_tile_tirx_matrix",
                           "test_tile_tirx_planner"}) do
        local source = "unit/tile/bridge/" .. name:gsub("test_tile_tirx", "test_tirx") .. ".cpp"
          test_proj(name, source, false, function()
              add_deps("lc-tile")
              -- the TIRx headers pull in tvm-ffi, which uses throw
              on_load(function(target) target:set("exceptions", "cxx") end)
          end)
    end
end

  -- integration/runtime: CUDA-only tests
  if has_config("lc_cuda_backend") then
      test_proj("test_cuda_llvm_ray_query", "unit/runtime/test_cuda_llvm_ray_query.cpp")
      local callback_llvm_path = get_config("lc_llvm_path")
      if type(callback_llvm_path) == "string" and #callback_llvm_path > 0 then
          test_proj("test_cuda_llvm_ray_query_callback_sharing", "unit/core/test_cuda_llvm_ray_query_callback_sharing.cpp", false, function()
              add_includedirs("../backends/cuda/llvm_codegen")
              add_rules("lc_llvm")
          end)
      end
      test_proj("test_cuda_llvm_shader_cache", "unit/runtime/test_cuda_llvm_shader_cache.cpp")
      test_proj("test_cuda_llvm_curve_ray_query", "unit/runtime/test_hip_curve_ray_query.cpp")
      test_proj("test_cuda_llvm_motion_ray_query", "unit/runtime/test_hip_motion_ray_query.cpp")
      test_proj("test_cuda_llvm_ray_query_bounds", "unit/runtime/test_cuda_llvm_ray_query_bounds.cpp")
      test_proj("test_cuda_llvm_float_atomics", "unit/runtime/test_cuda_llvm_float_atomics.cpp")
      test_proj("test_cuda_llvm_ray_query_images", "unit/runtime/test_cuda_llvm_ray_query_images.cpp")
      test_proj("test_cuda_llvm_bool_reductions", "unit/runtime/test_cuda_llvm_bool_reductions.cpp")
      -- Host-only PTX `.version` patcher test; no CUDA device/backend link.
test_proj("test_cuda_ptx_version", "unit/runtime/test_cuda_ptx_version.cpp", false, function()
 add_includedirs("../backends/cuda")
 end)
      -- CUDA whitebox texture test: it inspects cuda::CUDATexture (zero CUtexObject
      -- and sampler-table guarantees), so it needs the backend headers and the CUDA
      -- toolkit includes, exactly like the CMake target (LUISA_TEST_CUDA_WHITEBOX).
      test_proj("test_texture_direct_sample", "unit/runtime/test_texture_direct_sample.cpp", false, function()
add_includedirs("../backends/cuda")
    -- cuda_texture.h includes <cuda.h>; the configured toolkit root is recorded by
    -- xmake as the `cuda` configuration value (falling back to CUDA_PATH).
    local cuda_root = get_config("cuda")
    if type(cuda_root) ~= "string" or cuda_root == "" then
        cuda_root = os.getenv("CUDA_PATH")
    end
    if type(cuda_root) == "string" and cuda_root ~= "" then
        add_sysincludedirs(path.join(cuda_root, "include"))
    end
    add_defines("LUISA_TEST_CUDA_WHITEBOX=1")
      end)
      test_proj("test_cuda_graph", "integration/runtime/test_cuda_graph.cpp")
      test_proj("test_cuda_graph_dag", "integration/runtime/test_cuda_graph_dag.cpp")
      test_proj("test_cuda_graph_nodes", "integration/runtime/test_cuda_graph_nodes.cpp")
      test_proj("test_cuda_graph_conditional", "integration/runtime/test_cuda_graph_conditional.cpp")
      test_proj("test_cuda_graph_pdl", "integration/runtime/test_cuda_graph_pdl.cpp")
      test_proj("test_cuda_stream_pdl", "integration/runtime/test_cuda_stream_pdl.cpp")
      test_proj("test_cuda_feature_adoption", "integration/runtime/test_cuda_feature_adoption.cpp")
          test_proj("test_cuda_graph_device", "integration/runtime/test_cuda_graph_device.cpp")
      test_proj("test_cuda_graph_memory", "integration/runtime/test_cuda_graph_memory.cpp")
    -- xmake deliberately
    -- compiles the experimental native compiler out; --expect-unavailable verifies it.
    test_proj("test_tile_cuda_ir", "unit/tile/test_tile_cuda_ir.cpp", false, function()
        add_deps("lc-tile")
    end)
    test_proj("test_tile_cuda_graph", "unit/tile/test_tile_cuda_graph.cpp", false, function()
        add_deps("lc-tile")
    end)
    test_proj("test_tile_cuda_alignment", "unit/tile/test_tile_cuda_alignment.cpp", false, function()
        add_deps("lc-tile")
    end)

    -- The optional TIRx bridge is compiled into lc-tile when
    -- lc_tile_tirx_bridge is enabled. Without it this executable verifies the
    -- CUDA backend fails closed for tile TIRX requests; with it, the same
    -- source is compiled with LUISA_TEST_TILE_CUDA_TIRX=1 and runs the full
    -- oracle suite (mirrors the CMake LUISA_COMPUTE_ENABLE_TILE_TIRX_BRIDGE
    -- wiring in src/tests/CMakeLists.txt).
    test_proj("test_tile_cuda_ptx", "unit/tile/test_tile_cuda_ptx.cpp", false, function()
        add_deps("lc-tile")
          if has_config("lc_tile_tirx_bridge") then
              add_defines("LUISA_TEST_TILE_CUDA_TIRX=1")
              -- the TIRx headers pull in tvm-ffi, which uses throw
              on_load(function(target) target:set("exceptions", "cxx") end)
          end
    end)
    if has_config("lc_tile_tirx_bridge") then
          test_proj("test_tirx_device_cuda", "unit/tile/bridge/test_tirx_device_cuda.cpp", false, function()
              add_deps("lc-tile")
              -- the TIRx headers pull in tvm-ffi, which uses throw
              on_load(function(target) target:set("exceptions", "cxx") end)
          end)
    end
end

-- integration/runtime: external device config extension tests
-- Exercises backend-specific DeviceConfigExt subclasses (CUDA/DX/Vulkan) and,
-- for DX and Vulkan, the borrowed-command-list/command-buffer submission path.
if has_config("lc_cuda_backend") or has_config("lc_dx_backend") or has_config("lc_vk_backend") then
    test_proj("test_external_device", "integration/runtime/test_external_device.cpp", false, function()
        if has_config("lc_cuda_backend") then
            add_defines("LUISA_TEST_EXTERNAL_DEVICE_HAS_CUDA=1")
        end
        if has_config("lc_dx_backend") then
            add_defines("LUISA_TEST_EXTERNAL_DEVICE_HAS_DX=1")
            add_syslinks("dxgi", "d3d12")
        end
          if has_config("lc_vk_backend") then
              add_defines("LUISA_TEST_EXTERNAL_DEVICE_HAS_VK=1")
              add_deps("lc-volk")
          end
      end)
  end
  -- integration/runtime: hardware vs software (fallback) ray tracing.
  -- Builds the same scene on two devices - one with the backend's native
  -- acceleration structures, one with the luisa-fallback-rtx software BVH - and
  -- requires the two to agree. Requires a physical device; invoked manually with
  -- a backend argument.
  if has_config("lc_cuda_backend") or has_config("lc_dx_backend") or has_config("lc_vk_backend") then
      test_proj("test_fallback_rtx", "integration/runtime/test_fallback_rtx.cpp", false, function()
          if has_config("lc_cuda_backend") then
              add_defines("LUISA_TEST_FALLBACK_RTX_HAS_CUDA=1")
          end
          if has_config("lc_dx_backend") then
              add_defines("LUISA_TEST_FALLBACK_RTX_HAS_DX=1")
              add_syslinks("dxgi", "d3d12")
          end
          if has_config("lc_vk_backend") then
              add_defines("LUISA_TEST_FALLBACK_RTX_HAS_VK=1")
              add_deps("lc-volk")
          end
      end)
  end

-- integration/runtime: backend-agnostic GUI compute rasterizer test
test_proj("test_imgui_compute_offline", "integration/runtime/test_imgui_compute_offline.cpp", false)

-- integration/runtime: DX-only tests
if has_config("lc_dx_backend") then
    test_proj("test_raster", "integration/runtime/test_raster.cpp", true)
    test_proj("test_imgui_raster_offline", "integration/runtime/test_imgui_raster_offline.cpp", false)
    test_proj("test_memory_compact", "integration/runtime/test_memory_compact.cpp", false, function()
        if has_config("lc_vk_backend") then
            add_deps("lc-volk")
        end
    end)
    -- test_work_graph disabled: work_graph headers not found
    -- test_proj("test_work_graph", "integration/runtime/test_work_graph.cpp")
end

if has_config("lc_enable_xir") then
    test_proj("test_xir2ast_roundtrip", "integration/xir/test_xir2ast_roundtrip.cpp", false, function()
        add_defines("LUISA_ENABLE_XIR")
    end)
end

-- unit/dsl: standalone GPU tests
test_proj("test_dsl_mathematic", "unit/dsl/test_dsl_mathematic.cpp")
test_proj("test_dsl_special_functions", "unit/dsl/test_dsl_special_functions.cpp")
test_proj("test_dsl_bfloat16", "unit/dsl/test_dsl_bfloat16.cpp")
test_proj("test_dot2add", "unit/dsl/test_dot2add.cpp")

  -- unit/runtime: FP4/FP8 quantization tests
  test_proj("test_fp4", "unit/runtime/test_fp4.cpp")
  test_proj("test_fp4_quantization", "unit/runtime/test_fp4_quantization.cpp")
  test_proj("test_fp8", "unit/runtime/test_fp8.cpp")
  test_proj("test_fp8_quantization", "unit/runtime/test_fp8_quantization.cpp")

-- standalone CUDA tensor dispatch example: raw CUDA runtime + driver API with
-- runtime NVRTC JIT (kernel source is a C++ raw string; no .cu compilation).
-- Deliberately depends only on lc-core + lc-cuda-backend-base (NOT lc-runtime,
-- lc-dsl, lc-vstl, or lc-backends-dummy) so it stays a host-only example.
if has_config("lc_cuda_backend") then
    target("test_cuda_tensor_dispatch")
    _config_project({project_kind = "binary"})
    add_files("cuda/test_cuda_tensor_dispatch.cpp")
    add_includedirs("./", "./common")
    add_deps("lc-core", "lc-cuda-backend-base")
    add_links("cuda", "cudart", "nvrtc")
    on_load(function(target)
        local cuda_path = os.getenv("CUDA_PATH")
        if cuda_path then
            local forward = (cuda_path:gsub("\\", "/"))
            target:add("defines", string.format('LUISA_TEST_CUDA_PATH="%s"', forward))
            target:add("runenvs", "PATH", path.join(cuda_path, "bin"))
        end
    end)
    target_end()
end


-- Offline regression fixtures are independent of LuisaComputeGallery.
test_proj("test_path_tracing", {"integration/rendering/path_tracing.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_path_tracing_camera", {"integration/rendering/path_tracing_camera.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_path_tracing_cutout", {"integration/rendering/path_tracing_cutout.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_path_tracing_hdr", {"integration/rendering/path_tracing_hdr.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_path_tracing_nested_callable", {"integration/rendering/path_tracing_nested_callable.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_path_tracing_ray_masks", {"integration/rendering/path_tracing_ray_masks.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_path_tracing_spectrum", {"integration/rendering/path_tracing_spectrum.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
    add_rules("utils.bin2obj", {extensions = {".dat"}})
    add_files("SRGBToFourierEvenPacked.dat")
    add_defines("LUISA_BIN_2_OBJ")
end)
test_proj("test_photon_mapping", {"integration/rendering/photon_mapping.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_sdf_renderer", {"integration/rendering/sdf_renderer.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_blackhole", {"integration/rendering/blackhole.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_voxel_raytracer", {"integration/rendering/voxel_raytracer.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_procedural", {"integration/rendering/procedural.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_shader_toy_spacex", {"integration/rendering/shader_toy_spacex.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_shader_visuals_present", {"integration/rendering/shader_visuals_present.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
if has_config("lc_enable_xir") then
test_proj("test_path_tracing_xir2ast", {"integration/rendering/path_tracing_xir2ast.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
end
if has_config("lc_enable_xir") then
test_proj("test_sdf_renderer_xir2ast", {"integration/rendering/sdf_renderer_xir2ast.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
end
test_proj("test_fire_simulation", {"integration/simulation/fire_simulation.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_mpm3d", {"integration/simulation/mpm3d.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_mpm88", {"integration/simulation/mpm88.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_nbody_simulation", {"integration/simulation/nbody_simulation.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_wave_equation", {"integration/simulation/wave_equation.cpp"}, true, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_helloworld", {"integration/compute/helloworld.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_gdeflate", {"integration/compute/compact/main.cpp", "integration/compute/compact/gdeflate.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_shader_toy", {"integration/rendering/shader_toy.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_image_processing", {"integration/compute/image_processing.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_game_of_life", {"integration/simulation/game_of_life.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_async_copy_prefetch", {"integration/compute/async_copy_prefetch.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_software_lbvh", {"integration/compute/software_lbvh.cpp", "integration/compute/lbvh/lbvh_storage.cpp", "integration/compute/lbvh/lbvh_sort.cpp", "integration/compute/lbvh/blas.cpp", "integration/compute/lbvh/tlas.cpp", "integration/compute/lbvh/software_lbvh.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_software_lbvh_test", {"integration/compute/lbvh/test/lbvh_test.cpp", "integration/compute/lbvh/lbvh_storage.cpp", "integration/compute/lbvh/lbvh_sort.cpp", "integration/compute/lbvh/blas.cpp", "integration/compute/lbvh/tlas.cpp", "integration/compute/lbvh/software_lbvh.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_multi_head_attention", {"integration/ml/multi_head_attention.cpp", "integration/ml/attention_kernels.cpp", "integration/ml/attention_host_data.cpp", "integration/ml/attention_cpu_reference.cpp", "integration/ml/attention_runner.cpp", "integration/ml/paged_attention.cpp"}, false, function()
    add_includedirs("integration", "integration/common")
end)
test_proj("test_foreground_moments", "unit/core/test_foreground_moments.cpp", false, function()
    add_includedirs("integration/common")
end)
test_proj("test_example_options", "unit/core/test_example_options.cpp", false, function()
    add_includedirs("integration/common")
end)
test_proj("test_path_tracing_sample_plan", "unit/core/test_path_tracing_sample_plan.cpp", false, function()
    add_includedirs("integration/common")
end)
test_proj("test_nbody_render_plan", "unit/core/test_nbody_render_plan.cpp", false, function()
    add_includedirs("integration/common")
end)
test_proj("test_photon_mapping_plan", "unit/core/test_photon_mapping_plan.cpp", false, function()
    add_includedirs("integration/common")
end)

if has_config("lc_enable_xir") then
    test_proj("test_coro_external_stage_debug", "integration/coro/external_stage_debug.cpp", false, function()
        add_includedirs("integration")
        add_deps("lc-coro")
    end)

    test_proj("test_coro_external_stage_neural_sdf", "integration/coro/external_stage_neural_sdf.cpp", false, function()
        add_includedirs("integration")
        add_deps("lc-coro")
    end)

    test_proj("test_coro_on_demand_texture", "integration/coro/on_demand_texture.cpp", false, function()
        add_includedirs("integration")
        add_deps("lc-coro")
    end)
end

-- src/tests/repro: raw-D3D12 NVIDIA driver bug repro tests. They bypass every
-- Luisa layer (the workarounds under test live in those layers), load the
-- unpatched SDK dxcompiler.dll themselves and self-skip when no NVIDIA
-- adapter is present, so they take no backend argument.
if is_plat("windows") then
    for _, name in ipairs({
        "test_repro_nv_undef_const_array",
        "test_repro_nv_rayquery_pso"
    }) do
        test_proj(name, "repro/" .. name .. ".cpp", false, function()
            add_includedirs("../backends/common/hlsl")
            add_links("d3d12", "dxgi", "dxguid")
        end)
    end
    -- End-to-end DSL companion of the RayQuery PSO repro: runs through the dx
    -- backend (takes a backend argument like any other device test).
    test_proj("test_repro_nv_rayquery_dsl", "repro/test_repro_nv_rayquery_dsl.cpp")
end

-- Multi-tier shader ALU cost model: host-only analyzer/serializer tests and
-- cross-backend runtime contract tests (run with `xmake run test_shader_cost_model <backend>`).
test_proj("test_codegen_cost_model", "unit/ext/test_codegen_cost_model.cpp", false, function()
    add_deps("lc-shader-cost", "lc-dsl", "lc-runtime", "lc-shader-abi", "lc-yyjson")
    if has_config("lc_enable_dxil_builder") and has_config("lc_enable_xir") then
        add_deps("lc-dxil-codegen", "lc-dxil-builder")
        add_defines("LUISA_COST_TEST_HAS_DXIL=1")
        add_cxxflags("/bigobj", {tools = "cl"})
    end
    if has_spirv_codegen then
        add_deps("lc-spirv")
        add_defines("LUISA_COST_TEST_HAS_SPIRV=1")
    end
end)
test_proj("test_shader_cost_model", "unit/runtime/test_shader_cost_model.cpp", false, function()
    add_deps("lc-shader-cost", "lc-yyjson")
end)
-- Agent-facing multi-backend cost harness + 5 automated oracles.
-- Run with `xmake run codegen_cost_harness --backends dx,vk,cuda --out-dir ...`.
test_proj("codegen_cost_harness", "benchmark/codegen_cost_harness.cpp", false, function()
    add_deps("lc-shader-cost", "lc-yyjson")
    if has_config("lc_enable_dxil_builder") and has_config("lc_enable_xir") then
        add_deps("lc-dxil-codegen", "lc-dxil-builder")
        add_defines("LUISA_COST_HARNESS_HAS_DXIL=1")
        add_cxxflags("/bigobj", {tools = "cl"})
    end
    if has_spirv_codegen then
        add_deps("lc-spirv")
        add_defines("LUISA_COST_HARNESS_HAS_SPIRV=1")
    end
end)

-- ---- GPU profiling plan (A1/A2/A4/A5/A6) host tests + harness -------------
test_proj("test_cuda_kernel_entry_name", "unit/ext/test_cuda_kernel_entry_name.cpp", false, function()
    add_includedirs("../backends/cuda")
end)
test_proj("test_shader_artifact_manifest", "unit/ext/test_shader_artifact_manifest.cpp", false, function()
    add_includedirs("../backends/common")
    add_deps("lc-yyjson")
end)
test_proj("test_debug_capture_contract", "unit/ext/test_debug_capture_contract.cpp")
if has_volk then
    test_proj("test_vk_debug_labels", "unit/ext/test_vk_debug_labels.cpp", false, function()
        add_includedirs("../backends/vk")
        add_deps("lc-volk")
    end)
end
test_proj("benchmark_kernel_profile", "benchmark/benchmark_kernel_profile.cpp")
