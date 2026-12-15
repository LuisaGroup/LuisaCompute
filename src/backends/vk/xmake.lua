local vk_xmake_dir = path.relative(os.scriptdir(), os.projectdir())

-- When cross-compiling for Android, the built-in SPIR-V generator tools must
-- be host executables: they run glslang/spirv-tools/embedder on the developer
-- machine, not on the device. Force the generator tool targets to the host
-- platform/architecture.
local function force_host_platform(target)
    if is_plat("android") then
        target:set("plat", os.host())
        target:set("arch", os.arch())
    end
end

-- Host-side compiler used only while building Vulkan backend-private kernels.
-- The generated intrinsic header stays in xmake's autogen directory rather
-- than modifying the bundled glslang submodule.
target("lc-glslang-standalone")
set_basename("luisa-glslang")
set_kind("binary")
set_default(false)
set_policy("build.fence", true)
_config_project({
    project_kind = "binary"
})
add_deps("lc-glslang")
add_files("../../ext/glslang/StandAlone/StandAlone.cpp")
on_load(function(target)
    force_host_platform(target)
    target:add("includedirs", target:autogendir())
    if target:is_plat("windows") then
        target:add("syslinks", "psapi")
    end
end)
before_build(function(target)
    import("core.project.depend")
    import("lib.detect.find_tool")
    local glslang_dir = path.normalize(path.join(
        vk_xmake_dir, "../../ext/glslang"))
    local generated_header = path.join(
        target:autogendir(), "glslang", "glsl_intrinsic_header.h")
    local generator = path.join(glslang_dir, "gen_extension_headers.py")
    local input_dir = path.join(
        glslang_dir, "glslang", "ExtensionHeaders")
    local dependencies = os.files(path.join(input_dir, "*"))
    table.insert(dependencies, generator)
    depend.on_changed(function()
        local python = find_tool("python3") or find_tool("python")
        assert(python, "Python is required to generate glslang intrinsic headers.")
        os.mkdir(path.directory(generated_header))
        os.vrunv(python.program, {
            generator, "-i", input_dir, "-o", generated_header
        })
    end, {
        dependfile = target:dependfile(generated_header),
        files = dependencies,
        changed = target:is_rebuilt() or not os.isfile(generated_header)
    })
end)
target_end()

target("lc-vk-validate-spirv")
set_basename("luisa-validate-spirv")
set_kind("binary")
set_default(false)
set_policy("build.fence", true)
_config_project({
    project_kind = "binary"
})
add_deps("spirv-tools")
add_files("../common/spirv/validate_spirv.cpp")
on_load(function(target)
    force_host_platform(target)
end)
target_end()

target("lc-vk-embed-device-lib")
set_basename("luisa-embed-device-lib")
set_kind("binary")
set_default(false)
set_policy("build.fence", true)
_config_project({
    project_kind = "binary"
})
add_files("../../../utils/embed_device_lib.cpp")
on_load(function(target)
    force_host_platform(target)
end)
target_end()

target("lc-backend-vk")
set_basename("luisa-backend-vk")
_config_project({
    project_kind = "shared",
    batch_size = 8
})
-- The native shader extension compiles GLSL at runtime through the bundled
-- glslang (`glslang_compiler.cpp`), so the backend links the glslang library
-- that the StandAlone tool already depends on.
add_deps("lc-glslang")
-- `lc-shader-abi` owns the target-neutral binding metadata used by the
-- descriptor interface plan and the shader serializer.
  add_deps("lc-runtime", "lc-vstl", "lc-shader-abi",
           "lc-glslang-standalone", "lc-vk-validate-spirv",
           "lc-vk-embed-device-lib", "lc-tile", "lc-shader-cost")
-- Strict XIR closure (plans 06/08): the legacy HLSL/DXC codegen module is only
-- part of the compatibility configuration. An XIR build must not create, build
-- or link it, so the dependency, the HLSL-only translation units and their
-- include paths exist only when DXC compatibility is explicitly still on.
local vk_no_hlsl_builtin =
    has_config("lc_enable_xir") or
    not has_config("lc_vk_backend_enable_dxc_compatibility")
if vk_no_hlsl_builtin then
    add_defines("LC_NO_HLSL_BUILTIN")
else
    add_deps("lc-hlsl-codegen")
end
add_headerfiles("*.h")
add_files("*.cpp")
if vk_no_hlsl_builtin then
    -- `hlsl_spirv_opt.cpp` is the DXC compile/legalize entry point and
    -- `vk_raster_ext.cpp` lowers DSL raster shaders through the HLSL codegen;
    -- both are compatibility-only. The strict RasterExt implementation keeps
    -- depth-buffer resources available to NativeShaderExt while failing closed
    -- on DSL shader creation. Their shared pure-SPIR-V helper (denormal-mode
    -- stripping) lives in `spirv_denorm_modes.cpp`, which stays compiled.
    remove_files("hlsl_spirv_opt.cpp", "vk_raster_ext.cpp")
else
    remove_files("vk_raster_ext_strict.cpp")
end
lc_set_pcxxheader("lc_vk_pch.h")

on_load(function(target)
    -- Whenever the compatibility HLSL/DXC route is compiled out, a native
    -- SPIR-V code generator has to be there instead.
    if vk_no_hlsl_builtin and
       not has_config('lc_vk_backend_use_xir_spirv') and
       not has_config('lc_vk_backend_use_ast_llvm_spirv') then
        raise("The Vulkan backend needs a native SPIR-V codegen route " ..
              "when DXC compatibility is disabled.")
    end
    -- The software ray-tracing fallback (src/backends/common/rtx): the library
    -- that answers `create_mesh` / `create_accel` when the user asked for the
    -- fallback through `VulkanDeviceConfigExt::use_fallback_rtx()` or when the
    -- physical device has no hardware ray-tracing path (see device.cpp).
    -- `src/backends/common/xmake.lua` builds it whenever a backend that can
    -- fall back is enabled.
    target:add("deps", "luisa-fallback-rtx")
    local generated_dir = path.join(target:autogendir(), "vk_builtin")
    target:add("includedirs", generated_dir)
    target:add("files", path.join(
        generated_dir, "vulkan_builtin_spirv_embedded.cpp"), {
            always_added = true
        })
    if target:is_plat("windows") then
        target:add("defines", "NOMINMAX", "VK_USE_PLATFORM_WIN32_KHR")
    elseif target:is_plat("linux") then
        target:add("defines", "VK_USE_PLATFORM_XCB_KHR", "VK_USE_PLATFORM_XLIB_KHR")
    elseif target:is_plat("android") then
        target:add("defines", "VK_USE_PLATFORM_ANDROID_KHR")
        target:add("syslinks", "android", "log")
    end
    -- Thread the configurable bindless heap capacity into the backend as a
    -- compile-time define so mobile builds can lower it.
    local requested_capacity = tonumber(get_config("lc_vk_bindless_heap_capacity"))
    if requested_capacity and requested_capacity > 0 then
        target:add("defines", "LC_VK_BINDLESS_HEAP_CAPACITY=" .. requested_capacity)
    end
    -- Thread the configurable minimum API version. "auto" leaves the backend
    -- free to use the driver's capabilities; "1.2"/"1.3" force the
    -- corresponding path so CI can validate the legacy barrier/copy code.
    local min_api = get_config("lc_vk_min_api_version")
    if min_api == "1.2" then
        target:add("defines", "LC_VK_MIN_API_VERSION=VK_API_VERSION_1_2")
    elseif min_api == "1.3" then
        target:add("defines", "LC_VK_MIN_API_VERSION=VK_API_VERSION_1_3")
    end
    local function rela(p)
        return path.normalize(path.join(os.scriptdir(), p))
    end
    target:add("headerfiles", rela("../common/default_binary_io.h"))
    target:add("files", rela("../common/default_binary_io.cpp"))
    -- Standard Microsoft DirectStorage GDeflate 1.0 CPU codec used by the
    -- Vulkan direct-storage fallback: decodes GDeflate payloads and backs
    -- `Device::create_dstorage_compressor()`/`dstorage_compress()` on this backend.
    target:add("headerfiles", rela("../common/dstorage_gdeflate_cpu.h"))
    target:add("files", rela("../common/dstorage_gdeflate_cpu.cpp"))
    target:add("deps", "lc-volk")
    if target:is_plat("macosx") then
        target:add("files", rela("../common/moltenvk_surface.mm"))
        target:add("frameworks", "Foundation", "Metal", "QuartzCore", "AppKit")
    end
    if has_config("lc_vk_cuda_interop") then
        target:add("defines", "LUISA_VULKAN_ENABLE_CUDA_INTEROP")
        -- VK_NV_cuda_kernel_launch types live in vulkan_beta.h, only exposed
        -- with VK_ENABLE_BETA_EXTENSIONS (must precede the volk include).
        target:add("defines", "VK_ENABLE_BETA_EXTENSIONS")
        -- Only the CUDA driver API is needed: the primary context and
        -- external memory are managed here, while the module image (PTX or
        -- linked cubin) is produced by the cuda backend; this backend no
        -- longer compiles CUDA source at runtime.
        target:add("links", "cuda")
        target:add('deps', '_lc_cuda_base')
    end
    if has_config('lc_vk_backend_use_ast_llvm_spirv')  or has_config('lc_vk_backend_use_xir_spirv') then
        target:add('deps', 'lc-spirv')
    end
end)
before_build(function(target)
    import("core.project.depend")

    local generated_dir = path.join(target:autogendir(), "vk_builtin")
    local embedded_cpp = path.join(
        generated_dir, "vulkan_builtin_spirv_embedded.cpp")
    local embedded_h = path.join(
        generated_dir, "vulkan_builtin_spirv_embedded.h")
    local common_dir = path.normalize(path.join(vk_xmake_dir, "../common"))
    local builtin_dir = path.join(vk_xmake_dir, "builtin")
    local sources = {
        path.join(builtin_dir, "indirect_prepare.comp"),
        path.join(builtin_dir, "accel_process.comp"),
        path.join(builtin_dir, "bindless_upload.comp"),
        path.join(builtin_dir, "accel_archive_checksum.comp")
    }
    local outputs = {
        path.join(generated_dir, "indirect_prepare.spv"),
        path.join(generated_dir, "accel_process.spv"),
        path.join(generated_dir, "bindless_upload.spv"),
        path.join(generated_dir, "accel_archive_checksum.spv")
    }
    local dependencies = {
        path.join(common_dir, "indirect_dispatch_layout.def"),
        path.join(builtin_dir, "vulkan_accel_update_layout.def"),
        path.join(vk_xmake_dir, "xmake.lua")
    }
    for _, source in ipairs(sources) do
        table.insert(dependencies, source)
    end

    local glslang = target:dep("lc-glslang-standalone"):targetfile()
    local validator = target:dep("lc-vk-validate-spirv"):targetfile()
    local embedder = target:dep("lc-vk-embed-device-lib"):targetfile()
    table.insert(dependencies, glslang)
    table.insert(dependencies, validator)
    table.insert(dependencies, embedder)

    local missing_output = not os.isfile(embedded_cpp) or
                           not os.isfile(embedded_h)
    for _, output in ipairs(outputs) do
        missing_output = missing_output or not os.isfile(output)
    end
    depend.on_changed(function()
        os.mkdir(generated_dir)
        for index, source in ipairs(sources) do
            -- No `-D`: the built-ins are native GLSL 450 (`*.comp`), not
            -- HLSL. glslang's HLSL front end is forbidden for Vulkan
            -- built-ins (plan 08 §5).
            os.vrunv(glslang, {
                "-V", "--target-env", "vulkan1.2",
                "-S", "comp", "-e", "main", "-I" .. common_dir,
                "-o", outputs[index], source
            })
            os.vrunv(validator, {outputs[index]})
        end
        local embed_arguments = {}
        for _, output in ipairs(outputs) do
            table.insert(embed_arguments, output)
        end
        for _, argument in ipairs({
            "--unsigned", "--preserve-ext",
            "--prefix", "luisa_compute_vk_builtin_",
            "-o", embedded_cpp, "-h", embedded_h
        }) do
            table.insert(embed_arguments, argument)
        end
        os.vrunv(embedder, embed_arguments)
    end, {
        dependfile = target:dependfile(embedded_cpp),
        files = dependencies,
        changed = target:is_rebuilt() or missing_output
    })
end)
if has_config('lc_vk_backend_use_xir_spirv') then
    add_defines('LUISA_XIR_TO_SPIRV')
end
-- AST LLVM → SPIR-V codegen path
if has_config('lc_vk_backend_use_ast_llvm_spirv') then
    add_deps('lc-spirv-llvm')
    add_defines('LUISA_AST_LLVM_TO_SPIRV')
end
-- `LC_NO_HLSL_BUILTIN` is decided once, before `add_files`, because it also
-- selects the translation units (see `vk_no_hlsl_builtin`).
target_end()
