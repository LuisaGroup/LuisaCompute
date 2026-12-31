-- Target-neutral shader binding metadata (ShaderVariableType/Property, AST ->
-- runtime-argument conversion, artifact type identity).  It is shared by the
-- HLSL codegen, the native SPIR-V code generators and the native DX root-signature
-- layout, so it is included first and unconditionally: it depends only on the
-- runtime and vstl.
includes("shader_abi")
includes("shader_cost")

-- The legacy HLSL/DXC code generator is only needed by the backends that still
-- have an HLSL route, and only in a non-XIR build: a strict XIR build generates
-- every shader natively (XIR -> SPIR-V, XIR -> DXIL), so `lc-hlsl-codegen` is
-- neither created nor linked there (plans 06/08).
if not has_config("lc_enable_xir") and
   (has_config("lc_vk_backend") or has_config("lc_dx_backend")) then
    includes("hlsl")
end
if has_config("lc_enable_dxil_builder") and has_config("lc_enable_xir") then
    includes("dxil")
end

-- The software ray-tracing fallback (src/backends/common/rtx) is what a backend
-- without hardware ray tracing - or one the user asked to run in fallback mode -
-- builds its acceleration structures with, so it is built whenever at least one
-- of those backends is.
if has_config("lc_cuda_backend") or has_config("lc_dx_backend") or
   has_config("lc_vk_backend") or has_config("lc_fallback_backend") then
    includes("rtx")
end

-- The native XIR -> SPIR-V compiler (`lc-spirv`) is available offline when
-- `lc_enable_spirv_codegen` and `lc_enable_xir` are both enabled, or through
-- the Vulkan backend routes. The LLVM SPIR-V backend (`lc-spirv-llvm`) remains
-- Vulkan-only.
local has_offline_spirv =
    has_config("lc_enable_spirv_codegen") and
    has_config("lc_enable_xir")

local use_vk_xir_spirv =
    has_config("lc_vk_backend") and
    has_config("lc_vk_backend_use_xir_spirv")

local use_vk_ast_llvm_spirv =
    has_config("lc_vk_backend") and
    has_config("lc_vk_backend_use_ast_llvm_spirv")

if has_offline_spirv or
   use_vk_xir_spirv or
   use_vk_ast_llvm_spirv then
    includes("spirv")
end

if use_vk_ast_llvm_spirv then
    includes("spirv_llvm")
end
if has_config("lc_cuda_backend") or has_config("lc_fallback_backend") then
    target("lc-vulkan-swapchain")
    _config_project({
        project_kind = "object"
    })
    set_values("vk_public", true)
    add_headerfiles("vulkan_instance.h")
    add_files("vulkan_swapchain.cpp", "vulkan_instance.cpp")
    add_deps("lc-core", "lc-volk")
    if is_plat("linux") then
        add_syslinks("xcb", "X11", {
            public = true
        })
    end
    on_load(function(target)
        if target:is_plat("macosx") then
            target:add("files", path.join(os.scriptdir(), "moltenvk_surface.mm"))
        end
    end)
    target_end()
end

if has_config("lc_cuda_backend") or has_config('lc_dx_cuda_interop') or has_config('lc_vk_cuda_interop') then
    target("_lc_cuda_base")
    set_kind('phony')
    on_load(function(target)
        import("cuda_sdkdir", {
            rootdir = get_config('lc_scripts_path')
        })
        import("detect.sdks.find_cuda")
        local cuda = find_cuda(cuda_sdkdir())
        if cuda then
            local cuda_linkdirs = cuda["linkdirs"]
            target:add("linkdirs", cuda_linkdirs, {
                public = true
            })
            if target:is_plat("linux") and type(cuda_linkdirs) == "table" then
                for _, v in ipairs(cuda_linkdirs) do
                    local stubs_dir = path.join(v, "stubs")
                    if os.exists(stubs_dir) then
                        target:add("linkdirs", stubs_dir, {
                            public = true
                        })
                    end
                end
            end
            target:add("includedirs", cuda["includedirs"], {
                public = true
            })
        else
            utils.error('cuda not found.')
            return
        end
    end)
    target_end()
end
