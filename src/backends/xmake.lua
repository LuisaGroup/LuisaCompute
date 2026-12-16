includes("common")
target("lc_backend_sdk")
do
    set_kind("phony")
    -- SDK allowlist (plan 08 §2): a strict XIR build deploys runtime
    -- redistributables only. DXC (`dxcompiler.dll`/`dxil.dll`) and the Linux
    -- `libdxcompiler.so` are source compilers, so they are never installed and
    -- never fetched by an XIR build.
    local strict_xir = has_config("lc_enable_xir")
    local libnames = {}
    -- Per-SDK deployment allowlist, keyed by the SDK name used in `libnames`.
    local file_allowlists = {}
    -- The DX SDK archive exists *only* for the legacy non-XIR HLSL route, which
    -- links `lc-hlsl-codegen` and therefore needs DXC.  A strict XIR build compiles
    -- every shader with the native XIR -> DXIL compiler, so it requests no DX SDK at
    -- all: no download, no extracted directory and no rule invocation.  The
    -- deployment allowlist carries the two DXC files only; a DirectStorage payload
    -- is never fetched or deployed by any configuration.
    if not strict_xir and os.host() == "windows" and has_config("lc_dx_backend") then
        table.insert(libnames, 'dx_sdk')
        file_allowlists.dx_sdk = {'dxcompiler.dll', 'dxil.dll'}
    end
    -- `vk_sdk` is the Linux DXC runtime (`libdxcompiler.so`) of the legacy
    -- Vulkan HLSL compatibility route. It has no consumer in an XIR build, so it
    -- is neither fetched nor installed there.
    if not strict_xir and
       os.host() == "linux" and os.arch() == "x86_64" and
       has_config("lc_vk_backend") then
        table.insert(libnames, 'vk_sdk')
    end
    if #libnames > 0 then
        add_rules('lc_install_sdk', {
            libnames = libnames,
            file_allowlist = file_allowlists
        })
    end
end
target_end()

if has_config("lc_dx_backend") then
    includes("dx")
end
if has_config("lc_cuda_backend") then
    includes("cuda")
end
if has_config("lc_metal_backend") then
    includes("metal")
end
if has_config("lc_fallback_backend") then
    includes("fallback")
end
if has_config("lc_vk_backend") then
    includes("vk")
end
includes("validation")

-- Builtin shader compilation tool (AOT-compile raw HLSL builtins to the DX/VK
-- bytecode artifacts). It links the shared HLSL codegen/dxc wrapper, so it only
-- exists in the legacy (non-XIR) configuration: a strict XIR build has no HLSL
-- source to compile and must not create the `lc_compile_builtin` target at all.
if not has_config("lc_enable_xir") and
   (has_config("lc_dx_backend") or
    (has_config("lc_vk_backend") and
     has_config("lc_vk_backend_enable_dxc_compatibility"))) then
    includes("tools")
end

-- `lc-backends-dummy` is the phony "build every enabled backend" hub that
-- test/tutorial binaries depend on.  The edges below deliberately keep the
-- default `links = true`:
--
--   * a phony target has no targetfile, so `links = true` adds nothing to
--     any link line (no `-l`, no `-libpath`), which is why the binaries are
--     still "linked against none of them";
--   * but xmake only orders a dependent's link stage after its dependency's
--     (`_add_targetjobs_plain_orders()` skips that ordering for deps declared
--     with `{links = false}`).  With `links = false` the binaries could link
--     before `luisa-shader-abi.lib`/`luisa-spirv.lib`/... were re-archived, so
--     `get_linkdepfiles()` (which tracks every transitive static dep) made them
--     stale again and the *next* `xmake` relinked every binary in the tree.
rule("lc-backend-deps")
on_load(function(target)
    target:add("deps", "lc-validation-layer", {
        inherit = false,
        links = false
    })
    target:add("deps", "lc_backend_sdk");
    if has_config("lc_dx_backend") then
        target:add("deps", "lc-backend-dx", {inherit = false})
    end
    if has_config("lc_cuda_backend") then
        target:add("deps", "lc-backend-cuda", {inherit = false})
    end
    if has_config("lc_metal_backend") then
        target:add("deps", "lc-backend-metal", {inherit = false})
    end
    if has_config("lc_vk_backend") then
        target:add("deps", "lc-backend-vk", {inherit = false})
    end
    if has_config("lc_fallback_backend") then
        target:add("deps", "lc-backend-fallback", {inherit = false})
    end
end)
rule_end()

target("lc-backends-dummy")
set_kind("phony")
add_rules("lc-backend-deps")
target_end()