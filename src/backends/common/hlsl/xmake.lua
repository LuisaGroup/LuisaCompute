target("lc-hlsl-codegen")
set_basename("luisa-hlsl-codegen")
_config_project({
    project_kind = "static",
    batch_size = 2
})
-- `lc-shader-abi` owns the target-neutral binding metadata that the `lc::hlsl`
-- names forward to (single source of truth).
add_deps("lc-vstl", "lc-tile", "lc-shader-abi")
on_load(function(target)
    if not target:is_plat("windows") then
        target:add("cxflags", "-fms-extensions", {
            tools = {"clang"},
            public = true
        })
    end
end)
add_files("*.cpp", 'codegen_utils/*.cpp')
lc_set_pcxxheader("lc_hlsl_pch.h")
add_headerfiles("*.h")
-- XMake embeds the canonical inputs directly into objects, so it never
-- consumes CMake's checked-in aggregate and tracks each input independently.
add_rules("utils.bin2obj", {extensions = {".bytes", ".dxil"}})
add_defines('LUISA_BIN_2_OBJ')
add_files('builtin/*.bytes', 'builtin/*.dxil')
add_files(
    'builtin/bc6_encode_block',
    'builtin/bc6_header',
    'builtin/bc6_trymode_g10cs',
    'builtin/bc6_trymode_le10cs',
    'builtin/bc7_encode_block',
    'builtin/bc7_header',
    'builtin/bc7_trymode_02cs',
    'builtin/bc7_trymode_137cs',
    'builtin/bc7_trymode_456cs',
    {rules = "utils.bin2obj"})
target_end()
