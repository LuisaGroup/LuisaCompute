-- luisa-dxil-codegen: native XIR -> DXIL code generation.
--
-- Mirrors the CMake target of the same module.  XIR lives in `lc-runtime`, so it
-- is not a separate dependency here (the same way `lc-spirv` depends on
-- `lc-runtime`).  The only DXIL implementation dependency is the public
-- `lc-dxil-builder` facade: no HLSL codegen target, no external DXC SDK and no
-- vendor include directory is added to this target.
target("lc-dxil-codegen")
set_basename("luisa-dxil-codegen")
_config_project({
    project_kind = "static",
    batch_size = 2
})
add_deps("lc-dxil-builder", "lc-vstl", "lc-runtime", "lc-shader-abi", "lc-shader-cost")
add_files("dxil_codegen/*.cpp")
lc_set_pcxxheader("dxil_codegen/lc_dxil_codegen_pch.h")
add_headerfiles("dxil_codegen/*.h")
add_includedirs(".", {
    public = true
})
target_end()