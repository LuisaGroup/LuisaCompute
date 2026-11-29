-- luisa-shader-abi: target-neutral shader binding metadata.
--
-- `ShaderVariableType`/`Property` describe the device binding ABI of one shader
-- argument (a DX root-signature table, a Vulkan descriptor set/binding), and
-- `binding_to_arg`/`get_type_md5` are the neutral AST -> runtime-argument
-- conversion and the artifact identity hash.  The legacy HLSL codegen, the native
-- SPIR-V code generators and the native DX root-signature layout all consume this
-- module, so it must never depend on `lc-hlsl-codegen` (nor DXC).
target("lc-shader-abi")
set_basename("luisa-shader-abi")
_config_project({
    project_kind = "static"
})
add_deps("lc-vstl", "lc-runtime")
add_files("*.cpp")
add_headerfiles("*.h")
add_includedirs(".", {
    public = true
})
target_end()