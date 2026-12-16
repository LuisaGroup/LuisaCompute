target("lc-spirv")
set_basename("luisa-spirv")
_config_project({
    project_kind = "static",
    batch_size = 2
})
-- `lc-shader-abi` owns the target-neutral property/binding metadata; this native
-- code generator must not depend on `lc-hlsl-codegen`.
  add_deps("lc-vstl", 'lc-runtime', 'lc-shader-abi', 'lc-glslang', 'spirv-tools', 'lc-shader-cost')
  add_includedirs("../../../ext/SPIRV-Tools/build_generated", {
      public = false
  })
  add_includedirs("../../../ext/spirv-headers/include",
                  "../../../ext/spirv-headers/include/spirv/unified1", {
      public = false
  })
on_load(function(target)
    if not target:is_plat("windows") then
        target:add("cxflags", "-fms-extensions", {
            tools = {"clang"},
            public = true
        })
    end
end)
add_files("spirv_codegen/*.cpp")
lc_set_pcxxheader("spirv_codegen/lc_spirv_pch.h")
add_headerfiles("*.h")
add_includedirs('.', {
    public = true
})
target_end()
