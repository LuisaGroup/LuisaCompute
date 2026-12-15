-- luisa-shader-cost: target-neutral read-only shader ALU cost model schema,
-- opcode weight tables, vstd::StringBuilder JSON serializer, XIR cost bridge,
-- and standalone PTX static analyzer.
target("lc-shader-cost")
set_basename("luisa-shader-cost")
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
