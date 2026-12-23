-- Tracy host-profiler shared library (upstream submodule at src/ext/tracy).
-- Intentionally standalone: luisa-core and the backends resolve the Tracy C API
-- dynamically at runtime and must never link this target.
local tracy_dir = path.join(os.scriptdir(), "tracy")
if not os.isfile(path.join(tracy_dir, "public", "TracyClient.cpp")) then
    raise("The tracy submodule is missing. Run 'git submodule update --init src/ext/tracy'.")
end

target("luisa-tracy")
    set_kind("shared")
    set_basename("luisa-tracy")
    set_languages("cxx17")
    set_warnings("none")
    set_exceptions("cxx")
    add_defines("TRACY_ENABLE=1", "TRACY_EXPORTS=1")
    add_sysincludedirs(path.join(tracy_dir, "public"))
    add_files(path.join(tracy_dir, "public", "TracyClient.cpp"))
    if is_plat("windows") then
        -- This target skips _config_project, so apply lc_win_runtime here.
        local runtime = get_config("lc_win_runtime")
        if type(runtime) ~= "string" or runtime == "" then
            runtime = is_mode("debug") and "MDd" or "MD"
        end
        set_runtimes(runtime)
        add_syslinks("ws2_32", "dbghelp", "advapi32", "user32", "secur32")
    else
        add_syslinks("dl", "pthread")
    end
target_end()
