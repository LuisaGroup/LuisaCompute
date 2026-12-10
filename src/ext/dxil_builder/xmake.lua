-- src/ext/dxil_builder/xmake.lua
--
-- Light-weight, cross-platform DXIL builder: a C++20 `luisa::dxil::Builder`
-- facade on top of a *vendored*, pruned DXC / LLVM 3.7 subset (see
-- plans/02_dxc_source_extraction_map.md and plans/05_build_system_xmake_cmake.md).
--
-- Two-target layering (mirrors plans/05 section 1):
--
--   lc-dxil-builder-core  STATIC, C++17, exceptions ON, hidden visibility,
--                         no unity build.  Pure vendored DXC/LLVM - it never
--                         links lc-core, so LLVM 3.7 symbols stay private.
--   lc-dxil-builder       SHARED, C++20, links lc-core PUBLIC and the core
--                         archive PRIVATE.  Its artifact is the only place
--                         where LLVM 3.7 and LuisaCompute's LLVM 22 can meet,
--                         so on Linux it is exported through exports.map.
--
-- The source lists come from sources.lua, which scripts/sync_from_dxc.py
-- regenerates together with sources.cmake (single source of truth for the
-- XMake and CMake builds).  xmake only allows import() inside scripts (not in
-- the description scope) and re-exports a module's global functions only,
-- hence the on_load() + get_* accessors below.

-- Internal vendored DXC/LLVM 3.7 core (static, C++17, exceptions ON, hidden
-- visibility, no unity build).
target("lc-dxil-builder-core")
set_basename("luisa-ext-dxil-builder-core")
_config_project({
    project_kind = "static",
    enable_exception = true,
    cxx_standard = "cxx17",
    warnings = "none"
    -- Intentionally omit batch_size so c++.unity_build is NEVER attached:
    -- LLVM 3.7 uses file-local DEBUG_TYPE macros, anonymous namespaces and
    -- pathologically equal static cl::opt names across translation units.
})
on_load(function(target)
    -- `lc-rename-ext` (src/ext/xmake.lua) renames every extension target to
    -- "luisa-ext-lc-<name>" from its own on_load(); rule on_loads run before
    -- this one, so re-assert the intended basename here (must match the CMake
    -- OUTPUT_NAME so both build systems emit luisa-ext-dxil-builder*).
    target:set("basename", "luisa-ext-dxil-builder-core")
    -- `lc_basic_settings` publishes the language standard with public = true,
    -- which would force C++17 onto lc-dxil-builder (a C++20 target: it includes
    -- <luisa/core/...> and the public headers).  Keep C++17 private, mirroring
    -- target_compile_features(... PRIVATE cxx_std_17) on the CMake side.
    target:set("languages", "cxx17", {public = false})

    local srcs = import("sources")
    if type(srcs) ~= "table" or type(srcs.get_all) ~= "function" then
        raise("dxil_builder: sources.lua is missing or malformed; run "
              .. "`python src/ext/dxil_builder/scripts/sync_from_dxc.py "
              .. "--dxc-root <DXC checkout> --apply-patches`")
    end
    -- xmake resolves add_files()/add_includedirs() in on_load() against the
    -- project directory. Resolve sources.lua entries against this directory,
    -- then emit project-relative paths so junction/real-path invocation does
    -- not change compiler flags or dependency values.
    local root = os.scriptdir()
    local function to_project_relative(list)
        local out = {}
        for _, item in ipairs(list) do
            local absolute = path.absolute(path.join(root, item))
            out[#out + 1] = path.relative(absolute, os.projectdir())
        end
        return out
    end
    -- config/, generated/, vendor/include/,
    -- vendor/include/llvm/llvm_assert, vendor/lib/Support
    target:add("includedirs", to_project_relative(srcs.get_includedirs()), {public = false})
    target:add("files", to_project_relative(srcs.get_all()))
    target:add("defines", "DXC_DISABLE_ALLOCATOR_OVERRIDES=1",
               "__STDC_LIMIT_MACROS", "__STDC_CONSTANT_MACROS",
               "__STDC_FORMAT_MACROS", {public = false})
    if target:is_plat("windows") then
        target:add("defines", "_CRT_SECURE_NO_WARNINGS", "_SCL_SECURE_NO_WARNINGS",
                   "NOMINMAX", "WIN32_LEAN_AND_MEAN", "UNICODE", "_UNICODE",
                   {public = false})
        target:add("cxflags", "/wd4146", "/wd4244", "/wd4267", "/wd4291",
                   "/wd4624", "/wd4996",
                   {tools = {"cl", "clang_cl"}, public = false})
        -- NOTE: no /Zc:preprocessor- is needed; dxc/Support/Global.h is patched
        -- (patches/0007) so the vendored subset also builds with the conforming
        -- preprocessor that _config_project passes globally on cl.
    else
        target:add("cxflags", "-fPIC", "-fvisibility=hidden",
                   "-Wno-deprecated-declarations", "-Wno-unused-function",
                   "-Wno-unused-variable", "-Wno-sign-compare", "-Wno-switch",
                   {tools = {"clang", "gcc"}, public = false})
        target:add("cxxflags", "-fvisibility-inlines-hidden", "-fno-rtti",
                   {tools = {"clang", "gcc"}, public = false})
    end
end)
target_end()

-- Public C++20 luisa::dxil::Builder facade.  Built as a shared library so that
-- the embedded LLVM 3.7 symbols can never interpose on (or be interposed by) a
-- host process that links LLVM 22.
target("lc-dxil-builder")
set_basename("luisa-ext-dxil-builder")
_config_project({
    project_kind = "shared",
    enable_exception = true
})
add_deps("lc-core", {public = true})
add_deps("lc-dxil-builder-core")
add_includedirs("include", {public = true})
add_includedirs("config", "generated", "vendor/include", {public = false})
add_files("src/*.cpp")
add_headerfiles("include/dxil_builder/*.h")
add_defines("LUISA_DXIL_BUILDER_EXPORT_DLL=1", {public = false})
on_load(function(target)
    target:set("basename", "luisa-ext-dxil-builder")
    if target:is_plat("windows") then
        target:add("defines", "NOMINMAX", "WIN32_LEAN_AND_MEAN", "UNICODE",
                   "_UNICODE", {public = false})
        -- CoTaskMemAlloc / COM GUID helpers of the dxcapi shim.
        target:add("syslinks", "ole32")
    elseif target:is_plat("linux") then
        -- Match lc-dxil-builder-core's -fno-rtti so derived LLVM classes
        -- (MemoryStreamOStream, DxcAssemblyAnnotationWriter) never reference
        -- missing typeinfo for core classes compiled with -fno-rtti.
        target:add("cxxflags", "-fno-rtti", {tools = {"clang", "gcc"}, public = false})
        -- Hide every LLVM 3.7 / DXC symbol behind the version script and bind
        -- internal references to this copy of them (-Bsymbolic), so an
        -- LLVM 22 in the same process can never interpose.
        local map_file = path.relative(path.absolute("exports.map", os.scriptdir()), os.projectdir())
        target:add("shflags",
                   "-Wl,--version-script=" .. map_file,
                   "-Wl,--exclude-libs,ALL",
                   "-Wl,-Bsymbolic",
                   {force = true})
        target:add("syslinks", "pthread", "dl", "m")
    end
end)
target_end()