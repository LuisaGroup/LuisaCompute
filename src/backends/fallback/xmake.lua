local fallback_xmake_dir = path.relative(os.scriptdir(), os.projectdir())

-- Resolve the Embree library and binary directories from an installation root.
-- A standard Embree install exposes lib/ (import libs + shared libs on Linux)
-- and bin/ (DLLs on Windows). The Embree distribution bundled inside
-- src/ext/HIPRT/contrib/embree uses a platform-specific layout instead:
-- include/ (headers), win/ (Windows .lib + .dll), linux/ (Linux .so).
local function embree_resolve_dirs(embree_root)
    local function pick(subdir, plat_subdir)
        local dir = path.join(embree_root, subdir)
        if not os.isdir(dir) then
            dir = path.join(embree_root, plat_subdir)
        end
        return dir
    end
    local lib_dir, bin_dir
    if is_plat("windows") then
        lib_dir = pick("lib", "win")
        bin_dir = pick("bin", "win")
    elseif is_plat("linux") then
        lib_dir = pick("lib", "linux")
        bin_dir = pick("bin", "linux")
    else
        lib_dir = path.join(embree_root, "lib")
        bin_dir = path.join(embree_root, "bin")
    end
    return lib_dir, bin_dir
end

-- The unified CPU backend: the packet (VECTOR_CPU) Schedule-IR -> LLVM code
-- generator plus its Embree-backed runtime. There is no scalar code generator
-- and no embedded device-API bitcode any more.
target("lc-backend-fallback")
set_basename("luisa-backend-fallback")
_config_project({
    project_kind = "shared",
    -- Mirror CMake's UNITY_BUILD OFF on the backend module and all three
    -- static codegen libraries: the packet runtime and codegen contain
    -- file-local anonymous-namespace helpers and rely on stable object layout.
    batch_size = 1
})
on_load(function(target, opt)
    local libs = {}
    local lc_llvm_path = get_config("lc_llvm_path")
    local lc_embree_path = get_config("lc_embree_path")
    local embree_lib_dir = embree_resolve_dirs(lc_embree_path)
    target:add("linkdirs", path.join(lc_llvm_path, "lib"), embree_lib_dir)
    target:add("includedirs", path.join(lc_llvm_path, "include"), path.join(lc_embree_path, "include"))
    target:add("links", "embree4", is_plat("windows") and "tbb12" or "tbb")
    -- Detect the Embree major version from rtcore_config.h so the
    -- LUISA_COMPUTE_FALLBACK_EMBREE_VERSION define matches the linked library.
    local embree_version = 4
    local embree_include = path.join(lc_embree_path, "include")
    for _, rel in ipairs({"embree4/rtcore_config.h", "embree3/rtcore_config.h"}) do
        local config_file = path.join(embree_include, rel)
        if os.isfile(config_file) then
            local content = io.readfile(config_file)
            local major = content:match("RTC_VERSION_MAJOR%s+(%d+)")
            if major then
                embree_version = tonumber(major)
                break
            end
        end
    end
    target:add("defines", "LUISA_COMPUTE_FALLBACK_EMBREE_VERSION=" .. embree_version)
    -- The bundled Embree is TBB-tasked; the scheduler-handle quiesce path is
    -- only compiled on non-Windows hosts.
    target:add("defines", "LUISA_COMPUTE_FALLBACK_HAS_TBB_SCHEDULER_HANDLE=" ..
        (is_plat("windows") and "0" or "1"))
    for __, filepath in ipairs(os.files(path.join(lc_llvm_path, "lib/*.lib"))) do
        local basename = path.basename(filepath)
        if basename:match("LLVM") ~= nil and basename ~= "LLVM-C" then
            table.insert(libs, basename)
        end
    end
    target:add("links", libs)
    if is_plat("windows") then
        target:add("syslinks", "Version", "advapi32", "Shcore", "user32", "shell32", "Ole32", 'Ws2_32', 'ntdll', {
            public = true
        })
    elseif is_plat("linux") then
        target:add("syslinks", "uuid")
    elseif is_plat("macosx") then
        target:add("frameworks", "CoreFoundation")
    end
    target:add("defines", "LUISA_BACKEND_ENABLE_VULKAN_SWAPCHAIN")
    target:add("deps", "lc-vulkan-swapchain", "lc-volk", "lc-tile")
end)
on_config(function(target)
    if target:has_tool("cxx", "gcc") then
        -- Keep the optional W8/W16 ray-query filter from contributing a small
        -- .text.unlikely partition ahead of the established narrow hot text
        -- (GCC-only flag, mirroring CMake's CMAKE_CXX_COMPILER_ID == GNU).
        for _, filepath in ipairs(os.files("fallback_accel_ray_query*.cpp")) do
            target:add("files", filepath, {cxflags = "-fno-reorder-blocks-and-partition"})
        end
    end
end)
after_build(function(target)
    if not is_plat("windows") then
        goto END
    end
    local function copy(src_path, dst_path)
        os.cp(src_path, dst_path, {
            copy_if_different = true,
            async = true,
            detach = true
        })
    end
    local lc_llvm_path = get_config("lc_llvm_path")
    local lc_embree_path = get_config("lc_embree_path")
    local _, embree_bin_dir = embree_resolve_dirs(lc_embree_path)
    local dst_path = target:targetdir()
    for __, filepath in ipairs(os.files(path.join(embree_bin_dir, "*.dll"))) do
        copy(filepath, path.join(dst_path, path.filename(filepath)))
    end
    for __, filepath in ipairs(os.files(path.join(lc_llvm_path, "bin/*.dll"))) do
        copy(filepath, path.join(dst_path, path.filename(filepath)))
    end
    ::END::
end)
add_includedirs(".", "schedule", "llvm", "../common", {public = false})
add_files("*.cpp")
add_files("schedule/*.cpp", "llvm/*.cpp")
add_files("../common/default_binary_io.cpp")
add_files("../common/embree_accel_archive.cpp")
add_files(
    "../common/llvm_native_math.cpp",
    "../common/llvm_native_math_atan2.cpp",
    "../common/llvm_native_math_fast_exp_log.cpp",
    "../common/llvm_native_math_fast_inverse_trig.cpp",
    "../common/llvm_native_math_fast_trig.cpp",
    "../common/llvm_native_math_hyperbolic.cpp",
    "../common/llvm_native_math_pow.cpp",
    "../common/llvm_native_math_precise_exp_log.cpp",
    "../common/llvm_native_math_precise_inverse_trig.cpp",
    "../common/llvm_native_math_precise_trig.cpp",
    "../common/llvm_native_math_range_reduction.cpp")
add_deps("lc-runtime")
target_end()
