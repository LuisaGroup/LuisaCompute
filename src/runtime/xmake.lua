target("lc-runtime")
set_basename("luisa-runtime")
_config_project({
    project_kind = "shared",
    batch_size = 8
})
add_deps("lc-core", "lc-vstl")
-- json2ast/xir2json include <yyjson.h>; the bundled lc-yyjson dep must be
-- registered at target scope: an add_deps issued from on_load is too late for
-- link resolution. The xrepo package variant is handled in on_load below.
if not has_config("lc_yyjson_use_xrepo") then
    add_deps("lc-yyjson")
end
  lc_set_pcxxheader("lc_runtime_pch.h")
  add_defines("LUISA_RUNTIME_EXPORT_DLL", "LUISA_AST_EXPORT_DLL", "LUISA_XIR_EXPORT_DLL")
  add_headerfiles("../../include/luisa/runtime/**.h", "../../include/luisa/ast/**.h")
on_load(function(target)
    local function rela(p)
        return path.relative(path.absolute(p, os.scriptdir()), os.projectdir())
    end
    if has_config('lc_safe_mode') then
        target:add('defines', 'LUISA_ENABLE_SAFE_MODE', {public = true})
    end
    if has_config("lc_enable_xir") then
        target:add("defines", "LUISA_ENABLE_XIR", {public = true})
          if has_config("lc_yyjson_use_xrepo") then
              target:add("packages", "yyjson")
          else
              target:add("deps", "lc-yyjson")
              target:add("includedirs", rela("../ext/yyjson/src"), {public = true})
          end
    end
    if target:is_plat("windows") then
        target:add("cxxflags", "/bigobj", {tools = "cl"})
    end
    -- Mirror CMake's backend_models.inl so Context::backend_execution_model()
    -- answers device-free queries in xmake builds without loading a plugin.
    local metadata_dir = path.join(target:autogendir(), "runtime-metadata")
    os.mkdir(metadata_dir)
    local models = {}
    local function add_model(config_name, backend_name, model)
        if has_config(config_name) then
            table.insert(models, string.format('{"%s", Model::%s},', backend_name, model))
        end
    end
    add_model("lc_dx_backend", "dx", "GPU")
    add_model("lc_vk_backend", "vk", "GPU")
    add_model("lc_cuda_backend", "cuda", "GPU")
    add_model("lc_metal_backend", "metal", "GPU")
    add_model("lc_fallback_backend", "fallback", "VECTOR_CPU")
    io.writefile(path.join(metadata_dir, "backend_models.inl"), table.concat(models, "\n") .. "\n")
    target:add("includedirs", metadata_dir)
    target:add("files", rela("../ast/*.cpp"), rela("**.cpp"))
    if has_config("lc_enable_xir") then
        local ir_path = rela("../xir")
        target:add("files", path.join(ir_path, "*.cpp"), path.join(ir_path, "instructions/*.cpp"),
            path.join(ir_path, "metadata/*.cpp"), path.join(ir_path, "translators/*.cpp"),
            path.join(ir_path, "passes/*.cpp"))
    end
end)
target_end()
