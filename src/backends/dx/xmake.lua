target("lc-backend-dx")
set_basename("luisa-backend-dx")
_config_project({
    project_kind = "shared",
    batch_size = 8
})
-- `lc-shader-abi` owns the target-neutral binding metadata used by the DX
-- root-signature layout and the shader serializer.
--
-- With `lc_enable_xir` the backend is built in the strict native profile: every
-- shader comes from `lc-dxil-codegen` (native XIR -> DXIL), and the HLSL codegen
-- module is not a dependency at all, so no `lc::hlsl`/DXC symbol can be linked.
if has_config("lc_enable_xir") then
    -- `lc-dsl` is an explicit dependency: the native texture compressor
    -- (`DXApi/dx_tex_compress_native.cpp`) is written in the DSL, exactly like
    -- `lc::fallback_rtx`, and `<luisa/dsl/syntax.h>` must come from this
    -- dependency rather than from an incidental transitive include.
    add_deps("lc-runtime", "lc-vstl", "lc-shader-abi", "lc-dxil-codegen", "lc-tile", "lc-dsl")
    add_defines("LUISA_XIR_TO_DXIL=1", "LC_NO_HLSL_BUILTIN=1")
    -- Export the native artifact entry points so a host test can link the
    -- module and exercise the on-disk format without a device.
    add_defines("LC_DX_ARTIFACT_EXPORTS=1")
else
    add_deps("lc-runtime", "lc-vstl", "lc-shader-abi", "lc-hlsl-codegen", "lc-tile")
end
add_files("**.cpp")
if has_config("lc_enable_xir") then
    -- HLSL-only translation units: the HLSL raster codegen and the hand-written
    -- native shader (HLSL) route. `DXApi/dx_accel_archive_ext.cpp` is part of the
    -- module: its archive-checksum kernel comes from the native XIR -> DXIL
    -- builtin `build_native_builtin_accel_archive_checksum`.
    remove_files(
        "Shader/RasterShader.cpp",
        "DXApi/native_shader_ext.cpp")
else
    -- `LCDeviceXIR.cpp` defines `LCDevice::create_shader` for the native profile.
    remove_files("DXApi/LCDeviceXIR.cpp")
end
add_headerfiles("**.h")
add_includedirs("./")
add_syslinks("dxgi")
if is_plat("windows") then
    add_defines("NOMINMAX", "UNICODE", "_CRT_SECURE_NO_WARNINGS")
end
	on_load(function(target)
	    target:add("headerfiles", path.normalize(path.join(os.scriptdir(), "../common/default_binary_io.h")))
	    target:add("syslinks", "D3D12", "dcomp")
	    target:add("defines", "LUISA_DX_SDK")
	    -- Standard Microsoft DirectStorage GDeflate 1.0 CPU codec: the DX upload
	    -- decoder and the backing implementation of
	    -- `Device::create_dstorage_compressor()`/`dstorage_compress()`, exactly as
	    -- on Vulkan.  No DirectStorage DLL is involved.
	    target:add("headerfiles", path.normalize(path.join(os.scriptdir(), "../common/dstorage_gdeflate_cpu.h")))
	    target:add("files", path.normalize(path.join(os.scriptdir(), "../common/dstorage_gdeflate_cpu.cpp")))
	    -- The software ray-tracing fallback (src/backends/common/rtx): the library
	    -- that answers create_mesh / create_accel when the user asked for it or when
	    -- the device reports no DXR support (see
	    -- include/luisa/backends/ext/dx_config_ext.h and DXApi/LCDevice.cpp).
	    -- `src/backends/common/xmake.lua` builds it whenever a backend that can
	    -- fall back is enabled.
	    target:add("deps", "luisa-fallback-rtx")
	    if has_config("lc_enable_win_pix") then
	        target:add("linkdirs", target:targetdir())
	        target:add("links", "WinPixEventRuntime")
	        target:add("defines", "LCDX_ENABLE_WINPIX")
	    end
	    if has_config("lc_enable_dxagsdk") then
	        target:add("defines", "LCDX_ENABLE_AGILITY_SDK")
	    end
	    if has_config("lc_dx_cuda_interop") then
	        import("detect.sdks.find_cuda")
	        target:add("links", "nvrtc_static", "cudart_static", "cuda")
	        target:add("defines", "LCDX_ENABLE_CUDA")
	        target:add("syslinks", "Cfgmgr32", "Advapi32")
	        target:add('deps', '_lc_cuda_base')
	    end
	end)
lc_set_pcxxheader("lc_dx_pch.h")
target_end()