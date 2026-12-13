# TODO
if (WIN32)
    message(STATUS "Build with DirectX backend")

    file(GLOB_RECURSE LC_BACKEND_DX_SOURCES CONFIGURE_DEPENDS "*.cpp")
    # The DirectX backend is built in the strict native profile only: every shader
    # comes from the native XIR -> DXIL compiler, so the HLSL-only translation
    # units are not part of the module. They are dropped here (instead of being
    # #ifdef-ed out) so no HLSL/DXC symbol can end up in the binary at all.
    #   * Shader/RasterShader.cpp - HLSL raster codegen / DXC path
    #   * DXApi/native_shader_ext.cpp  - hand-written HLSL raster/dispatch route
    #
    # `DXApi/dx_accel_archive_ext.cpp` is part of the module: its archive-checksum
    # kernel is produced by the native XIR -> DXIL builtin
    # (`build_native_builtin_accel_archive_checksum`), so the translation unit has
    # no HLSL/DXC dependency in this profile.
    list(FILTER LC_BACKEND_DX_SOURCES EXCLUDE REGEX ".*/Shader/RasterShader\\.cpp$")
    list(FILTER LC_BACKEND_DX_SOURCES EXCLUDE REGEX ".*/DXApi/native_shader_ext\\.cpp$")

    # The shared CPU GDeflate codec (bit-exact Microsoft-wire compatible) is the
    # DX upload *and* compression implementation, exactly as it is on Vulkan.
    list(APPEND LC_BACKEND_DX_SOURCES "${CMAKE_CURRENT_LIST_DIR}/../common/dstorage_gdeflate_cpu.cpp")
    luisa_compute_add_backend(dx MODEL GPU
            SOURCES ${LC_BACKEND_DX_SOURCES})
      target_include_directories(luisa-compute-backend-dx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
      # `luisa-compute-shader-abi` owns the target-neutral binding metadata
      # (ShaderVariableType/Property, binding_to_arg, artifact type identity).
      # `luisa-compute-dxil-codegen` is the native XIR -> DXIL compiler; the HLSL
      # codegen module and `d3dcompiler` are intentionally not linked.
      target_link_libraries(luisa-compute-backend-dx PRIVATE D3D12 dxgi DirectML dcomp luisa-compute-shader-abi luisa-compute-dxil-codegen luisa-compute-xir luisa::tile-xir)
      # The software ray-tracing fallback (src/backends/common/rtx).  Guarded so
      # that a configuration that does not build it still links.
      if (TARGET luisa-fallback-rtx)
          target_link_libraries(luisa-compute-backend-dx PRIVATE luisa-fallback-rtx)
      endif ()
    target_compile_definitions(luisa-compute-backend-dx PRIVATE UNICODE)
    target_compile_definitions(luisa-compute-backend-dx PRIVATE
            LUISA_XIR_TO_DXIL=1 LC_NO_HLSL_BUILTIN=1 LC_DX_ARTIFACT_EXPORTS=1)

    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_definitions(luisa-compute-backend-dx PRIVATE
                _XM_NO_INTRINSICS_
                m128_f32=vector4_f32
                m128_u32=vector4_u32)
    endif ()

    # CUDA interop links the driver API (nvcuda.dll), which is not present on
    # systems without an NVIDIA driver even when the CUDA toolkit is installed.
    # Keep the historical developer-build default, but make it opt-in for a
    # redistributable package so the DirectX module remains loadable there.
    if (LUISA_COMPUTE_ENABLE_DX_CUDA_INTEROP)
        find_package(CUDAToolkit 11.7 QUIET)
        if (CUDAToolkit_FOUND)
            target_link_libraries(luisa-compute-backend-dx PRIVATE CUDA::cuda_driver)
            target_compile_definitions(luisa-compute-backend-dx PRIVATE LCDX_ENABLE_CUDA)
            set_property(GLOBAL PROPERTY
                    LUISA_COMPUTE_DX_CUDA_INTEROP_ENABLED ON)
        endif ()
    endif ()

    if (TARGET luisa-compute-oidn-ext)
        target_link_libraries(luisa-compute-backend-dx PRIVATE luisa-compute-oidn-ext)
    endif ()

elseif (NOT LUISA_COMPUTE_CHECK_BACKEND_DEPENDENCIES)
    message(FATAL_ERROR "The DirectX backend will not be built on non-Windows platforms.")
else ()
    message(WARNING "The DirectX backend will not be built on non-Windows platforms.")
endif ()