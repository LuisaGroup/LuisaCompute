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

    # Locate DirectStorage runtime DLLs (dstorage.dll, dstoragecore.dll) without
    # configuring or shipping any external DXC SDK options or compiler binaries.
    set(LUISA_COMPUTE_DOWNLOADED_SDK_FILE "${CMAKE_CURRENT_LIST_DIR}/../../../scripts/downloaded_sdks.cmake")
    if (EXISTS "${LUISA_COMPUTE_DOWNLOADED_SDK_FILE}")
        include("${LUISA_COMPUTE_DOWNLOADED_SDK_FILE}")
    endif ()
    include(${CMAKE_CURRENT_LIST_DIR}/../../../scripts/sdks.cmake)
    set(LUISA_COMPUTE_DSTORAGE_DIR "" CACHE PATH "Directory containing DirectStorage runtime DLLs (dstorage.dll, dstoragecore.dll)")
    if (LUISA_COMPUTE_DSTORAGE_DIR)
        cmake_path(IS_RELATIVE LUISA_COMPUTE_DSTORAGE_DIR _dstorage_dir_is_relative)
        if (_dstorage_dir_is_relative)
            set(LUISA_COMPUTE_DSTORAGE_DIR "${CMAKE_SOURCE_DIR}/${LUISA_COMPUTE_DSTORAGE_DIR}")
        endif ()
        cmake_path(NORMAL_PATH LUISA_COMPUTE_DSTORAGE_DIR OUTPUT_VARIABLE LUISA_COMPUTE_DSTORAGE_DIR)
    elseif (EXISTS "${CMAKE_SOURCE_DIR}/SDKs/dx_sdk_20261119/dstorage.dll"
            AND EXISTS "${CMAKE_SOURCE_DIR}/SDKs/dx_sdk_20261119/dstoragecore.dll")
        set(_dstorage_runtime_dir "${CMAKE_SOURCE_DIR}/SDKs/dx_sdk_20261119")
    endif ()
    if (LUISA_COMPUTE_DSTORAGE_DIR AND EXISTS "${LUISA_COMPUTE_DSTORAGE_DIR}")
        set(_dstorage_runtime_dir "${LUISA_COMPUTE_DSTORAGE_DIR}")
    endif ()
    if (NOT _dstorage_runtime_dir OR NOT EXISTS "${_dstorage_runtime_dir}")
        list(GET LUISA_COMPUTE_DX_SDK 0 _dstorage_download_url)
        list(GET LUISA_COMPUTE_DX_SDK 1 _dstorage_download_sha256)
        message(STATUS "Downloading DirectStorage runtime archive from ${_dstorage_download_url}")
        include(FetchContent)
        FetchContent_Declare(luisa_compute_dstorage_runtime
                URL ${_dstorage_download_url}
                URL_HASH SHA256=${_dstorage_download_sha256})
        FetchContent_MakeAvailable(luisa_compute_dstorage_runtime)
        FetchContent_GetProperties(luisa_compute_dstorage_runtime)
        set(_dstorage_runtime_dir ${luisa_compute_dstorage_runtime_SOURCE_DIR})
    endif ()

    # Only the DirectStorage redistributables are required. `dxcompiler.dll` and
    # `dxil.dll` are deliberately NOT part of this list: the native profile never
    # loads them, and a build that required them would be a silent dependency on
    # the HLSL/DXC route.
    set(_dstorage_runtime_files
            dstorage.dll
            dstoragecore.dll)
    foreach (file ${_dstorage_runtime_files})
        if (NOT EXISTS "${_dstorage_runtime_dir}/${file}")
            message(FATAL_ERROR "The required DirectStorage file ${file} is missing in ${_dstorage_runtime_dir}. \
            Set LUISA_COMPUTE_DSTORAGE_DIR to a directory containing dstorage.dll and dstoragecore.dll.")
        endif ()
    endforeach ()

    # No SUPPORT_DIR: that option copies the *whole* SDK directory beside the
    # module, which would ship dxcompiler.dll/dxil.dll. Only the two DirectStorage
    # DLLs the module actually loads at runtime are copied and installed.
    luisa_compute_add_backend(dx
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

    # Copy / install only the DirectStorage redistributables beside the module.
    add_custom_target(luisa-compute-backend-dx-copy-support ALL
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:luisa-compute-backend-dx>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_dstorage_runtime_dir}/dstorage.dll"
            "${_dstorage_runtime_dir}/dstoragecore.dll"
            "$<TARGET_FILE_DIR:luisa-compute-backend-dx>"
            DEPENDS luisa-compute-backend-dx
            COMMENT "Copying DirectStorage redistributables for the DirectX backend")
    install(FILES
            "${_dstorage_runtime_dir}/dstorage.dll"
            "${_dstorage_runtime_dir}/dstoragecore.dll"
            DESTINATION ${CMAKE_INSTALL_BINDIR})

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