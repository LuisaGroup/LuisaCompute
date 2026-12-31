if (LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN)
    find_package(CUDAToolkit 12.1 COMPONENTS cuda_driver)
else ()
    find_package(CUDAToolkit 12.1 COMPONENTS cuda_driver nvrtc_static)
endif ()

if (CUDAToolkit_FOUND)
    message(STATUS "Build with CUDA backend: ${CUDAToolkit_VERSION}")

    # The static NVRTC/nvPTX archives shipped with CUDA 13.4 are compiled with
    # the static CRT (`/FAILIFMISMATCH:"RuntimeLibrary=MT_StaticRelease"`), so a
    # host tool that links them with the default `/MD` fails with LNK2038/LNK2005
    # errors (MSVC link.exe) or a `/failifmismatch` error (lld-link/clang). This
    # applies to every Windows toolchain, not just MSVC. `lc-nvrtc` in
    # src/backends/cuda/xmake.lua solves the same problem with `runtime = "MT"`.
    set(LUISA_COMPUTE_CUDA_STATIC_NVRTC_HOST_RUNTIME "")
    if (WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "MSVC|Clang")
        set(LUISA_COMPUTE_CUDA_STATIC_NVRTC_HOST_RUNTIME MultiThreaded)
    endif ()

    function(luisa_compute_cuda_configure_nvrtc_host_tool target)
        if (LUISA_COMPUTE_CUDA_STATIC_NVRTC_HOST_RUNTIME)
            set_property(TARGET ${target} PROPERTY
                    MSVC_RUNTIME_LIBRARY "${LUISA_COMPUTE_CUDA_STATIC_NVRTC_HOST_RUNTIME}")
        endif ()
    endfunction()

    # embed CUDA built-in PTX (and NVRTC device headers when AST/NVRTC is enabled)
    if (LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN)
        set(LUISA_COMPUTE_CUDA_DEVICE_LIB_SOURCES
                "${CMAKE_CURRENT_LIST_DIR}/cuda_builtin/cuda_builtin_kernels.ptx")
    else ()
        file(GLOB LUISA_COMPUTE_CUDA_DEVICE_LIB_SOURCES CONFIGURE_DEPENDS
                "${CMAKE_CURRENT_LIST_DIR}/cuda_builtin/cuda_builtin_kernels.ptx"
                "${CMAKE_CURRENT_LIST_DIR}/cuda_builtin/*.h")
    endif ()
    set(_cuda_builtin_embedded_cpp "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_embedded.cpp")
    set(_cuda_builtin_embedded_h "${CMAKE_CURRENT_BINARY_DIR}/cuda_builtin_embedded.h")
    if (LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN)
        set(_cuda_embed_comment "Embedding CUDA built-in PTX...")
    else ()
        set(_cuda_embed_comment "Embedding CUDA built-in PTX and NVRTC headers...")
    endif ()
    add_custom_command(
            OUTPUT "${_cuda_builtin_embedded_cpp}" "${_cuda_builtin_embedded_h}"
            COMMAND $<TARGET_FILE:luisa_embed_device_lib>
                    ${LUISA_COMPUTE_CUDA_DEVICE_LIB_SOURCES}
                    --unsigned --prefix luisa_compute_ --remove-carriage
                    -o "${_cuda_builtin_embedded_cpp}"
                    -h "${_cuda_builtin_embedded_h}"
            DEPENDS luisa_embed_device_lib ${CMAKE_CURRENT_LIST_FILE} ${LUISA_COMPUTE_CUDA_DEVICE_LIB_SOURCES}
            COMMENT "${_cuda_embed_comment}"
            VERBATIM)
    add_custom_target(luisa-compute-backend-cuda-embed
            DEPENDS "${_cuda_builtin_embedded_cpp}" "${_cuda_builtin_embedded_h}")
    set_source_files_properties(
            "${_cuda_builtin_embedded_cpp}"
            "${_cuda_builtin_embedded_h}"
            PROPERTIES GENERATED TRUE SKIP_UNITY_BUILD_INCLUSION TRUE)

    set(LUISA_COMPUTE_CUDA_SOURCES
            cuda_error.h
            optix_error.h
            cuda_bindless_array.cpp cuda_bindless_array.h
            cuda_buffer.cpp cuda_buffer.h
            cuda_stream.cpp cuda_stream.h
            cuda_device.cpp cuda_device.h
            cuda_event.cpp cuda_event.h
            cuda_host_buffer_pool.cpp cuda_host_buffer_pool.h
            cuda_command_encoder.cpp cuda_command_encoder.h
            cuda_texture.cpp cuda_texture.h
            cuda_compiler.h
            cuda_accel.cpp cuda_accel.h
            cuda_primitive.cpp cuda_primitive.h
            cuda_procedural_primitive.cpp cuda_procedural_primitive.h
            cuda_curve.cpp cuda_curve.h
            cuda_mesh.cpp cuda_mesh.h
            cuda_motion_instance.cpp cuda_motion_instance.h
              cuda_shader.cpp cuda_shader.h
              cuda_shader_metadata.cpp cuda_shader_metadata.h
              cuda_shader_native.cpp cuda_shader_native.h
              cuda_shader_tile.cpp cuda_shader_tile.h
              tile/cuda_tile.cpp tile/cuda_tile.h
              tile/cuda_tile_codegen.cpp tile/cuda_tile_codegen.h
              tile/cuda_tile_cub_scan.cpp tile/cuda_tile_cub_scan.h
              tile/cuda_tile_partition_codegen.cpp tile/cuda_tile_partition_codegen.h
              tile/cuda_tile_streaming_scan.cpp tile/cuda_tile_streaming_scan.h
              tile/cuda_tile_streaming_scan_codegen.cpp tile/cuda_tile_streaming_guard.h
              tile/cuda_tile_ir.cpp tile/cuda_tile_ir.h
              cuda_shader_optix.cpp cuda_shader_optix.h
            cuda_shader_printer.cpp cuda_shader_printer.h
            cuda_isa_cost.cpp cuda_isa_cost.h
            cuda_sparse_heap.cpp cuda_sparse_heap.h
            cuda_swapchain.cpp cuda_swapchain.h
              native_shader.cpp native_shader.h
              native_shader_ext.cpp native_shader_ext.h
              cuda_debug_capture.cpp cuda_debug_capture.h
            native_shader_reflection.h
            cuda_callback_context.h
            "${_cuda_builtin_embedded_cpp}" "${_cuda_builtin_embedded_h}"
            optix_api.cpp optix_api.h
            default_binary_io.cpp)

    if (NOT LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN)
        message(WARNING
                "The CUDA AST/NVRTC codegen path is deprecated and has worse compilation "
                "and runtime performance than the LLVM codegen path. Enable "
                "LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN=ON to use LLVM codegen.")
        list(APPEND LUISA_COMPUTE_CUDA_SOURCES
                cuda_codegen_ast.cpp cuda_codegen_ast.h
                cuda_compiler.cpp)
    endif ()

    luisa_compute_add_backend(cuda MODEL GPU SOURCES ${LUISA_COMPUTE_CUDA_SOURCES})
    add_dependencies(luisa-compute-backend-cuda luisa-compute-backend-cuda-embed)

    # Host headers only. The matching driver ABI is loaded at runtime; no
    # OptiX runtime library is linked. A parent project can select its own SDK.
    if (LUISA_COMPUTE_OPTIX_INCLUDE_DIR)
        get_filename_component(_luisa_optix_include "${LUISA_COMPUTE_OPTIX_INCLUDE_DIR}"
                ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
    else ()
        set(_luisa_optix_include "${CMAKE_CURRENT_LIST_DIR}/../../ext/optix/include")
    endif ()
    foreach (_luisa_optix_header IN ITEMS optix.h optix_host.h optix_types.h optix_function_table.h)
        if (NOT EXISTS "${_luisa_optix_include}/${_luisa_optix_header}")
            message(FATAL_ERROR
                    "OptiX header ${_luisa_optix_header} is missing from ${_luisa_optix_include}. "
                    "Set LUISA_COMPUTE_OPTIX_INCLUDE_DIR to a complete OptiX 9.0+ include directory, "
                    "or leave it empty and run git submodule update --init src/ext/optix.")
        endif ()
    endforeach ()
    file(STRINGS "${_luisa_optix_include}/optix.h" _luisa_optix_version_define
            REGEX "^#[ \t]*define[ \t]+OPTIX_VERSION[ \t]+[0-9]+")
    if (NOT _luisa_optix_version_define MATCHES "OPTIX_VERSION[ \t]+([0-9]+)")
        message(FATAL_ERROR "Cannot read OPTIX_VERSION from ${_luisa_optix_include}/optix.h")
    endif ()
    set(_luisa_optix_version "${CMAKE_MATCH_1}")
    if (_luisa_optix_version LESS 90000)
        message(FATAL_ERROR "OptiX 9.0 or newer headers are required; found ${_luisa_optix_version} in ${_luisa_optix_include}")
    endif ()
    message(STATUS "OptiX headers: ${_luisa_optix_include} (OPTIX_VERSION=${_luisa_optix_version})")
    target_include_directories(luisa-compute-backend-cuda SYSTEM BEFORE PRIVATE "${_luisa_optix_include}")

    # extensions
    target_sources(luisa-compute-backend-cuda PRIVATE
            extensions/cuda_external_ext.cpp extensions/cuda_external_ext.h
            extensions/cuda_pinned_memory.cpp extensions/cuda_pinned_memory.h
            extensions/cuda_accel_archive_ext.cpp extensions/cuda_accel_archive_ext.h extensions/cuda_accel_archive_codec.h
            extensions/cuda_dstorage.cpp extensions/cuda_dstorage.h
            extensions/cuda_dstorage_upload_engine.h
            extensions/cuda_denoiser.cpp extensions/cuda_denoiser.h
            extensions/cuda_graph_ext.cpp extensions/cuda_graph_ext.h
            extensions/cuda_pdl_stream.cpp extensions/cuda_pdl_stream.h)

    if (LUISA_COMPUTE_USE_SYSTEM_REPROC)
        find_package(reproc REQUIRED)
        find_package(reproc++ REQUIRED)
    endif ()
    target_link_libraries(luisa-compute-backend-cuda PRIVATE
            CUDA::cuda_driver
            luisa-compute-vulkan-swapchain
            luisa-compute-xir
            luisa-compute-tile
            luisa-compute-shader-cost
            reproc reproc++)

    if (TARGET luisa-compute-tile-bridge-tirx)
        target_link_libraries(luisa-compute-backend-cuda PRIVATE luisa-compute-tile-bridge-tirx)
        target_compile_definitions(luisa-compute-backend-cuda PRIVATE LUISA_CUDA_TILE_TIRX=1)
    endif ()
    # Ordinary CUDA Tile realizers use SDK headers in the standalone NVRTC
    # compiler, including when the optional TIRx bridge is disabled.
    list(GET CUDAToolkit_INCLUDE_DIRS 0 _luisa_cuda_tile_include)
    file(TO_CMAKE_PATH "${_luisa_cuda_tile_include}" _luisa_cuda_tile_include)
    target_compile_definitions(luisa-compute-backend-cuda PRIVATE
            "LUISA_CUDA_TILE_TOOLKIT_INCLUDE_DIR=\"${_luisa_cuda_tile_include}\"")

    # software ray-tracing fallback (src/backends/common/rtx).  Guarded so that a
    # tree which does not build the module yet still configures.
    if (TARGET luisa-fallback-rtx)
        target_link_libraries(luisa-compute-backend-cuda PRIVATE luisa-fallback-rtx)
    endif ()

    # LLVM
    if (LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN)
        add_subdirectory(llvm_codegen)
    endif ()

    option(LUISA_COMPUTE_ENABLE_CUDA_RELOCATABLE_PTX "Enable optional separate PTX assembly and linking" OFF)
    if (LUISA_COMPUTE_ENABLE_CUDA_RELOCATABLE_PTX AND LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN AND TARGET CUDA::nvptxcompiler_static)
        target_link_libraries(luisa-compute-backend-cuda PRIVATE CUDA::nvptxcompiler_static)
        target_compile_definitions(luisa-compute-backend-cuda PRIVATE LUISA_CUDA_RELOCATABLE_PTX=1)
    endif ()

    if (NOT LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN)
    # device runtime library
    find_library(CUDA_DEVICE_RUNTIME_LIBRARY cudadevrt ${CUDAToolkit_LIBRARY_DIR} NO_DEFAULT_PATH)
    if (CUDA_DEVICE_RUNTIME_LIBRARY)
        add_custom_target(luisa-compute-backend-cudadevrt-embed
                COMMAND $<TARGET_FILE:luisa_embed_device_lib> ${CUDA_DEVICE_RUNTIME_LIBRARY} --unsigned --prefix luisa_compute_ --remove-prefix lib -o cuda_devrt_embedded.cpp -h cuda_devrt_embedded.h
                BYPRODUCTS ${CMAKE_CURRENT_LIST_DIR}/cuda_devrt_embedded.cpp ${CMAKE_CURRENT_LIST_DIR}/cuda_devrt_embedded.h
                DEPENDS luisa_embed_device_lib ${CMAKE_CURRENT_LIST_FILE}
                SOURCES ${CUDAToolkit_LIBRARY_DIR}
                WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
                COMMENT "Embedding CUDA built-in sources..."
                VERBATIM)
        target_sources(luisa-compute-backend-cuda PRIVATE cuda_devrt_embedded.cpp cuda_devrt_embedded.h)
        target_compile_definitions(luisa-compute-backend-cuda PRIVATE LUISA_COMPUTE_ENABLE_CUDADEVRT=1)
    else ()
        message(WARNING "Could not find CUDA device runtime library (cudadevrt) in ${CUDAToolkit_LIBRARY_DIR}. CUDA indirect launches may not work.")
    endif ()

    # nvrtc standalone compiler
    add_executable(luisa-cuda-nvrtc-standalone-compiler cuda_nvrtc_compiler.cpp)
    target_link_libraries(luisa-cuda-nvrtc-standalone-compiler PRIVATE CUDA::nvrtc_static)
    luisa_compute_cuda_configure_nvrtc_host_tool(luisa-cuda-nvrtc-standalone-compiler)
    set_target_properties(luisa-cuda-nvrtc-standalone-compiler PROPERTIES OUTPUT_NAME "luisa_nvrtc")
    if (UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_link_options(luisa-cuda-nvrtc-standalone-compiler PRIVATE -stdlib=libstdc++)
        target_compile_options(luisa-cuda-nvrtc-standalone-compiler PRIVATE -stdlib=libstdc++)
    endif ()
    if (WIN32)
        if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_link_options(luisa-cuda-nvrtc-standalone-compiler PRIVATE
                    "LINKER:/FORCE:MULTIPLE"
                    "LINKER:/OPT:REF")
        endif ()
        # Recent static NVRTC libraries import RtlGetLastNtStatus from ntdll.
        target_link_libraries(luisa-cuda-nvrtc-standalone-compiler PRIVATE Ws2_32 ntdll)
    endif ()
    # CUDA 12.1 remains sufficient for the ordinary PTX/OptiX backend. The
    # independent native Tile helper is built only with its actual SDK tools.
    if (CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.4 AND
        (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
        find_path(_luisa_cuda_tile_ir_include NAMES cuda_tile.h
                PATHS ${CUDAToolkit_INCLUDE_DIRS} NO_DEFAULT_PATH NO_CACHE)
        find_program(_luisa_cuda_tile_ir_assembler NAMES tileiras
                PATHS "${CUDAToolkit_BIN_DIR}" "${CUDAToolkit_BIN_DIR}/.."
                NO_DEFAULT_PATH NO_CACHE)
        if (_luisa_cuda_tile_ir_include AND _luisa_cuda_tile_ir_assembler)
            file(TO_CMAKE_PATH "${_luisa_cuda_tile_ir_include}" _luisa_cuda_tile_ir_include)
            file(TO_CMAKE_PATH "${_luisa_cuda_tile_ir_assembler}" _luisa_cuda_tile_ir_assembler)
            string(REPLACE "\"" "\\\"" _luisa_cuda_tile_ir_include "${_luisa_cuda_tile_ir_include}")
            string(REPLACE "\"" "\\\"" _luisa_cuda_tile_ir_assembler "${_luisa_cuda_tile_ir_assembler}")
            add_executable(luisa-cuda-tile-compiler cuda_tile_ir_compiler.cpp)
            target_compile_features(luisa-cuda-tile-compiler PRIVATE cxx_std_20)
            target_link_libraries(luisa-cuda-tile-compiler PRIVATE CUDA::nvrtc_static)
            luisa_compute_cuda_configure_nvrtc_host_tool(luisa-cuda-tile-compiler)
            if (UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(luisa-cuda-tile-compiler PRIVATE -stdlib=libstdc++)
                target_link_options(luisa-cuda-tile-compiler PRIVATE -stdlib=libstdc++)
            endif ()
            target_compile_definitions(luisa-cuda-tile-compiler PRIVATE
                    "LUISA_CUDA_TILE_IR_INCLUDE_DIR=\"${_luisa_cuda_tile_ir_include}\"")
            set_target_properties(luisa-cuda-tile-compiler PROPERTIES OUTPUT_NAME "luisa_cuda_tile_compiler")
            if (WIN32)
                # Large Tile expressions exceed the default 1 MiB NVRTC process stack.
                # Reserve more address space without increasing the initial commit.
                if (MINGW)
                    target_link_options(luisa-cuda-tile-compiler PRIVATE "LINKER:--stack,16777216")
                else ()
                    target_link_options(luisa-cuda-tile-compiler PRIVATE "LINKER:/STACK:16777216")
                endif ()
                target_link_libraries(luisa-cuda-tile-compiler PRIVATE Ws2_32 ntdll)
                if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                    target_link_options(luisa-cuda-tile-compiler PRIVATE
                            "LINKER:/FORCE:MULTIPLE" "LINKER:/OPT:REF")
                endif ()
                if (MINGW)
                    target_link_options(luisa-cuda-tile-compiler PRIVATE -municode)
                endif ()
            endif ()
            target_compile_definitions(luisa-compute-backend-cuda PRIVATE
                    LUISA_CUDA_TILE_IR_ENABLED=1
                    "LUISA_CUDA_TILE_IR_ASSEMBLER=\"${_luisa_cuda_tile_ir_assembler}\"")
            add_dependencies(luisa-compute-backend-cuda luisa-cuda-tile-compiler)
            install(TARGETS luisa-cuda-tile-compiler RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif ()
    endif ()

    add_dependencies(luisa-compute-backend-cuda luisa-cuda-nvrtc-standalone-compiler)
    install(TARGETS luisa-cuda-nvrtc-standalone-compiler RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif ()

    if (WIN32)
        target_link_libraries(luisa-compute-backend-cuda PRIVATE cfgmgr32)
    endif ()

    if (TARGET luisa-compute-oidn-ext)
        target_link_libraries(luisa-compute-backend-cuda PRIVATE luisa-compute-oidn-ext)
    endif ()

    # nvCOMP
    if (LUISA_COMPUTE_DOWNLOAD_NVCOMP)
        # https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/windows-x86_64/nvcomp-windows-x86_64-4.2.0.11_cuda12-archive.zip
        # https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/linux-x86_64/nvcomp-linux-x86_64-4.2.0.11_cuda12-archive.tar.xz
        # https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/linux-sbsa/nvcomp-linux-sbsa-4.2.0.11_cuda12-archive.tar.xz
        if (WIN32)
            set(NVCOMP_PLATFORM "windows-x86_64")
            set(NVCOMP_EXT "zip")
        elseif (UNIX)
            if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
                set(NVCOMP_PLATFORM "linux-sbsa")
            elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
                set(NVCOMP_PLATFORM "linux-x86_64")
            else ()
                message(FATAL_ERROR "Unsupported Linux architecture: ${CMAKE_SYSTEM_PROCESSOR}")
            endif ()
            set(NVCOMP_EXT "tar.xz")
        else ()
            message(FATAL_ERROR "Unsupported operating system")
        endif ()
        set(NVCOMP_VERSION "4.2.0.11")
        set(NVCOMP_DOWNLOAD_URL "https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/${NVCOMP_PLATFORM}/nvcomp-${NVCOMP_PLATFORM}-${NVCOMP_VERSION}_cuda${CUDAToolkit_VERSION_MAJOR}-archive.${NVCOMP_EXT}")
        message(STATUS "Downloading nvcomp from ${NVCOMP_DOWNLOAD_URL}")
        include(FetchContent)
        FetchContent_Declare(nvcomp URL ${NVCOMP_DOWNLOAD_URL} DOWNLOAD_EXTRACT_TIMESTAMP ON)
        FetchContent_MakeAvailable(nvcomp)
        FetchContent_GetProperties(nvcomp)
        set(nvcomp_DIR ${nvcomp_SOURCE_DIR}/lib/cmake/nvcomp)
    endif ()

    find_package(nvcomp CONFIG)
    set(_NVCOMP_WARNING_MSG "nvCOMP not found. The CUDA backend will be built without GPU compression support. You may want to set the LUISA_COMPUTE_DOWNLOAD_NVCOMP option to ON to let LuisaCompute automatically download it.")
    if (NOT nvcomp_FOUND)
        message(WARNING ${_NVCOMP_WARNING_MSG})
    else ()
        if (${nvcomp_VERSION} VERSION_LESS "4.0.0")
            message(WARNING ${_NVCOMP_WARNING_MSG})
        else ()
            target_compile_definitions(luisa-compute-backend-cuda PRIVATE LUISA_COMPUTE_ENABLE_NVCOMP=1)
            set(NVCOMP_TARGETS
                    nvcomp::nvcomp_static
                    nvcomp::nvcomp_cpu_static
                    nvcomp::nvcomp_device_static)
            target_link_libraries(luisa-compute-backend-cuda PRIVATE ${NVCOMP_TARGETS})
        endif ()
    endif ()

    # CUB LuisaCompute integration
    if (LUISA_COMPUTE_ENABLE_CUDA_EXT_LCUB)
        add_subdirectory(lcub)
    endif ()

    # NVTT
    if (NOT NVTT_DIR)
        set(_SEARCH_PATHS
                "${CMAKE_CURRENT_LIST_DIR}"
                "${CMAKE_CURRENT_LIST_DIR}/.."
                "${CMAKE_CURRENT_LIST_DIR}/../nvtt"
                "C:/Program Files/NVIDIA Corporation/NVIDIA Texture Tools"
                "$ENV{NVTT_DIR}")

        foreach (_PATH ${_SEARCH_PATHS})
            file(GLOB _DLL_POSSIBILITIES "${_PATH}/nvtt*.dll" "${_PATH}/libnvtt.so.*")
            if (_DLL_POSSIBILITIES) # If this folder contains a DLL matching the NVTT DLL pattern
                set(NVTT_DIR "${_PATH}")
                break ()
            endif ()
        endforeach ()

        if (NOT NVTT_DIR)
            message(WARNING "NVTT not found! Please install NVTT from https://developer.nvidia.com/nvidia-texture-tools-exporter and set the CMake NVTT_DIR variable to the folder containing nvtt*.dll (e.g. C:\\Program Files\\NVIDIA Corporation\\NVIDIA Texture Tools) .")
        endif ()
    endif ()

    # Get the NVTT shared library name.
    file(GLOB _NVTT_SL_POSSIBILITIES "${NVTT_DIR}/nvtt*.dll" "${NVTT_DIR}/libnvtt.so.*")
    if (NOT _NVTT_SL_POSSIBILITIES)
        message(WARNING "NVTT_DIR didn't contain an NVTT shared library of the form nvtt*.dll or libnvtt.so.*! Is NVTT_DIR set correctly? NVTT_DIR was ${NVTT_DIR}")
        return()
    else ()
        list(LENGTH _NVTT_SL_POSSIBILITIES _NVTT_SL_POSSIBILITIES_LEN)
        math(EXPR _NVTT_SL_IDX ${_NVTT_SL_POSSIBILITIES_LEN}-1)
        list(GET _NVTT_SL_POSSIBILITIES ${_NVTT_SL_IDX} _NVTT_SL)
    endif ()

    # Find the NVTT linker library on Windows.
    if (WIN32)
        if (NOT NVTT_LIB)
            file(GLOB _NVTT_LIB_ALL "${NVTT_DIR}/lib/x64-v*/nvtt*.lib")
            if (NOT _NVTT_LIB_ALL)
                message(WARNING "Found nvtt.dll in ${NVTT_DIR}, but was unable to find nvtt.lib in ${NVTT_DIR}/lib/... ! Please check the NVTT directory and this CMake script to see if the path is correct.")
            else ()
                list(LENGTH _NVTT_LIB_ALL _NVTT_LIB_LEN)
                math(EXPR _NVTT_LIB_IDX ${_NVTT_LIB_LEN}-1)
                list(GET _NVTT_LIB_ALL ${_NVTT_LIB_IDX} NVTT_LIB)
            endif ()
        endif ()
    endif ()

    if (_NVTT_SL)
        message(STATUS "Found NVTT shared library: ${_NVTT_SL}")
        # get include directories
        get_filename_component(_NVTT_SL_DIR "${_NVTT_SL}" DIRECTORY)
        if (EXISTS "${_NVTT_SL_DIR}/include/nvtt/nvtt.h" AND
                EXISTS "${_NVTT_SL_DIR}/include/nvtt/nvtt_wrapper.h" AND
                EXISTS "${_NVTT_SL_DIR}/include/nvtt/nvtt_lowlevel.h")
            set(NVTT_INCLUDE_DIR "${_NVTT_SL_DIR}/include")
        else ()
            message(WARNING "Unable to find NVTT include directory! NVTT shared library directory was ${_NVTT_SL_DIR}")
        endif ()
        # parse the NVTT shared library name to get the version number
        if (WIN32) # nvtt*.dll
            if (NVTT_LIB) # necessary on Windows
                string(REGEX MATCH "nvtt([0-9]+).dll" _NVTT_SL_VERSION "${_NVTT_SL}")
                if (NOT _NVTT_SL_VERSION OR _NVTT_SL_VERSION LESS 30200)
                    message(WARNING "Unable to parse the NVTT shared library name to get the version number! NVTT shared library name was ${_NVTT_SL}")
                else ()
                    set(NVTT_VERSION ${CMAKE_MATCH_1})
                    set(NVTT_LINKER_LIB ${NVTT_LIB})
                    set(NVTT_RUNTIME_LIB ${_NVTT_SL})
                endif ()
            endif ()
        else () # libnvtt.so.*
            string(REGEX MATCH "libnvtt.so.([0-9]+)" _NVTT_SL_VERSION "${_NVTT_SL}")
            if (NOT _NVTT_SL_VERSION OR _NVTT_SL_VERSION LESS 30200)
                message(WARNING "Unable to parse the NVTT shared library name to get the version number! NVTT shared library name was ${_NVTT_SL}")
            else ()
                set(NVTT_VERSION ${CMAKE_MATCH_1})
                set(NVTT_LINKER_LIB ${_NVTT_SL})
                set(NVTT_RUNTIME_LIB ${_NVTT_SL})
            endif ()
        endif ()
        if (NVTT_INCLUDE_DIR AND NVTT_VERSION AND NVTT_RUNTIME_LIB AND NVTT_LINKER_LIB)
            message(STATUS "Found NVTT ${NVTT_VERSION}\n NVTT_INCLUDE_DIR: ${NVTT_INCLUDE_DIR}\n NVTT_RUNTIME_LIB: ${NVTT_RUNTIME_LIB}\n NVTT_LINKER_LIB: ${NVTT_LINKER_LIB}")
            target_compile_definitions(luisa-compute-backend-cuda PRIVATE LUISA_COMPUTE_ENABLE_NVTT=1)
            target_include_directories(luisa-compute-backend-cuda PRIVATE ${NVTT_INCLUDE_DIR})
            target_link_libraries(luisa-compute-backend-cuda PRIVATE "${NVTT_LINKER_LIB}")
            target_sources(luisa-compute-backend-cuda PRIVATE
                    extensions/cuda_texture_compression.cpp
                    extensions/cuda_texture_compression.h)
            # The misplaced [[deprecated]] attributes in NVTT result in an error with Clang so we disable them.
            target_compile_definitions(luisa-compute-backend-cuda PRIVATE "NVTT_DEPRECATED_API=")
            # TODO: fix rpath on Linux?
            add_custom_command(TARGET luisa-compute-backend-cuda POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${NVTT_RUNTIME_LIB}" "$<TARGET_FILE_DIR:luisa-compute-core>")
            install(FILES "${NVTT_RUNTIME_LIB}" DESTINATION ${CMAKE_INSTALL_BINDIR})
        endif ()

    endif ()

elseif (NOT LUISA_COMPUTE_CHECK_BACKEND_DEPENDENCIES)
    message(FATAL_ERROR "CUDA not found. The CUDA backend will not be built.")
else ()
    message(WARNING "CUDA not found. The CUDA backend will not be built.")
endif ()
