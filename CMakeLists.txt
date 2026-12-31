cmake_minimum_required(VERSION 3.26...3.29)
cmake_policy(VERSION 3.26)

set(CMAKE_POLICY_DEFAULT_CMP0042 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0048 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0063 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0068 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0069 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0072 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0135 NEW)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# set basic compilation options
include(scripts/setup_compilation.cmake)

# parse version from include/luisa/version.h
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/luisa/version.h" LUISA_VERSION_H_CONTENTS)
string(REGEX MATCH "#define LUISA_COMPUTE_VERSION_MAJOR ([0-9]+)" _ ${LUISA_VERSION_H_CONTENTS})
set(LUISA_COMPUTE_VERSION_MAJOR "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define LUISA_COMPUTE_VERSION_MINOR ([0-9]+)" _ ${LUISA_VERSION_H_CONTENTS})
set(LUISA_COMPUTE_VERSION_MINOR "${CMAKE_MATCH_1}")
string(REGEX MATCH "#define LUISA_COMPUTE_VERSION_PATCH ([0-9]+)" _ ${LUISA_VERSION_H_CONTENTS})
set(LUISA_COMPUTE_VERSION_PATCH "${CMAKE_MATCH_1}")

set(LUISA_COMPUTE_VERSION
        "${LUISA_COMPUTE_VERSION_MAJOR}.${LUISA_COMPUTE_VERSION_MINOR}.${LUISA_COMPUTE_VERSION_PATCH}"
        CACHE STRING "Version of LuisaCompute"
        FORCE)
message(STATUS "Configuring LuisaCompute ${LUISA_COMPUTE_VERSION}...")

# define the project
project(LuisaCompute LANGUAGES C CXX VERSION ${LUISA_COMPUTE_VERSION})

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

if (${CMAKE_CURRENT_SOURCE_DIR} STREQUAL ${CMAKE_SOURCE_DIR})
    set(LUISA_COMPUTE_MASTER_PROJECT ON)
else ()
    set(LUISA_COMPUTE_MASTER_PROJECT OFF)
endif ()

option(LUISA_COMPUTE_ENABLE_PACKAGE_DISTRIBUTION
        "Configure a relocatable CPack distribution build" OFF)

set(_LUISA_COMPUTE_DEFAULT_DEVELOPER_FEATURES ON)
set(_LUISA_COMPUTE_DEFAULT_BUILD_TESTS ${LUISA_COMPUTE_MASTER_PROJECT})
option(LUISA_COMPUTE_ENABLE_TRACY "Enable host profiling via Tracy (builds luisa-tracy shared library)" OFF)
if (LUISA_COMPUTE_ENABLE_PACKAGE_DISTRIBUTION)
    # The fallback backend has additional toolchain/runtime distribution
    # requirements. It remains opt-in for a binary SDK while the native GPU
    # backend for the host platform is packaged and tested end to end.
    set(_LUISA_COMPUTE_DEFAULT_DEVELOPER_FEATURES OFF)
    set(_LUISA_COMPUTE_DEFAULT_BUILD_TESTS OFF)
endif ()

if (NOT SKBUILD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/scripts/options.cmake")
    message(STATUS "Loading bootstrap options from \"scripts/options.cmake\"")
    include(scripts/options.cmake)
else ()
    option(LUISA_COMPUTE_ENABLE_DSL "Enable C++ DSL" ON)
    option(LUISA_COMPUTE_ENABLE_DX "Enable DirectX backend" ON)
    option(LUISA_COMPUTE_ENABLE_METAL "Enable Metal backend" ON)
    option(LUISA_COMPUTE_ENABLE_METAL4 "Enable experimental Metal 4 AIR backend" OFF)
    option(LUISA_COMPUTE_ENABLE_HIP "Enable HIP backend" OFF) # still WIP
    option(LUISA_COMPUTE_ENABLE_CUDA "Enable CUDA backend" ON)
    option(LUISA_COMPUTE_ENABLE_CUDA_EXT_LCUB "Enable CUDA extension: LCUB" OFF)
    option(LUISA_COMPUTE_ENABLE_VULKAN "Enable Vulkan backend" ON)
    option(LUISA_COMPUTE_ENABLE_FALLBACK "Enable Fallback backend" ${_LUISA_COMPUTE_DEFAULT_DEVELOPER_FEATURES})
    option(LUISA_COMPUTE_ENABLE_GUI "Enable GUI support" ON)
    option(LUISA_COMPUTE_ENABLE_CLANG_CXX "Enable ClangTooling-based C++ shading language" OFF)
    # Lightweight cross-platform DXIL builder: a pruned, vendored DXC / LLVM 3.7
    # subset behind a C++20 luisa::dxil::Builder facade. Works on Windows and Linux
    # (offline DXIL compilation/optimization/validation/disassembly without DXC).
    # Auto-enabled when the DirectX backend is selected on Windows.
    set(_LUISA_COMPUTE_DEFAULT_DXIL_BUILDER OFF)
    if (WIN32 AND LUISA_COMPUTE_ENABLE_DX)
        set(_LUISA_COMPUTE_DEFAULT_DXIL_BUILDER ON)
    endif ()
    option(LUISA_COMPUTE_ENABLE_DXIL_BUILDER
           "Enable lightweight cross-platform DXIL builder (src/ext/dxil_builder)" ${_LUISA_COMPUTE_DEFAULT_DXIL_BUILDER})
# Strict XIR closure (plans 06/08): the DirectX backend on Windows lowers every
# shader through XIR -> DXIL, so the DXIL builder is a required dependency there and
# an explicit OFF is a configuration error instead of a broken build.
if (WIN32 AND LUISA_COMPUTE_ENABLE_DX AND NOT LUISA_COMPUTE_ENABLE_DXIL_BUILDER)
    message(FATAL_ERROR
            "LUISA_COMPUTE_ENABLE_DXIL_BUILDER cannot be OFF while the DirectX "
            "backend is enabled on Windows: the strict XIR profile lowers every DX "
            "shader through the native DXIL builder and links no DXC runtime.")
endif ()
    option(LUISA_COMPUTE_BUILD_TESTS "Build tests for LuisaCompute" ${_LUISA_COMPUTE_DEFAULT_BUILD_TESTS})
    option(LUISA_COMPUTE_ENABLE_SAFE_MODE "Enable safe mode for runtime" OFF)
endif ()

set(_LUISA_COMPUTE_DEFAULT_SPIRV_CODEGEN OFF)
if (LUISA_COMPUTE_ENABLE_VULKAN)
    set(_LUISA_COMPUTE_DEFAULT_SPIRV_CODEGEN ON)
endif ()

option(LUISA_COMPUTE_ENABLE_SPIRV_CODEGEN
        "Enable offline XIR-to-SPIR-V code generation"
        ${_LUISA_COMPUTE_DEFAULT_SPIRV_CODEGEN})

if (LUISA_COMPUTE_ENABLE_VULKAN AND
        NOT LUISA_COMPUTE_ENABLE_SPIRV_CODEGEN)
    message(FATAL_ERROR
            "LUISA_COMPUTE_ENABLE_SPIRV_CODEGEN cannot be OFF "
            "while the Vulkan backend is enabled. "
            "Reconfigure with -DLUISA_COMPUTE_ENABLE_SPIRV_CODEGEN=ON.")
endif ()

# Declare CUDA compiler options before src/ext so its optional legacy bitcode
# writer is available when the CUDA backend is configured later.
option(LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN
        "Enable experimental LLVM-based CUDA codegen" OFF)
option(LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_OPTIX_IR
        "Enable experimental LLVM-to-OptiX IR support for CUDA" OFF)
set(LUISA_COMPUTE_OPTIX_INCLUDE_DIR "" CACHE PATH
        "OptiX 9.0+ headers directory containing optix.h (empty uses the bundled headers)")

# The SIMD CPU backend is staged behind an explicit option until the Phase 2
# runtime shell reaches parity with the selected fallback core suite.
option(LUISA_COMPUTE_ENABLE_SIMD "Enable experimental SIMD CPU backend" OFF)

# TVMx is an optional external compiler bridge rather than a Luisa hardware
# backend. Keep its headers and libraries out of the TileIR core unless the
# bridge is explicitly requested.
option(LUISA_COMPUTE_ENABLE_TILE_TIRX_BRIDGE
        "Enable the native C++ TileIR to TVM TIRx bridge" OFF)
set(LUISA_COMPUTE_TVM_INCLUDE_DIR "" CACHE PATH
        "TVM development include directory containing tvm/tirx")
set(LUISA_COMPUTE_TVM_FFI_INCLUDE_DIR "" CACHE PATH
        "TVM FFI include directory containing tvm/ffi")
set(LUISA_COMPUTE_TVM_LIBRARY_DIR "" CACHE PATH
        "Directory containing the TVM compiler/runtime libraries")
set(LUISA_COMPUTE_TVM_FFI_LIBRARY_DIR "" CACHE PATH
        "Directory containing the TVM FFI library")

# The C++ remote backend is opt-in while its protocol and backend coverage are
# being brought to parity with the native backends. It has no dependency on
# the removed legacy Rust workspace.
option(LUISA_COMPUTE_ENABLE_REMOTE "Enable experimental C++ remote backend" OFF)

# Application examples and device-conformance harnesses live in
# LuisaComputeGallery. Keep a library-only static-link check here for iOS CI.
option(LUISA_COMPUTE_BUILD_IOS_LINK_TESTS
        "Build unsigned iOS backend static-link smoke tests" OFF)
if (LUISA_COMPUTE_BUILD_IOS_LINK_TESTS AND
        NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    message(FATAL_ERROR
            "LUISA_COMPUTE_BUILD_IOS_LINK_TESTS requires an iOS toolchain.")
endif ()

option(LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV "Enable XIR to SPIR-V code generation for Vulkan backend" ON)
option(LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV "Use AST LLVM codegen for Vulkan backend SPIR-V generation" OFF)
# Strict XIR closure (plans 06/08): the Vulkan backend lowers every shader with the
# native XIR -> SPIR-V code generator and links no HLSL/DXC module, so the legacy
# HLSL-to-SPIR-V compatibility route is off and asking for it is a configuration
# error (see src/backends/vk/CMakeLists.txt).
option(LUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY
        "Enable legacy Vulkan HLSL-to-SPIR-V compatibility through DXC (unsupported: strict XIR)" OFF)
if (LUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY)
    message(FATAL_ERROR
            "LUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY is not supported: the "
            "strict XIR Vulkan backend has one codegen family (native SPIR-V) and "
            "never links the HLSL/DXC module nor deploys a DXC runtime.")
endif ()
if (LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV AND LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV)
    message(FATAL_ERROR "Vulkan compute shader codegen options are mutually exclusive. "
            "Use LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV for the default native SPIR-V path, "
            "or LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV for the experimental LLVM SPIR-V path.")
endif ()

option(LUISA_COMPUTE_USE_SYSTEM_LIBS "Prefer system libraries over bundled ones"
        ${LUISA_COMPUTE_ENABLE_PACKAGE_DISTRIBUTION})

option(LUISA_COMPUTE_PACKAGE_REQUIRE_SYSTEM_LIBS
        "Fail a distribution build when a preferred system library is unavailable" OFF)

option(LUISA_COMPUTE_ENABLE_DX_CUDA_INTEROP
        "Enable CUDA interop in the DirectX backend when CUDAToolkit is available"
        ${_LUISA_COMPUTE_DEFAULT_DEVELOPER_FEATURES})

option(LUISA_COMPUTE_ENABLE_VK_CUDA_INTEROP
        "Enable CUDA interop in the Vulkan backend when CUDAToolkit is available"
        ${_LUISA_COMPUTE_DEFAULT_DEVELOPER_FEATURES})

option(LUISA_COMPUTE_USE_SYSTEM_STL "Use system STL instead of the bundled EASTL" ON)
option(LUISA_COMPUTE_USE_SYSTEM_GLFW "Use system GLFW instead of the bundled one" ${LUISA_COMPUTE_USE_SYSTEM_LIBS})
option(LUISA_COMPUTE_USE_SYSTEM_LMDB "Use system LMDB instead of the bundled one" ${LUISA_COMPUTE_USE_SYSTEM_LIBS})
option(LUISA_COMPUTE_USE_SYSTEM_REPROC "Use system reproc instead of the bundled one" ${LUISA_COMPUTE_USE_SYSTEM_LIBS})
option(LUISA_COMPUTE_USE_SYSTEM_SPDLOG "Use system spdlog instead of the bundled one" ${LUISA_COMPUTE_USE_SYSTEM_LIBS})
option(LUISA_COMPUTE_USE_SYSTEM_XXHASH "Use system xxHash instead of the bundled one" ${LUISA_COMPUTE_USE_SYSTEM_LIBS})
option(LUISA_COMPUTE_USE_SYSTEM_YYJSON "Use system yyjson instead of the bundled one" ${LUISA_COMPUTE_USE_SYSTEM_LIBS})
option(LUISA_COMPUTE_USE_SYSTEM_MAGIC_ENUM "Use system magic enum instead of the bundled one" ${LUISA_COMPUTE_USE_SYSTEM_LIBS})
option(LUISA_COMPUTE_USE_SYSTEM_MARL "Use system marl instead of the bundled one" ${LUISA_COMPUTE_USE_SYSTEM_LIBS})
option(LUISA_COMPUTE_DISABLE_WIN_MESSAGE_BOX "Disable windows message box" ON)

if (LUISA_COMPUTE_ENABLE_PACKAGE_DISTRIBUTION AND
        LUISA_COMPUTE_USE_SYSTEM_LIBS)
    include(cmake/LuisaComputeSystemDependencies.cmake)
endif ()

option(LUISA_COMPUTE_ENABLE_SANITIZERS "Enable sanitizers" OFF)
option(LUISA_COMPUTE_ENABLE_UNITY_BUILD "Enable unity build (which might accelerate the compilation but could break VS Code's clangd indexing)" OFF)
option(LUISA_COMPUTE_CHECK_BACKEND_DEPENDENCIES "Check dependencies of backends (and disable the unsatisfied ones instead of reporting a configuration error)" ON)

if (UNIX AND NOT APPLE)
    option(LUISA_COMPUTE_ENABLE_WAYLAND "Enable Wayland support in GUI and Vulkan swapchains" OFF)
else ()
    set(LUISA_COMPUTE_ENABLE_WAYLAND OFF)
endif ()

if (LUISA_COMPUTE_ENABLE_HIP)
    option(LUISA_COMPUTE_HIP_PLATFORM_NVIDIA "Use HIP with NVIDIA backend (requires HIP SDK with CUDA support)" OFF)
    if (LUISA_COMPUTE_HIP_PLATFORM_NVIDIA)
        set(CMAKE_HIP_PLATFORM "nvidia")
        set(HIP_PLATFORM "nvidia")
    endif ()
endif ()

# validate the options
include(scripts/validate_options.cmake)

if (LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_OPTIX_IR AND
        (NOT LUISA_COMPUTE_ENABLE_CUDA OR
                NOT LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN))
    message(FATAL_ERROR
            "CUDA OptiX IR requires LUISA_COMPUTE_ENABLE_CUDA=ON and "
            "LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN=ON.")
endif ()

# enable objc and objcxx for Apple platforms
if (APPLE)
    if (LUISA_COMPUTE_ENABLE_METAL OR LUISA_COMPUTE_ENABLE_METAL4 OR LUISA_COMPUTE_ENABLE_GUI)
        enable_language(OBJC)
        enable_language(OBJCXX)
    endif ()
endif ()

# Open Image Denoise
option(LUISA_COMPUTE_DOWNLOAD_OIDN "Download OpenImageDenoise for denoiser extension" OFF)

# nvCOMP
if (LUISA_COMPUTE_ENABLE_CUDA)
    option(LUISA_COMPUTE_DOWNLOAD_NVCOMP "Download the nvCOMP library for CUDA GPU decompression" OFF)
endif ()

# setup the build output directories
include(scripts/setup_output_dirs.cmake)

# rpath
set(CMAKE_MACOSX_RPATH ON)
set(CMAKE_SKIP_BUILD_RPATH OFF)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
# Keep installed binaries relocatable. Appending linker search directories here
# leaks dependency build paths into RUNPATH (for example, a locally built
# libuuid directory) even when the exported CMake targets themselves are clean.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH OFF)

if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path;@loader_path/../bin;@loader_path/../lib")
elseif (UNIX)
    set(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/../bin;$ORIGIN/../lib")
endif ()

if (NOT CMAKE_INSTALL_PREFIX)
    set(CMAKE_INSTALL_PREFIX "dist")
endif ()

if (SKBUILD)
    set(CMAKE_INSTALL_INCLUDEDIR ${SKBUILD_NULL_DIR})
    set(CMAKE_INSTALL_DOCDIR ${SKBUILD_NULL_DIR})
    if (WIN32)
        set(CMAKE_INSTALL_LIBDIR ${SKBUILD_NULL_DIR})
    else ()
        set(CMAKE_INSTALL_LIBDIR ${SKBUILD_PLATLIB_DIR}/luisa/dylibs)
    endif ()
    set(CMAKE_INSTALL_BINDIR ${SKBUILD_PLATLIB_DIR}/luisa/dylibs)
else ()
    include(GNUInstallDirs)
    set(LUISA_COMPUTE_INSTALL_CMAKEDIR
            "${CMAKE_INSTALL_LIBDIR}/cmake/LuisaCompute"
            CACHE STRING "Installation directory for LuisaCompute CMake package files")
    mark_as_advanced(LUISA_COMPUTE_INSTALL_CMAKEDIR)
endif ()

install(FILES README.md LICENSE
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/)

# include
file(GLOB_RECURSE LUISA_COMPUTE_HEADERS CONFIGURE_DEPENDS
        "include/luisa/*.h"
        "include/luisa/*.hpp")
add_library(luisa-compute-include INTERFACE ${LUISA_COMPUTE_HEADERS})
target_include_directories(luisa-compute-include INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(luisa-compute-include INTERFACE c_std_11 cxx_std_20)

if (UNIX AND NOT APPLE AND LUISA_COMPUTE_ENABLE_WAYLAND)
    target_compile_definitions(luisa-compute-include INTERFACE LUISA_ENABLE_WAYLAND=1)
endif ()

# add platform macros
if (WIN32)
    target_compile_definitions(luisa-compute-include INTERFACE LUISA_PLATFORM_WINDOWS=1)
elseif (UNIX)
    target_compile_definitions(luisa-compute-include INTERFACE LUISA_PLATFORM_UNIX=1)
    if (APPLE)
        target_compile_definitions(luisa-compute-include INTERFACE LUISA_PLATFORM_APPLE=1)
        if (CMAKE_SYSTEM_NAME STREQUAL "iOS")
            target_compile_definitions(luisa-compute-include INTERFACE LUISA_PLATFORM_IOS=1)
        endif ()
    endif ()
endif ()

# sanitizers
if (LUISA_COMPUTE_ENABLE_SANITIZERS)
    if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
        set(LUISA_COMPUTE_SANITIZER_FLAGS "/fsanitize=address")
        target_compile_options(luisa-compute-include INTERFACE ${LUISA_COMPUTE_SANITIZER_FLAGS})
    else ()
        set(LUISA_COMPUTE_SANITIZER_FLAGS "-fsanitize=address" "-fsanitize=leak" "-fsanitize=undefined")
        target_compile_options(luisa-compute-include INTERFACE ${LUISA_COMPUTE_SANITIZER_FLAGS})
        target_link_options(luisa-compute-include INTERFACE ${LUISA_COMPUTE_SANITIZER_FLAGS})
    endif ()
    mark_as_advanced(LUISA_COMPUTE_SANITIZER_FLAGS)
endif ()

if (LUISA_COMPUTE_ENABLE_DSL)
    target_compile_definitions(luisa-compute-include INTERFACE LUISA_ENABLE_DSL=1)
    # Strict XIR closure: XIR is the single intermediate representation of every backend
    # in this tree and no AST-only code path is left, so a CMake build is always a strict
    # XIR build. The umbrella header (`include/luisa/luisa-compute.h`), the device
    # configuration extensions (`dx_config_ext.h`) and the tests switch on this
    # definition, and `cmake/tests/package/main.cpp` asserts that it is exported.
    target_compile_definitions(luisa-compute-include INTERFACE LUISA_ENABLE_XIR=1)
endif ()
if (LUISA_COMPUTE_ENABLE_TRACY)
    target_compile_definitions(luisa-compute-include INTERFACE LUISA_ENABLE_TRACY=1)
endif ()

install(TARGETS luisa-compute-include
        EXPORT LuisaComputeTargets)

install(DIRECTORY include/luisa
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")

# Global definition to avoid MSVC ABI break.
# See https://github.com/microsoft/STL/releases/tag/vs-2022-17.10 for details.
if (WIN32)
    add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
    target_compile_definitions(luisa-compute-include INTERFACE _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif ()

add_subdirectory(utils)
add_subdirectory(src)

# The examples (including the iOS ones) moved to the LuisaComputeGallery
# repository: https://github.com/LuisaGroup/LuisaComputeGallery

if (NOT SKBUILD)
    include(CMakePackageConfigHelpers)
    get_property(LUISA_COMPUTE_BUILT_BACKENDS
            GLOBAL PROPERTY LUISA_COMPUTE_BUILT_BACKENDS)
    if (NOT LUISA_COMPUTE_BUILT_BACKENDS)
        set(LUISA_COMPUTE_BUILT_BACKENDS "")
    endif ()
    get_property(LUISA_COMPUTE_DX_CUDA_INTEROP_ENABLED
            GLOBAL PROPERTY LUISA_COMPUTE_DX_CUDA_INTEROP_ENABLED)
    if (NOT LUISA_COMPUTE_DX_CUDA_INTEROP_ENABLED)
        set(LUISA_COMPUTE_DX_CUDA_INTEROP_ENABLED OFF)
    endif ()
    get_property(LUISA_COMPUTE_VK_CUDA_INTEROP_ENABLED
            GLOBAL PROPERTY LUISA_COMPUTE_VK_CUDA_INTEROP_ENABLED)
    if (NOT LUISA_COMPUTE_VK_CUDA_INTEROP_ENABLED)
        set(LUISA_COMPUTE_VK_CUDA_INTEROP_ENABLED OFF)
    endif ()
    if (PROJECT_VERSION_MAJOR EQUAL 0)
        set(LUISA_COMPUTE_VERSION_COMPATIBILITY SameMinorVersion)
    else ()
        set(LUISA_COMPUTE_VERSION_COMPATIBILITY SameMajorVersion)
    endif ()
    configure_package_config_file(
            cmake/LuisaComputeConfig.cmake.in
            "${CMAKE_CURRENT_BINARY_DIR}/LuisaComputeConfig.cmake"
            INSTALL_DESTINATION "${LUISA_COMPUTE_INSTALL_CMAKEDIR}"
            PATH_VARS
            CMAKE_INSTALL_BINDIR
            CMAKE_INSTALL_LIBDIR
            CMAKE_INSTALL_INCLUDEDIR)
    write_basic_package_version_file(
            "${CMAKE_CURRENT_BINARY_DIR}/LuisaComputeConfigVersion.cmake"
            VERSION "${PROJECT_VERSION}"
            COMPATIBILITY ${LUISA_COMPUTE_VERSION_COMPATIBILITY})
    install(FILES
            "${CMAKE_CURRENT_BINARY_DIR}/LuisaComputeConfig.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/LuisaComputeConfigVersion.cmake"
            DESTINATION "${LUISA_COMPUTE_INSTALL_CMAKEDIR}")
endif ()

if (LUISA_COMPUTE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tutorials)
endif()

if (NOT SKBUILD AND LUISA_COMPUTE_ENABLE_PACKAGE_DISTRIBUTION)
    include(cmake/LuisaComputeCPack.cmake)
endif ()
