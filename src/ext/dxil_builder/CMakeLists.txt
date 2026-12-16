# src/ext/dxil_builder/CMakeLists.txt
#
# Light-weight, cross-platform DXIL builder: a C++20 `luisa::dxil::Builder`
# facade on top of a *vendored*, pruned DXC / LLVM 3.7 subset (see
# plans/02_dxc_source_extraction_map.md and plans/05_build_system_xmake_cmake.md).
#
# Two-target layering (mirrors plans/05 section 1):
#
#   luisa-compute-ext-dxil-builder-core  STATIC, C++17, exceptions ON, hidden
#       visibility, no unity build. Pure vendored DXC/LLVM; it never links
#       luisa-compute-core, so the LLVM 3.7 symbols stay private.
#   luisa-compute-ext-dxil-builder       SHARED, C++20, links luisa-compute-core
#       PUBLIC and the core archive PRIVATE. On Linux the DLL-equivalent
#       boundary is enforced with exports.map + --exclude-libs,ALL + -Bsymbolic
#       so that an LLVM 22 in the same process can never interpose.
#
# The source lists come from sources.cmake, which
# scripts/sync_from_dxc.py regenerates together with sources.lua (single source
# of truth for the XMake and CMake builds).

include("${CMAKE_CURRENT_SOURCE_DIR}/sources.cmake")

# ---------------------------------------------------------------------------
# 1. Private internal static core (C++17, exceptions ON, hidden visibility,
#    no unity build)
# ---------------------------------------------------------------------------
add_library(luisa-compute-ext-dxil-builder-core STATIC
        ${DXIL_BUILDER_CORE_SOURCES})
target_compile_features(luisa-compute-ext-dxil-builder-core
        PRIVATE cxx_std_17 c_std_11)
set_target_properties(luisa-compute-ext-dxil-builder-core PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        C_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        UNITY_BUILD OFF
        FOLDER ext/dxil_builder
        OUTPUT_NAME luisa-ext-dxil-builder-core)
# DXIL_BUILDER_CORE_PRIVATE_INCLUDE_DIRS is relative to this directory:
#   config/                          hand-audited portable llvm/Config/*.h
#   generated/                       DxilValidation*.inc, DxcDisassembler.inc
#   vendor/include/                  the DXC + LLVM 3.7 header subset
#   vendor/include/llvm/llvm_assert  what lib/Support/assert.cpp #includes
#   vendor/lib/Support/              LLVM 3.7 private Support headers
set(_dxil_builder_core_includedirs "")
foreach (_inc ${DXIL_BUILDER_CORE_PRIVATE_INCLUDE_DIRS})
    list(APPEND _dxil_builder_core_includedirs
            "${CMAKE_CURRENT_SOURCE_DIR}/${_inc}")
endforeach ()
target_include_directories(luisa-compute-ext-dxil-builder-core PRIVATE
        ${_dxil_builder_core_includedirs})
target_compile_definitions(luisa-compute-ext-dxil-builder-core PRIVATE
        DXC_DISABLE_ALLOCATOR_OVERRIDES=1
        __STDC_LIMIT_MACROS
        __STDC_CONSTANT_MACROS
        __STDC_FORMAT_MACROS)
if (WIN32)
    target_compile_definitions(luisa-compute-ext-dxil-builder-core PRIVATE
            _CRT_SECURE_NO_WARNINGS
            _SCL_SECURE_NO_WARNINGS
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            UNICODE _UNICODE)
endif ()
if (MSVC)
    # NOTE: no /Zc:preprocessor- needed; dxc/Support/Global.h is patched
    # (patches/0007) so the subset also builds with the conforming preprocessor.
    target_compile_options(luisa-compute-ext-dxil-builder-core PRIVATE
            /W0
            /wd4146 /wd4244 /wd4267 /wd4291 /wd4624 /wd4996
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
            $<$<COMPILE_LANGUAGE:CXX>:/GR->)
else ()
    target_compile_options(luisa-compute-ext-dxil-builder-core PRIVATE
            -w
            -fvisibility=hidden
            -Wno-deprecated-declarations
            $<$<COMPILE_LANGUAGE:CXX>:-fexceptions>
            $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>
            $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden>)
endif ()

# ---------------------------------------------------------------------------
# 2. Public C++20 luisa::dxil::Builder facade (shared library for strict
#    symbol isolation; links luisa-compute-core for the lc_api types)
# ---------------------------------------------------------------------------
add_library(luisa-compute-ext-dxil-builder SHARED
        src/dxil_builder.cpp
        src/dxil_pipeline.cpp
          src/dxil_container_bridge.cpp
          src/dxil_disassembler_bridge.cpp
          src/dxil_cost_model.cpp)
add_library(luisa::dxil-builder ALIAS luisa-compute-ext-dxil-builder)
target_compile_features(luisa-compute-ext-dxil-builder PUBLIC cxx_std_20)
set_target_properties(luisa-compute-ext-dxil-builder PROPERTIES
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        FOLDER ext/dxil_builder
        OUTPUT_NAME luisa-ext-dxil-builder)
target_include_directories(luisa-compute-ext-dxil-builder
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>
        PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/config"
        "${CMAKE_CURRENT_SOURCE_DIR}/generated"
        "${CMAKE_CURRENT_SOURCE_DIR}/vendor/include")
target_compile_definitions(luisa-compute-ext-dxil-builder
        PRIVATE
        LUISA_DXIL_BUILDER_EXPORT_DLL=1
        DXC_DISABLE_ALLOCATOR_OVERRIDES=1
        __STDC_LIMIT_MACROS
        __STDC_CONSTANT_MACROS
        __STDC_FORMAT_MACROS)
if (WIN32)
    target_compile_definitions(luisa-compute-ext-dxil-builder PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            UNICODE _UNICODE)
endif ()
if (MSVC)
    target_compile_options(luisa-compute-ext-dxil-builder PRIVATE /EHsc /GR-)
else ()
    target_compile_options(luisa-compute-ext-dxil-builder PRIVATE -fexceptions -fno-rtti)
endif ()
target_link_libraries(luisa-compute-ext-dxil-builder
        PUBLIC luisa-compute-core
        PRIVATE luisa-compute-ext-dxil-builder-core)
if (WIN32)
    # CoTaskMemAlloc / COM GUID helpers of the dxcapi shim.
    target_link_libraries(luisa-compute-ext-dxil-builder PRIVATE ole32)
elseif (UNIX AND NOT APPLE)
    # Only luisa::dxil::* leaves the library; every LLVM 3.7 / DXC symbol stays
    # local and internal references bind to this copy (-Bsymbolic), so an
    # LLVM 22 loaded in the same process can never interpose.
    target_link_options(luisa-compute-ext-dxil-builder PRIVATE
            "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
            "-Wl,--exclude-libs,ALL"
            "-Wl,-Bsymbolic")
    find_package(Threads REQUIRED)
    target_link_libraries(luisa-compute-ext-dxil-builder PRIVATE
            Threads::Threads ${CMAKE_DL_LIBS} m)
endif ()