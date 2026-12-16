file(GLOB LUISA_COMPUTE_SPIRV_SOURCES CONFIGURE_DEPENDS spirv_codegen/*.cpp)
# The bundled static glslang target provides its SPIR-V builder and frontend
# internals together, including the private APIs used by this code generator.
set(_LUISA_GLSLANG_DIR
        "${CMAKE_CURRENT_LIST_DIR}/../../../ext/glslang")
get_filename_component(_LUISA_SPIRV_TOOLS_DIR
        "${CMAKE_CURRENT_LIST_DIR}/../../../ext/SPIRV-Tools" ABSOLUTE)
# The optimizer's internal headers include the generated grammar table.
get_property(_LUISA_SPIRV_TOOLS_BUILD_DIR DIRECTORY "${_LUISA_SPIRV_TOOLS_DIR}" PROPERTY BINARY_DIR)
add_library(luisa-compute-spirv STATIC ${LUISA_COMPUTE_SPIRV_SOURCES})
add_dependencies(luisa-compute-spirv spirv-tools-tables)
set_target_properties(luisa-compute-spirv PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME luisa-spirv)
target_include_directories(luisa-compute-spirv PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${_LUISA_GLSLANG_DIR}>)
target_include_directories(luisa-compute-spirv PRIVATE
        "${_LUISA_SPIRV_TOOLS_DIR}"
        "${_LUISA_SPIRV_TOOLS_DIR}/source"
        "${_LUISA_SPIRV_TOOLS_BUILD_DIR}"
        ${CMAKE_CURRENT_LIST_DIR}/../../../ext/spirv-headers/include
        ${CMAKE_CURRENT_LIST_DIR}/../../../ext/spirv-headers/include/spirv/unified1)
target_link_libraries(luisa-compute-spirv PUBLIC
        luisa-compute-runtime
        luisa-compute-xir
        luisa-compute-shader-abi
        luisa-compute-shader-cost
        glslang
        SPIRV-Tools-opt)
if (NOT WIN32)
    target_compile_options(luisa-compute-spirv PUBLIC
            $<$<CXX_COMPILER_ID:Clang,AppleClang>:-fms-extensions>)
endif ()
target_precompile_headers(luisa-compute-spirv PRIVATE spirv_codegen/lc_spirv_pch.h)

# Keep build-time SPIR-V validation available even though the upstream
# SPIRV-Tools command-line executables are disabled in the bundled build.
add_executable(luisa_validate_spirv validate_spirv.cpp)
set_target_properties(luisa_validate_spirv PROPERTIES
        EXCLUDE_FROM_ALL TRUE
        EXCLUDE_FROM_DEFAULT_BUILD TRUE)
target_link_libraries(luisa_validate_spirv PRIVATE SPIRV-Tools-static)
