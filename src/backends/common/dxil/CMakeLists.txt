# luisa-dxil-codegen: native XIR -> DXIL code generation.
#
# This is the backend-neutral DXIL compiler used by the strict XIR DirectX
# profile (plans 01/05/08). It only consumes the public luisa::dxil::Builder
# facade: no HLSL source generator, no external DXC compiler/validator, no
# vendored LLVM/DXC header, no Win32 header and no common/hlsl header is visible
# to these translation units, so host tests link it directly and need no D3D12
# device to compile shaders.
file(GLOB LUISA_COMPUTE_DXIL_SOURCES CONFIGURE_DEPENDS dxil_codegen/*.cpp)
add_library(luisa-compute-dxil-codegen STATIC ${LUISA_COMPUTE_DXIL_SOURCES})
set_target_properties(luisa-compute-dxil-codegen PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME luisa-dxil-codegen)
target_include_directories(luisa-compute-dxil-codegen PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
  target_link_libraries(luisa-compute-dxil-codegen PUBLIC
          luisa-compute-ext-dxil-builder
          luisa-compute-runtime
          luisa-compute-xir
          luisa-compute-shader-abi
          luisa-compute-shader-cost)
target_precompile_headers(luisa-compute-dxil-codegen PRIVATE dxil_codegen/lc_dxil_codegen_pch.h)