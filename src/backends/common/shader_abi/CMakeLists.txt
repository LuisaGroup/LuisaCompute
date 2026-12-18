# luisa-shader-abi: target-neutral shader binding metadata.
#
# `ShaderVariableType`/`Property` describe the device binding ABI of one shader
# argument (a DX root-signature table, a Vulkan descriptor set/binding), and
# `binding_to_arg`/`get_type_md5` are the neutral AST -> runtime-argument
# conversion and the artifact identity hash.  The legacy HLSL codegen, the native
# SPIR-V code generators and the native DX root-signature layout all consume this
# module, so it must never include or link `luisa-compute-hlsl-codegen` (nor DXC).
add_library(luisa-compute-shader-abi STATIC
        binding_to_arg.cpp
        binding_to_arg.h
        raster_plan.cpp
        raster_plan.h
        raster_draw.h
        shader_property.h
        type_md5.cpp
        type_md5.h)
set_target_properties(luisa-compute-shader-abi PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME luisa-shader-abi)
target_include_directories(luisa-compute-shader-abi PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
target_link_libraries(luisa-compute-shader-abi PUBLIC
        luisa-compute-runtime
        luisa-compute-core
        luisa-compute-vstl)