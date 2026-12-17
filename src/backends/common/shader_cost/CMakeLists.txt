add_library(luisa-compute-shader-cost STATIC
        shader_cost_types.h
        opcode_cost_table.h
        opcode_cost_table.cpp
        cost_report_serializer.h
        cost_report_serializer.cpp
        xir_cost_bridge.h
        xir_cost_bridge.cpp
        oracle_scoring.h
        ptx_cost_analyzer.h
        ptx_cost_analyzer.cpp)
set_target_properties(luisa-compute-shader-cost PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME luisa-shader-cost)
target_include_directories(luisa-compute-shader-cost PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)
target_link_libraries(luisa-compute-shader-cost PUBLIC
        luisa-compute-runtime
        luisa-compute-core
        luisa-compute-vstl)
if (TARGET luisa-compute-xir)
    target_link_libraries(luisa-compute-shader-cost PUBLIC luisa-compute-xir)
endif ()
