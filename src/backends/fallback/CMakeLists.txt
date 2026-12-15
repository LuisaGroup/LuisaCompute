# LLVMConfig.cmake exports its build-time CMAKE_MSVC_RUNTIME_LIBRARY into the
# including directory. Preserve the project's value across this dependency
# probe: otherwise a later LLVM consumer could mistake LLVM's leaked setting
# for the project's own CRT selection and turn its ABI check into a tautology.
set(_luisa_fallback_had_msvc_runtime_library FALSE)
if (DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(_luisa_fallback_had_msvc_runtime_library TRUE)
    set(_luisa_fallback_project_msvc_runtime_library
            "${CMAKE_MSVC_RUNTIME_LIBRARY}")
endif ()
find_package(LLVM CONFIG)
if (_luisa_fallback_had_msvc_runtime_library)
    set(CMAKE_MSVC_RUNTIME_LIBRARY
            "${_luisa_fallback_project_msvc_runtime_library}")
else ()
    unset(CMAKE_MSVC_RUNTIME_LIBRARY)
endif ()
find_package(embree CONFIG)

if (NOT LLVM_FOUND OR NOT embree_FOUND)
    if (LUISA_COMPUTE_CHECK_BACKEND_DEPENDENCIES)
        if (NOT LLVM_FOUND)
            message(WARNING "LLVM not found. Fallback backend will not be built.")
        endif ()
        if (NOT embree_FOUND)
            message(WARNING "Embree not found. Fallback backend will not be built.")
        endif ()
        return()
    endif ()
    message(FATAL_ERROR "LLVM or Embree not found for the fallback backend.")
endif ()

message(STATUS "Build with fallback CPU backend (LLVM ${LLVM_PACKAGE_VERSION}, Embree ${embree_VERSION})")

separate_arguments(_luisa_fallback_llvm_definitions NATIVE_COMMAND
        "${LLVM_DEFINITIONS}")

# ---------------------------------------------------------------------------
# Code generation libraries
# ---------------------------------------------------------------------------
add_library(luisa-compute-fallback-schedule STATIC
        schedule/block_barrier.cpp
        schedule/buffer_read_latency_hiding.cpp
        schedule/predicated_if_conversion.cpp
        schedule/loop_unswitch.cpp
        schedule/schedule_ir.cpp
        schedule/warp_uniformity.cpp
        schedule/xir_to_schedule.cpp)
target_compile_features(luisa-compute-fallback-schedule PUBLIC cxx_std_20)
target_include_directories(luisa-compute-fallback-schedule PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/schedule)
target_link_libraries(luisa-compute-fallback-schedule PUBLIC
        luisa-compute-xir)
set_target_properties(luisa-compute-fallback-schedule PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        UNITY_BUILD OFF)

set(LUISA_FALLBACK_LLVM_CODEGEN_SOURCES
        llvm/llvm_schedule_codegen.cpp
        llvm/llvm_schedule_codegen_cooperative.cpp
        llvm/llvm_schedule_emitter_bindless.cpp
        llvm/llvm_schedule_emitter_bindless_texture.cpp
        llvm/llvm_schedule_emitter_bindless_texture_helpers.cpp
        llvm/llvm_schedule_emitter.cpp
        llvm/llvm_schedule_emitter_arithmetic.cpp
        llvm/llvm_schedule_emitter_arithmetic_ops.cpp
        llvm/llvm_schedule_emitter_accel.cpp
        llvm/llvm_schedule_emitter_build.cpp
        llvm/llvm_schedule_emitter_callable.cpp
        llvm/llvm_schedule_emitter_collectives.cpp
        llvm/llvm_schedule_emitter_cooperative.cpp
        llvm/llvm_schedule_emitter_control.cpp
        llvm/llvm_schedule_emitter_debug.cpp
        llvm/llvm_schedule_emitter_direct.cpp
        llvm/llvm_schedule_emitter_memory.cpp
        llvm/llvm_schedule_emitter_resource.cpp
        llvm/llvm_schedule_emitter_mma.cpp
        llvm/llvm_schedule_emitter_texture.cpp
        llvm/llvm_schedule_emitter_terminators.cpp
        llvm/llvm_schedule_emitter_local_regions.cpp
        llvm/llvm_schedule_emitter_predication.cpp
        llvm/llvm_schedule_emitter_state.cpp
        llvm/llvm_schedule_emitter_structured_loop.cpp
        llvm/llvm_schedule_emitter_ray_query_analysis.cpp
        llvm/llvm_schedule_emitter_ray_query.cpp
        llvm/llvm_schedule_emitter_ray_query_filter.cpp
        llvm/llvm_schedule_emitter_ray_query_pipeline.cpp
        llvm/llvm_schedule_emitter_ray_query_packet.cpp)
# Keep the hand-written code generator reviewable. Generated sources are not
# part of this list; a focused lowering unit that grows past this budget must
# be split by responsibility before more functionality is added to it.
foreach (_luisa_fallback_codegen_source IN LISTS LUISA_FALLBACK_LLVM_CODEGEN_SOURCES)
    file(STRINGS
            "${CMAKE_CURRENT_SOURCE_DIR}/${_luisa_fallback_codegen_source}"
            _luisa_fallback_codegen_lines)
    list(LENGTH _luisa_fallback_codegen_lines _luisa_fallback_codegen_line_count)
    if (_luisa_fallback_codegen_line_count GREATER 2000)
        message(FATAL_ERROR
                "Fallback LLVM source ${_luisa_fallback_codegen_source} has "
                "${_luisa_fallback_codegen_line_count} non-empty lines; split it "
                "before exceeding the 2000-line review budget.")
    endif ()
endforeach ()
unset(_luisa_fallback_codegen_source)
unset(_luisa_fallback_codegen_lines)
unset(_luisa_fallback_codegen_line_count)

if (LLVM_LINK_LLVM_DYLIB AND TARGET LLVM)
    set(_luisa_fallback_llvm_libraries LLVM)
else ()
    llvm_map_components_to_libnames(_luisa_fallback_llvm_libraries
            core
            irreader # REQUIRED for llvm::parseIR in fallback_tex_compress.cpp
            support
            analysis
            passes
            executionengine
            orcjit
            nativecodegen)
endif ()

add_library(luisa-compute-fallback-llvm STATIC
        ../common/llvm_native_math.cpp
        ../common/llvm_native_math_atan2.cpp
        ../common/llvm_native_math_fast_exp_log.cpp
        ../common/llvm_native_math_fast_inverse_trig.cpp
        ../common/llvm_native_math_fast_trig.cpp
        ../common/llvm_native_math_hyperbolic.cpp
        ../common/llvm_native_math_pow.cpp
        ../common/llvm_native_math_precise_exp_log.cpp
        ../common/llvm_native_math_precise_inverse_trig.cpp
        ../common/llvm_native_math_precise_trig.cpp
        ../common/llvm_native_math_range_reduction.cpp
        llvm/llvm_jit.cpp
        ${LUISA_FALLBACK_LLVM_CODEGEN_SOURCES}
        llvm/llvm_value_layout.cpp
        llvm/llvm_warp_collectives.cpp)
target_compile_features(luisa-compute-fallback-llvm PUBLIC cxx_std_20)
target_include_directories(luisa-compute-fallback-llvm
        PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../common
        ${CMAKE_CURRENT_SOURCE_DIR}/llvm
        ${CMAKE_CURRENT_SOURCE_DIR}/schedule)
target_include_directories(luisa-compute-fallback-llvm SYSTEM PUBLIC
        ${LLVM_INCLUDE_DIRS})
luisa_compute_get_llvm_static_crt_libraries(
        luisa-compute-fallback-llvm _luisa_fallback_llvm_static_crt_libraries)
target_link_libraries(luisa-compute-fallback-llvm
        PUBLIC luisa-compute-fallback-schedule
        PRIVATE ${_luisa_fallback_llvm_static_crt_libraries}
        ${_luisa_fallback_llvm_libraries}
        embree)
# Public LLVM headers require the same ABI definitions in their consumers.
# In particular, LLVM 21 enables EXPERIMENTAL_KEY_INSTRUCTIONS in its SDK.
target_compile_definitions(luisa-compute-fallback-llvm
        PUBLIC ${_luisa_fallback_llvm_definitions}
        PRIVATE LUISA_COMPUTE_FALLBACK_EMBREE_VERSION=${embree_VERSION_MAJOR})
# LLVM's C++ ABI includes its RTTI mode; match the selected LLVM package the
# same way luisa_compute_link_llvm_into_backend() does.
if (DEFINED LLVM_ENABLE_RTTI AND NOT LLVM_ENABLE_RTTI)
    if (MSVC)
        target_compile_options(luisa-compute-fallback-llvm PRIVATE /GR-)
    else ()
        target_compile_options(luisa-compute-fallback-llvm PRIVATE
                "$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang,GNU>:-fno-rtti>")
    endif ()
endif ()
set_target_properties(luisa-compute-fallback-llvm PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        UNITY_BUILD OFF)

add_library(luisa-compute-fallback-compiler STATIC
        fallback_compiler.cpp)
target_compile_features(luisa-compute-fallback-compiler PUBLIC cxx_std_20)
target_include_directories(luisa-compute-fallback-compiler PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(luisa-compute-fallback-compiler PUBLIC
        luisa-compute-fallback-llvm)
set_target_properties(luisa-compute-fallback-compiler PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        UNITY_BUILD OFF)

# ---------------------------------------------------------------------------
# Backend module
# ---------------------------------------------------------------------------
luisa_compute_add_backend(fallback MODEL VECTOR_CPU SOURCES
        fallback_accel.cpp
        fallback_accel_motion.cpp
        fallback_bindless_array.cpp
        fallback_buffer.cpp
        fallback_curve.cpp
        fallback_device.cpp
        fallback_event.cpp
        fallback_host_texture.cpp
        fallback_mesh.cpp
        fallback_motion_instance.cpp
        fallback_procedural_primitive.cpp
        fallback_shader.cpp
        fallback_tex_compress.cpp
        fallback_texture.cpp
        fallback_texture_bc.cpp
        fallback_tile.cpp
        fallback_stream.cpp
        fallback_thread_pool.cpp
        # Keep these append-only specializations last so existing narrow
        # runtime object order and hot-code layout remain stable.
        fallback_accel_ray_query.cpp
        fallback_accel_ray_query_triangle.cpp
        fallback_accel_ray_query_status.cpp
        fallback_accel_ray_query_filter_pipeline.cpp
        fallback_swapchain.cpp
        ../common/embree_accel_archive.cpp
        ../common/default_binary_io.cpp)
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # Keep the optional W8/W16 ray-query filter from contributing a small
    # .text.unlikely partition ahead of the established narrow hot text. On
    # GCC that 65-byte split shifts every narrow callback by 128 bytes and is
    # measurably harmful even though their machine code is otherwise equal.
    set_source_files_properties(
            fallback_accel_ray_query.cpp
            fallback_accel_ray_query_triangle.cpp
            fallback_accel_ray_query_status.cpp
            fallback_accel_ray_query_filter_pipeline.cpp
            PROPERTIES COMPILE_OPTIONS "-fno-reorder-blocks-and-partition")
endif ()
target_compile_definitions(luisa-compute-backend-fallback PRIVATE
        LUISA_COMPUTE_FALLBACK_EMBREE_VERSION=${embree_VERSION_MAJOR})
target_link_libraries(luisa-compute-backend-fallback PRIVATE
        luisa-compute-fallback-compiler
        luisa::tile-xir
        embree)
if (LUISA_COMPUTE_ENABLE_GUI AND NOT APPLE)
    target_link_libraries(luisa-compute-backend-fallback PRIVATE
            luisa-compute-vulkan-swapchain)
endif ()
if (EMBREE_TASKING_SYSTEM STREQUAL "TBB" AND TARGET TBB::tbb)
    target_link_libraries(luisa-compute-backend-fallback PRIVATE TBB::tbb)
    target_compile_definitions(luisa-compute-backend-fallback PRIVATE
            LUISA_COMPUTE_FALLBACK_HAS_TBB_SCHEDULER_HANDLE=1)
else ()
    target_compile_definitions(luisa-compute-backend-fallback PRIVATE
            LUISA_COMPUTE_FALLBACK_HAS_TBB_SCHEDULER_HANDLE=0)
endif ()
set_target_properties(luisa-compute-backend-fallback PROPERTIES
        UNITY_BUILD OFF)
