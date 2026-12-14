luisa_compute_link_llvm_into_backend(hip
        COMPONENTS core amdgpucodegen amdgpuasmparser support targetparser irreader bitreader passes analysis linker bitwriter asmparser
        DEFINITIONS LUISA_COMPUTE_ENABLE_LLVM=1)
if (LUISA_COMPUTE_HIP_LINKED_LLVM)
    message(STATUS "Linking LLVM AMDGPU into the HIP backend")
    set(_luisa_hip_lld_hints "")
    if (DEFINED LLVM_CMAKE_DIR AND NOT LLVM_CMAKE_DIR STREQUAL "")
        list(APPEND _luisa_hip_lld_hints "${LLVM_CMAKE_DIR}/../lld")
    endif ()
    if (TARGET LLVMCore)
        get_target_property(_luisa_hip_llvm_inc LLVMCore INTERFACE_INCLUDE_DIRECTORIES)
        if (_luisa_hip_llvm_inc)
            list(GET _luisa_hip_llvm_inc 0 _luisa_hip_llvm_inc0)
            list(APPEND _luisa_hip_lld_hints "${_luisa_hip_llvm_inc0}/../lib/cmake/lld")
        endif ()
    endif ()
    if (DEFINED ENV{ROCM_PATH})
        list(APPEND _luisa_hip_lld_hints "$ENV{ROCM_PATH}/lib/llvm/lib/cmake/lld")
    endif ()
    find_package(LLD QUIET CONFIG HINTS ${_luisa_hip_lld_hints})
    if (LLD_FOUND AND TARGET lldELF AND TARGET lldCommon)
        message(STATUS "Linking LLD ELF into the HIP backend for direct HSACO linking")
        target_include_directories(luisa-compute-backend-hip AFTER PRIVATE ${LLD_INCLUDE_DIRS})
        target_link_libraries(luisa-compute-backend-hip PRIVATE lldELF lldCommon)
        target_compile_definitions(luisa-compute-backend-hip PRIVATE LUISA_COMPUTE_HIP_ENABLE_LLD=1)
    else ()
        message(STATUS "LLD ELF not found; relocatable HIP objects will link via HIPRTC")
    endif ()
    # find AMD OCML/OCKL device library bitcode
    set(HIP_OCML_SEARCH_PATHS
            /opt/rocm/amdgcn/bitcode
            $ENV{ROCM_PATH}/amdgcn/bitcode
    )
    find_file(HIP_OCML_FILE NAMES ocml.bc HINTS ${HIP_OCML_SEARCH_PATHS} NO_DEFAULT_PATH)
    find_file(HIP_OCKL_FILE NAMES ockl.bc HINTS ${HIP_OCML_SEARCH_PATHS} NO_DEFAULT_PATH)
    if (HIP_OCML_FILE AND HIP_OCKL_FILE)
        message(STATUS "Found AMD device libraries: ${HIP_OCML_FILE};${HIP_OCKL_FILE}")
    else ()
        message(FATAL_ERROR "Could not find AMD OCML/OCKL (ocml.bc and ockl.bc) in ${HIP_OCML_SEARCH_PATHS}")
    endif ()
    # Use luisa-embed-device-lib to embed OCML and the OCKL hostcall
    # implementation. Keep generated payloads in the build tree so the result
    # is derived from the selected ROCm installation without modifying tracked
    # source files.
    set(_hip_device_bitcode_cpp "${CMAKE_CURRENT_BINARY_DIR}/hip_codegen_llvm_device_bitcode.cpp")
    set(_hip_device_bitcode_h "${CMAKE_CURRENT_BINARY_DIR}/hip_codegen_llvm_device_bitcode.h")
    add_custom_command(
            OUTPUT "${_hip_device_bitcode_cpp}" "${_hip_device_bitcode_h}"
            COMMAND $<TARGET_FILE:luisa_embed_device_lib> ${HIP_OCML_FILE} ${HIP_OCKL_FILE}
            --unsigned --prefix luisa_compute_hip_
            -o "${_hip_device_bitcode_cpp}"
            -h "${_hip_device_bitcode_h}"
            DEPENDS luisa_embed_device_lib ${CMAKE_CURRENT_LIST_FILE} ${HIP_OCML_FILE} ${HIP_OCKL_FILE}
            COMMENT "Embedding AMD OCML/OCKL bitcode..."
            VERBATIM)
    add_custom_target(luisa-compute-backend-hip-embed-ocml
            DEPENDS "${_hip_device_bitcode_cpp}" "${_hip_device_bitcode_h}")
    add_dependencies(luisa-compute-backend-hip luisa-compute-backend-hip-embed-ocml)
    target_include_directories(luisa-compute-backend-hip BEFORE PRIVATE
            "${CMAKE_CURRENT_BINARY_DIR}")
    target_sources(luisa-compute-backend-hip PRIVATE
            "${_hip_device_bitcode_cpp}" "${_hip_device_bitcode_h}"
            hip_codegen_llvm.h
            hip_codegen_llvm.cpp
            hip_codegen_llvm_impl.h
            hip_codegen_llvm_impl.cpp
            hip_codegen_llvm_impl_type.cpp
            hip_codegen_llvm_impl_func.cpp
            hip_callable_abi.h
            hip_callable_abi.cpp
            hip_private_memory.h
            hip_private_memory.cpp
            hip_inlining_policy.h
            hip_inlining_policy.cpp
            hip_codegen_llvm_impl_inst.cpp
            hip_codegen_llvm_impl_cflow.cpp
            hip_codegen_llvm_impl_arith.cpp
            hip_floating_remainder.h
            hip_floating_remainder.cpp
            hip_codegen_llvm_impl_var.cpp
            hip_codegen_llvm_impl_resource.cpp
            hip_codegen_llvm_impl_cast.cpp
            hip_codegen_llvm_impl_atomic.cpp
            hip_codegen_llvm_impl_sreg.cpp
            hip_codegen_llvm_impl_const.cpp
            hip_codegen_llvm_impl_debug.cpp
            hip_codegen_llvm_impl_phi.cpp
            hip_codegen_llvm_impl_cta.cpp
            hip_codegen_llvm_impl_rq.cpp
            hip_llvm_pipeline.h
            hip_llvm_pipeline.cpp
    )

    # -----------------------------------------------------------------------
    # Compile HIPRT wrapper .hip -> per-arch .bc at build time.
    # Each architecture gets its own bitcode so arch-specific features
    # (e.g., hardware BVH stack on gfx1200/1201) are correctly compiled.
    # -----------------------------------------------------------------------
    set(LUISA_HIP_RT_WRAPPER_SOURCE ${CMAKE_CURRENT_LIST_DIR}/hiprt_device_wrapper.hip)
    # Include both the generated header dir and the source tree
    set(_HIPRT_WRAPPER_INCLUDE_ARGS -I ${LUISA_COMPUTE_HIPRT_SDK_INCLUDE_DIR} -I ${HIPRT_SOURCE_DIR})
    # The wrapper includes the header-only HIPRT traversal implementation. Track
    # the complete transitive header tree so ABI or stack-layout changes always
    # regenerate every per-architecture wrapper instead of reusing stale BC.
    file(GLOB_RECURSE _hiprt_wrapper_dependencies CONFIGURE_DEPENDS
            "${HIPRT_SOURCE_DIR}/hiprt/*.h"
            "${HIPRT_SOURCE_DIR}/hiprt/*.inl")
    # Build traversal for the same processors as the HIPRT builder. Compile
    # one wrapper per base architecture, just as HIPDevice strips the feature
    # suffix from gcnArchName before asking LLVM for the target processor.
    set(_hip_wrapper_archs "")
    foreach (_target IN LISTS _hiprt_gpu_archs)
        string(STRIP "${_target}" _target)
        if (_target STREQUAL "")
            continue()
        endif ()
        string(REGEX REPLACE ":.*$" "" _arch "${_target}")
        if (NOT _arch MATCHES "^gfx[0-9a-zA-Z_-]+$")
            message(FATAL_ERROR "Invalid HIPRT processor: ${_target}")
        endif ()
        list(APPEND _hip_wrapper_archs "${_arch}")
    endforeach ()
    list(REMOVE_DUPLICATES _hip_wrapper_archs)
    if (NOT _hip_wrapper_archs)
        message(FATAL_ERROR "HIPRT_GPU_ARCHS contains no AMDGPU processors")
    endif ()
    set(_wrapper_includes "")
    set(_wrapper_entries "")

    # Per-arch wrapper compilation and embedding
    set(_wrapper_bc_dir "${CMAKE_CURRENT_BINARY_DIR}")
    set(_wrapper_all_bcs "")
    set(_wrapper_all_embedded_sources "")

    foreach (_arch ${_hip_wrapper_archs})
        set(_wrapper_bc "${_wrapper_bc_dir}/hiprt_wrapper_${_arch}.bc")
        set(_wrapper_cpp "${_wrapper_bc_dir}/hiprt_wrapper_${_arch}_embedded.cpp")
        set(_wrapper_h "${_wrapper_bc_dir}/hiprt_wrapper_${_arch}_embedded.h")
        string(REPLACE "-" "_" _symbol_arch "${_arch}")
        set(_symbol "luisa_compute_hip_hiprt_wrapper_${_symbol_arch}")
        string(APPEND _wrapper_includes "#include \"hiprt_wrapper_${_arch}_embedded.h\"\n")
        string(APPEND _wrapper_entries "    {\"${_arch}\", ${_symbol}, &${_symbol}_size},\n")

        # Compile wrapper for this arch
        add_custom_command(
                OUTPUT "${_wrapper_bc}"
                COMMAND $<TARGET_FILE:luisa_hip_compile_wrapper>
                -i ${LUISA_HIP_RT_WRAPPER_SOURCE}
                -o "${_wrapper_bc}"
                -a "${_arch}"
                --define HIPRT_MATRIX_FRAME=1
                ${_HIPRT_WRAPPER_INCLUDE_ARGS}
                DEPENDS luisa_hip_compile_wrapper ${LUISA_HIP_RT_WRAPPER_SOURCE}
                        ${_hiprt_wrapper_dependencies}
                WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
                COMMENT "[HIPRT wrapper] Compiling for ${_arch}..."
                VERBATIM)

        # Embed the per-arch bitcode into C++ source
        add_custom_command(
                OUTPUT "${_wrapper_cpp}" "${_wrapper_h}"
                COMMAND $<TARGET_FILE:luisa_embed_device_lib>
                "${_wrapper_bc}"
                --unsigned --prefix luisa_compute_hip_
                -o "${_wrapper_cpp}"
                -h "${_wrapper_h}"
                DEPENDS luisa_embed_device_lib "${_wrapper_bc}"
                WORKING_DIRECTORY "${_wrapper_bc_dir}"
                COMMENT "[HIPRT wrapper] Embedding ${_arch} bitcode..."
                VERBATIM)

        list(APPEND _wrapper_all_bcs "${_wrapper_bc}")
        list(APPEND _wrapper_all_embedded_sources "${_wrapper_cpp}" "${_wrapper_h}")
    endforeach ()

    file(GENERATE OUTPUT "${_wrapper_bc_dir}/hiprt_wrapper_table.h"
            CONTENT "#pragma once
#include <string_view>
${_wrapper_includes}
namespace luisa::compute::hip {
struct HIPRTWrapper {
    std::string_view arch;
    const unsigned char *data;
    const unsigned long long *size;
};
inline constexpr HIPRTWrapper hiprt_wrappers[] = {
${_wrapper_entries}};
inline const HIPRTWrapper *find_hiprt_wrapper(std::string_view arch) noexcept {
    for (auto &&entry : hiprt_wrappers) {
        if (entry.arch == arch) { return &entry; }
    }
    return nullptr;
}
}
")
    add_custom_target(luisa-compute-backend-hip-embed-wrapper
            DEPENDS ${_wrapper_all_bcs} ${_wrapper_all_embedded_sources})
    add_dependencies(luisa-compute-backend-hip luisa-compute-backend-hip-embed-wrapper)
    target_sources(luisa-compute-backend-hip PRIVATE ${_wrapper_all_embedded_sources})

endif ()
