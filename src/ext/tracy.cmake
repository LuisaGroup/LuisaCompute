# Tracy host-profiler shared library (upstream submodule at src/ext/tracy).
# This target is intentionally standalone: luisa-compute-core and the backends
# resolve the Tracy C API dynamically at runtime and must never link it.
set(LUISA_TRACY_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tracy")
if (NOT EXISTS "${LUISA_TRACY_SOURCE_DIR}/public/TracyClient.cpp")
    message(FATAL_ERROR
            "The tracy submodule is missing. Run "
            "'git submodule update --init src/ext/tracy'.")
endif ()

add_library(luisa-compute-ext-tracy SHARED
        "${LUISA_TRACY_SOURCE_DIR}/public/TracyClient.cpp")
target_compile_definitions(luisa-compute-ext-tracy PRIVATE TRACY_ENABLE=1 TRACY_EXPORTS=1)
target_include_directories(luisa-compute-ext-tracy SYSTEM PRIVATE
        "${LUISA_TRACY_SOURCE_DIR}/public")
target_compile_features(luisa-compute-ext-tracy PRIVATE cxx_std_17)
set_target_properties(luisa-compute-ext-tracy PROPERTIES
        OUTPUT_NAME luisa-tracy
        UNITY_BUILD OFF
        POSITION_INDEPENDENT_CODE ON)
if (WIN32)
    target_link_libraries(luisa-compute-ext-tracy PRIVATE
            ws2_32 dbghelp advapi32 user32 secur32)
elseif (UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(luisa-compute-ext-tracy PRIVATE
            ${CMAKE_DL_LIBS} Threads::Threads)
endif ()
install(TARGETS luisa-compute-ext-tracy
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
