add_library(luisa-compute-ext INTERFACE)

if ((APPLE AND LUISA_COMPUTE_ENABLE_METAL4) OR
        LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_OPTIX_IR)
    # LLVMConfig exports its own CRT choice. Do not let it change the
    # directory default inherited by the remaining third-party targets.
    set(LUISA_LLVM_DOWNGRADE_MSVC_RUNTIME_WAS_DEFINED FALSE)
    if (DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
        set(LUISA_LLVM_DOWNGRADE_MSVC_RUNTIME_WAS_DEFINED TRUE)
        set(LUISA_LLVM_DOWNGRADE_MSVC_RUNTIME "${CMAKE_MSVC_RUNTIME_LIBRARY}")
    endif ()
    find_package(LLVM CONFIG REQUIRED)
    if (LUISA_LLVM_DOWNGRADE_MSVC_RUNTIME_WAS_DEFINED)
        set(CMAKE_MSVC_RUNTIME_LIBRARY "${LUISA_LLVM_DOWNGRADE_MSVC_RUNTIME}")
    else ()
        unset(CMAKE_MSVC_RUNTIME_LIBRARY)
    endif ()
    unset(LUISA_LLVM_DOWNGRADE_MSVC_RUNTIME_WAS_DEFINED)
    unset(LUISA_LLVM_DOWNGRADE_MSVC_RUNTIME)
    if (NOT (LLVM_VERSION_MAJOR EQUAL 22 OR LLVM_VERSION_MAJOR EQUAL 23))
        message(FATAL_ERROR
                "The in-tree llvm-downgrade sources require LLVM 22 or 23, "
                "but LLVM ${LLVM_PACKAGE_VERSION} was found. Point LLVM_DIR at LLVM 22 or 23.")
    endif ()
    # LLVM may have been configured on a generic Unix host while targeting
    # iOS, in which case its exported LLVMSupport target carries a standalone
    # librt dependency. iOS provides those APIs from libSystem and has no
    # librt archive, so remove the invalid dependency before this static
    # target captures LLVM's transitive link interface.
    if (CMAKE_SYSTEM_NAME STREQUAL "iOS" AND TARGET LLVMSupport)
        get_target_property(_luisa_llvm_support_link_libraries
                LLVMSupport INTERFACE_LINK_LIBRARIES)
        if (_luisa_llvm_support_link_libraries)
            list(FILTER _luisa_llvm_support_link_libraries
                    EXCLUDE REGEX "^rt$")
            set_property(TARGET LLVMSupport PROPERTY
                    INTERFACE_LINK_LIBRARIES
                    "${_luisa_llvm_support_link_libraries}")
        endif ()
    endif ()

    set(LUISA_LLVM_DOWNGRADE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llvm-downgrade")
    set(LUISA_LLVM_DOWNGRADE_PATCH
            "${CMAKE_CURRENT_SOURCE_DIR}/llvm-downgrade-llvm22-air.patch")
    set(LUISA_LLVM_DOWNGRADE_EXPECTED_COMMIT
            "9a9505f992c02b5e8dea642bceef71a3da46fe30")
    set(LUISA_LLVM_DOWNGRADE_EXPECTED_SOURCE_FINGERPRINT
            "8e6f275216c0b3b809df0cde394d1848856f5d3ff69dab8ec472e5667735bf43")
    if (NOT EXISTS "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/src/BitcodeWriter140.cpp")
        message(FATAL_ERROR
                "The llvm-downgrade submodule is missing. Run "
                "'git submodule update --init src/ext/llvm-downgrade'.")
    endif ()

    file(GLOB_RECURSE LUISA_LLVM_DOWNGRADE_MIRROR_INPUTS CONFIGURE_DEPENDS
            LIST_DIRECTORIES false
            "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/CMakeLists.txt"
            "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/LICENSE.TXT"
            "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/README.md"
            "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/common/*"
            "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/include/*"
            "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/src/*"
            "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/test/*"
            "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/tools/*")
    list(SORT LUISA_LLVM_DOWNGRADE_MIRROR_INPUTS)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            "${LUISA_LLVM_DOWNGRADE_PATCH}"
            ${LUISA_LLVM_DOWNGRADE_MIRROR_INPUTS})

    find_package(Git REQUIRED)
    if (EXISTS "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/.git")
        execute_process(
                COMMAND "${CMAKE_COMMAND}" -E env
                --unset=GIT_DIR --unset=GIT_WORK_TREE
                "${GIT_EXECUTABLE}" -C "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}"
                rev-parse --verify HEAD
                RESULT_VARIABLE LUISA_LLVM_DOWNGRADE_HEAD_RESULT
                OUTPUT_VARIABLE LUISA_LLVM_DOWNGRADE_HEAD
                ERROR_VARIABLE LUISA_LLVM_DOWNGRADE_HEAD_ERROR
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (NOT LUISA_LLVM_DOWNGRADE_HEAD_RESULT EQUAL 0)
            message(FATAL_ERROR
                    "Failed to inspect the llvm-downgrade submodule revision.\n"
                    "${LUISA_LLVM_DOWNGRADE_HEAD_ERROR}")
        endif ()
        if (NOT LUISA_LLVM_DOWNGRADE_HEAD STREQUAL
                LUISA_LLVM_DOWNGRADE_EXPECTED_COMMIT)
            message(FATAL_ERROR
                    "The llvm-downgrade submodule is at "
                    "${LUISA_LLVM_DOWNGRADE_HEAD}, but LuisaCompute requires "
                    "${LUISA_LLVM_DOWNGRADE_EXPECTED_COMMIT}.")
        endif ()
        execute_process(
                COMMAND "${CMAKE_COMMAND}" -E env
                --unset=GIT_DIR --unset=GIT_WORK_TREE
                "${GIT_EXECUTABLE}" -C "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}"
                status --porcelain=v1 --untracked-files=all
                RESULT_VARIABLE LUISA_LLVM_DOWNGRADE_STATUS_RESULT
                OUTPUT_VARIABLE LUISA_LLVM_DOWNGRADE_STATUS
                ERROR_VARIABLE LUISA_LLVM_DOWNGRADE_STATUS_ERROR
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (NOT LUISA_LLVM_DOWNGRADE_STATUS_RESULT EQUAL 0)
            message(FATAL_ERROR
                    "Failed to inspect the llvm-downgrade submodule status.\n"
                    "${LUISA_LLVM_DOWNGRADE_STATUS_ERROR}")
        endif ()
        if (NOT LUISA_LLVM_DOWNGRADE_STATUS STREQUAL "")
            message(FATAL_ERROR
                    "The llvm-downgrade submodule must be pristine. Found:\n"
                    "${LUISA_LLVM_DOWNGRADE_STATUS}")
        endif ()
    endif ()

    set(LUISA_LLVM_DOWNGRADE_FINGERPRINT_INPUT
            "base:${LUISA_LLVM_DOWNGRADE_EXPECTED_COMMIT}\n")
    foreach (LUISA_LLVM_DOWNGRADE_INPUT IN LISTS
            LUISA_LLVM_DOWNGRADE_MIRROR_INPUTS)
        file(RELATIVE_PATH LUISA_LLVM_DOWNGRADE_INPUT_RELATIVE
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}"
                "${LUISA_LLVM_DOWNGRADE_INPUT}")
        # Git may check these text sources out as CRLF on Windows. Validate
        # their canonical contents, then prepare the same LF mirror everywhere.
        file(READ "${LUISA_LLVM_DOWNGRADE_INPUT}" LUISA_LLVM_DOWNGRADE_INPUT_TEXT)
        string(REPLACE "\r\n" "\n" LUISA_LLVM_DOWNGRADE_INPUT_TEXT
                "${LUISA_LLVM_DOWNGRADE_INPUT_TEXT}")
        string(SHA256 LUISA_LLVM_DOWNGRADE_INPUT_SHA256
                "${LUISA_LLVM_DOWNGRADE_INPUT_TEXT}")
        string(APPEND LUISA_LLVM_DOWNGRADE_FINGERPRINT_INPUT
                "${LUISA_LLVM_DOWNGRADE_INPUT_RELATIVE}:"
                "${LUISA_LLVM_DOWNGRADE_INPUT_SHA256}\n")
    endforeach ()
    string(SHA256 LUISA_LLVM_DOWNGRADE_SOURCE_FINGERPRINT
            "${LUISA_LLVM_DOWNGRADE_FINGERPRINT_INPUT}")
    if (NOT LUISA_LLVM_DOWNGRADE_SOURCE_FINGERPRINT STREQUAL
            LUISA_LLVM_DOWNGRADE_EXPECTED_SOURCE_FINGERPRINT)
        message(FATAL_ERROR
                "The llvm-downgrade source contents do not match pinned commit "
                "${LUISA_LLVM_DOWNGRADE_EXPECTED_COMMIT}. Expected source "
                "fingerprint ${LUISA_LLVM_DOWNGRADE_EXPECTED_SOURCE_FINGERPRINT}, "
                "found ${LUISA_LLVM_DOWNGRADE_SOURCE_FINGERPRINT}.")
    endif ()
    file(READ "${LUISA_LLVM_DOWNGRADE_PATCH}" LUISA_LLVM_DOWNGRADE_PATCH_TEXT)
    string(REPLACE "\r\n" "\n" LUISA_LLVM_DOWNGRADE_PATCH_TEXT
            "${LUISA_LLVM_DOWNGRADE_PATCH_TEXT}")
    string(SHA256 LUISA_LLVM_DOWNGRADE_PATCH_SHA256
            "${LUISA_LLVM_DOWNGRADE_PATCH_TEXT}")
    string(APPEND LUISA_LLVM_DOWNGRADE_FINGERPRINT_INPUT
            "overlay:${LUISA_LLVM_DOWNGRADE_PATCH_SHA256}\n")
    string(SHA256 LUISA_LLVM_DOWNGRADE_FINGERPRINT
            "${LUISA_LLVM_DOWNGRADE_FINGERPRINT_INPUT}")

    # Keep the pinned third-party checkout pristine. The LLVM 22/23 and AIR typed-
    # pointer extensions live in the parent repository as a reviewable patch,
    # which is applied to a disposable copy in the build tree. Reuse a matching
    # mirror so ordinary reconfiguration does not invalidate its object files.
    set(LUISA_LLVM_DOWNGRADE_DIR
            "${CMAKE_CURRENT_BINARY_DIR}/llvm-downgrade-llvm${LLVM_VERSION_MAJOR}-air")
    set(LUISA_LLVM_DOWNGRADE_FINGERPRINT_FILE
            "${LUISA_LLVM_DOWNGRADE_DIR}/.luisa-source-fingerprint")
    set(LUISA_LLVM_DOWNGRADE_REFRESH_MIRROR ON)
    if (EXISTS "${LUISA_LLVM_DOWNGRADE_FINGERPRINT_FILE}")
        file(READ "${LUISA_LLVM_DOWNGRADE_FINGERPRINT_FILE}"
                LUISA_LLVM_DOWNGRADE_CACHED_FINGERPRINT)
        string(STRIP "${LUISA_LLVM_DOWNGRADE_CACHED_FINGERPRINT}"
                LUISA_LLVM_DOWNGRADE_CACHED_FINGERPRINT)
        if (LUISA_LLVM_DOWNGRADE_CACHED_FINGERPRINT STREQUAL
                LUISA_LLVM_DOWNGRADE_FINGERPRINT)
            set(LUISA_LLVM_DOWNGRADE_REFRESH_MIRROR OFF)
        endif ()
    endif ()
    if (LUISA_LLVM_DOWNGRADE_REFRESH_MIRROR)
        file(REMOVE_RECURSE "${LUISA_LLVM_DOWNGRADE_DIR}")
        file(MAKE_DIRECTORY "${LUISA_LLVM_DOWNGRADE_DIR}")
        file(COPY
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/CMakeLists.txt"
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/LICENSE.TXT"
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/README.md"
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/common"
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/include"
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/src"
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/test"
                "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}/tools"
                DESTINATION "${LUISA_LLVM_DOWNGRADE_DIR}")
        foreach (LUISA_LLVM_DOWNGRADE_INPUT IN LISTS
                LUISA_LLVM_DOWNGRADE_MIRROR_INPUTS)
            file(RELATIVE_PATH LUISA_LLVM_DOWNGRADE_INPUT_RELATIVE
                    "${LUISA_LLVM_DOWNGRADE_SOURCE_DIR}"
                    "${LUISA_LLVM_DOWNGRADE_INPUT}")
            file(READ "${LUISA_LLVM_DOWNGRADE_INPUT}" LUISA_LLVM_DOWNGRADE_INPUT_TEXT)
            string(REPLACE "\r\n" "\n" LUISA_LLVM_DOWNGRADE_INPUT_TEXT
                    "${LUISA_LLVM_DOWNGRADE_INPUT_TEXT}")
            file(WRITE "${LUISA_LLVM_DOWNGRADE_DIR}/${LUISA_LLVM_DOWNGRADE_INPUT_RELATIVE}"
                    "${LUISA_LLVM_DOWNGRADE_INPUT_TEXT}")
        endforeach ()
        set(LUISA_LLVM_DOWNGRADE_MIRROR_PATCH
                "${LUISA_LLVM_DOWNGRADE_DIR}/.luisa-llvm22-23-air.patch")
        file(WRITE "${LUISA_LLVM_DOWNGRADE_MIRROR_PATCH}"
                "${LUISA_LLVM_DOWNGRADE_PATCH_TEXT}")
        set(LUISA_LLVM_DOWNGRADE_GIT_ENV
                "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}")
        execute_process(
                COMMAND "${CMAKE_COMMAND}" -E env
                --unset=GIT_DIR --unset=GIT_WORK_TREE
                "${LUISA_LLVM_DOWNGRADE_GIT_ENV}"
                "${GIT_EXECUTABLE}" -c core.autocrlf=false apply --check --whitespace=nowarn
                "${LUISA_LLVM_DOWNGRADE_MIRROR_PATCH}"
                WORKING_DIRECTORY "${LUISA_LLVM_DOWNGRADE_DIR}"
                RESULT_VARIABLE LUISA_LLVM_DOWNGRADE_PATCH_CHECK_RESULT
                OUTPUT_VARIABLE LUISA_LLVM_DOWNGRADE_PATCH_CHECK_OUTPUT
                ERROR_VARIABLE LUISA_LLVM_DOWNGRADE_PATCH_CHECK_ERROR)
        if (NOT LUISA_LLVM_DOWNGRADE_PATCH_CHECK_RESULT EQUAL 0)
            message(FATAL_ERROR
                    "The LuisaCompute llvm-downgrade patch no longer applies to "
                    "the pinned submodule.\n"
                    "${LUISA_LLVM_DOWNGRADE_PATCH_CHECK_OUTPUT}"
                    "${LUISA_LLVM_DOWNGRADE_PATCH_CHECK_ERROR}")
        endif ()
        execute_process(
                COMMAND "${CMAKE_COMMAND}" -E env
                --unset=GIT_DIR --unset=GIT_WORK_TREE
                "${LUISA_LLVM_DOWNGRADE_GIT_ENV}"
                "${GIT_EXECUTABLE}" -c core.autocrlf=false apply --whitespace=nowarn
                "${LUISA_LLVM_DOWNGRADE_MIRROR_PATCH}"
                WORKING_DIRECTORY "${LUISA_LLVM_DOWNGRADE_DIR}"
                RESULT_VARIABLE LUISA_LLVM_DOWNGRADE_PATCH_RESULT
                OUTPUT_VARIABLE LUISA_LLVM_DOWNGRADE_PATCH_OUTPUT
                ERROR_VARIABLE LUISA_LLVM_DOWNGRADE_PATCH_ERROR)
        if (NOT LUISA_LLVM_DOWNGRADE_PATCH_RESULT EQUAL 0)
            message(FATAL_ERROR
                    "Failed to prepare the patched llvm-downgrade sources.\n"
                    "${LUISA_LLVM_DOWNGRADE_PATCH_OUTPUT}"
                    "${LUISA_LLVM_DOWNGRADE_PATCH_ERROR}")
        endif ()
        file(WRITE "${LUISA_LLVM_DOWNGRADE_FINGERPRINT_FILE}"
                "${LUISA_LLVM_DOWNGRADE_FINGERPRINT}\n")
    endif ()

    add_library(luisa-compute-ext-llvm-downgrade STATIC
            llvm_downgrade.h
            ${LUISA_LLVM_DOWNGRADE_DIR}/common/legacy_opts.cpp
            ${LUISA_LLVM_DOWNGRADE_DIR}/src/PointerRewriter.cpp
            ${LUISA_LLVM_DOWNGRADE_DIR}/src/PointerRewriter.h)
    if (APPLE AND LUISA_COMPUTE_ENABLE_METAL4)
        target_sources(luisa-compute-ext-llvm-downgrade PRIVATE
                llvm_downgrade.cpp
                ${LUISA_LLVM_DOWNGRADE_DIR}/src/BitcodeWriter140.cpp
                ${LUISA_LLVM_DOWNGRADE_DIR}/src/ModuleRewriter140.cpp
                ${LUISA_LLVM_DOWNGRADE_DIR}/src/ValueEnumerator140.cpp
                ${LUISA_LLVM_DOWNGRADE_DIR}/src/ValueEnumerator140.h)
        target_compile_definitions(luisa-compute-ext-llvm-downgrade PRIVATE LLVMDG_HAS_140=1)
    endif ()
    if (LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_OPTIX_IR)
        target_sources(luisa-compute-ext-llvm-downgrade PRIVATE
                llvm_downgrade70.cpp
                ${LUISA_LLVM_DOWNGRADE_DIR}/src/BitcodeWriter70.cpp
                ${LUISA_LLVM_DOWNGRADE_DIR}/src/ModuleRewriter70.cpp
                ${LUISA_LLVM_DOWNGRADE_DIR}/src/ValueEnumerator70.cpp
                ${LUISA_LLVM_DOWNGRADE_DIR}/src/ValueEnumerator70.h)
    endif ()
    # The embedding wrappers deliberately preserve the pre-C-API fatal-error
    # contract: do not let upstream writer exceptions escape their boundaries.
    target_compile_definitions(luisa-compute-ext-llvm-downgrade PRIVATE
            LLVMDG_ABORT_ON_ERROR=1)
    target_include_directories(luisa-compute-ext-llvm-downgrade
            BEFORE PRIVATE ${LUISA_LLVM_DOWNGRADE_DIR}/include)
    target_include_directories(luisa-compute-ext-llvm-downgrade
            PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${LUISA_LLVM_DOWNGRADE_DIR}/src
            ${LUISA_LLVM_DOWNGRADE_DIR}/common
            ${LLVM_INCLUDE_DIRS})
    separate_arguments(LUISA_LLVM_DOWNGRADE_DEFINITIONS NATIVE_COMMAND "${LLVM_DEFINITIONS}")
    target_compile_options(luisa-compute-ext-llvm-downgrade PRIVATE
            ${LUISA_LLVM_DOWNGRADE_DEFINITIONS})
    if (MSVC)
        target_compile_options(luisa-compute-ext-llvm-downgrade PRIVATE
                "/FI${LUISA_LLVM_DOWNGRADE_DIR}/common/LegacyOpts.h")
    else ()
        target_compile_options(luisa-compute-ext-llvm-downgrade PRIVATE
                -include ${LUISA_LLVM_DOWNGRADE_DIR}/common/LegacyOpts.h)
    endif ()
    if (NOT LLVM_ENABLE_RTTI)
        if (MSVC)
            target_compile_options(luisa-compute-ext-llvm-downgrade PRIVATE /GR-)
        else ()
            target_compile_options(luisa-compute-ext-llvm-downgrade PRIVATE -fno-rtti)
        endif ()
    endif ()
    target_compile_features(luisa-compute-ext-llvm-downgrade PUBLIC cxx_std_20)
    set_target_properties(luisa-compute-ext-llvm-downgrade PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            FOLDER ext
            OUTPUT_NAME luisa-ext-llvm-downgrade)
    if (LLVM_LINK_LLVM_DYLIB AND TARGET LLVM)
        # Share LLVM state with the AIR emitter and other linked consumers.
        set(LUISA_LLVM_DOWNGRADE_LIBS LLVM)
    else ()
        llvm_map_components_to_libnames(LUISA_LLVM_DOWNGRADE_LIBS
                bitwriter core support transformutils)
    endif ()
    target_link_libraries(luisa-compute-ext-llvm-downgrade
            PRIVATE ${LUISA_LLVM_DOWNGRADE_LIBS})
endif ()

find_package(Threads REQUIRED)
target_link_libraries(luisa-compute-ext INTERFACE Threads::Threads)

add_custom_target(luisa-compute-ext-copy ALL
        COMMENT "Copy necessary files for third-party libraries")
add_dependencies(luisa-compute-ext-copy luisa-compute-ext)

function(luisa_compute_install_extension target)
    cmake_parse_arguments("EXT" "" "INCLUDE;HEADER_DESTINATION" "INCLUDES;HEADER_FILES" ${ARGN})
    install(TARGETS ${target}
            EXPORT LuisaComputeTargets
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext)
    if (EXT_INCLUDE)
        install(DIRECTORY ${EXT_INCLUDE}
                DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext
                FILES_MATCHING REGEX ".*\\.(h|hpp|hxx|hxx|inl)$")
    endif ()
    if (EXT_INCLUDES)
        foreach (include ${EXT_INCLUDES})
            install(DIRECTORY ${include}
                    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext
                    FILES_MATCHING REGEX ".*\\.(h|hpp|hxx|hxx|inl)$")
        endforeach ()
    endif ()
    if (EXT_HEADER_FILES)
        install(FILES ${EXT_HEADER_FILES}
                DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext/${EXT_HEADER_DESTINATION})
    endif ()
endfunction()

# include/luisa/core/stl/map.h publicly includes <fc/btree.h>. Keep the bundled
# header-only dependency on the same transitive interface as the other core
# STL dependencies so every CMake consumer sees it in both build and install
# trees. The upstream BTree project is intentionally not added as a CMake
# subdirectory: its standalone build config enables tests and mutates the
# enclosing project, while Luisa only consumes its public headers.
add_library(luisa-compute-ext-btree INTERFACE)
target_include_directories(luisa-compute-ext-btree INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/BTree/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
target_link_libraries(luisa-compute-ext INTERFACE luisa-compute-ext-btree)
luisa_compute_install_extension(luisa-compute-ext-btree
        INCLUDE BTree/include/fc)

if (LUISA_COMPUTE_USE_SYSTEM_SPDLOG)
    find_package(spdlog REQUIRED)
    target_link_libraries(luisa-compute-ext INTERFACE spdlog::spdlog_header_only)
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_SPDLOG=1)
else ()
    set(SPDLOG_ENABLE_PCH OFF CACHE BOOL "" FORCE)
    set(SPDLOG_BUILD_SHARED ON CACHE BOOL "" FORCE)
    set(SPDLOG_NO_EXCEPTIONS ON CACHE BOOL "" FORCE)
    set(SPDLOG_NO_THREAD_ID ON CACHE BOOL "" FORCE)
    set(SPDLOG_FMT_EXTERNAL OFF CACHE BOOL "" FORCE)
    set(SPDLOG_FMT_EXTERNAL_HO OFF CACHE BOOL "" FORCE)
    set(SPDLOG_DISABLE_DEFAULT_LOGGER ON CACHE BOOL "" FORCE)
    add_subdirectory(spdlog)
    target_compile_definitions(spdlog_header_only INTERFACE
            FMT_USE_CONSTEVAL=0
            FMT_EXCEPTIONS=0
            FMT_HEADER_ONLY=1
            FMT_USE_NOEXCEPT=1)
    target_compile_definitions(spdlog PUBLIC
            FMT_USE_CONSTEVAL=0
            FMT_EXCEPTIONS=0
            FMT_HEADER_ONLY=1
            FMT_USE_NOEXCEPT=1)
    target_include_directories(spdlog_header_only INTERFACE
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
    set_target_properties(spdlog PROPERTIES EXCLUDE_FROM_ALL ON)
    target_link_libraries(luisa-compute-ext INTERFACE spdlog::spdlog_header_only)
    luisa_compute_install_extension(spdlog_header_only INCLUDE spdlog/include/spdlog)
endif ()

if (LUISA_COMPUTE_USE_SYSTEM_XXHASH)
    find_package(xxHash CONFIG)
    if (TARGET xxHash::xxhash)
        target_link_libraries(luisa-compute-ext INTERFACE xxHash::xxhash)
    else () # via pkg-config
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(XXHASH REQUIRED IMPORTED_TARGET libxxhash)
        target_link_libraries(luisa-compute-ext INTERFACE PkgConfig::XXHASH)
    endif ()
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_XXHASH=1)
else ()
    add_library(xxhash INTERFACE)
    # NOTE: the bundled submodule directory is src/ext/xxHash (mixed case, as
    # upstream names it); keep the casing in sync here and in src/core/xmake.lua
    # or case-sensitive platforms (Linux, macOS) cannot find <xxhash.h>.
    target_include_directories(xxhash INTERFACE
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/xxHash>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext/xxHash>)
    target_compile_definitions(xxhash INTERFACE XXH_INLINE_ALL)
    set_target_properties(xxhash PROPERTIES
            UNITY_BUILD ${LUISA_COMPUTE_ENABLE_UNITY_BUILD}
            OUTPUT_NAME luisa-ext-xxhash)
    target_link_libraries(luisa-compute-ext INTERFACE xxhash)
    luisa_compute_install_extension(xxhash HEADER_FILES
            xxHash/xxh3.h
            xxHash/xxhash.h
            HEADER_DESTINATION xxHash)
endif ()

# magic enum
if (LUISA_COMPUTE_USE_SYSTEM_MAGIC_ENUM)
    find_package(magic_enum REQUIRED)
    target_link_libraries(luisa-compute-ext INTERFACE magic_enum::magic_enum)
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_MAGIC_ENUM=1)
else ()
    add_library(magic_enum INTERFACE)
    target_include_directories(magic_enum INTERFACE
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/magic_enum/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
    target_link_libraries(luisa-compute-ext INTERFACE magic_enum)
    luisa_compute_install_extension(magic_enum INCLUDE magic_enum/include/magic_enum)
endif ()

# glfw
if (LUISA_COMPUTE_ENABLE_GUI AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    if (LUISA_COMPUTE_USE_SYSTEM_GLFW)
        find_package(glfw3 REQUIRED)
        if (TARGET glfw)
            target_link_libraries(luisa-compute-ext INTERFACE glfw)
        else ()
            target_link_libraries(luisa-compute-ext INTERFACE glfw3::glfw)
        endif ()
        target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_GLFW=1)
    else ()
        if (UNIX AND NOT APPLE)
            set(GLFW_BUILD_WAYLAND ${LUISA_COMPUTE_ENABLE_WAYLAND} CACHE BOOL "" FORCE)
        endif ()
        set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
        set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
        set(GLFW_LIBRARY_TYPE SHARED CACHE STRING "" FORCE)
        add_subdirectory(glfw)
        set_target_properties(glfw PROPERTIES OUTPUT_NAME luisa-ext-glfw)
        target_include_directories(glfw INTERFACE
                $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
        target_link_libraries(luisa-compute-ext INTERFACE glfw)
        luisa_compute_install_extension(glfw INCLUDE glfw/include/GLFW)
    endif ()
endif ()

if (LUISA_COMPUTE_USE_SYSTEM_STL)
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_STL=1)
else ()
    add_subdirectory(EASTL)
    target_include_directories(EASTL-interface INTERFACE
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
    target_include_directories(EABase INTERFACE
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
    set_target_properties(EASTL-object PROPERTIES UNITY_BUILD ${LUISA_COMPUTE_ENABLE_UNITY_BUILD})
    target_link_libraries(luisa-compute-ext INTERFACE EASTL-interface)
    luisa_compute_install_extension(EASTL-interface INCLUDE EASTL/include/EASTL)
    luisa_compute_install_extension(EABase INCLUDE EASTL/packages/EABase/include/Common/EABase)
    target_compile_features(EASTL-interface INTERFACE cxx_std_20)
    # silence deprecation warnings from EASTL for now (we will fix them when the upstream does)
    target_compile_definitions(EASTL-interface INTERFACE EASTL_DEPRECATIONS_FOR_2024_APRIL=EA_DISABLED)
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND
            CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15.0)
        target_compile_options(EASTL-interface INTERFACE -Wno-deprecated-builtins)
    endif ()
endif ()

# reproc
if (LUISA_COMPUTE_USE_SYSTEM_REPROC)
    find_package(reproc REQUIRED)
    find_package(reproc++ REQUIRED)
    if (TARGET reproc::reproc AND TARGET reproc::reproc++)
        target_link_libraries(luisa-compute-ext INTERFACE
                reproc::reproc reproc::reproc++)
    else ()
        target_link_libraries(luisa-compute-ext INTERFACE reproc reproc++)
    endif ()
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_REPROC=1)
else ()
    set(REPROC_DEVELOP OFF CACHE BOOL "" FORCE)
    set(REPROC_TEST OFF CACHE BOOL "" FORCE)
    set(REPROC_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(REPROC_WARNINGS ON CACHE BOOL "" FORCE)
    set(REPROC_TIDY OFF CACHE BOOL "" FORCE)
    set(REPROC_SANITIZERS OFF CACHE BOOL "" FORCE)
    set(REPROC_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
    set(REPROC_OBJECT_LIBRARIES ON CACHE BOOL "" FORCE)
    set(REPROC_INSTALL OFF CACHE BOOL "" FORCE)
    set(REPROC_INSTALL_PKGCONFIG OFF CACHE BOOL "" FORCE)
    set(REPROC++ ON CACHE BOOL "" FORCE)
    set(REPROC_MULTITHREADED ON CACHE BOOL "" FORCE)
    add_subdirectory(reproc)
    if (UNIX AND NOT APPLE)
        set_target_properties(reproc PROPERTIES POSITION_INDEPENDENT_CODE ON)
        set_target_properties(reproc++ PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif ()
    add_library(reproc-interface INTERFACE)
    target_compile_definitions(reproc-interface INTERFACE REPROC_SHARED REPROCXX_SHARED)
    target_include_directories(reproc-interface INTERFACE
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/reproc/reproc/include>
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/reproc/reproc++/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
    target_link_libraries(luisa-compute-ext INTERFACE reproc-interface)
    install(TARGETS reproc-interface EXPORT LuisaComputeTargets)

    target_compile_definitions(reproc PRIVATE REPROC_BUILDING PUBLIC REPROC_SHARED)
    target_compile_definitions(reproc++ PRIVATE REPROCXX_BUILDING PUBLIC REPROCXX_SHARED)
    target_link_libraries(reproc PUBLIC reproc-interface)
    target_link_libraries(reproc++ PUBLIC reproc-interface)

    install(DIRECTORY reproc/reproc/include/reproc
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext
            FILES_MATCHING REGEX ".*\\.h$")
    install(DIRECTORY reproc/reproc++/include/reproc++
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext
            FILES_MATCHING REGEX ".*\\.hpp$")
    # Note: we do not link `reproc` and `reproc++` to `luisa-compute-ext` but
    #       instead to `luisa-compute-core` since this is an OBJECT library.
endif ()

# yyjson
if (LUISA_COMPUTE_USE_SYSTEM_YYJSON)
    find_package(yyjson REQUIRED)
    target_link_libraries(luisa-compute-ext INTERFACE yyjson::yyjson)
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_YYJSON=1)
else ()
    add_library(luisa-compute-ext-yyjson-interface INTERFACE)
    target_include_directories(luisa-compute-ext-yyjson-interface INTERFACE
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/yyjson/src>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
    target_compile_definitions(luisa-compute-ext-yyjson-interface INTERFACE YYJSON_IMPORTS=1)
    luisa_compute_install_extension(luisa-compute-ext-yyjson-interface
            HEADER_FILES yyjson/src/yyjson.h)
    add_library(luisa-compute-ext-yyjson OBJECT yyjson/src/yyjson.c yyjson/src/yyjson.h)
    target_link_libraries(luisa-compute-ext-yyjson PUBLIC luisa-compute-ext-yyjson-interface)
    target_compile_definitions(luisa-compute-ext-yyjson PRIVATE YYJSON_EXPORTS=1)
    if (UNIX AND NOT APPLE)
        set_target_properties(luisa-compute-ext-yyjson PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif ()
endif ()

# marl
if (LUISA_COMPUTE_USE_SYSTEM_MARL)
    find_package(marl CONFIG REQUIRED)
    target_link_libraries(luisa-compute-ext INTERFACE marl::marl)
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_MARL=1)
else ()
    add_library(luisa-compute-ext-marl-interface INTERFACE)
    target_include_directories(luisa-compute-ext-marl-interface INTERFACE
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/marl/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
    target_compile_definitions(luisa-compute-ext-marl-interface INTERFACE MARL_DLL=1)
    target_link_libraries(luisa-compute-ext INTERFACE luisa-compute-ext-marl-interface)
    luisa_compute_install_extension(luisa-compute-ext-marl-interface INCLUDE marl/include/marl)

    file(GLOB LUISA_COMPUTE_MARL_HEADERS CONFIGURE_DEPENDS marl/include/marl/*.h)
    file(GLOB LUISA_COMPUTE_MARL_C_SOURCES CONFIGURE_DEPENDS marl/src/*.c)
    file(GLOB LUISA_COMPUTE_MARL_ASM_SOURCES CONFIGURE_DEPENDS marl/src/*.S)
    file(GLOB LUISA_COMPUTE_MARL_CXX_SOURCES CONFIGURE_DEPENDS marl/src/*.cpp)
    # remove the manual unity build file "build.marl.cpp" and let CMake handle it
    list(FILTER LUISA_COMPUTE_MARL_CXX_SOURCES EXCLUDE REGEX ".*build.marl.cpp$")
    add_library(luisa-compute-ext-marl OBJECT ${LUISA_COMPUTE_MARL_HEADERS} ${LUISA_COMPUTE_MARL_CXX_SOURCES})
    if (LUISA_COMPUTE_USE_SYSTEM_STL)
        target_compile_definitions(luisa-compute-ext-marl-interface INTERFACE MARL_USE_SYSTEM_STL=1)
    else ()
        target_link_libraries(luisa-compute-ext-marl-interface INTERFACE EASTL-interface)
    endif ()
    target_compile_definitions(luisa-compute-ext-marl PRIVATE MARL_BUILDING_DLL=1)
    target_link_libraries(luisa-compute-ext-marl PRIVATE luisa-compute-ext-marl-interface)

    set_target_properties(luisa-compute-ext-marl PROPERTIES UNITY_BUILD ${LUISA_COMPUTE_ENABLE_UNITY_BUILD})
    if (NOT WIN32)
        enable_language(ASM)
        target_sources(luisa-compute-ext-marl PRIVATE ${LUISA_COMPUTE_MARL_C_SOURCES} ${LUISA_COMPUTE_MARL_ASM_SOURCES})
    endif ()
    if (UNIX AND NOT APPLE)
        set_target_properties(luisa-compute-ext-marl PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif ()
endif ()

# lmdb
if (LUISA_COMPUTE_USE_SYSTEM_LMDB)
    find_package(unofficial-lmdb CONFIG)
    if (TARGET unofficial::lmdb::lmdb)
        target_link_libraries(luisa-compute-ext INTERFACE unofficial::lmdb::lmdb)
    else () # via pkg-config
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(LMDB REQUIRED IMPORTED_TARGET lmdb)
        target_link_libraries(luisa-compute-ext INTERFACE PkgConfig::LMDB)
    endif ()
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_LMDB=1)
else ()
    # A STATIC (rather than OBJECT) archive so that consumers of the
    # luisa-compute-vstl OBJECT library inherit the mdb/midl objects on their
    # link lines: CMake never propagates object files through
    # object-library -> object-library links, which left plain vstl consumers
    # (e.g. fallback_rtx_selfcheck on Windows) with unresolved mdb_* symbols.
    add_library(luisa-compute-ext-lmdb STATIC
            liblmdb/mdb.c liblmdb/lmdb.h
            liblmdb/midl.c liblmdb/midl.h)
    target_include_directories(luisa-compute-ext-lmdb PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/liblmdb>)
    set_target_properties(luisa-compute-ext-lmdb PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if (WIN32)
        target_compile_options(luisa-compute-ext-lmdb PRIVATE "-UWIN32_LEAN_AND_MEAN")
    endif ()
    set_target_properties(luisa-compute-ext-lmdb PROPERTIES
            UNITY_BUILD ${LUISA_COMPUTE_ENABLE_UNITY_BUILD}
            OUTPUT_NAME luisa-ext-lmdb)
endif ()

# TODO: support system half and stb

# half
add_library(half INTERFACE)
target_include_directories(half INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/half/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
target_link_libraries(luisa-compute-ext INTERFACE half)
luisa_compute_install_extension(half HEADER_FILES half/include/half.hpp)
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 20.0)
    target_compile_options(half INTERFACE
            -Wno-invalid-specialization
            -Wno-deprecated-literal-operator
            -Wno-elaborated-enum-base)
endif ()

# stb
add_subdirectory(stb)
target_include_directories(luisa-compute-ext-stb-interface INTERFACE
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext>)
target_link_libraries(luisa-compute-ext INTERFACE luisa-compute-ext-stb-interface)

# upstream stb moved stb_image_resize2.h out of the submodule; this tree keeps
  # a copy under src/ext/stb/compat so <stb/stb_image_resize2.h> still resolves
  # for both the build interface and the installed package.
  luisa_compute_install_extension(luisa-compute-ext-stb-interface HEADER_FILES
          stb/stb/stb_image.h
          stb/compat/stb/stb_image_resize2.h
          stb/stb/stb_image_write.h
          HEADER_DESTINATION stb)

if (LUISA_COMPUTE_ENABLE_SPIRV_CODEGEN)
# glslang
# Vulkan's backend-private compute kernels are compiled to SPIR-V during the
# build. Use the bundled, version-pinned glslang executable so those artifacts
# are reproducible and never need to be checked into the source tree.
set(ENABLE_GLSLANG_BINARIES ${LUISA_COMPUTE_ENABLE_VULKAN} CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL ${LUISA_COMPUTE_ENABLE_VULKAN} CACHE BOOL "" FORCE)
set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ALLOW_EXTERNAL_SPIRV_TOOLS OFF CACHE BOOL "" FORCE)
set(LUISA_VSTL ON CACHE BOOL "" FORCE)
# LuisaCompute uses glslang's private spv::Builder API, whose implementation
# also depends on non-exported frontend helpers. Keep the bundled compiler in
# a single static archive instead of duplicating its SPIR-V sources next to a
# shared glslang library. Scope this choice to the dependency; core/runtime and
# backend libraries retain the project's BUILD_SHARED_LIBS setting.
set(_luisa_glslang_build_shared_libs ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
add_subdirectory(glslang)
set(BUILD_SHARED_LIBS ${_luisa_glslang_build_shared_libs})
unset(_luisa_glslang_build_shared_libs)
set_target_properties(glslang PROPERTIES POSITION_INDEPENDENT_CODE ON)
# glslang's package payload (exported only when LUISA_COMPUTE_ENABLE_SPIRV_CODEGEN
# is ON). Its private sibling libraries are static too, so their code is linked
# into consumers rather than installed as separate runtime libraries.
# Note: luisa-compute-spirv itself is currently a build-tree static library.
install(TARGETS glslang EXPORT LuisaComputeTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
# spvIR.h's spv::Instruction inherits vstd::IOperatorNewBase, so the glslang
# target (which compiles the SPIRV sources) needs the luisa/EASTL headers, a
# link dependency on the luisa core allocator its class-specific operators
# call, and C++20 for the vstd headers.
# The previous `luisa-compute-ext INTERFACE glslang` edge had to go for the
# same reason: luisa-compute-core links luisa-compute-ext, so that edge made
# core weakly depend on glslang, which now depends back on core -- a
# shared-library cycle CMake refuses to generate. Nothing relied on the
# transitive edge: every real glslang consumer links it explicitly
# (luisa-compute-backend-vk, luisa-compute-spirv, test_native_shader_reflection).
if (TARGET glslang AND LUISA_VSTL)
        # NOTE: keyword signature, because upstream glslang already links its own
        # dependencies that way (`PUBLIC SPIRV-Tools-opt` under ENABLE_OPT and
        # `PRIVATE Threads::Threads` on UNIX/Fuchsia/Android). CMake rejects
        # mixing the plain and keyword forms on the same target ("The keyword
        # signature for target_link_libraries has already been used..."), so
        # these edges must stay keyword-form too. PUBLIC keeps the propagation
        # the previous plain form had: consumers still inherit the usage
        # requirements of luisa-compute-include/core and EASTL-interface.
        target_link_libraries(glslang PUBLIC luisa-compute-include luisa-compute-core)
        if (NOT LUISA_COMPUTE_USE_SYSTEM_STL)
                target_link_libraries(glslang PUBLIC EASTL-interface)
        endif ()
        set_property(TARGET glslang PROPERTY CXX_STANDARD 20)
endif ()
endif ()

if (SKBUILD OR LUISA_COMPUTE_FORCE_PYTHON_BINDINGS)
    add_subdirectory(pybind11)
endif ()

if (LUISA_COMPUTE_ENABLE_SPIRV_CODEGEN)
# SPIRV-Tools
#
# NOTE: src/ext/spirv-headers and src/ext/SPIRV-Tools are a pinned PAIR.
# SPIRV-Tools synthesises its operand tables from the SPIR-V grammar in
# spirv-headers (source/CMakeLists.txt runs utils/ggt.py over
# spirv.core.grammar.json), and ggt.py maps every operand "kind" in that JSON
# to an SPV_OPERAND_TYPE_<KIND> enumerant of spv_operand_type_t. A
# spirv-headers checkout newer than the revision SPIRV-Tools was written
# against therefore emits enumerants that do not exist and SPIRV-Tools fails
# to compile: SPIR-V 1.6 revision 8 (spirv-headers f6f78c7) added the
# "AccessShape" operand of SPV_QCOM_image_vector_read_write, which only
# becomes SPV_OPERAND_TYPE_ACCESS_SHAPE from SPIRV-Tools #7062 on. Move both
  # submodules together, keeping the spirv-headers revision equal to the SHA in
  # src/ext/spirv-headers.pin (see the note there for why the pin does not live
  # in src/ext/SPIRV-Tools/DEPS).
set(SPIRV-Headers_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/spirv-headers CACHE PATH "" FORCE)
set(SPIRV_HEADER_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/spirv-headers/include CACHE PATH "" FORCE)
set(SPIRV_SKIP_EXECUTABLES ON CACHE BOOL "" FORCE)
set(SPIRV_SKIP_TESTS ON CACHE BOOL "" FORCE)
set(SKIP_SPIRV_TOOLS_INSTALL ON CACHE BOOL "" FORCE)
set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
# Enforce the pair before the mismatch degenerates into an unreadable C++
# error inside a generated *_tables_body.inc. Skipped when the sources are
# not a git checkout (release tarballs, SDK exports).
find_package(Git QUIET)
  # The expected revision comes from spirv-headers.pin next to this file, NOT
  # from the vendored SPIRV-Tools/DEPS. The build never reads DEPS -- it only
  # feeds Chromium's gclient -- and every upstream "roll deps" merge rewrites
  # spirv_headers_revision there, which silently re-pointed this guard and made
  # an unrelated submodule bump (b1047d04b) fail every Vulkan configure.
  set(LUISA_SPIRV_HEADERS_PIN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/spirv-headers.pin")
  if (GIT_EXECUTABLE
          AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/spirv-headers/.git"
          AND EXISTS "${LUISA_SPIRV_HEADERS_PIN_FILE}")
      # No "$" anchor: the file is checked out with CRLF on Windows, and a
      # trailing CR would defeat an end-anchored match.
      file(STRINGS "${LUISA_SPIRV_HEADERS_PIN_FILE}" LUISA_SPIRV_HEADERS_PIN_ENTRY
              REGEX "^[ \t]*[0-9a-f]+" LIMIT_COUNT 1)
      if (LUISA_SPIRV_HEADERS_PIN_ENTRY MATCHES "^[ \t]*([0-9a-f]+)")
          set(LUISA_SPIRV_HEADERS_EXPECTED_PIN "${CMAKE_MATCH_1}")
        execute_process(
                COMMAND "${CMAKE_COMMAND}" -E env
                --unset=GIT_DIR --unset=GIT_WORK_TREE
                "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}/spirv-headers"
                rev-parse --verify HEAD
                RESULT_VARIABLE LUISA_SPIRV_HEADERS_HEAD_RESULT
                OUTPUT_VARIABLE LUISA_SPIRV_HEADERS_HEAD
                ERROR_VARIABLE LUISA_SPIRV_HEADERS_HEAD_ERROR
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (NOT LUISA_SPIRV_HEADERS_HEAD_RESULT EQUAL 0)
            message(FATAL_ERROR
                    "Failed to inspect the spirv-headers submodule revision.\n"
                    "${LUISA_SPIRV_HEADERS_HEAD_ERROR}")
        endif ()
          if (NOT LUISA_SPIRV_HEADERS_HEAD STREQUAL LUISA_SPIRV_HEADERS_EXPECTED_PIN)
              file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/spirv-headers/include/spirv/unified1/spirv.core.grammar.json"
                      LUISA_SPIRV_GRAMMAR_REVISION REGEX "\"revision\"[ \t]*:" LIMIT_COUNT 1)
              if (LUISA_SPIRV_GRAMMAR_REVISION MATCHES "\"revision\"[ \t]*:[ \t]*([0-9]+)")
                  set(LUISA_SPIRV_GRAMMAR_REVISION "${CMAKE_MATCH_1}")
              endif ()
              message(FATAL_ERROR
                      "src/ext/spirv-headers is at ${LUISA_SPIRV_HEADERS_HEAD}, but "
                      "src/ext/spirv-headers.pin expects "
                      "${LUISA_SPIRV_HEADERS_EXPECTED_PIN}.\n"
                      "Bundled SPIRV-Tools generates its operand and instruction tables "
                      "from the SPIR-V grammar in spirv-headers, so a newer grammar can "
                      "emit SPV_OPERAND_TYPE_* enumerants it has no name for.\n"
                      "Checkout grammar: ${LUISA_SPIRV_GRAMMAR_REVISION}\n"
                      "To advance the pin: build once with LUISA_COMPUTE_ENABLE_VULKAN=ON, "
                      "then update src/ext/spirv-headers.pin and commit both submodule "
                      "pointers together.\n"
                      "To return to the pinned revision: git submodule update "
                      "src/ext/spirv-headers")
              unset(LUISA_SPIRV_GRAMMAR_REVISION)
          endif ()
          unset(LUISA_SPIRV_HEADERS_HEAD)
          unset(LUISA_SPIRV_HEADERS_EXPECTED_PIN)
      endif ()
      unset(LUISA_SPIRV_HEADERS_PIN_ENTRY)
  endif ()
add_subdirectory(SPIRV-Tools)
# SPIRV-Tools adds /WX to its base MSVC warning list even when SPIRV_WERROR is
# disabled. Append /WX- so warnings in the bundled dependency stay non-fatal.
if (MSVC)
    foreach(_spirv_target IN ITEMS
            SPIRV-Tools SPIRV-Tools-static SPIRV-Tools-shared
            SPIRV-Tools-opt SPIRV-Tools-link SPIRV-Tools-reduce
            SPIRV-Tools-lint SPIRV-Tools-diff)
        if (TARGET ${_spirv_target})
            # target_compile_options cannot be used on ALIAS targets; resolve first
            get_target_property(_spirv_aliased ${_spirv_target} ALIASED_TARGET)
            if (_spirv_aliased)
                target_compile_options(${_spirv_aliased} PRIVATE /WX-)
            else()
                target_compile_options(${_spirv_target} PRIVATE /WX-)
            endif()
            unset(_spirv_aliased)
        endif()
    endforeach()
    unset(_spirv_target)
endif()
endif ()


install(TARGETS luisa-compute-ext EXPORT LuisaComputeTargets)

if (LUISA_COMPUTE_ENABLE_VULKAN OR
    LUISA_COMPUTE_ENABLE_CUDA OR
    LUISA_COMPUTE_ENABLE_FALLBACK OR
    LUISA_COMPUTE_ENABLE_HIP OR
    (LUISA_COMPUTE_ENABLE_SIMD AND LUISA_COMPUTE_ENABLE_GUI AND NOT APPLE))
    add_subdirectory(volk)
endif ()

# Lightweight cross-platform DXIL builder (vendored DXC / LLVM 3.7 subset +
# C++20 luisa::dxil::Builder facade).  Deliberately NOT attached to the
# luisa-compute-ext INTERFACE target: luisa-compute-core links that umbrella,
# while luisa-ext-dxil-builder links luisa-compute-core PUBLIC, which would be a
# cycle (same reasoning as glslang above).  Consumers link it explicitly.
  if (LUISA_COMPUTE_ENABLE_DXIL_BUILDER)
      add_subdirectory(dxil_builder)
      luisa_compute_install_extension(luisa-compute-ext-dxil-builder
              INCLUDE dxil_builder/include/dxil_builder)
  endif ()
  # Optional host profiling (Tracy) shared library. Deliberately not attached to
  # the luisa-compute-ext interface and never linked by core/backends: core
  # resolves the Tracy C API dynamically at runtime.
  if (LUISA_COMPUTE_ENABLE_TRACY)
      include(${CMAKE_CURRENT_SOURCE_DIR}/tracy.cmake)
  endif ()
