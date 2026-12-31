#pragma once

#include <cuda.h>

#include <luisa/core/dynamic_module.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/lru_cache.h>
#include <luisa/core/string_scratch.h>
#include <luisa/ast/function.h>
#include <luisa/runtime/context.h>

#include "cuda_shader_metadata.h"

namespace luisa::compute::cuda {

class CUDADevice;

/**
 * @brief Kernel compiler of CUDA
 * 
 */
class CUDACompiler {

public:
    using Cache = LRUCache<uint64_t /* hash */,
                           luisa::vector<std::byte> /* compiled ptx */>;
    static constexpr auto max_cache_item_count = 64u;

private:
    const CUDADevice *_device{nullptr};
    mutable luisa::unique_ptr<Cache> _cache;
    luisa::string _nvrtc_path;
    uint32_t _nvrtc_version{0u};
    luisa::string _device_library;
    // The device-side software ray-tracing traversal (cuda_builtin/
    // cuda_device_fallback_rtx.h).  It is kept out of `_device_library` on
    // purpose: a shader only gets it when the fallback is in use, so the source
    // of every hardware-path shader - and therefore its hash - is unchanged.
    luisa::string _fallback_rtx_device_library;

public:
#if defined(LUISA_COMPUTE_ENABLE_LLVM)
    explicit CUDACompiler(const CUDADevice *) noexcept = delete;
    [[nodiscard]] auto nvrtc_version() const noexcept { return 0u; }
    [[nodiscard]] auto device_library() const noexcept { return luisa::string_view{}; }
    [[nodiscard]] auto fallback_rtx_device_library() const noexcept { return luisa::string_view{}; }
    [[nodiscard]] luisa::vector<std::byte> compile(const luisa::string &, const luisa::string &,
                                                   luisa::span<const char *const>,
                                                   const CUDAShaderMetadata * = nullptr,
                                                   luisa::string *error = nullptr) const noexcept {
        if (error != nullptr) {
            *error = "NVRTC is disabled when CUDA LLVM code generation is enabled.";
        }
        return {};
    }
#else
    explicit CUDACompiler(const CUDADevice *device) noexcept;
    [[nodiscard]] auto nvrtc_version() const noexcept { return _nvrtc_version; }
    [[nodiscard]] auto device_library() const noexcept { return luisa::string_view{_device_library}; }
    [[nodiscard]] auto fallback_rtx_device_library() const noexcept {
        return luisa::string_view{_fallback_rtx_device_library};
    }
    // On failure returns an empty vector; when `error` is non-null it receives
    // a message with the NVRTC diagnostics (the compiler log and exit code)
    // instead of the failure only being logged.
    [[nodiscard]] luisa::vector<std::byte> compile(const luisa::string &src, const luisa::string &src_filename,
                                                   luisa::span<const char *const> options,
                                                   const CUDAShaderMetadata *metadata = nullptr,
                                                   luisa::string *error = nullptr) const noexcept;
#endif
    CUDACompiler(CUDACompiler &&) noexcept = default;
    CUDACompiler(const CUDACompiler &) noexcept = delete;
    CUDACompiler &operator=(CUDACompiler &&) noexcept = default;
    CUDACompiler &operator=(const CUDACompiler &) noexcept = delete;
    [[nodiscard]] static uint64_t compute_hash(const luisa::string &src, luisa::span<const char *const> options) noexcept {
        auto hash = hash_value(src);
        for (auto o : options) { hash = hash_value(luisa::string_view{o}, hash); }
        return hash;
    }
    [[nodiscard]] static size_t type_size(const Type *type) noexcept {
        if (type == nullptr) { return 1u; }
        if (!type->is_custom()) { return type->size(); }
        if (type->description() == "LC_IndirectKernelDispatch") {
            LUISA_ERROR_WITH_LOCATION("Not implemented.");
        }
        LUISA_ERROR_WITH_LOCATION("Not implemented.");
    }
    [[nodiscard]] auto device() const noexcept { return _device; }
    static void process_builtin(luisa::string &result, char const *data, size_t size) noexcept {
        if (size > 0u && data[size - 1] == '\0') { size--; }
        auto n = size - std::count(data, data + size, '\r');
        auto old_size = result.size();
        result.resize(result.size() + n);
        std::copy_if(data, data + size, result.begin() + old_size,
                     [](char c) noexcept { return c != '\r'; });
    }
};

}// namespace luisa::compute::cuda
