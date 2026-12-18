#pragma once

// CUDA runtime capability query (`cuda.capabilities.v1`).
//
// Every field is answered from runtime probing (cuDriverGetVersion /
// cuDeviceGetAttribute / NVRTC / extension capability probes), never from the
// compile-time CUDA_VERSION / __CUDA_ARCH__ macros. The wire format is a
// semicolon-separated `key=value;` list so a consumer (e.g. Psycles host-side
// JIT recording) can decode it without linking the CUDA backend:
//
//   auto caps = device.query<CudaCapabilities>();
//   // or: decode_cuda_capabilities(device.query("cuda.capabilities.v1"))
//
// Non-CUDA backends answer an empty string; decoding an empty or malformed
// reply fails closed with `luisa::nullopt` (conservative: all optional
// features disabled). Unknown keys are ignored for forward compatibility.

#include <algorithm>
#include <charconv>
#include <cstdint>

#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>

namespace luisa::compute {

/// \brief The versioned query name of the CUDA capability schema.
inline constexpr luisa::string_view cuda_capabilities_query_name = "cuda.capabilities.v1";

struct CudaCapabilities;

/// \brief Encodes a capability snapshot in the `cuda.capabilities.v1` wire format.
[[nodiscard]] inline luisa::string encode_cuda_capabilities(const CudaCapabilities &caps) noexcept;

/// \brief Decodes a `cuda.capabilities.v1` reply.
/// \returns `nullopt` on empty or malformed input; unknown keys are ignored.
[[nodiscard]] inline luisa::optional<CudaCapabilities> decode_cuda_capabilities(luisa::string_view text) noexcept;

/// \brief Runtime-probed CUDA device/driver capability snapshot.
struct CudaCapabilities {

    /// \brief Versioned query key (`Device::query<CudaCapabilities>()` support).
    static constexpr luisa::string_view query_name = cuda_capabilities_query_name;

    /// \brief Typed-decoder entry point (`Device::query<CudaCapabilities>()` support).
    [[nodiscard]] static luisa::optional<CudaCapabilities> decode(luisa::string_view text) noexcept {
        return decode_cuda_capabilities(text);
    }

    /// \brief Compute capability in `major * 10 + minor` form (e.g. 89, 90, 107, 121).
    uint32_t compute_capability{0u};
    /// \brief Driver version (e.g. 12000, 13050, as reported by cuDriverGetVersion).
    int32_t driver_version{0};
    /// \brief Active NVRTC compiler version (e.g. 130500), 0 when unavailable.
    int32_t nvrtc_version{0};
    /// \brief Number of device locality domains (0 when unsupported/unknown).
    uint32_t locality_domain_count{0u};
    /// \brief Maximum oversized shared memory per block in bytes (0 when unsupported).
    uint32_t max_oversized_shared_memory_per_block{0u};

    /// \brief `__sin2pif` / `__cos2pif` / `__sincos2pif` device intrinsics (NVRTC >= 13.5).
    bool shader_sin_2pi{false};
    /// \brief `elect.sync` (sm_90+).
    bool elect_sync{false};
    /// \brief `prefetch.global.L2` inline PTX (true on every CUDA device).
    bool prefetch_l2{false};
    /// \brief `setmaxnreg` warpgroup register reallocation (sm_90+).
    bool set_max_nreg{false};
    /// \brief Programmatic dependent launch (sm_90+ and driver >= 12.0).
    bool pdl{false};
    /// \brief Cluster launches via `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` (sm_90+ and driver >= 12.0).
    bool cluster_launch{false};
    /// \brief `CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE` (sm_90+ and driver >= 13.5).
    bool portable_cluster_size_mode{false};
    /// \brief `CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE` (driver >= 13.5).
    bool shared_memory_mode{false};
    /// \brief Batched stream memory operations via `cuStreamBatchMemOp` (driver >= 11.7).
    bool stream_mem_op{false};
    /// \brief `CU_STREAM_MEM_OP_ATOMIC_REDUCTION` batched stream ops (driver >= 13.5 and device support).
    bool stream_mem_op_atomic{false};
    /// \brief `cuMemcpyWithAttributesAsync` / `CUmemcpyAttributes` (driver >= 13.5).
    bool memcpy_attributes{false};
    /// \brief `cuStreamBeginRecaptureToGraph` (toolkit and driver >= 13.5).
    bool graph_recapture{false};
    /// \brief `cuGraphNodeGetParams` / `cuGraphNodeSetParams_v2` / `cuGraphAddNode_v3` (toolkit and driver >= 13.5).
    bool graph_node_params{false};
    /// \brief `cuLaunchHostFunc_v2` host-task spinwait sync mode (toolkit and driver >= 13.5).
    bool graph_host_func_sync_mode{false};
    /// \brief Green contexts / SM resource partitioning (probed via `cuDeviceGetDevResource`).
    bool green_context{false};
    /// \brief CIG streams with Direct3D 12 (driver >= 13.5 and device support).
    bool cig_d3d12{false};
    /// \brief CIG streams with Vulkan (driver >= 13.5 and device support).
    bool cig_vulkan{false};
    /// \brief CUDA Tile IR / `--enable-tile` (sm_90+ and NVRTC >= 13.4).
    bool cuda_tile{false};
};

/// \brief Raw runtime-probed inputs the capability bits are derived from.
/// \details Separated from the device so hosts tests can inject synthetic
///   old-driver / old-arch values and exercise the exact degradation rules.
struct CudaCapabilityProbeInputs {
    uint32_t compute_capability{0u};
    int32_t driver_version{0};
    int32_t nvrtc_version{0};
    /// Toolkit version (CUDA_VERSION at compile time), e.g. 13050.
    int32_t cuda_version{0};
    uint32_t locality_domain_count{0u};
    uint32_t max_oversized_shared_memory_per_block{0u};
    /// CU_DEVICE_ATTRIBUTE_ATOMIC_REDUCTION_SUPPORTED (probed only on 13.5+).
    bool atomic_reduction_supported{false};
    /// cuDeviceGetDevResource(SM) probe result (driver >= 12.4).
    bool green_context_available{false};
    /// CU_DEVICE_ATTRIBUTE_D3D12_CIG_STREAMS_SUPPORTED (probed only on 13.5+).
    bool cig_d3d12_supported{false};
    /// CU_DEVICE_ATTRIBUTE_VULKAN_CIG_STREAMS_SUPPORTED (probed only on 13.5+).
    bool cig_vulkan_supported{false};
};

/// \brief Derives the capability flags from runtime-probed inputs.
/// \details Every version gate is applied here (never inferred from a
///   compile-time macro alone): a feature is enabled only when the toolkit,
///   driver and device capability all provide it.
[[nodiscard]] inline CudaCapabilities derive_cuda_capabilities(const CudaCapabilityProbeInputs &inputs) noexcept {
    CudaCapabilities caps{};
    auto cc = inputs.compute_capability;
    auto driver = static_cast<uint32_t>(inputs.driver_version > 0 ? inputs.driver_version : 0);
    auto nvrtc = static_cast<uint32_t>(inputs.nvrtc_version > 0 ? inputs.nvrtc_version : 0);
    auto api = static_cast<uint32_t>(inputs.cuda_version > 0 ? inputs.cuda_version : 0);
    auto runtime_version = std::min(api, driver);
    caps.compute_capability = cc;
    caps.driver_version = inputs.driver_version;
    caps.nvrtc_version = inputs.nvrtc_version;
    caps.locality_domain_count =
        (api >= 13050u && driver >= 13050u) ? inputs.locality_domain_count : 0u;
    caps.max_oversized_shared_memory_per_block =
        (api >= 13050u && driver >= 13050u) ? inputs.max_oversized_shared_memory_per_block : 0u;
    caps.shader_sin_2pi = nvrtc >= 130500u;
    caps.elect_sync = cc >= 90u;
    caps.prefetch_l2 = true;// prefetch.global.L2 is available on every CUDA SM
    caps.set_max_nreg = cc >= 90u;
    caps.pdl = cc >= 90u && driver >= 12000u;
    caps.cluster_launch = cc >= 90u && driver >= 12000u;
    caps.portable_cluster_size_mode = cc >= 90u && api >= 13050u && driver >= 13050u;
    caps.shared_memory_mode = api >= 13050u && driver >= 13050u;
    caps.stream_mem_op = driver >= 11070u;
    caps.stream_mem_op_atomic =
        api >= 13050u && driver >= 13050u && inputs.atomic_reduction_supported;
    caps.memcpy_attributes = api >= 13050u && driver >= 13050u;
    caps.graph_recapture = runtime_version >= 13050u;
    caps.graph_node_params = runtime_version >= 13050u;
    caps.graph_host_func_sync_mode = runtime_version >= 13050u;
    caps.green_context = driver >= 12040u && inputs.green_context_available;
    caps.cig_d3d12 = api >= 13050u && driver >= 13050u && inputs.cig_d3d12_supported;
    caps.cig_vulkan = api >= 13050u && driver >= 13050u && inputs.cig_vulkan_supported;
    caps.cuda_tile = cc >= 90u && nvrtc >= 130400u;
    return caps;
}

namespace detail {

inline void append_capability_field(luisa::string &text, luisa::string_view key, uint64_t value) noexcept {
    char digits[20];
    auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
    text.append(key.data(), key.size());
    text.push_back('=');
    text.append(digits, static_cast<size_t>(end - digits));
    text.push_back(';');
}

inline void append_capability_flag(luisa::string &text, luisa::string_view key, bool value) noexcept {
    append_capability_field(text, key, value ? 1ull : 0ull);
}

[[nodiscard]] inline bool parse_capability_uint(luisa::string_view text, uint64_t &value) noexcept {
    if (text.empty()) { return false; }
    uint64_t parsed{};
    auto begin = text.data();
    auto end = begin + text.size();
    auto result = std::from_chars(begin, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end) { return false; }
    value = parsed;
    return true;
}

[[nodiscard]] inline bool parse_capability_bool(luisa::string_view text, bool &value) noexcept {
    if (text == "1") {
        value = true;
        return true;
    }
    if (text == "0") {
        value = false;
        return true;
    }
    return false;
}

}// namespace detail

/// \brief Encodes a capability snapshot in the `cuda.capabilities.v1` wire format.
[[nodiscard]] inline luisa::string encode_cuda_capabilities(const CudaCapabilities &caps) noexcept {
    luisa::string text;
    text.reserve(384u);
    detail::append_capability_field(text, "compute_capability", static_cast<uint64_t>(caps.compute_capability));
    detail::append_capability_field(text, "driver_version", static_cast<uint64_t>(static_cast<int64_t>(caps.driver_version)));
    detail::append_capability_field(text, "nvrtc_version", static_cast<uint64_t>(static_cast<int64_t>(caps.nvrtc_version)));
    detail::append_capability_field(text, "locality_domain_count", static_cast<uint64_t>(caps.locality_domain_count));
    detail::append_capability_field(text, "max_oversized_shared_memory_per_block", static_cast<uint64_t>(caps.max_oversized_shared_memory_per_block));
    detail::append_capability_flag(text, "shader_sin_2pi", caps.shader_sin_2pi);
    detail::append_capability_flag(text, "elect_sync", caps.elect_sync);
    detail::append_capability_flag(text, "prefetch_l2", caps.prefetch_l2);
    detail::append_capability_flag(text, "set_max_nreg", caps.set_max_nreg);
    detail::append_capability_flag(text, "pdl", caps.pdl);
    detail::append_capability_flag(text, "cluster_launch", caps.cluster_launch);
    detail::append_capability_flag(text, "portable_cluster_size_mode", caps.portable_cluster_size_mode);
    detail::append_capability_flag(text, "shared_memory_mode", caps.shared_memory_mode);
    detail::append_capability_flag(text, "stream_mem_op", caps.stream_mem_op);
    detail::append_capability_flag(text, "stream_mem_op_atomic", caps.stream_mem_op_atomic);
    detail::append_capability_flag(text, "memcpy_attributes", caps.memcpy_attributes);
    detail::append_capability_flag(text, "graph_recapture", caps.graph_recapture);
    detail::append_capability_flag(text, "graph_node_params", caps.graph_node_params);
    detail::append_capability_flag(text, "graph_host_func_sync_mode", caps.graph_host_func_sync_mode);
    detail::append_capability_flag(text, "green_context", caps.green_context);
    detail::append_capability_flag(text, "cig_d3d12", caps.cig_d3d12);
    detail::append_capability_flag(text, "cig_vulkan", caps.cig_vulkan);
    detail::append_capability_flag(text, "cuda_tile", caps.cuda_tile);
    return text;
}

/// \brief Decodes a `cuda.capabilities.v1` reply.
/// \returns `nullopt` on empty or malformed input; unknown keys are ignored.
[[nodiscard]] inline luisa::optional<CudaCapabilities> decode_cuda_capabilities(luisa::string_view text) noexcept {
    if (text.empty()) { return luisa::nullopt; }
    CudaCapabilities caps{};
    auto saw_any = false;
    auto remaining = text;
    while (!remaining.empty()) {
        auto separator = remaining.find(';');
        auto pair = remaining.substr(0u, separator);
        if (separator != luisa::string_view::npos) {
            remaining.remove_prefix(separator + 1u);
        } else {
            remaining = {};
        }
        if (pair.empty()) {
            // Only a single trailing separator is tolerated.
            if (separator != luisa::string_view::npos && remaining.empty()) { continue; }
            return luisa::nullopt;
        }
        auto eq = pair.find('=');
        if (eq == luisa::string_view::npos || eq == 0u || eq + 1u >= pair.size()) {
            return luisa::nullopt;
        }
        auto key = pair.substr(0u, eq);
        auto value = pair.substr(eq + 1u);
        saw_any = true;
        uint64_t number{};
        auto parse_uint = [&]() noexcept { return detail::parse_capability_uint(value, number); };
        auto parse_bool = [&](bool &out) noexcept { return detail::parse_capability_bool(value, out); };
        if (key == "compute_capability") {
            if (!parse_uint() || number > UINT32_MAX) { return luisa::nullopt; }
            caps.compute_capability = static_cast<uint32_t>(number);
        } else if (key == "driver_version") {
            if (!parse_uint() || number > static_cast<uint64_t>(INT32_MAX)) { return luisa::nullopt; }
            caps.driver_version = static_cast<int32_t>(number);
        } else if (key == "nvrtc_version") {
            if (!parse_uint() || number > static_cast<uint64_t>(INT32_MAX)) { return luisa::nullopt; }
            caps.nvrtc_version = static_cast<int32_t>(number);
        } else if (key == "locality_domain_count") {
            if (!parse_uint() || number > UINT32_MAX) { return luisa::nullopt; }
            caps.locality_domain_count = static_cast<uint32_t>(number);
        } else if (key == "max_oversized_shared_memory_per_block") {
            if (!parse_uint() || number > UINT32_MAX) { return luisa::nullopt; }
            caps.max_oversized_shared_memory_per_block = static_cast<uint32_t>(number);
        } else if (key == "shader_sin_2pi") {
            if (!parse_bool(caps.shader_sin_2pi)) { return luisa::nullopt; }
        } else if (key == "elect_sync") {
            if (!parse_bool(caps.elect_sync)) { return luisa::nullopt; }
        } else if (key == "prefetch_l2") {
            if (!parse_bool(caps.prefetch_l2)) { return luisa::nullopt; }
        } else if (key == "set_max_nreg") {
            if (!parse_bool(caps.set_max_nreg)) { return luisa::nullopt; }
        } else if (key == "pdl") {
            if (!parse_bool(caps.pdl)) { return luisa::nullopt; }
        } else if (key == "cluster_launch") {
            if (!parse_bool(caps.cluster_launch)) { return luisa::nullopt; }
        } else if (key == "portable_cluster_size_mode") {
            if (!parse_bool(caps.portable_cluster_size_mode)) { return luisa::nullopt; }
        } else if (key == "shared_memory_mode") {
            if (!parse_bool(caps.shared_memory_mode)) { return luisa::nullopt; }
        } else if (key == "stream_mem_op") {
            if (!parse_bool(caps.stream_mem_op)) { return luisa::nullopt; }
        } else if (key == "stream_mem_op_atomic") {
            if (!parse_bool(caps.stream_mem_op_atomic)) { return luisa::nullopt; }
        } else if (key == "memcpy_attributes") {
            if (!parse_bool(caps.memcpy_attributes)) { return luisa::nullopt; }
        } else if (key == "graph_recapture") {
            if (!parse_bool(caps.graph_recapture)) { return luisa::nullopt; }
        } else if (key == "graph_node_params") {
            if (!parse_bool(caps.graph_node_params)) { return luisa::nullopt; }
        } else if (key == "graph_host_func_sync_mode") {
            if (!parse_bool(caps.graph_host_func_sync_mode)) { return luisa::nullopt; }
        } else if (key == "green_context") {
            if (!parse_bool(caps.green_context)) { return luisa::nullopt; }
        } else if (key == "cig_d3d12") {
            if (!parse_bool(caps.cig_d3d12)) { return luisa::nullopt; }
        } else if (key == "cig_vulkan") {
            if (!parse_bool(caps.cig_vulkan)) { return luisa::nullopt; }
        } else if (key == "cuda_tile") {
            if (!parse_bool(caps.cuda_tile)) { return luisa::nullopt; }
        } else {
            // Unknown keys are ignored for forward compatibility.
        }
    }
    if (!saw_any) { return luisa::nullopt; }
    return caps;
}

}// namespace luisa::compute
