// Plan 1B (#5-#12) runtime tests.
//
// Covers:
//   1. cuda.capabilities.v1 codec round-trip / malformed rejection and
//      synthetic old-driver / old-arch capability degradation.
//   2. Live capability query on cuda (must decode with sm_89 + driver >= 13.5)
//      and on dx / vk (must return an empty string -> decode -> nullopt).
//   3. ShaderOption hash sensitivity for the CUDA-only launch attributes.
//   4. CUDAStreamMemOpCommand (write / wait / atomic reductions) on cuda.
//   5. CUDAMemcpyWithAttrsCommand H2D -> D2D -> D2H 64 KiB round-trip on cuda.
//   6. CudaGraphExt CUDA 13.5 capabilities, host-func sync mode and node params.
//
// Run with: test_cuda_135_runtime cuda | dx | vk
#include "ut/ut.hpp"
#include "test_device.h"

#include <atomic>
#include <cstdint>
#include <cstring>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/rhi/cuda_capabilities.h>
#include <luisa/backends/ext/registry.h>
#include <luisa/backends/ext/cuda_stream_mem_op_cmd.h>
#include <luisa/backends/ext/cuda_memcpy_attrs_cmd.h>
#include <luisa/backends/ext/cuda/cuda_graph_ext.h>
#include <luisa/dsl/sugar.h>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] bool same_capabilities(const CudaCapabilities &a, const CudaCapabilities &b) noexcept {
    return a.compute_capability == b.compute_capability &&
           a.driver_version == b.driver_version &&
           a.nvrtc_version == b.nvrtc_version &&
           a.locality_domain_count == b.locality_domain_count &&
           a.max_oversized_shared_memory_per_block == b.max_oversized_shared_memory_per_block &&
           a.shader_sin_2pi == b.shader_sin_2pi &&
           a.elect_sync == b.elect_sync &&
           a.prefetch_l2 == b.prefetch_l2 &&
           a.set_max_nreg == b.set_max_nreg &&
           a.pdl == b.pdl &&
           a.cluster_launch == b.cluster_launch &&
           a.portable_cluster_size_mode == b.portable_cluster_size_mode &&
           a.shared_memory_mode == b.shared_memory_mode &&
           a.stream_mem_op == b.stream_mem_op &&
           a.stream_mem_op_atomic == b.stream_mem_op_atomic &&
           a.memcpy_attributes == b.memcpy_attributes &&
           a.graph_recapture == b.graph_recapture &&
           a.graph_node_params == b.graph_node_params &&
           a.graph_host_func_sync_mode == b.graph_host_func_sync_mode &&
           a.green_context == b.green_context &&
           a.cig_d3d12 == b.cig_d3d12 &&
           a.cig_vulkan == b.cig_vulkan &&
           a.cuda_tile == b.cuda_tile;
}

void test_capability_codec() {
    CudaCapabilities caps{};
    caps.compute_capability = 121u;
    caps.driver_version = 13050;
    caps.nvrtc_version = 130500;
    caps.locality_domain_count = 2u;
    caps.max_oversized_shared_memory_per_block = 256u * 1024u;
    caps.shader_sin_2pi = true;
    caps.elect_sync = true;
    caps.prefetch_l2 = true;
    caps.set_max_nreg = true;
    caps.pdl = true;
    caps.cluster_launch = true;
    caps.portable_cluster_size_mode = true;
    caps.shared_memory_mode = true;
    caps.stream_mem_op = true;
    caps.stream_mem_op_atomic = true;
    caps.memcpy_attributes = true;
    caps.graph_recapture = true;
    caps.graph_node_params = true;
    caps.graph_host_func_sync_mode = true;
    caps.green_context = true;
    caps.cig_d3d12 = true;
    caps.cig_vulkan = true;
    caps.cuda_tile = true;

    auto encoded = encode_cuda_capabilities(caps);
    expect(!encoded.empty());
    auto decoded = decode_cuda_capabilities(encoded);
    expect(decoded.has_value()) << "round-trip must decode";
    if (decoded) {
        expect(same_capabilities(*decoded, caps)) << "round-trip must preserve every field";
    }
    // The typed static decoder agrees with the free function.
    auto typed = CudaCapabilities::decode(encoded);
    expect(typed.has_value() && same_capabilities(*typed, caps));

    // Mixed true/false and default snapshot round-trip as well.
    CudaCapabilities mixed{};
    mixed.compute_capability = 89u;
    mixed.driver_version = 12000;
    mixed.nvrtc_version = 120400;
    mixed.prefetch_l2 = true;
    mixed.stream_mem_op = true;
    auto mixed_round_trip = decode_cuda_capabilities(encode_cuda_capabilities(mixed));
    expect(mixed_round_trip.has_value() && same_capabilities(*mixed_round_trip, mixed));

    // Unknown keys are ignored for forward compatibility.
    auto forward = decode_cuda_capabilities("compute_capability=89;future_field=42;elect_sync=1;");
    expect(forward.has_value());
    if (forward) {
        expect(forward->compute_capability == 89u);
        expect(forward->elect_sync);
        expect(forward->prefetch_l2 == false);
    }
    auto unknown_only = decode_cuda_capabilities("future_only=7");
    expect(unknown_only.has_value() && unknown_only->compute_capability == 0u);

    // Empty and malformed inputs fail closed with nullopt.
    const char *malformed[] = {
        "",
        ";",
        "garbage",
        "=1",
        "compute_capability=",
        "compute_capability=abc",
        "compute_capability=-1",
        "compute_capability=99999999999999999999999",
        "compute_capability=89;shader_sin_2pi=2",
        "compute_capability=89;elect_sync=true",
        "compute_capability=89;;elect_sync=1",
        ";elect_sync=1",
        "compute_capability=89;driver_version=9999999999999",
        "compute_capability=89 shader_sin_2pi=1",
    };
    for (auto text : malformed) {
        expect(!decode_cuda_capabilities(text).has_value())
            << "malformed capability reply must be rejected: '" << text << "'";
    }
    expect(!decode_cuda_capabilities(luisa::string_view{}).has_value());
}

void test_synthetic_capability_gates() {
    // sm_80 + driver 11.7 (CUDA 11.7): only the base bits are available.
    {
        CudaCapabilityProbeInputs in{};
        in.compute_capability = 80u;
        in.driver_version = 11070;
        in.nvrtc_version = 11070;
        in.cuda_version = 13050;
        in.atomic_reduction_supported = true;// must be ignored: driver too old
        in.green_context_available = true;   // must be ignored: driver < 12.4
        auto c = derive_cuda_capabilities(in);
        expect(c.compute_capability == 80u);
        expect(c.driver_version == 11070);
        expect(!c.shader_sin_2pi);
        expect(!c.elect_sync);
        expect(c.prefetch_l2);
        expect(!c.set_max_nreg);
        expect(!c.pdl);
        expect(!c.cluster_launch);
        expect(!c.portable_cluster_size_mode);
        expect(!c.shared_memory_mode);
        expect(c.stream_mem_op);
        expect(!c.stream_mem_op_atomic);
        expect(!c.memcpy_attributes);
        expect(!c.graph_recapture && !c.graph_node_params && !c.graph_host_func_sync_mode);
        expect(!c.green_context);
        expect(!c.cig_d3d12 && !c.cig_vulkan);
        expect(!c.cuda_tile);
    }
    // sm_89 (Ada) + driver 12.0: still below Hopper for cluster/PDL, below 13.5
    // for every CUDA 13.5 feature.
    {
        CudaCapabilityProbeInputs in{};
        in.compute_capability = 89u;
        in.driver_version = 12000;
        in.nvrtc_version = 120400;
        in.cuda_version = 13050;
        auto c = derive_cuda_capabilities(in);
        expect(!c.elect_sync);
        expect(c.prefetch_l2);
        expect(!c.set_max_nreg);
        expect(!c.pdl);
        expect(!c.cluster_launch);
        expect(!c.portable_cluster_size_mode);
        expect(!c.shared_memory_mode);
        expect(c.stream_mem_op);
        expect(!c.memcpy_attributes);
        expect(!c.graph_recapture);
        expect(!c.cuda_tile);
    }
    // sm_90 (Hopper) + driver 12.0: Hopper features on, 13.5 features off.
    {
        CudaCapabilityProbeInputs in{};
        in.compute_capability = 90u;
        in.driver_version = 12000;
        in.nvrtc_version = 120400;
        in.cuda_version = 13050;
        auto c = derive_cuda_capabilities(in);
        expect(c.elect_sync);
        expect(c.set_max_nreg);
        expect(c.pdl);
        expect(c.cluster_launch);
        expect(!c.portable_cluster_size_mode);// driver < 13.5
        expect(!c.shared_memory_mode);
        expect(!c.memcpy_attributes);
        expect(!c.graph_node_params && !c.graph_recapture && !c.graph_host_func_sync_mode);
        expect(!c.cuda_tile);// NVRTC 12.4 < 13.4
    }
    // sm_107 (Rubin) + driver 13.0: arch is known, 13.5 still gated by driver,
    // and the compile-time toolkit version is min()ed with the driver.
    {
        CudaCapabilityProbeInputs in{};
        in.compute_capability = 107u;
        in.driver_version = 13000;
        in.nvrtc_version = 130400;
        in.cuda_version = 13050;
        in.atomic_reduction_supported = true;
        in.cig_d3d12_supported = true;
        in.cig_vulkan_supported = true;
        auto c = derive_cuda_capabilities(in);
        expect(c.elect_sync && c.prefetch_l2 && c.set_max_nreg);
        expect(c.pdl && c.cluster_launch);
        expect(!c.portable_cluster_size_mode);
        expect(!c.shared_memory_mode);
        expect(!c.stream_mem_op_atomic);
        expect(!c.memcpy_attributes);
        expect(!c.graph_recapture && !c.graph_node_params && !c.graph_host_func_sync_mode);
        expect(!c.cig_d3d12 && !c.cig_vulkan);
        expect(c.cuda_tile);// sm_90+ and NVRTC >= 13.4
    }
    // Old toolkit (13.0) with a new driver (13.5): compile-time API gating still
    // disables the 13.5-only features.
    {
        CudaCapabilityProbeInputs in{};
        in.compute_capability = 121u;
        in.driver_version = 13050;
        in.nvrtc_version = 130000;
        in.cuda_version = 13000;
        in.atomic_reduction_supported = true;
        in.green_context_available = true;
        auto c = derive_cuda_capabilities(in);
        expect(!c.portable_cluster_size_mode);
        expect(!c.shared_memory_mode);
        expect(!c.stream_mem_op_atomic);
        expect(!c.memcpy_attributes);
        expect(!c.graph_recapture && !c.graph_node_params && !c.graph_host_func_sync_mode);
        expect(c.green_context);// driver >= 12.4 probe is independent of 13.5
        expect(!c.cuda_tile);// NVRTC 13.0 < 13.4
    }
    // sm_121 (Blackwell) + driver 13.5 + NVRTC 13.5 with every device probe on.
    {
        CudaCapabilityProbeInputs in{};
        in.compute_capability = 121u;
        in.driver_version = 13050;
        in.nvrtc_version = 130500;
        in.cuda_version = 13050;
        in.locality_domain_count = 2u;
        in.max_oversized_shared_memory_per_block = 256u * 1024u;
        in.atomic_reduction_supported = true;
        in.green_context_available = true;
        in.cig_d3d12_supported = true;
        in.cig_vulkan_supported = true;
        auto c = derive_cuda_capabilities(in);
        expect(c.compute_capability == 121u);
        expect(c.locality_domain_count == 2u);
        expect(c.max_oversized_shared_memory_per_block == 256u * 1024u);
        expect(c.shader_sin_2pi);
        expect(c.elect_sync && c.prefetch_l2 && c.set_max_nreg);
        expect(c.pdl && c.cluster_launch);
        expect(c.portable_cluster_size_mode && c.shared_memory_mode);
        expect(c.stream_mem_op && c.stream_mem_op_atomic);
        expect(c.memcpy_attributes);
        expect(c.graph_recapture && c.graph_node_params && c.graph_host_func_sync_mode);
        expect(c.green_context);
        expect(c.cig_d3d12 && c.cig_vulkan);
        expect(c.cuda_tile);
    }
}

void test_shader_option_hash() {
    luisa::hash<ShaderOption> hasher{};
    auto base = ShaderOption{.enable_cache = false};
    auto base_hash = hasher(base);
    expect(cuda_only_shader_option_attribute(base) == nullptr);

    auto cluster = base;
    cluster.cluster_dim = make_uint3(2u, 1u, 1u);
    auto cluster2 = base;
    cluster2.cluster_dim = make_uint3(4u, 1u, 1u);
    auto portable = base;
    portable.portable_cluster_size_mode = 1u;
    auto portable2 = base;
    portable2.portable_cluster_size_mode = 2u;
    auto shared = base;
    shared.shared_memory_mode = 2u;
    auto dynamic_shared = base;
    dynamic_shared.dynamic_shared_memory_bytes = 16384u;

    expect(base_hash != hasher(cluster)) << "cluster_dim must affect the hash";
    expect(hasher(cluster) != hasher(cluster2)) << "distinct cluster_dim must hash differently";
    expect(base_hash != hasher(portable)) << "portable_cluster_size_mode must affect the hash";
    expect(hasher(portable) != hasher(portable2)) << "distinct portable modes must hash differently";
    expect(base_hash != hasher(shared)) << "shared_memory_mode must affect the hash";
    expect(base_hash != hasher(dynamic_shared))
        << "dynamic_shared_memory_bytes must affect the hash";

    auto attr_name = [](const ShaderOption &opt) noexcept -> luisa::string_view {
        auto name = cuda_only_shader_option_attribute(opt);
        return name == nullptr ? luisa::string_view{} : luisa::string_view{name};
    };
    expect(attr_name(cluster) == "cluster_dim");
    expect(attr_name(portable) == "portable_cluster_size_mode");
    expect(attr_name(shared) == "shared_memory_mode");
    expect(attr_name(dynamic_shared) == "dynamic_shared_memory_bytes");

    // Registry names for the new CUDA custom command UUIDs.
    expect(luisa::to_string(CustomCommandUUID::CUDA_STREAM_MEM_OP) == "CUDA_STREAM_MEM_OP");
    expect(luisa::to_string(CustomCommandUUID::CUDA_MEMCPY_WITH_ATTRS) == "CUDA_MEMCPY_WITH_ATTRS");
}

void test_live_query(Device &device, luisa::string_view backend) {
    auto raw = device.query(cuda_capabilities_query_name);
    auto decoded = decode_cuda_capabilities(raw);
    if (backend == "cuda") {
        expect(decoded.has_value()) << "CUDA backend must answer cuda.capabilities.v1";
        if (!decoded) { return; }
        auto caps = *decoded;
        LUISA_INFO("CUDA capabilities: cc={} driver={} nvrtc={} "
                   "stream_mem_op_atomic={} memcpy_attrs={} graph_node_params={} "
                   "green_context={} locality_domains={}",
                   caps.compute_capability, caps.driver_version, caps.nvrtc_version,
                   caps.stream_mem_op_atomic, caps.memcpy_attributes,
                   caps.graph_node_params, caps.green_context,
                   caps.locality_domain_count);
        expect(caps.compute_capability == 89u)
            << "expected the RTX 4080 SUPER sm_89 device";
        expect(caps.driver_version >= 13050);
        expect(caps.nvrtc_version >= 130500);
        expect(caps.shader_sin_2pi);
        expect(caps.prefetch_l2);
        expect(caps.stream_mem_op);
        expect(caps.pdl == (caps.compute_capability >= 90u));
        expect(caps.elect_sync == (caps.compute_capability >= 90u));
        // The typed query decodes the same schema.
        auto typed = device.query<CudaCapabilities>();
        expect(typed.has_value() && same_capabilities(*typed, caps));
    } else {
        expect(raw.empty())
            << "non-CUDA backend must answer an empty cuda.capabilities.v1";
        expect(!decoded.has_value())
            << "empty capability reply must decode to nullopt";
    }
}

void test_stream_mem_op(Device &device) {
    auto caps_opt = decode_cuda_capabilities(device.query(cuda_capabilities_query_name));
    expect(caps_opt.has_value());
    if (!caps_opt) { return; }
    auto caps = *caps_opt;
    expect(caps.stream_mem_op) << "CUDA stream mem ops require driver >= 11.7";
    if (!caps.stream_mem_op) { return; }

    // Layout (24 uint slots = 96 bytes, 64-bit values live on 8-byte slots):
    //   [0]      wait GEQ target (pre-set 5)
    //   [1]      wait EQ target  (pre-set 7)
    //   [2]      WRITE_VALUE_32 target
    //   [4..5]   WRITE_VALUE_64 target
    //   [6]      atomic ADD 32: 10 + 5 = 15
    //   [7]      atomic OR 32: 0xF0 | 0x0F = 0xFF
    //   [8]      atomic AND 32: 0xFF & 0x0F = 0x0F
    //   [12..13] atomic ADD 64: 0x0000000100000000 + 0x0000000200000000
    //   [14..15] atomic OR 64: 0xF0 | 0x0F = 0xFF
    //   [18..19] atomic AND 64: 0xFF & 0x0F = 0x0F
    constexpr auto slot_count = 24u;
    Buffer<uint> counters = device.create_buffer<uint>(slot_count);
    luisa::vector<uint> initial(slot_count, 0u);
    initial[0] = 5u;
    initial[1] = 7u;
    initial[6] = 10u;
    initial[7] = 0xF0u;
    initial[8] = 0xFFu;
    auto store_u64 = [&](size_t slot, uint64_t value) noexcept {
        std::memcpy(&initial[slot], &value, sizeof(value));
    };
    store_u64(12u, 0x0000000100000000ull);
    store_u64(14u, 0x00000000000000F0ull);
    store_u64(18u, 0x00000000000000FFull);

    auto stream = device.create_stream();
    stream << counters.copy_from(luisa::span{initial}) << synchronize();

    using Op = CUDAStreamMemOpCommand::Op;
    using Entry = CUDAStreamMemOpCommand::Entry;
    const auto buffer_handle = counters.handle();
    luisa::vector<Entry> entries;
    entries.emplace_back(Entry{Op::WAIT_VALUE_32_GEQ, buffer_handle, 0u * 4u, 5u, 0u});
    entries.emplace_back(Entry{Op::WAIT_VALUE_32_EQ, buffer_handle, 1u * 4u, 7u, 0u});
    entries.emplace_back(Entry{Op::WRITE_VALUE_32, buffer_handle, 2u * 4u, 0xCAFEBABEu, 0u});
    entries.emplace_back(Entry{Op::WRITE_VALUE_64, buffer_handle, 4u * 4u,
                               0x0123456789ABCDEFull, 0u});
    if (caps.stream_mem_op_atomic) {
        entries.emplace_back(Entry{Op::ATOMIC_REDUCTION_ADD_32, buffer_handle, 6u * 4u, 5u, 0u});
        entries.emplace_back(Entry{Op::ATOMIC_REDUCTION_OR_32, buffer_handle, 7u * 4u, 0x0Fu, 0u});
        entries.emplace_back(Entry{Op::ATOMIC_REDUCTION_AND_32, buffer_handle, 8u * 4u, 0x0Fu, 0u});
        entries.emplace_back(Entry{Op::ATOMIC_REDUCTION_ADD_64, buffer_handle, 12u * 4u,
                                   0x0000000200000000ull, 0u});
        entries.emplace_back(Entry{Op::ATOMIC_REDUCTION_OR_64, buffer_handle, 14u * 4u,
                                   0x000000000000000Full, 0u});
        entries.emplace_back(Entry{Op::ATOMIC_REDUCTION_AND_64, buffer_handle, 18u * 4u,
                                   0x000000000000000Full, 0u});
    } else {
        LUISA_INFO("CUDA stream mem op atomic reductions unsupported on this "
                   "device; checking write/wait only.");
    }

    // Resource usage tracking reports READ_WRITE on every referenced buffer.
    auto command = luisa::make_unique<CUDAStreamMemOpCommand>(std::move(entries));
    {
        auto visited = 0u;
        command->traverse_arguments([&]<typename T>(const T &resource, Usage usage) noexcept {
            if constexpr (std::is_same_v<std::decay_t<T>, Argument::Buffer>) {
                expect(resource.handle == buffer_handle);
                expect(luisa::to_underlying(usage) == luisa::to_underlying(Usage::READ_WRITE));
                ++visited;
            }
        });
        expect(visited == command->entries().size());
    }

    CommandList list;
    list << std::move(command);
    stream << list.commit() << synchronize();

    luisa::vector<uint> result(slot_count, 0u);
    stream << counters.copy_to(luisa::span{result}) << synchronize();
    expect(result[2] == 0xCAFEBABEu) << "WRITE_VALUE_32 must store the value";
    uint64_t written64 = 0u;
    std::memcpy(&written64, &result[4], sizeof(written64));
    expect(written64 == 0x0123456789ABCDEFull) << "WRITE_VALUE_64 must store the value";
    if (caps.stream_mem_op_atomic) {
        expect(result[6] == 15u) << "ATOMIC_REDUCTION_ADD_32";
        expect(result[7] == 0xFFu) << "ATOMIC_REDUCTION_OR_32";
        expect(result[8] == 0x0Fu) << "ATOMIC_REDUCTION_AND_32";
        uint64_t add64 = 0u;
        uint64_t or64 = 0u;
        uint64_t and64 = 0u;
        std::memcpy(&add64, &result[12], sizeof(add64));
        std::memcpy(&or64, &result[14], sizeof(or64));
        std::memcpy(&and64, &result[18], sizeof(and64));
        expect(add64 == 0x0000000300000000ull) << "ATOMIC_REDUCTION_ADD_64";
        expect(or64 == 0x00000000000000FFull) << "ATOMIC_REDUCTION_OR_64";
        expect(and64 == 0x000000000000000Full) << "ATOMIC_REDUCTION_AND_64";
    }
}

void test_shader_option_launch_attributes(Device &device) {
    // Cluster launches require sm_90+, so on this sm_89 device only the
    // dynamic-shared and shared-memory-mode attributes are exercised live.
    constexpr auto count = 64u;
    Buffer<uint> out = device.create_buffer<uint>(count);
    Kernel1D kernel = [](BufferUInt o) noexcept {
        set_block_size(64u, 1u, 1u);
        auto i = dispatch_id().x;
        o.write(i, i + 1u);
    };
    auto stream = device.create_stream();
    auto check = [&](const ShaderOption &option, const char *what) noexcept {
        auto shader = device.compile(kernel, option);
        expect(bool(shader)) << what << ": shader must compile";
        if (!shader) { return; }
        stream << shader(out).dispatch(count) << synchronize();
        luisa::vector<uint> host(count, 0u);
        stream << out.copy_to(luisa::span{host}) << synchronize();
        auto ok = true;
        for (auto i = 0u; i < count; i++) {
            if (host[i] != i + 1u) { ok = false; }
        }
        expect(ok) << what << ": dispatch must produce the expected values";
    };
    check(ShaderOption{.enable_cache = false,
                       .dynamic_shared_memory_bytes = 1024u},
          "ShaderOption::dynamic_shared_memory_bytes");
    check(ShaderOption{.enable_cache = false,
                       .shared_memory_mode = 1u},
          "ShaderOption::shared_memory_mode = 1");
    check(ShaderOption{.enable_cache = false,
                       .shared_memory_mode = 2u,
                       .dynamic_shared_memory_bytes = 1024u},
          "ShaderOption::shared_memory_mode = 2");
}

void test_memcpy_with_attrs(Device &device) {
    auto caps_opt = decode_cuda_capabilities(device.query(cuda_capabilities_query_name));
    expect(caps_opt.has_value());
    if (!caps_opt) { return; }
    if (!caps_opt->memcpy_attributes) {
        LUISA_WARNING("cuMemcpyWithAttributesAsync unsupported on this driver; "
                      "skipping CUDAMemcpyWithAttrsCommand test.");
        return;
    }

    constexpr size_t element_count = 64u * 1024u / sizeof(uint);// 64 KiB
    constexpr size_t offset_elements = 256u;                  // 1024-byte offset
    constexpr size_t total_elements = element_count + 2u * offset_elements;
    constexpr uint sentinel = 0xDEADBEEFu;

    luisa::vector<uint> pattern(element_count);
    for (size_t i = 0u; i < element_count; i++) {
        pattern[i] = 0xA5A50000u ^ static_cast<uint>(i * 2654435761u);
    }
    luisa::vector<uint> initial(total_elements, sentinel);
    luisa::vector<uint> output(element_count, 0u);

    Buffer<uint> src = device.create_buffer<uint>(total_elements);
    Buffer<uint> dst = device.create_buffer<uint>(total_elements);
    auto stream = device.create_stream();
    stream << src.copy_from(luisa::span{initial})
           << dst.copy_from(luisa::span{initial})
           << synchronize();

    using Cmd = CUDAMemcpyWithAttrsCommand;
    const auto byte_size = static_cast<size_t>(element_count * sizeof(uint));
    const auto byte_offset = static_cast<size_t>(offset_elements * sizeof(uint));

    CommandList list;
    // H2D: pageable host source -> device buffer with the overlap hint.
    list << luisa::make_unique<Cmd>(Cmd::host_to_buffer(
        src.handle(), byte_offset, pattern.data(), byte_size,
        true, Cmd::SrcAccessOrder::ANY));
    // D2D: stream-ordered device source.
    list << luisa::make_unique<Cmd>(Cmd::buffer_to_buffer(
        dst.handle(), byte_offset, src.handle(), byte_offset, byte_size,
        true, Cmd::SrcAccessOrder::STREAM));
    // D2H: device source -> host destination.
    list << luisa::make_unique<Cmd>(Cmd::buffer_to_host(
        dst.handle(), byte_offset, output.data(), byte_size,
        false, Cmd::SrcAccessOrder::STREAM));
    stream << list.commit() << synchronize();

    auto mismatches = 0u;
    for (size_t i = 0u; i < element_count; i++) {
        if (output[i] != pattern[i]) {
            if (mismatches < 4u) {
                LUISA_WARNING("CUDAMemcpyWithAttrsCommand mismatch at {}: got 0x{:08x}, "
                              "expected 0x{:08x}",
                              i, output[i], pattern[i]);
            }
            ++mismatches;
        }
    }
    expect(mismatches == 0u) << "H2D -> D2D -> D2H 64 KiB round-trip must be bitwise exact";

    // The bytes surrounding the offset region must be untouched.
    luisa::vector<uint> dst_check(total_elements, 0u);
    stream << dst.copy_to(luisa::span{dst_check}) << synchronize();
    expect(dst_check[0] == sentinel);
    expect(dst_check[offset_elements - 1u] == sentinel);
    expect(dst_check[offset_elements] == pattern[0]);
    expect(dst_check[offset_elements + element_count - 1u] == pattern[element_count - 1u]);
    expect(dst_check[offset_elements + element_count] == sentinel);
}

std::atomic<int> g_graph_host_calls{0};

void graph_host_func_callback(void *user_data) noexcept {
    auto *counter = static_cast<std::atomic<int> *>(user_data);
    if (counter != nullptr) { counter->fetch_add(1, std::memory_order_relaxed); }
}

void test_graph_ext(Device &device, luisa::string_view backend) {
    auto *ext = device.extension<CudaGraphExt>();
    if (backend != "cuda") {
        expect(ext == nullptr) << "CudaGraphExt must be null on non-CUDA backends";
        return;
    }
    expect(ext != nullptr) << "CudaGraphExt must be available on CUDA";
    if (ext == nullptr) { return; }

    auto caps = ext->capabilities();
    LUISA_INFO("CudaGraphExt capabilities: toolkit={} recapture={} node_params={} "
               "host_func_sync_mode={}",
               caps.cuda_version, caps.recapture, caps.node_params,
               caps.host_func_sync_mode);
    expect(caps.cuda_version >= 13050u);
    expect(caps.recapture) << "driver 13.5 must expose cuStreamBeginRecaptureToGraph";
    expect(caps.node_params) << "driver 13.5 must expose graph node parameter APIs";
    expect(caps.host_func_sync_mode) << "driver 13.5 must expose cuLaunchHostFunc_v2";
    expect(ext->node_params_size() > 0u) << "CUgraphNodeParams size must be reported";

    auto stream = device.create_stream();
    // Host function with the 13.5 spinwait sync mode.
    g_graph_host_calls.store(0, std::memory_order_relaxed);
    expect(ext->launch_host_func(stream.handle(), graph_host_func_callback,
                                 &g_graph_host_calls,
                                 CudaGraphExt::HostFuncSyncMode::SPINWAIT))
        << "cuLaunchHostFunc_v2(SPINWAIT) must be accepted";
    stream << synchronize();
    expect(g_graph_host_calls.load(std::memory_order_relaxed) == 1)
        << "the spinwait host function must have executed";

    // Node parameter round-trip on a graph built from a kernel dispatch.
    Buffer<uint> buffer = device.create_buffer<uint>(256u);
    Kernel1D kernel = [](BufferUInt b) noexcept {
        set_block_size(256u, 1u, 1u);
        b.write(dispatch_id().x, dispatch_id().x);
    };
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = false});
    expect(bool(shader)) << "trivial CUDA kernel must compile";
    if (shader) {
        auto cmdlist = CommandList::create();
        cmdlist << shader(buffer).dispatch(256u);
        auto graph = ext->create_graph(std::move(cmdlist.commit()).command_list());
        if (graph.handle().handle != CudaGraphExt::invalid_handle) {
            auto bytes = ext->node_params_size();
            luisa::vector<std::byte> params(bytes);
            auto fetched = ext->get_node_params(graph.handle().handle, 0u,
                                                params.data(), bytes);
            expect(fetched) << "cuGraphNodeGetParams must read the kernel node params";
            if (fetched) {
                expect(ext->set_node_params(graph.handle().handle, 0u,
                                            params.data(), bytes))
                    << "cuGraphNodeSetParams_v2 must accept the node's own params";
            }
            expect(!ext->get_node_params(graph.handle().handle, 0u,
                                         params.data(), bytes - 1u))
                << "a wrong params buffer size must fail closed";
            expect(!ext->get_node_params(CudaGraphExt::invalid_handle, 0u,
                                         params.data(), bytes));
        } else {
            LUISA_WARNING("create_graph failed; skipping graph node params check.");
        }
    }

    // Recapture on invalid handles fails closed without touching the driver.
    expect(!ext->begin_recapture(CudaGraphExt::invalid_handle, stream.handle(),
                                 nullptr, nullptr));
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));

    // Host-only checks: run without creating a device.
    "cuda_capabilities_codec"_test = test_capability_codec;
    "cuda_capabilities_synthetic_gates"_test = test_synthetic_capability_gates;
    "shader_option_launch_attribute_hash"_test = test_shader_option_hash;

    auto backend = luisa::test::backend_name_from_ut(argc, argv);
    if (!backend) { return 0; }
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) { return 0; }
    auto &device = dc->device;

    "live_cuda_capabilities_query"_test = [&] { test_live_query(device, *backend); };
    if (*backend == "cuda") {
        "cuda_shader_option_launch_attributes"_test = [&] { test_shader_option_launch_attributes(device); };
        "cuda_stream_mem_op"_test = [&] { test_stream_mem_op(device); };
        "cuda_memcpy_with_attrs"_test = [&] { test_memcpy_with_attrs(device); };
    }
    "cuda_graph_ext_135"_test = [&] { test_graph_ext(device, *backend); };
    return 0;
}
