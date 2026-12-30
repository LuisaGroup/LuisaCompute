#include <luisa/runtime/rhi/device_execution_info.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/hash.h>
#include <luisa/ast/statement.h>

#include "metal_builtin_air.h"
#include "metal_compiler.h"
#include "metal_buffer.h"
#include "metal_texture.h"
#include "metal_stream.h"
#include "metal_event.h"
#include "metal_swapchain.h"
#include "metal_bindless_array.h"
#include "metal_accel.h"
#include "metal_mesh.h"
#include "metal_curve.h"
#include "metal_procedural_primitive.h"
#include "metal_motion_instance.h"
#include "metal_shader.h"
#include "metal_depth_buffer.h"
#include "metal_raster_ext.h"
#include "metal_raster_shader.h"
#include "metal_device.h"
#include "metal_static_backend.h"

#include "llvm_codegen/metal_codegen_llvm.h"
#include "metal_air_pipeline.h"
#include "metal_xir_pipeline.h"

// extensions
#include "metal_denoiser.h"
#include "metal_dstorage.h"
#include "metal_pinned_memory.h"
#include "metal_debug_capture.h"
#if LUISA_METAL4_ENABLE_TEX_COMPRESS
#include "metal_tex_compress.h"
#endif
#include "metal_timing.h"
#ifdef LUISA_ENABLE_XIR
#include "../common/xir_autodiff.h"
#endif

#include <cstdlib>
#include <algorithm>

namespace luisa::compute::metal {

namespace {

// Bump this whenever a Metal AIR lowering or ABI change can alter generated
// code without changing the source AST, ShaderOption, or target tuple.
constexpr auto metal_air_compute_cache_revision =
    0x4c55495341414923ull;

[[nodiscard]] uint64_t pack_air_version(
    MetalAIRVersion version) noexcept {
    return static_cast<uint64_t>(version.major) << 42u |
           static_cast<uint64_t>(version.minor) << 21u |
           static_cast<uint64_t>(version.patch);
}

[[nodiscard]] uint64_t metal_air_compute_cache_key(
    Function kernel, const ShaderOption &option,
    const MetalAIRTarget &target,
    MetalRayQueryPipelinePolicy ray_query_policy) noexcept {
    const auto respect_noinline = []() noexcept -> uint64_t {
        if (auto env = std::getenv("LUISA_METAL4_RESPECT_NOINLINE")) {
            return luisa::string_view{env} != "0" ? 1u : 0u;
        }
        return 2u;
    }();
    const uint64_t enable_lsv = []() noexcept -> uint64_t {
        if (auto env = std::getenv("LUISA_METAL4_ENABLE_LSV")) {
            return luisa::string_view{env} != "0" ? 1u : 0u;
        }
        return 0u;
    }();
    const uint64_t disable_dyn_fo = []() noexcept -> uint64_t {
        if (auto env = std::getenv("LUISA_METAL4_DISABLE_DYN_FORCE_OPAQUE")) {
            return luisa::string_view{env} != "0" ? 1u : 0u;
        }
        return 0u;
    }();
    return luisa::hash_combine({kernel.hash(),
                                luisa::hash_value(option),
                                static_cast<uint64_t>(target.platform),
                                pack_air_version(target.operating_system_version),
                                pack_air_version(target.sdk_version),
                                static_cast<uint64_t>(ray_query_policy.enabled),
                                static_cast<uint64_t>(
                                    ray_query_policy.max_captured_payload_bytes),
                                respect_noinline,
                                enable_lsv,
                                disable_dyn_fo,
                                metal_air_compute_cache_revision});
}

[[nodiscard]] MetalRayQueryPipelinePolicy
metal_ray_query_pipeline_policy(
    MTL::Device *device, Function kernel,
    const ShaderOption &option) noexcept {
    auto builtin_callables = kernel.propagated_builtin_callables();
    auto uses_ray_query = builtin_callables.uses_ray_query();
    auto uses_motion_ray_query =
        builtin_callables.uses_ray_query_motion_blur();
    MetalRayQueryPipelinePolicy policy{
        .enabled = false,
        .max_captured_payload_bytes = 0u};
    if (uses_ray_query && option.enable_ray_query_pipeline) {
        if (option.force_ray_query_pipeline || uses_motion_ray_query) {
            policy = {};
        } else if (device->supportsFamily(MTL::GPUFamilyApple10)) {
            // Matched AB/BA measurements on Apple10 show that the IFT path is
            // decisively faster through 128 bytes of callback payload, while
            // larger payloads cross over or regress. Older measured Apple7
            // hardware consistently favors the stateful loop; Apple8/9 stay
            // conservative until matched device evidence is available.
            policy.enabled = true;
            policy.max_captured_payload_bytes = 128u;
        }
    }
    if (uses_ray_query) {
        auto payload_budget = luisa::string{"not applicable"};
        if (policy.enabled) {
            payload_budget =
                policy.max_captured_payload_bytes ==
                        std::numeric_limits<size_t>::max() ?
                    luisa::string{"unlimited"} :
                    luisa::format(
                        "{} byte(s)", policy.max_captured_payload_bytes);
        }
        LUISA_VERBOSE(
            "Metal4 ray-query lowering policy: {} (payload budget = {}, "
            "forced = {}, motion-required = {}).",
            policy.enabled ? "IFT enabled" : "stateful loop",
            payload_budget,
            option.force_ray_query_pipeline,
            uses_motion_ray_query);
    }
    return policy;
}

class SampledTextureArgumentAnalysis {

private:
    luisa::unordered_map<uint64_t, luisa::unordered_set<uint32_t>> _sampled;

private:
    [[nodiscard]] bool _is_sampled(Function function, Variable variable) const noexcept {
        if (auto iter = _sampled.find(function.hash()); iter != _sampled.end()) {
            return iter->second.contains(variable.uid());
        }
        return false;
    }

    void _analyze(Function function) noexcept {
        auto [iter, inserted] = _sampled.try_emplace(function.hash());
        if (!inserted) { return; }
        for (auto callable : function.custom_callables()) {
            _analyze(callable->function());
        }
        auto &&sampled = iter->second;
        auto mark_argument = [&sampled](const Expression *expression) noexcept {
            if (expression->tag() != Expression::Tag::REF) { return; }
            auto variable = static_cast<const RefExpr *>(expression)->variable();
            if (variable.type()->is_texture()) { sampled.emplace(variable.uid()); }
        };
        traverse_expressions<true>(
            function.body(),
            [&](const Expression *expression) noexcept {
                if (expression->tag() != Expression::Tag::CALL) { return; }
                auto call = static_cast<const CallExpr *>(expression);
                switch (call->op()) {
                    case CallOp::TEXTURE2D_SAMPLE: [[fallthrough]];
                    case CallOp::TEXTURE2D_SAMPLE_LEVEL: [[fallthrough]];
                    case CallOp::TEXTURE2D_SAMPLE_GRAD: [[fallthrough]];
                    case CallOp::TEXTURE2D_SAMPLE_GRAD_LEVEL: [[fallthrough]];
                    case CallOp::TEXTURE3D_SAMPLE: [[fallthrough]];
                    case CallOp::TEXTURE3D_SAMPLE_LEVEL: [[fallthrough]];
                    case CallOp::TEXTURE3D_SAMPLE_GRAD: [[fallthrough]];
                    case CallOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
                        mark_argument(call->arguments().front());
                        break;
                    case CallOp::CUSTOM: {
                        auto callable = call->custom();
                        for (auto i = 0u; i < callable.arguments().size(); i++) {
                            if (_is_sampled(callable, callable.arguments()[i])) {
                                mark_argument(call->arguments()[i]);
                            }
                        }
                        break;
                    }
                    default: break;
                }
            },
            [](auto) noexcept {},
            [](auto) noexcept {});
    }

public:
    [[nodiscard]] luisa::vector<uint8_t> analyze(Function kernel) noexcept {
        _analyze(kernel);
        luisa::vector<uint8_t> result;
        result.reserve(kernel.arguments().size());
        for (auto argument : kernel.arguments()) {
            result.emplace_back(
                argument.type()->is_texture() && _is_sampled(kernel, argument));
        }
        return result;
    }
};

}// namespace

MetalDevice::MetalDevice(Context &&ctx, const DeviceConfig *config) noexcept
    : DeviceInterface{std::move(ctx)}, _io{nullptr},
      _inqueue_buffer_limit{config == nullptr || config->inqueue_buffer_limit} {

    auto device_index = config == nullptr ||
                                config->device_index == std::numeric_limits<size_t>::max() ?
                            0u :
                            config->device_index;
#if defined(LUISA_PLATFORM_IOS)
    if (!__builtin_available(iOS 26.0, *)) {
        LUISA_ERROR_WITH_LOCATION(
            "The Metal 4 backend requires iOS 26.0 or newer.");
    }
    auto compatible_device_count = static_cast<size_t>(0u);
    if (auto device = MTL::CreateSystemDefaultDevice()) {
        if (device->supportsFamily(MTL::GPUFamilyMetal4)) {
            compatible_device_count = 1u;
            if (device_index == 0u) { _handle = device; }
        }
        if (_handle == nullptr) { device->release(); }
    }
#else
    if (!__builtin_available(macOS 26.0, *)) {
        LUISA_ERROR_WITH_LOCATION(
            "The Metal 4 backend requires macOS 26.0 or newer.");
    }
    auto all_devices = MTL::CopyAllDevices();
    auto compatible_device_count = static_cast<size_t>(0u);
    for (auto i = static_cast<NS::UInteger>(0u); i < all_devices->count(); i++) {
        auto device = all_devices->object<MTL::Device>(i);
        if (!device->supportsFamily(MTL::GPUFamilyMetal4)) { continue; }
        if (compatible_device_count++ == device_index) {
            _handle = device->retain();
        }
    }
    all_devices->release();
#endif
    LUISA_ASSERT(
        _handle != nullptr,
        "Metal 4 device index out of range (required = {}, count = {}).",
        device_index, compatible_device_count);

    NS::Error *error{nullptr};
    auto metal4_compiler_desc = MTL4::CompilerDescriptor::alloc()->init();
    metal4_compiler_desc->setLabel(MTLSTR("LuisaCompute Metal 4 compiler"));
    _metal4_compiler = _handle->newCompiler(metal4_compiler_desc, &error);
    metal4_compiler_desc->release();
    if (error != nullptr) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to create Metal 4 compiler: {}.",
            error->localizedDescription()->utf8String());
    }
    LUISA_ASSERT(_metal4_compiler != nullptr,
                 "Failed to create Metal 4 compiler for device '{}'.",
                 _handle->name()->utf8String());

    // create a default binary IO if none is provided
    if (config == nullptr || config->binary_io == nullptr) {
        auto headless = config != nullptr && config->headless;
        auto use_lmdb = config != nullptr && config->use_lmdb;
        _default_io = luisa::make_unique<DefaultBinaryIO>(
            context(), headless, use_lmdb);
        _io = _default_io.get();
    } else {
        _io = config->binary_io;
    }

    // create a compiler
    _compiler = luisa::make_unique<MetalCompiler>(this);

    // Generate the fixed runtime-support library through the same LLVM/AIR
    // path as user shaders. The Metal 4 backend never invokes an MSL compiler.
    auto builtin_metallib = metal_codegen_builtin_air(
        metal_air_target_for_current_device());
    auto builtin_library_data = dispatch_data_create(
        builtin_metallib.data(), builtin_metallib.size(), nullptr,
        DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    error = nullptr;
    auto builtin_library = _handle->newLibrary(
        builtin_library_data, &error);
    dispatch_release(builtin_library_data);

    if (error != nullptr) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to load built-in Metal AIR library: {}",
            error->localizedDescription()->utf8String());
    }
    error = nullptr;
    LUISA_ASSERT(builtin_library != nullptr,
                 "Failed to load built-in Metal AIR library.");
    builtin_library->setLabel(MTLSTR("luisa_builtin"));

    // compute pipelines
    auto compute_pipeline_desc = MTL4::ComputePipelineDescriptor::alloc()->init();
    auto compute_function_desc = MTL4::LibraryFunctionDescriptor::alloc()->init();
    compute_function_desc->setLibrary(builtin_library);
    compute_pipeline_desc->setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
    auto create_builtin_compute_shader = [&](auto name, auto block_size) noexcept {
        compute_pipeline_desc->setMaxTotalThreadsPerThreadgroup(block_size);
        compute_pipeline_desc->setLabel(name);
        compute_function_desc->setName(name);
        // MTL4ComputePipelineDescriptor copies its function descriptor. Set the
        // function name before assigning it so that the copied descriptor is
        // complete (and repeat the assignment when reusing the descriptor).
        compute_pipeline_desc->setComputeFunctionDescriptor(compute_function_desc);
        error = nullptr;
        auto pipeline = _metal4_compiler->newComputePipelineState(
            compute_pipeline_desc, nullptr, &error);
        if (error != nullptr) {
            LUISA_WARNING_WITH_LOCATION(
                "Failed to compile built-in Metal 4 kernel '{}': {}",
                name->utf8String(), error->localizedDescription()->utf8String());
        }
        LUISA_ASSERT(pipeline != nullptr,
                     "Failed to compile built-in Metal 4 kernel '{}'.",
                     name->utf8String());
        return pipeline;
    };
    _builtin_update_bindless_slots = create_builtin_compute_shader(
        MTLSTR("update_bindless_array"), update_bindless_slots_block_size);
    _builtin_update_accel_instances = create_builtin_compute_shader(
        MTLSTR("update_accel_instances"), update_accel_instances_block_size);
    _builtin_prepare_indirect_dispatches = create_builtin_compute_shader(
        MTLSTR("prepare_indirect_dispatches"), prepare_indirect_dispatches_block_size);
    compute_function_desc->release();
    compute_pipeline_desc->release();

    // render pipeline
    auto builtin_swapchain_vertex_shader = MTL4::LibraryFunctionDescriptor::alloc()->init();
    builtin_swapchain_vertex_shader->setLibrary(builtin_library);
    builtin_swapchain_vertex_shader->setName(MTLSTR("swapchain_vertex_shader"));
    auto builtin_swapchain_fragment_shader = MTL4::LibraryFunctionDescriptor::alloc()->init();
    builtin_swapchain_fragment_shader->setLibrary(builtin_library);
    builtin_swapchain_fragment_shader->setName(MTLSTR("swapchain_fragment_shader"));

    auto render_pipeline_desc = MTL4::RenderPipelineDescriptor::alloc()->init();
    render_pipeline_desc->setVertexFunctionDescriptor(builtin_swapchain_vertex_shader);
    render_pipeline_desc->setFragmentFunctionDescriptor(builtin_swapchain_fragment_shader);
    auto color_attachment = render_pipeline_desc->colorAttachments()->object(0u);
    color_attachment->setBlendingState(MTL4::BlendStateDisabled);
    auto create_builtin_present_shader = [&](auto format) noexcept {
        color_attachment->setPixelFormat(format);
        error = nullptr;
        auto shader = _metal4_compiler->newRenderPipelineState(
            render_pipeline_desc, nullptr, &error);
        if (error != nullptr) {
            LUISA_WARNING_WITH_LOCATION(
                "Failed to compile built-in Metal 4 present pipeline: {}",
                error->localizedDescription()->utf8String());
        }
        LUISA_ASSERT(shader != nullptr,
                     "Failed to compile built-in Metal 4 present pipeline.");
        return shader;
    };
    _builtin_swapchain_present_ldr = create_builtin_present_shader(MTL::PixelFormatBGRA8Unorm);
    _builtin_swapchain_present_hdr = create_builtin_present_shader(MTL::PixelFormatRGBA16Float);
    render_pipeline_desc->release();
    builtin_swapchain_vertex_shader->release();
    builtin_swapchain_fragment_shader->release();

    builtin_library->release();

    _shared_buffer_heap_pool.storage_mode = MTL::StorageModeShared;
    _shared_buffer_heap_pool.chunk_size = 32ull * 1024ull * 1024ull;
    _private_buffer_heap_pool.storage_mode = MTL::StorageModePrivate;
    _private_buffer_heap_pool.chunk_size = 64ull * 1024ull * 1024ull;
    _accel_heap_pool.storage_mode = MTL::StorageModePrivate;
    _accel_heap_pool.chunk_size = 64ull * 1024ull * 1024ull;

    {
        {
            std::scoped_lock lock{_residency_mutex};
            auto first_shard = _create_residency_shard_locked();
            _residency_set = _residency_shards[first_shard].set;
        }
        register_residency(_builtin_update_bindless_slots);
        register_residency(_builtin_update_accel_instances);
        register_residency(_builtin_prepare_indirect_dispatches);
        register_residency(_builtin_swapchain_present_ldr);
        register_residency(_builtin_swapchain_present_hdr);
        commit_residency_if_needed();
    }

    LUISA_INFO("Created Metal 4 device '{}' at index {}.",
               _handle->name()->utf8String(), device_index);
}

MetalDevice::~MetalDevice() noexcept {
    _compiler.reset();
    unregister_residency(_builtin_update_bindless_slots);
    unregister_residency(_builtin_update_accel_instances);
    unregister_residency(_builtin_prepare_indirect_dispatches);
    unregister_residency(_builtin_swapchain_present_ldr);
    unregister_residency(_builtin_swapchain_present_hdr);
    auto release_heap_pool = [](BufferHeapPool &pool) noexcept {
        std::scoped_lock lock{pool.mutex};
        for (auto &chunk : pool.chunks) {
            if (chunk.heap != nullptr) {
                chunk.heap->release();
                chunk.heap = nullptr;
            }
        }
        pool.chunks.clear();
        pool.heap_to_index.clear();
    };
    release_heap_pool(_shared_buffer_heap_pool);
    release_heap_pool(_private_buffer_heap_pool);
    release_heap_pool(_accel_heap_pool);
    if (_residency_set != nullptr) {
        std::scoped_lock lock{_residency_mutex};
        for (auto &[alloc, entry] : _residency_refcounts) {
            auto shard_idx = entry.second;
            if (shard_idx < _residency_shards.size() &&
                _residency_shards[shard_idx].set != nullptr) {
                _residency_shards[shard_idx].set->removeAllocation(alloc);
                _residency_shards[shard_idx].dirty = true;
            }
            _pending_residency_releases.emplace_back(alloc);
        }
        _residency_refcounts.clear();
        for (auto &shard : _residency_shards) {
            if (shard.set != nullptr) {
                shard.set->commit();
                shard.set->endResidency();
                shard.set->release();
                shard.set = nullptr;
            }
        }
        _residency_shards.clear();
        _residency_shard_count.store(0u, std::memory_order_release);
        for (auto *alloc : _pending_residency_releases) {
            const_cast<MTL::Allocation *>(alloc)->release();
        }
        _pending_residency_releases.clear();
        _residency_dirty.store(false, std::memory_order_release);
        _residency_set = nullptr;
    }
    _builtin_update_bindless_slots->release();
    _builtin_update_accel_instances->release();
    _builtin_prepare_indirect_dispatches->release();
    _builtin_swapchain_present_ldr->release();
    _builtin_swapchain_present_hdr->release();
    _metal4_compiler->release();
    _handle->release();
}

const MTL::Allocation *MetalDevice::residency_allocation_for(
    const MTL::Resource *resource) noexcept {
    if (resource == nullptr) { return nullptr; }
    if (auto *heap = const_cast<MTL::Resource *>(resource)->heap()) {
        return heap;
    }
    return resource;
}

size_t MetalDevice::_create_residency_shard_locked() noexcept {
    auto residency_desc = NS::TransferPtr(
        MTL::ResidencySetDescriptor::alloc()->init());
    residency_desc->setInitialCapacity(residency_shard_capacity);
    residency_desc->setLabel(MTLSTR("LuisaCompute Metal 4 Device ResidencySet"));
    NS::Error *error = nullptr;
    auto *set = _handle->newResidencySet(residency_desc.get(), &error);
    if (error != nullptr) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to create Metal 4 device residency set shard: {}.",
            error->localizedDescription()->utf8String());
    }
    LUISA_ASSERT(set != nullptr,
                 "Failed to create Metal 4 device residency set shard.");
    set->commit();
    set->requestResidency();
    auto idx = _residency_shards.size();
    _residency_shards.push_back(ResidencyShard{.set = set, .count = 0u, .dirty = false});
    _residency_shard_count.store(_residency_shards.size(), std::memory_order_release);
    return idx;
}

void MetalDevice::_commit_dirty_residency_shards_locked() noexcept {
    for (auto &shard : _residency_shards) {
        if (shard.dirty && shard.set != nullptr) {
            shard.set->commit();
            shard.dirty = false;
        }
    }
    for (auto *alloc : _pending_residency_releases) {
        const_cast<MTL::Allocation *>(alloc)->release();
    }
    _pending_residency_releases.clear();
    _residency_dirty.store(false, std::memory_order_release);
}

void MetalDevice::register_residency(const MTL::Allocation *allocation) noexcept {
    if (allocation == nullptr) { return; }
    register_residency(luisa::span{&allocation, 1u});
}

void MetalDevice::register_residency(
    luisa::span<const MTL::Allocation *const> allocations) noexcept {
    if (allocations.empty() || _residency_set == nullptr) { return; }
    std::scoped_lock lock{_residency_mutex};
    luisa::fixed_vector<const MTL::Allocation *, 64u> batch;
    size_t batch_shard = ~size_t{0u};
    auto flush_batch = [&]() noexcept {
        if (!batch.empty() && batch_shard < _residency_shards.size()) {
            auto &shard = _residency_shards[batch_shard];
            shard.set->addAllocations(batch.data(), batch.size());
            shard.count += batch.size();
            shard.dirty = true;
            batch.clear();
        }
    };
    bool any_dirty = false;
    for (auto *allocation : allocations) {
        if (allocation == nullptr) { continue; }
        auto [it, inserted] = _residency_refcounts.try_emplace(allocation, std::pair<size_t, size_t>{0u, 0u});
        if (++it->second.first == 1u) {
            const_cast<MTL::Allocation *>(allocation)->retain();
            auto target_shard = _residency_shards.size() - 1u;
            if (_residency_shards.size() < max_residency_shards &&
                _residency_shards[target_shard].count + (batch_shard == target_shard ? batch.size() : 0u) >=
                    residency_shard_capacity) {
                flush_batch();
                target_shard = _create_residency_shard_locked();
            }
            if (batch_shard != target_shard) {
                flush_batch();
                batch_shard = target_shard;
            }
            it->second.second = target_shard;
            batch.emplace_back(allocation);
            any_dirty = true;
        }
    }
    flush_batch();
    if (any_dirty) {
        _residency_dirty.store(true, std::memory_order_release);
    }
}

void MetalDevice::register_resource_residency(
    luisa::span<const MTL::Allocation *const> resources) noexcept {
    if (resources.empty() || _residency_set == nullptr) { return; }
    luisa::fixed_vector<const MTL::Allocation *, 64u> resolved;
    resolved.reserve(resources.size());
    for (auto *alloc : resources) {
        if (alloc == nullptr) { continue; }
        resolved.emplace_back(residency_allocation_for(
            static_cast<const MTL::Resource *>(alloc)));
    }
    register_residency(resolved);
}

void MetalDevice::unregister_residency(const MTL::Allocation *allocation) noexcept {
    if (allocation == nullptr) { return; }
    unregister_residency(luisa::span{&allocation, 1u});
}

void MetalDevice::unregister_residency(
    luisa::span<const MTL::Allocation *const> allocations) noexcept {
    if (allocations.empty() || _residency_set == nullptr) { return; }
    std::scoped_lock lock{_residency_mutex};
    luisa::fixed_vector<const MTL::Allocation *, 64u> batch;
    size_t batch_shard = ~size_t{0u};
    auto flush_batch = [&]() noexcept {
        if (!batch.empty() && batch_shard < _residency_shards.size()) {
            auto &shard = _residency_shards[batch_shard];
            shard.set->removeAllocations(batch.data(), batch.size());
            shard.count = shard.count > batch.size() ? shard.count - batch.size() : 0u;
            shard.dirty = true;
            batch.clear();
        }
    };
    bool any_dirty = false;
    for (auto *allocation : allocations) {
        if (allocation == nullptr) { continue; }
        if (auto it = _residency_refcounts.find(allocation);
            it != _residency_refcounts.end() && --it->second.first == 0u) {
            auto shard_idx = it->second.second;
            _residency_refcounts.erase(it);
            if (batch_shard != shard_idx) {
                flush_batch();
                batch_shard = shard_idx;
            }
            batch.emplace_back(allocation);
            _pending_residency_releases.emplace_back(allocation);
            any_dirty = true;
        }
    }
    flush_batch();
    if (any_dirty) {
        if (_pending_residency_releases.size() >= 1024u) {
            _commit_dirty_residency_shards_locked();
        } else {
            _residency_dirty.store(true, std::memory_order_release);
        }
    }
}

void MetalDevice::unregister_resource_residency(
    luisa::span<const MTL::Allocation *const> resources) noexcept {
    if (resources.empty() || _residency_set == nullptr) { return; }
    luisa::fixed_vector<const MTL::Allocation *, 64u> resolved;
    resolved.reserve(resources.size());
    for (auto *alloc : resources) {
        if (alloc == nullptr) { continue; }
        resolved.emplace_back(residency_allocation_for(
            static_cast<const MTL::Resource *>(alloc)));
    }
    unregister_residency(resolved);
}

void MetalDevice::commit_residency_if_needed() noexcept {
    if (!_residency_dirty.load(std::memory_order_acquire) || _residency_set == nullptr) {
        return;
    }
    std::scoped_lock lock{_residency_mutex};
    if (!_residency_dirty.load(std::memory_order_relaxed)) { return; }
    _commit_dirty_residency_shards_locked();
}

void MetalDevice::attach_stream_residency(
    MTL4::CommandQueue *queue, size_t &attached_shards) noexcept {
    if (queue == nullptr || _residency_set == nullptr) { return; }
    std::scoped_lock lock{_residency_mutex};
    if (_residency_shards.size() > attached_shards) {
        luisa::fixed_vector<const MTL::ResidencySet *, 16u> sets;
        sets.reserve(_residency_shards.size() - attached_shards);
        for (size_t i = attached_shards; i < _residency_shards.size(); ++i) {
            sets.emplace_back(_residency_shards[i].set);
        }
        queue->addResidencySets(sets.data(), sets.size());
        attached_shards = _residency_shards.size();
    }
}

void MetalDevice::commit_and_sync_residency(
    MTL4::CommandQueue *queue, size_t &attached_shards) noexcept {
    if (_residency_set == nullptr) { return; }
    auto dirty = _residency_dirty.load(std::memory_order_acquire);
    auto shard_count = _residency_shard_count.load(std::memory_order_acquire);
    if (!dirty && attached_shards == shard_count) { return; }
    std::scoped_lock lock{_residency_mutex};
    if (_residency_dirty.load(std::memory_order_relaxed)) {
        _commit_dirty_residency_shards_locked();
    }
    if (queue != nullptr && _residency_shards.size() > attached_shards) {
        luisa::fixed_vector<const MTL::ResidencySet *, 16u> sets;
        sets.reserve(_residency_shards.size() - attached_shards);
        for (size_t i = attached_shards; i < _residency_shards.size(); ++i) {
            sets.emplace_back(_residency_shards[i].set);
        }
        queue->addResidencySets(sets.data(), sets.size());
        attached_shards = _residency_shards.size();
    }
}

void MetalDevice::detach_stream_residency(
    MTL4::CommandQueue *queue, size_t &attached_shards) noexcept {
    if (queue == nullptr || attached_shards == 0u || _residency_set == nullptr) { return; }
    std::scoped_lock lock{_residency_mutex};
    auto count = std::min(attached_shards, _residency_shards.size());
    if (count > 0u) {
        luisa::fixed_vector<const MTL::ResidencySet *, 16u> sets;
        sets.reserve(count);
        for (size_t i = 0u; i < count; ++i) {
            sets.emplace_back(_residency_shards[i].set);
        }
        queue->removeResidencySets(sets.data(), sets.size());
    }
    attached_shards = 0u;
}

MTL::Buffer *MetalDevice::_allocate_pooled_buffer(size_t size) noexcept {
    static constexpr size_t max_pooled_buffer_size = 1024ull * 1024ull;
    if (size == 0u || size > max_pooled_buffer_size) { return nullptr; }
    const bool use_shared = _handle->hasUnifiedMemory() && size <= 65536u;
    auto &pool = use_shared ? _shared_buffer_heap_pool : _private_buffer_heap_pool;
    const auto options =
        (use_shared ? MTL::ResourceStorageModeShared : MTL::ResourceStorageModePrivate) |
        MTL::ResourceCPUCacheModeDefaultCache |
        MTL::ResourceHazardTrackingModeUntracked;
    std::scoped_lock lock{pool.mutex};
    auto try_alloc = [&](BufferHeapPool::Chunk &chunk) noexcept -> MTL::Buffer * {
        if (chunk.heap == nullptr) { return nullptr; }
        auto *buf = chunk.heap->newBuffer(size, options);
        if (buf != nullptr) {
            chunk.live_count++;
            chunk.allocated_bytes += static_cast<size_t>(buf->allocatedSize());
        }
        return buf;
    };
    if (!pool.chunks.empty()) {
        if (auto *buf = try_alloc(pool.chunks.back())) { return buf; }
        size_t scanned = 0u;
        for (size_t i = pool.chunks.size() - 1u; i-- > 0u && scanned < 4u;) {
            auto &chunk = pool.chunks[i];
            if (chunk.allocated_bytes + size <= chunk.capacity_bytes) {
                ++scanned;
                if (auto *buf = try_alloc(chunk)) { return buf; }
            }
        }
    }
    auto desc = NS::TransferPtr(MTL::HeapDescriptor::alloc()->init());
    desc->setType(MTL::HeapTypeAutomatic);
    desc->setStorageMode(pool.storage_mode);
    desc->setCpuCacheMode(MTL::CPUCacheModeDefaultCache);
    desc->setHazardTrackingMode(MTL::HazardTrackingModeUntracked);
    desc->setSize(pool.chunk_size);
    auto *heap = _handle->newHeap(desc.get());
    if (heap == nullptr) { return nullptr; }
    auto idx = pool.chunks.size();
    pool.chunks.push_back(BufferHeapPool::Chunk{
        .heap = heap,
        .live_count = 0u,
        .allocated_bytes = 0u,
        .capacity_bytes = static_cast<size_t>(heap->size())});
    pool.heap_to_index.emplace(heap, idx);
    auto *buf = try_alloc(pool.chunks.back());
    if (buf == nullptr) {
        pool.heap_to_index.erase(heap);
        pool.chunks.pop_back();
        heap->release();
    }
    return buf;
}

void MetalDevice::_release_pooled_buffer_heap(
    MTL::Heap *heap, MTL::StorageMode storage_mode, size_t allocated_bytes) noexcept {
    if (heap == nullptr) { return; }
    auto &pool = (storage_mode == MTL::StorageModeShared) ?
                     _shared_buffer_heap_pool :
                     _private_buffer_heap_pool;
    MTL::Heap *to_release = nullptr;
    {
        std::scoped_lock lock{pool.mutex};
        if (auto it = pool.heap_to_index.find(heap); it != pool.heap_to_index.end()) {
            auto idx = it->second;
            auto &chunk = pool.chunks[idx];
            if (chunk.live_count > 0u) { chunk.live_count--; }
            chunk.allocated_bytes = chunk.allocated_bytes > allocated_bytes ?
                                        chunk.allocated_bytes - allocated_bytes :
                                        0u;
            if (chunk.live_count == 0u && pool.chunks.size() > 1u) {
                to_release = chunk.heap;
                pool.heap_to_index.erase(it);
                auto last_idx = pool.chunks.size() - 1u;
                if (idx != last_idx) {
                    pool.chunks[idx] = pool.chunks[last_idx];
                    pool.heap_to_index[pool.chunks[idx].heap] = idx;
                }
                pool.chunks.pop_back();
            }
        }
    }
    if (to_release != nullptr) {
        to_release->release();
    }
}

MTL::AccelerationStructure *MetalDevice::allocate_acceleration_structure(size_t size) noexcept {
    static constexpr size_t max_pooled_accel_size = 4ull * 1024ull * 1024ull;
    if (size == 0u || size > max_pooled_accel_size) {
        return _handle->newAccelerationStructure(size);
    }
    auto &pool = _accel_heap_pool;
    std::scoped_lock lock{pool.mutex};
    auto try_alloc = [&](BufferHeapPool::Chunk &chunk) noexcept -> MTL::AccelerationStructure * {
        if (chunk.heap == nullptr) { return nullptr; }
        auto *accel = chunk.heap->newAccelerationStructure(size);
        if (accel != nullptr) {
            chunk.live_count++;
            chunk.allocated_bytes += static_cast<size_t>(accel->allocatedSize());
        }
        return accel;
    };
    if (!pool.chunks.empty()) {
        if (auto *accel = try_alloc(pool.chunks.back())) { return accel; }
        size_t scanned = 0u;
        for (size_t i = pool.chunks.size() - 1u; i-- > 0u && scanned < 4u;) {
            auto &chunk = pool.chunks[i];
            if (chunk.allocated_bytes + size <= chunk.capacity_bytes) {
                ++scanned;
                if (auto *accel = try_alloc(chunk)) { return accel; }
            }
        }
    }
    auto desc = NS::TransferPtr(MTL::HeapDescriptor::alloc()->init());
    desc->setType(MTL::HeapTypeAutomatic);
    desc->setStorageMode(pool.storage_mode);
    desc->setCpuCacheMode(MTL::CPUCacheModeDefaultCache);
    desc->setHazardTrackingMode(MTL::HazardTrackingModeUntracked);
    desc->setSize(pool.chunk_size);
    auto *heap = _handle->newHeap(desc.get());
    if (heap != nullptr) {
        auto idx = pool.chunks.size();
        pool.chunks.push_back(BufferHeapPool::Chunk{
            .heap = heap,
            .live_count = 0u,
            .allocated_bytes = 0u,
            .capacity_bytes = static_cast<size_t>(heap->size())});
        pool.heap_to_index.emplace(heap, idx);
        if (auto *accel = try_alloc(pool.chunks.back())) {
            return accel;
        }
        pool.heap_to_index.erase(heap);
        pool.chunks.pop_back();
        heap->release();
    }
    return _handle->newAccelerationStructure(size);
}

void MetalDevice::release_acceleration_structure(MTL::AccelerationStructure *accel) noexcept {
    if (accel == nullptr) { return; }
    auto *heap = accel->heap();
    auto alloc_bytes = static_cast<size_t>(accel->allocatedSize());
    accel->release();
    if (heap == nullptr) { return; }
    auto &pool = _accel_heap_pool;
    MTL::Heap *to_release = nullptr;
    {
        std::scoped_lock lock{pool.mutex};
        if (auto it = pool.heap_to_index.find(heap); it != pool.heap_to_index.end()) {
            auto idx = it->second;
            auto &chunk = pool.chunks[idx];
            if (chunk.live_count > 0u) { chunk.live_count--; }
            chunk.allocated_bytes = chunk.allocated_bytes > alloc_bytes ?
                                        chunk.allocated_bytes - alloc_bytes :
                                        0u;
            if (chunk.live_count == 0u && pool.chunks.size() > 1u) {
                to_release = chunk.heap;
                pool.heap_to_index.erase(it);
                auto last_idx = pool.chunks.size() - 1u;
                if (idx != last_idx) {
                    pool.chunks[idx] = pool.chunks[last_idx];
                    pool.heap_to_index[pool.chunks[idx].heap] = idx;
                }
                pool.chunks.pop_back();
            }
        }
    }
    if (to_release != nullptr) {
        to_release->release();
    }
}

void *MetalDevice::native_handle() const noexcept {
    return _handle;
}

uint MetalDevice::compute_warp_size() const noexcept {
    return _builtin_update_bindless_slots->threadExecutionWidth();
}

size_t MetalDevice::compute_max_shared_memory_size() const noexcept {
    return _handle->maxThreadgroupMemoryLength();
}

uint64_t MetalDevice::memory_granularity() const noexcept {
    return 65536ull;// TODO
}

[[nodiscard]] inline auto create_device_buffer(MTL::Device *device,
                                               size_t element_stride,
                                               size_t element_count,
                                               void *external_memory) noexcept {
    auto buffer_size = element_stride * element_count;
    auto buffer = [&] {
        if (external_memory) {
            auto mtl_buffer = static_cast<MTL::Buffer *>(external_memory);
            LUISA_ASSERT(mtl_buffer->length() >= buffer_size, "External memory is not large enough.");
            return new_with_allocator<MetalBuffer>(mtl_buffer);
        }
        return new_with_allocator<MetalBuffer>(device, buffer_size);
    }();
    BufferCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(buffer);
    info.native_handle = buffer->handle();
    info.element_stride = element_stride;
    info.total_size_bytes = buffer_size;
    return info;
}

[[nodiscard]] inline auto create_device_buffer_from_external_memory(MTL::Buffer *external_buffer,
                                                                    size_t total_size,
                                                                    size_t element_stride) noexcept {
    auto buffer = new_with_allocator<MetalBuffer>(external_buffer);
    BufferCreationInfo info{};
    info.handle = reinterpret_cast<uint64_t>(buffer);
    info.native_handle = buffer->handle();
    info.element_stride = element_stride;
    info.total_size_bytes = total_size;
    return info;
}

BufferCreationInfo MetalDevice::create_buffer(const Type *element,
                                              size_t elem_count,
                                              void *external_memory) noexcept {
    return with_autorelease_pool([=, this] {
        auto make_normal_buffer = [&](size_t stride, size_t count) noexcept {
            auto total_size = stride * count;
            if (external_memory == nullptr) {
                if (auto *pooled = _allocate_pooled_buffer(total_size)) {
                    auto *buffer = new_with_allocator<MetalBuffer>(pooled);
                    pooled->release();
                    BufferCreationInfo info{};
                    info.handle = reinterpret_cast<uint64_t>(buffer);
                    info.native_handle = buffer->handle();
                    info.element_stride = stride;
                    info.total_size_bytes = total_size;
                    register_residency(residency_allocation_for(buffer->handle()));
                    return info;
                }
            }
            auto info = create_device_buffer(_handle, stride, count, external_memory);
            register_residency(residency_allocation_for(
                static_cast<MTL::Buffer *>(info.native_handle)));
            return info;
        };
        if (element == Type::of<void>()) {
            return make_normal_buffer(1u, elem_count);
        }
        if (element->is_custom()) {
            if (element == Type::of<IndirectKernelDispatch>()) {
                LUISA_ASSERT(external_memory == nullptr,
                             "External memory is not supported "
                             "for indirect dispatch buffer.");
                auto p = new_with_allocator<MetalIndirectDispatchBuffer>(_handle, elem_count);
                register_residency(p->dispatch_buffer());
                register_residency(p->command_buffer());
                BufferCreationInfo info{};
                info.handle = reinterpret_cast<uint64_t>(p);
                info.native_handle = p->dispatch_buffer();
                info.element_stride = sizeof(MetalIndirectDispatchBuffer::Dispatch);
                info.total_size_bytes = p->dispatch_buffer()->length();
                return info;
            }
            LUISA_ERROR_WITH_LOCATION("Invalid custom buffer type: {}",
                                      element->description());
        }
        return make_normal_buffer(element->size(), elem_count);
    });
}

void MetalDevice::destroy_buffer(uint64_t handle) noexcept {
    with_autorelease_pool([=, this] {
        auto buffer = reinterpret_cast<MetalBufferBase *>(handle);
        if (buffer->is_indirect()) {
            auto indirect = static_cast<MetalIndirectDispatchBuffer *>(buffer);
            unregister_residency(indirect->dispatch_buffer());
            unregister_residency(indirect->command_buffer());
            delete_with_allocator(buffer);
        } else {
            auto normal = static_cast<MetalBuffer *>(buffer);
            auto *mtl_buf = normal->handle();
            auto *heap = mtl_buf->heap();
            auto storage_mode = mtl_buf->storageMode();
            auto alloc_bytes = static_cast<size_t>(mtl_buf->allocatedSize());
            unregister_residency(residency_allocation_for(mtl_buf));
            delete_with_allocator(buffer);
            if (heap != nullptr) {
                _release_pooled_buffer_heap(heap, storage_mode, alloc_bytes);
            }
        }
    });
}

ResourceCreationInfo MetalDevice::create_texture(PixelFormat format, uint dimension,
                                                 uint width, uint height, uint depth,
                                                 uint mipmap_levels, void *external_native_handle,
                                                 bool allow_simultaneous_access, bool allow_raster_target) noexcept {
    LUISA_ASSERT(external_native_handle == nullptr, "Not implemented.");
    return with_autorelease_pool([=, this] {
        auto texture = new_with_allocator<MetalTexture>(
            _handle, format, dimension, width, height, depth,
            mipmap_levels, allow_simultaneous_access, allow_raster_target);
        auto levels = static_cast<uint>(texture->handle()->mipmapLevelCount());
        for (auto level = 0u; level < levels; level++) {
            register_residency(texture->handle(level));
        }
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(
            static_cast<MetalTextureBase *>(texture));
        info.native_handle = texture->handle();
        return info;
    });
}

void MetalDevice::destroy_texture(uint64_t handle) noexcept {
    with_autorelease_pool([=, this] {
        auto texture_base = reinterpret_cast<MetalTextureBase *>(handle);
        LUISA_ASSERT(texture_base->kind() == MetalTextureBase::Kind::TEXTURE,
                     "Attempting to destroy a non-color Metal texture as an image.");
        auto texture = static_cast<MetalTexture *>(texture_base);
        auto levels = static_cast<uint>(texture->handle()->mipmapLevelCount());
        for (auto level = 0u; level < levels; level++) {
            unregister_residency(texture->handle(level));
        }
        delete_with_allocator(texture);
    });
}

ResourceCreationInfo MetalDevice::create_bindless_array(size_t size, BindlessSlotType type) noexcept {
    LUISA_ASSERT(type == BindlessSlotType::MULTIPLE);
    return with_autorelease_pool([=, this] {
        auto array = new_with_allocator<MetalBindlessArray>(this, size);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(array);
        info.native_handle = array->handle();
        return info;
    });
}

void MetalDevice::destroy_bindless_array(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto array = reinterpret_cast<MetalBindlessArray *>(handle);
        delete_with_allocator(array);
    });
}

ResourceCreationInfo MetalDevice::create_stream(StreamTag stream_tag) noexcept {
    return with_autorelease_pool([=, this] {
        auto stream = new_with_allocator<MetalStream>(
            _handle, _inqueue_buffer_limit ? 4u : 0u, this);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(stream);
        info.native_handle = stream->queue();
        return info;
    });
}

void MetalDevice::destroy_stream(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto stream = reinterpret_cast<MetalStream *>(handle);
        delete_with_allocator(stream);
    });
}

void MetalDevice::synchronize_stream(uint64_t stream_handle) noexcept {
    with_autorelease_pool([=] {
        auto stream = reinterpret_cast<MetalStream *>(stream_handle);
        stream->synchronize();
    });
}

void MetalDevice::set_stream_log_callback(
    uint64_t stream_handle,
    const StreamLogCallback &callback) noexcept {
    auto stream = reinterpret_cast<MetalStream *>(stream_handle);
    stream->set_log_callback(callback);
}

void MetalDevice::dispatch(uint64_t stream_handle, CommandList &&list) noexcept {
    with_autorelease_pool([stream_handle, &list] {
        auto stream = reinterpret_cast<MetalStream *>(stream_handle);
        stream->dispatch(std::move(list));
    });
}

SwapchainCreationInfo MetalDevice::create_swapchain(const SwapchainOption &option, uint64_t stream_handle) noexcept {
    return with_autorelease_pool([=, this] {
        auto swapchain = new_with_allocator<MetalSwapchain>(
            this, option.window, option.size.x, option.size.y,
            option.wants_hdr, option.wants_vsync, option.back_buffer_count);
        SwapchainCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(swapchain);
        info.native_handle = swapchain->layer();
        info.storage = swapchain->pixel_storage();
        return info;
    });
}

void MetalDevice::destroy_swapchain(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto swpachain = reinterpret_cast<MetalSwapchain *>(handle);
        delete_with_allocator(swpachain);
    });
}

void MetalDevice::present_display_in_stream(uint64_t stream_handle, uint64_t swapchain_handle, uint64_t image_handle) noexcept {
    with_autorelease_pool([=] {
        auto stream = reinterpret_cast<MetalStream *>(stream_handle);
        auto swapchain = reinterpret_cast<MetalSwapchain *>(swapchain_handle);
        auto image_base = reinterpret_cast<MetalTextureBase *>(image_handle);
        LUISA_ASSERT(image_base->kind() == MetalTextureBase::Kind::TEXTURE,
                     "A Metal swap chain can only present a color texture.");
        auto image = static_cast<MetalTexture *>(image_base);
        stream->present(swapchain, image);
    });
}

  ShaderCreationInfo MetalDevice::create_shader(const ShaderOption &option, Function kernel) noexcept {
      {
          auto config = kernel.subgroup_config();
          auto warp_size = compute_warp_size();
          if (warp_size == 0u) { warp_size = 32u; }
          auto fits = [&]() noexcept {
              if (config.is_range()) {
                  return warp_size >= config.min_lanes && warp_size <= config.max_lanes;
              }
              return (config.min_lanes == 0u || config.min_lanes == warp_size) &&
                     (config.max_lanes == 0u || config.max_lanes == warp_size) &&
                     (config.preferred_lanes == 0u || config.preferred_lanes == warp_size);
          }();
          if (config.mode == SubgroupSizeMode::Required) {
              if (!fits) [[unlikely]] {
                  LUISA_ERROR(
                      "Metal4 backend only supports SIMD width {}, but the kernel "
                      "requires a subgroup configuration (min={}, max={}, preferred={}).",
                      warp_size, static_cast<uint32_t>(config.min_lanes),
                      static_cast<uint32_t>(config.max_lanes),
                      static_cast<uint32_t>(config.preferred_lanes));
              }
          } else if (config.mode == SubgroupSizeMode::Hint &&
                     config.has_size_request() && !fits) {
              LUISA_WARNING(
                  "Metal4 backend only supports SIMD width {}; the kernel's requested "
                  "subgroup configuration (min={}, max={}, preferred={}) is treated "
                    "as a hint and runs at {}.",
                    warp_size, static_cast<uint32_t>(config.min_lanes),
                    static_cast<uint32_t>(config.max_lanes),
                    static_cast<uint32_t>(config.preferred_lanes), warp_size);
          }
          if (config.require_full_subgroups) {
              auto block_size = kernel.block_size();
              auto block_threads = static_cast<uint64_t>(block_size.x) *
                                   static_cast<uint64_t>(block_size.y) *
                                   static_cast<uint64_t>(block_size.z);
              if ((block_threads % warp_size) != 0u) [[unlikely]] {
                  LUISA_ERROR(
                      "Metal kernel requires full subgroups, but its block size "
                      "({}, {}, {}) is not a multiple of the SIMD width {}.",
                      block_size.x, block_size.y, block_size.z, warp_size);
              }
          }
      }

      return with_autorelease_pool([=, this] {
        MetalShaderMetadata metadata{};
        metadata.block_size = kernel.block_size();
        metadata.argument_types.reserve(kernel.arguments().size());
        metadata.argument_usages.reserve(kernel.arguments().size());
        for (auto &&arg : kernel.arguments()) {
            metadata.argument_types.emplace_back(arg.type()->description());
            metadata.argument_usages.emplace_back(kernel.variable_usage(arg.uid()));
        }
        luisa::vector<MetalShader::Argument> bound_arguments;
        bound_arguments.reserve(kernel.bound_arguments().size());
        for (auto &&binding : kernel.bound_arguments()) {
            luisa::visit(
                [&bound_arguments](auto b) noexcept {
                    using T = std::remove_cvref_t<decltype(b)>;
                    MetalShader::Argument argument{};
                    if constexpr (std::is_same_v<T, Function::BufferBinding>) {
                        argument.tag = MetalShader::Argument::Tag::BUFFER;
                        argument.buffer.handle = b.handle;
                        argument.buffer.offset = b.offset;
                        argument.buffer.size = b.size;
                    } else if constexpr (std::is_same_v<T, Function::TextureBinding>) {
                        argument.tag = MetalShader::Argument::Tag::TEXTURE;
                        argument.texture.handle = b.handle;
                        argument.texture.level = b.level;
                    } else if constexpr (std::is_same_v<T, Function::BindlessArrayBinding>) {
                        argument.tag = MetalShader::Argument::Tag::BINDLESS_ARRAY;
                        argument.bindless_array.handle = b.handle;
                    } else if constexpr (std::is_same_v<T, Function::AccelBinding>) {
                        argument.tag = MetalShader::Argument::Tag::ACCEL;
                        argument.accel.handle = b.handle;
                    } else {
                        LUISA_ERROR_WITH_LOCATION("Invalid binding type.");
                    }
                    bound_arguments.emplace_back(argument);
                },
                binding);
        }

        metadata.argument_sampled =
            SampledTextureArgumentAnalysis{}.analyze(kernel);
        auto air_target = metal_air_target_for_current_device();
        auto ray_query_policy = metal_ray_query_pipeline_policy(
            _handle, kernel, option);
        auto cache_key = metal_air_compute_cache_key(
            kernel, option, air_target, ray_query_policy);
        metadata.checksum = cache_key;

        MetalShaderHandle pipeline;
        size_t generated_size_bytes = 0u;
        size_t generated_line_count = 0u;
        double codegen_ms = 0.0;
        double compile_ms = 0.0;
        {
            Clock cache_clock;
            pipeline = _compiler->load_cached(
                option, cache_key, metadata);
            compile_ms = cache_clock.toc();
        }
        if (!pipeline.entry || !pipeline.indirect_entry) {
            Clock codegen_clock;
            auto xir_module = metal_translate_ast_to_xir(
                kernel, option, ray_query_policy);
            luisa::string unsupported_reason;
            if (!luisa_compute_metal_codegen_llvm_supported(
                    *xir_module, &unsupported_reason)) {
                LUISA_ERROR_WITH_LOCATION(
                    "Metal4 LLVM/AIR code generation does not support this shader yet: {}.",
                    unsupported_reason);
            }
            auto air = metal_codegen_air(
                *xir_module, option, air_target);
            codegen_ms = codegen_clock.toc();
            generated_size_bytes = air.library.size();
            metadata.format_types = std::move(air.format_types);
            metadata.intersection_functions =
                std::move(air.intersection_functions);
            Clock compile_clock;
            pipeline = _compiler->compile(
                air.library, option, metadata);
            compile_ms = compile_clock.toc();
        }
        LUISA_ASSERT(pipeline.entry && pipeline.indirect_entry,
                     "Metal4 LLVM/AIR compilation failed to create both compute entry points.");
        auto shader = luisa::new_with_allocator<MetalShader>(
            this, std::move(pipeline),
            std::move(metadata.argument_usages),
            std::move(metadata.argument_sampled),
            std::move(bound_arguments),
            std::move(metadata.format_types),
            kernel.block_size(), metadata.checksum,
            generated_size_bytes, generated_line_count,
            codegen_ms, compile_ms);
        if (!option.name.empty()) {
            shader->set_name(option.name);
        }
        ShaderCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(shader);
        info.native_handle = shader->pso();
        info.block_size = kernel.block_size();
        return info;
    });
}

ShaderCreationInfo MetalDevice::load_shader(luisa::string_view name, luisa::span<const Type *const> arg_types) noexcept {
    return with_autorelease_pool([=, this] {
        MetalShaderMetadata metadata{};
        auto pipeline = _compiler->load(name, metadata);
        LUISA_ASSERT(pipeline.entry && pipeline.indirect_entry,
                     "Failed to load Metal AOT shader '{}'.", name);
        LUISA_ASSERT(metadata.argument_types.size() == arg_types.size(),
                     "Argument count mismatch in Metal AOT "
                     "shader '{}': expected {}, but got {}.",
                     name, metadata.argument_types.size(), arg_types.size());
        for (auto i = 0u; i < arg_types.size(); i++) {
            LUISA_ASSERT(metadata.argument_types[i] == arg_types[i]->description(),
                         "Argument type mismatch in Metal AOT "
                         "shader '{}': expected {}, but got {}.",
                         name, metadata.argument_types[i],
                         arg_types[i]->description());
        }
        auto shader = new_with_allocator<MetalShader>(
            this, std::move(pipeline),
            std::move(metadata.argument_usages),
            std::move(metadata.argument_sampled),
            luisa::vector<MetalShader::Argument>{},
            std::move(metadata.format_types),
            metadata.block_size, metadata.checksum,
            0u, 0u, 0.0, 0.0);
        ShaderCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(shader);
        info.native_handle = shader->pso();
        info.block_size = metadata.block_size;
        return info;
    });
}

Usage MetalDevice::shader_argument_usage(uint64_t handle, size_t index) noexcept {
    auto shader = reinterpret_cast<MetalShader *>(handle);
    return shader->argument_usage(index);
}

void MetalDevice::destroy_shader(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto shader = reinterpret_cast<MetalShader *>(handle);
        luisa::delete_with_allocator(shader);
    });
}

ResourceCreationInfo MetalDevice::create_event() noexcept {
    return with_autorelease_pool([=, this] {
        auto event = new_with_allocator<MetalEvent>(_handle);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(event);
        info.native_handle = event->handle();
        return info;
    });
}

void MetalDevice::destroy_event(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto event = reinterpret_cast<MetalEvent *>(handle);
        delete_with_allocator(event);
    });
}

void MetalDevice::signal_event(uint64_t handle, uint64_t stream_handle, uint64_t value) noexcept {
    with_autorelease_pool([=] {
        auto event = reinterpret_cast<MetalEvent *>(handle);
        auto stream = reinterpret_cast<MetalStream *>(stream_handle);
        stream->signal(event, value);
    });
}

void MetalDevice::wait_event(uint64_t handle, uint64_t stream_handle, uint64_t value) noexcept {
    with_autorelease_pool([=] {
        auto event = reinterpret_cast<MetalEvent *>(handle);
        auto stream = reinterpret_cast<MetalStream *>(stream_handle);
        stream->wait(event, value);
    });
}

void MetalDevice::synchronize_event(uint64_t handle, uint64_t value) noexcept {
    with_autorelease_pool([=] {
        auto event = reinterpret_cast<MetalEvent *>(handle);
        event->synchronize(value);
    });
}

bool MetalDevice::is_event_completed(uint64_t handle, uint64_t value) const noexcept {
    return with_autorelease_pool([=] {
        auto event = reinterpret_cast<MetalEvent *>(handle);
        return event->is_completed(value);
    });
}

ResourceCreationInfo MetalDevice::create_mesh(const AccelOption &option) noexcept {
    return with_autorelease_pool([=, this] {
        auto mesh = new_with_allocator<MetalMesh>(_handle, option);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(mesh);
        info.native_handle = mesh->pointer_to_handle();
        return info;
    });
}

void MetalDevice::destroy_mesh(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto mesh = reinterpret_cast<MetalMesh *>(handle);
        delete_with_allocator(mesh);
    });
}

ResourceCreationInfo MetalDevice::create_curve(const AccelOption &option) noexcept {
    return with_autorelease_pool([=, this] {
        auto curve = new_with_allocator<MetalCurve>(_handle, option);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(curve);
        info.native_handle = curve->pointer_to_handle();
        return info;
    });
}

void MetalDevice::destroy_curve(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto curve = reinterpret_cast<MetalCurve *>(handle);
        delete_with_allocator(curve);
    });
}

ResourceCreationInfo MetalDevice::create_procedural_primitive(const AccelOption &option) noexcept {
    return with_autorelease_pool([=, this] {
        auto primitive = new_with_allocator<MetalProceduralPrimitive>(_handle, option);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(primitive);
        info.native_handle = primitive->pointer_to_handle();
        return info;
    });
}

void MetalDevice::destroy_procedural_primitive(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto primitive = reinterpret_cast<MetalProceduralPrimitive *>(handle);
        delete_with_allocator(primitive);
    });
}

ResourceCreationInfo MetalDevice::create_motion_instance(
    const AccelMotionOption &option) noexcept {
    return with_autorelease_pool([=, this] {
        LUISA_ASSERT(
            _handle->supportsPrimitiveMotionBlur(),
            "Metal4 motion instances require a device with ray-tracing "
            "motion-blur support (device '{}').",
            _handle->name()->utf8String());
        if (option.mode == AccelMotionMode::SRT) {
            LUISA_ASSERT(
                _handle->supportsFamily(MTL::GPUFamilyApple9),
                "Metal4 SRT motion instances require Apple9 or newer for "
                "per-component motion interpolation; device '{}' supports "
                "matrix motion only.",
                _handle->name()->utf8String());
        }
        auto instance =
            new_with_allocator<MetalMotionInstance>(option);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(instance);
        info.native_handle = nullptr;
        return info;
    });
}

void MetalDevice::destroy_motion_instance(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto instance = reinterpret_cast<MetalMotionInstance *>(handle);
        delete_with_allocator(instance);
    });
}

ResourceCreationInfo MetalDevice::create_accel(const AccelOption &option) noexcept {
    return with_autorelease_pool([=, this] {
        auto accel = new_with_allocator<MetalAccel>(this, option);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(accel);
        info.native_handle = accel->pointer_to_handle();
        return info;
    });
}

void MetalDevice::destroy_accel(uint64_t handle) noexcept {
    with_autorelease_pool([=] {
        auto accel = reinterpret_cast<MetalAccel *>(handle);
        delete_with_allocator(accel);
    });
}

luisa::string MetalDevice::query(luisa::string_view property) noexcept {
    using Execution = luisa::compute::DeviceExecutionInfo;
    if (property == Execution::query_name) {
        return Execution{.model = Execution::Model::GPU}.encode();
    }
    auto bool_string = [](bool value) noexcept -> luisa::string {
        return value ? "true" : "false";
    };
    if (property == "device_name") {
        return _handle->name()->utf8String();
    }
    if (property == "total_memory") {
        return luisa::format("{}", _handle->recommendedMaxWorkingSetSize());
    }
    if (property == "free_memory") {
        return luisa::format("{}", _handle->recommendedMaxWorkingSetSize());
    }
    if (property == "metal4_address_driven_acceleration_structures") {
        return bool_string(_handle->supportsFamily(MTL::GPUFamilyApple9));
    }
    if (property == "metal4_component_motion") {
        return bool_string(_handle->supportsFamily(MTL::GPUFamilyApple9));
    }
    if (property == "metal_motion_blur") {
        return bool_string(_handle->supportsPrimitiveMotionBlur());
    }
    if (property == "metal4_gpu_family") {
        if (_handle->supportsFamily(MTL::GPUFamilyApple10)) { return "Apple10"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple9)) { return "Apple9"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple8)) { return "Apple8"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple7)) { return "Apple7"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple6)) { return "Apple6"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple5)) { return "Apple5"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple4)) { return "Apple4"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple3)) { return "Apple3"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple2)) { return "Apple2"; }
        if (_handle->supportsFamily(MTL::GPUFamilyApple1)) { return "Apple1"; }
        if (_handle->supportsFamily(MTL::GPUFamilyMac2)) { return "Mac2"; }
        if (_handle->supportsFamily(MTL::GPUFamilyMac1)) { return "Mac1"; }
        return "unknown";
    }
    if (property == "metal4_runtime") {
        return bool_string(_handle->supportsFamily(MTL::GPUFamilyMetal4) &&
                           _metal4_compiler != nullptr);
    }
    if (property == "metal_ray_tracing") {
        return bool_string(_handle->supportsRaytracing());
    }
    if (property == "metal_ray_tracing_from_render") {
        return bool_string(_handle->supportsRaytracingFromRender());
    }
    if (property == "metal_function_pointers") {
        return bool_string(_handle->supportsFunctionPointers());
    }
    if (property == "metal_function_pointers_from_render") {
        return bool_string(_handle->supportsFunctionPointersFromRender());
    }
    if (property == "metal_dynamic_libraries") {
        return bool_string(_handle->supportsDynamicLibraries());
    }
    if (property == "metal_render_dynamic_libraries") {
        return bool_string(_handle->supportsRenderDynamicLibraries());
    }
    if (property == "metal_argument_buffer_tier") {
        return luisa::format("{}", static_cast<uint32_t>(
                                      _handle->argumentBuffersSupport()));
    }
    if (property == "metal_read_write_texture_tier") {
        return luisa::format("{}", static_cast<uint32_t>(
                                      _handle->readWriteTextureSupport()));
    }
    if (property == "metal_raster_order_groups") {
        return bool_string(_handle->areRasterOrderGroupsSupported());
    }
    if (property == "metal_bc_texture_compression") {
        return bool_string(_handle->supportsBCTextureCompression());
    }
    if (property == "metal_shader_barycentric_coordinates") {
        return bool_string(_handle->supportsShaderBarycentricCoordinates());
    }
    if (property == "metal_pull_model_interpolation") {
        return bool_string(_handle->supportsPullModelInterpolation());
    }
    LUISA_WARNING_WITH_LOCATION("Device property \"{}\" is not supported on Metal.", property);
    return {};
}

DeviceExtension *MetalDevice::extension(luisa::string_view name) noexcept {
    return with_autorelease_pool([=, this]() noexcept -> DeviceExtension * {
        if (name == Metal4TimingExt::name) {
            std::scoped_lock lock{_ext_mutex};
            if (!_timing_ext) { _timing_ext = luisa::make_unique<MetalTimingExt>(_handle); }
            return _timing_ext.get();
        }
        if (name == PinnedMemoryExt::name) {
            std::scoped_lock lock{_ext_mutex};
            if (!_pinned_memory_ext) { _pinned_memory_ext = luisa::make_unique<MetalPinnedMemoryExt>(this); }
            return _pinned_memory_ext.get();
        }
        if (name == DebugCaptureExt::name) {
            std::scoped_lock lock{_ext_mutex};
            if (!_debug_capture_ext) { _debug_capture_ext = luisa::make_unique<MetalDebugCaptureExt>(this); }
            return _debug_capture_ext.get();
        }
#if LUISA_METAL4_ENABLE_TEX_COMPRESS
        if (name == TexCompressExt::name) {
            std::scoped_lock lock{_ext_mutex};
            if (!_tex_compress_ext) { _tex_compress_ext = luisa::make_unique<MetalTexCompressExt>(this); }
            return _tex_compress_ext.get();
        }
#endif
        if (name == RasterExt::name) {
            std::scoped_lock lock{_ext_mutex};
            if (!_raster_ext) { _raster_ext = luisa::make_unique<MetalRasterExt>(this); }
            return _raster_ext.get();
        }
#if LUISA_BACKEND_ENABLE_OIDN
        if (name == DenoiserExt::name) {
            std::scoped_lock lock{_ext_mutex};
            if (!_denoiser_ext) { _denoiser_ext = luisa::make_unique<MetalDenoiserExt>(this); }
            return _denoiser_ext.get();
        }
#endif
        LUISA_WARNING_WITH_LOCATION("Device extension \"{}\" is not supported on Metal.", name);
        return nullptr;
    });
}

void MetalDevice::set_name(luisa::compute::Resource::Tag resource_tag,
                           uint64_t resource_handle, luisa::string_view name) noexcept {

    with_autorelease_pool([=] {
        switch (resource_tag) {
            case Resource::Tag::BUFFER: {
                auto buffer = reinterpret_cast<MetalBufferBase *>(resource_handle);
                buffer->set_name(name);
                break;
            }
            case Resource::Tag::TEXTURE: {
                auto texture = reinterpret_cast<MetalTextureBase *>(resource_handle);
                texture->set_name(name);
                break;
            }
            case Resource::Tag::BINDLESS_ARRAY: {
                auto bindless_array = reinterpret_cast<MetalBindlessArray *>(resource_handle);
                bindless_array->set_name(name);
                break;
            }
            case Resource::Tag::MESH: {
                auto mesh = reinterpret_cast<MetalMesh *>(resource_handle);
                mesh->set_name(name);
                break;
            }
            case Resource::Tag::CURVE: {
                auto curve = reinterpret_cast<MetalCurve *>(resource_handle);
                curve->set_name(name);
                break;
            }
            case Resource::Tag::PROCEDURAL_PRIMITIVE: {
                auto prim = reinterpret_cast<MetalProceduralPrimitive *>(resource_handle);
                prim->set_name(name);
                break;
            }
            case Resource::Tag::ACCEL: {
                auto accel = reinterpret_cast<MetalAccel *>(resource_handle);
                accel->set_name(name);
                break;
            }
            case Resource::Tag::STREAM: {
                auto stream = reinterpret_cast<MetalStream *>(resource_handle);
                stream->set_name(name);
                break;
            }
            case Resource::Tag::EVENT: {
                auto event = reinterpret_cast<MetalEvent *>(resource_handle);
                event->set_name(name);
                break;
            }
            case Resource::Tag::SHADER: {
                auto shader = reinterpret_cast<MetalShader *>(resource_handle);
                shader->set_name(name);
                break;
            }
            case Resource::Tag::RASTER_SHADER: {
                auto shader = reinterpret_cast<MetalRasterShader *>(resource_handle);
                shader->set_name(name);
                break;
            }
            case Resource::Tag::SWAP_CHAIN: {
                auto swapchain = reinterpret_cast<MetalSwapchain *>(resource_handle);
                swapchain->set_name(name);
                break;
            }
            case Resource::Tag::DEPTH_BUFFER: {
                auto texture = reinterpret_cast<MetalTextureBase *>(resource_handle);
                LUISA_ASSERT(texture->kind() == MetalTextureBase::Kind::DEPTH,
                             "Invalid Metal depth-buffer resource handle.");
                texture->set_name(name);
                break;
            }
            case Resource::Tag::DSTORAGE_FILE: {
                auto file = reinterpret_cast<MetalFileHandle *>(resource_handle);
                file->set_name(name);
                break;
            }
            case Resource::Tag::DSTORAGE_PINNED_MEMORY: {
                auto mem = reinterpret_cast<MetalPinnedMemory *>(resource_handle);
                mem->set_name(name);
                break;
            }
            case Resource::Tag::SPARSE_BUFFER: break;
            case Resource::Tag::SPARSE_TEXTURE: break;
            case Resource::Tag::SPARSE_BUFFER_HEAP: break;
            case Resource::Tag::SPARSE_TEXTURE_HEAP: break;
            case Resource::Tag::MOTION_INSTANCE: {
                auto instance =
                    reinterpret_cast<MetalMotionInstance *>(resource_handle);
                instance->set_name(name);
                break;
            }
        }
    });
}

}// namespace luisa::compute::metal

LUISA_EXPORT_API luisa::compute::DeviceInterface *create(luisa::compute::Context &&ctx,
                                                         const luisa::compute::DeviceConfig *config) noexcept {
    return luisa::compute::metal::with_autorelease_pool([&] {
        return ::luisa::new_with_allocator<::luisa::compute::metal::MetalDevice>(std::move(ctx), config);
    });
}

LUISA_EXPORT_API void destroy(luisa::compute::DeviceInterface *device) noexcept {
    luisa::compute::metal::with_autorelease_pool([device] {
        auto p_device = static_cast<::luisa::compute::metal::MetalDevice *>(device);
        // auto p_device = dynamic_cast<::luisa::compute::metal::MetalDevice *>(device);
        // LUISA_ASSERT(p_device != nullptr, "Invalid device.");
        ::luisa::delete_with_allocator(p_device);
    });
}

LUISA_EXPORT_API void backend_device_names(luisa::vector<luisa::string> &names) noexcept {
    ::luisa::compute::metal::with_autorelease_pool([&names] {
        names.clear();
#if defined(LUISA_PLATFORM_IOS)
        if (!__builtin_available(iOS 26.0, *)) { return; }
        if (auto device = MTL::CreateSystemDefaultDevice()) {
            if (device->supportsFamily(MTL::GPUFamilyMetal4)) {
                names.emplace_back(device->name()->utf8String());
            }
            device->release();
        }
#else
        if (!__builtin_available(macOS 26.0, *)) { return; }
        auto all_devices = MTL::CopyAllDevices();
        if (auto n = all_devices->count()) {
            names.reserve(n);
            for (auto i = 0u; i < n; i++) {
                auto device = all_devices->object<MTL::Device>(i);
                if (!device->supportsFamily(MTL::GPUFamilyMetal4)) { continue; }
                names.emplace_back(device->name()->utf8String());
            }
        }
        all_devices->release();
#endif
    });
}

#if defined(LUISA_PLATFORM_IOS)
LUISA_EXPORT_API void
luisa_compute_metal4_register_static_backend() noexcept {
    luisa::compute::Context::register_static_backend(
        "metal4", create, destroy, backend_device_names);
}
#endif

#include "../common/export_version.inl.h"
