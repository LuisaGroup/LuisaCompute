#include <luisa/runtime/rhi/device_execution_info.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>

#include "metal_builtin_embedded.hpp"
#include "metal_codegen_ast.h"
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
#include "metal_shader.h"
#include "metal_device.h"
#include "metal_static_backend.h"

// extensions
#include "metal_denoiser.h"
#include "metal_dstorage.h"
#include "metal_pinned_memory.h"
#include "metal_debug_capture.h"
#include "metal_tex_compress.h"
#ifdef LUISA_ENABLE_XIR
#include "../common/xir_autodiff.h"
#endif

#include <cstdlib>
#include <algorithm>

namespace luisa::compute::metal {

MetalDevice::MetalDevice(Context &&ctx, const DeviceConfig *config) noexcept
    : DeviceInterface{std::move(ctx)}, _io{nullptr},
      _inqueue_buffer_limit{config == nullptr || config->inqueue_buffer_limit} {

    auto device_index = config == nullptr ||
                                config->device_index == std::numeric_limits<size_t>::max() ?
                            0u :
                            config->device_index;
#if defined(LUISA_PLATFORM_IOS)
    LUISA_ASSERT(device_index == 0u,
                 "Metal device index out of range on iOS (required = {}, count = 1).",
                 device_index);
    _handle = MTL::CreateSystemDefaultDevice();
    LUISA_ASSERT(_handle != nullptr, "Failed to create the default iOS Metal device.");
#else
    auto all_devices = MTL::CopyAllDevices();
    auto device_count = all_devices->count();
    LUISA_ASSERT(device_index < device_count,
                 "Metal device index out of range (required = {}, count = {}).",
                 device_index, device_count);
    _handle = all_devices->object<MTL::Device>(device_index)->retain();
    all_devices->release();
#endif

    LUISA_ASSERT(_handle->supportsFamily(MTL::GPUFamilyMetal3),
                 "Metal device '{}' at index {} does not support Metal 3.",
                 _handle->name()->utf8String(), device_index);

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

    // TODO: load built-in kernels
    auto builtin_kernel_source = NS::String::alloc()->init(
        const_cast<void *>(static_cast<const void *>(luisa_compute_metal_builtin_kernels)),
        luisa_compute_metal_builtin_kernels_size,
        NS::UTF8StringEncoding, false);
    auto compile_options = MTL::CompileOptions::alloc()->init();
    compile_options->setFastMathEnabled(true);
    compile_options->setLanguageVersion(MTL::LanguageVersion3_0);
    compile_options->setLibraryType(MTL::LibraryTypeExecutable);
    NS::Error *error{nullptr};
    auto builtin_library = _handle->newLibrary(builtin_kernel_source, compile_options, &error);
    builtin_library->setLabel(MTLSTR("luisa_builtin"));

    builtin_kernel_source->release();
    compile_options->release();

    if (error != nullptr) {
        LUISA_WARNING_WITH_LOCATION(
            "Failed to compile built-in Metal kernels: {}",
            error->localizedDescription()->utf8String());
    }
    error = nullptr;
    LUISA_ASSERT(builtin_library != nullptr,
                 "Failed to compile built-in Metal kernels.");

    // compute pipelines
    auto compute_pipeline_desc = MTL::ComputePipelineDescriptor::alloc()->init();
    compute_pipeline_desc->setThreadGroupSizeIsMultipleOfThreadExecutionWidth(true);
    auto create_builtin_compute_shader = [&](auto name, auto block_size) noexcept {
        compute_pipeline_desc->setMaxTotalThreadsPerThreadgroup(block_size);
        auto function_desc = MTL::FunctionDescriptor::alloc()->init();
        function_desc->setName(name);
        function_desc->setOptions(MTL::FunctionOptionCompileToBinary);
        auto function = builtin_library->newFunction(function_desc, &error);
        function_desc->release();
        if (error != nullptr) {
            LUISA_WARNING_WITH_LOCATION(
                "Failed to compile built-in Metal kernel '{}': {}",
                name->utf8String(), error->localizedDescription()->utf8String());
        }
        error = nullptr;
        LUISA_ASSERT(function != nullptr,
                     "Failed to compile built-in Metal kernel '{}'.",
                     name->utf8String());
        compute_pipeline_desc->setComputeFunction(function);
        auto pipeline = _handle->newComputePipelineState(
            compute_pipeline_desc, MTL::PipelineOptionNone, nullptr, &error);
        if (error != nullptr) {
            LUISA_WARNING_WITH_LOCATION(
                "Failed to compile built-in Metal kernel '{}': {}",
                name->utf8String(), error->localizedDescription()->utf8String());
        }
        error = nullptr;
        LUISA_ASSERT(pipeline != nullptr,
                     "Failed to compile built-in Metal kernel '{}'.",
                     name->utf8String());
        function->release();
        return pipeline;
    };
    _builtin_update_bindless_slots = create_builtin_compute_shader(
        MTLSTR("update_bindless_array"), update_bindless_slots_block_size);
    _builtin_update_accel_instances = create_builtin_compute_shader(
        MTLSTR("update_accel_instances"), update_accel_instances_block_size);
    _builtin_prepare_indirect_dispatches = create_builtin_compute_shader(
        MTLSTR("prepare_indirect_dispatches"), prepare_indirect_dispatches_block_size);
    compute_pipeline_desc->release();

    // render pipeline
    auto create_builtin_raster_shader = [&](auto name) noexcept {
        auto shader_desc = MTL::FunctionDescriptor::alloc()->init();
        shader_desc->setName(name);
        shader_desc->setOptions(MTL::FunctionOptionCompileToBinary);
        auto shader = builtin_library->newFunction(shader_desc, &error);
        shader_desc->release();
        if (error != nullptr) {
            LUISA_WARNING_WITH_LOCATION(
                "Failed to compile built-in Metal vertex shader '{}': {}",
                name->utf8String(), error->localizedDescription()->utf8String());
        }
        error = nullptr;
        LUISA_ASSERT(shader != nullptr,
                     "Failed to compile built-in Metal rasterization shader '{}'.",
                     name->utf8String());
        return shader;
    };
    auto builtin_swapchain_vertex_shader = create_builtin_raster_shader(MTLSTR("swapchain_vertex_shader"));
    auto builtin_swapchain_fragment_shader = create_builtin_raster_shader(MTLSTR("swapchain_fragment_shader"));

    auto render_pipeline_desc = MTL::RenderPipelineDescriptor::alloc()->init();
    render_pipeline_desc->setVertexFunction(builtin_swapchain_vertex_shader);
    render_pipeline_desc->setFragmentFunction(builtin_swapchain_fragment_shader);
    auto color_attachment = render_pipeline_desc->colorAttachments()->object(0u);
    color_attachment->setBlendingEnabled(false);
    auto create_builtin_present_shader = [&](auto format) noexcept {
        color_attachment->setPixelFormat(format);
        auto shader = _handle->newRenderPipelineState(
            render_pipeline_desc, MTL::PipelineOptionNone, nullptr, &error);
        if (error != nullptr) {
            LUISA_WARNING_WITH_LOCATION(
                "Failed to compile built-in Metal kernel 'swapchain_fragment_shader': {}",
                error->localizedDescription()->utf8String());
        }
        error = nullptr;
        LUISA_ASSERT(shader != nullptr,
                     "Failed to compile built-in Metal kernel 'swapchain_fragment_shader'.");
        return shader;
    };
    _builtin_swapchain_present_ldr = create_builtin_present_shader(MTL::PixelFormatBGRA8Unorm);
    _builtin_swapchain_present_hdr = create_builtin_present_shader(MTL::PixelFormatRGBA16Float);
    render_pipeline_desc->release();
    builtin_swapchain_vertex_shader->release();
    builtin_swapchain_fragment_shader->release();

    builtin_library->release();

    auto disable_residency_set = [] {
        auto v = std::getenv("LUISA_METAL_DISABLE_RESIDENCY_SET");
        return v != nullptr && v[0] != '\0' && (v[0] != '0' || v[1] != '\0');
    }();
    if (!disable_residency_set) {
        auto all_ok = true;
        for (size_t i = 0u; i < residency_shard_count; i++) {
            auto residency_desc = NS::TransferPtr(
                MTL::ResidencySetDescriptor::alloc()->init());
            residency_desc->setInitialCapacity(256u);
            residency_desc->setLabel(
                i == texture_residency_shard_index ?
                    MTLSTR("LuisaCompute Metal Texture ResidencySet") :
                    MTLSTR("LuisaCompute Metal Buffer ResidencySet"));
            error = nullptr;
            _residency_shards[i].set = _handle->newResidencySet(residency_desc.get(), &error);
            if (error != nullptr) {
                LUISA_WARNING_WITH_LOCATION(
                    "Failed to create Metal device residency set {}: {}.",
                    i, error->localizedDescription()->utf8String());
            }
            if (_residency_shards[i].set == nullptr) {
                all_ok = false;
                break;
            }
            _residency_shards[i].set->requestResidency();
        }
        if (all_ok) {
            _residency_entries.reserve(512u);
            _residency_enabled = true;
        } else {
            for (auto &shard : _residency_shards) {
                if (shard.set != nullptr) {
                    shard.set->endResidency();
                    shard.set->release();
                    shard.set = nullptr;
                }
            }
        }
    }

    LUISA_INFO("Created Metal device '{}' at index {}.",
               _handle->name()->utf8String(), device_index);
}

MetalDevice::~MetalDevice() noexcept {
    _compiler.reset();
    if (_residency_enabled) {
        {
            std::scoped_lock lock{_residency_mutex};
            std::array<luisa::vector<const MTL::Allocation *>, residency_shard_count> to_remove;
            for (auto &[alloc, entry] : _residency_entries) {
                to_remove[entry.shard].emplace_back(alloc);
                _residency_shards[entry.shard].pending_releases.emplace_back(alloc);
            }
            _residency_entries.clear();
            for (size_t i = 0u; i < residency_shard_count; i++) {
                auto &shard = _residency_shards[i];
                if (shard.set == nullptr) { continue; }
                if (!to_remove[i].empty()) {
                    shard.set->removeAllocations(to_remove[i].data(), to_remove[i].size());
                    shard.dirty = true;
                }
                if (shard.dirty || !shard.pending_releases.empty()) {
                    shard.set->commit();
                    shard.dirty = false;
                }
                shard.set->endResidency();
                for (auto *alloc : shard.pending_releases) {
                    const_cast<MTL::Allocation *>(alloc)->release();
                }
                shard.pending_releases.clear();
                shard.set->release();
                shard.set = nullptr;
            }
            _residency_enabled = false;
            _residency_dirty.store(false, std::memory_order_relaxed);
        }
    }
    _builtin_update_bindless_slots->release();
    _builtin_update_accel_instances->release();
    _builtin_prepare_indirect_dispatches->release();
    _builtin_swapchain_present_ldr->release();
    _builtin_swapchain_present_hdr->release();
    _handle->release();
}

void MetalDevice::attach_residency_sets(MTL::CommandQueue *queue) const noexcept {
    if (!_residency_enabled || queue == nullptr) { return; }
    for (const auto &shard : _residency_shards) {
        if (shard.set != nullptr) {
            queue->addResidencySet(shard.set);
        }
    }
}

void MetalDevice::detach_residency_sets(MTL::CommandQueue *queue) const noexcept {
    if (!_residency_enabled || queue == nullptr) { return; }
    for (const auto &shard : _residency_shards) {
        if (shard.set != nullptr) {
            queue->removeResidencySet(shard.set);
        }
    }
}

void MetalDevice::register_residency(const MTL::Allocation *allocation, bool is_texture) noexcept {
    if (allocation == nullptr) { return; }
    register_residency(luisa::span{&allocation, 1u}, is_texture);
}

void MetalDevice::register_residency(
    luisa::span<const MTL::Allocation *const> allocations, bool is_texture) noexcept {
    if (allocations.empty() || !_residency_enabled) { return; }
    std::scoped_lock lock{_residency_mutex};
    std::array<luisa::fixed_vector<const MTL::Allocation *, 64u>, residency_shard_count> newly_added;
    const auto default_shard = static_cast<uint32_t>(
        is_texture ? texture_residency_shard_index : buffer_residency_shard_index);
    for (auto *allocation : allocations) {
        if (allocation == nullptr) { continue; }
        auto [it, inserted] = _residency_entries.try_emplace(allocation, ResidencyEntry{0u, default_shard});
        static_cast<void>(inserted);
        if (++it->second.refcount == 1u) {
            const_cast<MTL::Allocation *>(allocation)->retain();
            newly_added[it->second.shard].emplace_back(allocation);
        }
    }
    auto any_dirty = false;
    for (size_t i = 0u; i < residency_shard_count; i++) {
        if (!newly_added[i].empty()) {
            auto &shard = _residency_shards[i];
            shard.set->addAllocations(newly_added[i].data(), newly_added[i].size());
            shard.dirty = true;
            any_dirty = true;
        }
    }
    if (any_dirty) {
        _residency_dirty.store(true, std::memory_order_release);
    }
}

void MetalDevice::unregister_residency(const MTL::Allocation *allocation) noexcept {
    if (allocation == nullptr) { return; }
    unregister_residency(luisa::span{&allocation, 1u});
}

void MetalDevice::unregister_residency(
    luisa::span<const MTL::Allocation *const> allocations) noexcept {
    if (allocations.empty() || !_residency_enabled) { return; }
    std::scoped_lock lock{_residency_mutex};
    std::array<luisa::fixed_vector<const MTL::Allocation *, 64u>, residency_shard_count> newly_removed;
    for (auto *allocation : allocations) {
        if (allocation == nullptr) { continue; }
        if (auto it = _residency_entries.find(allocation);
            it != _residency_entries.end() && --it->second.refcount == 0u) {
            auto shard_idx = it->second.shard;
            _residency_entries.erase(it);
            newly_removed[shard_idx].emplace_back(allocation);
            _residency_shards[shard_idx].pending_releases.emplace_back(allocation);
        }
    }
    auto any_dirty = false;
    for (size_t i = 0u; i < residency_shard_count; i++) {
        if (newly_removed[i].empty()) { continue; }
        auto &shard = _residency_shards[i];
        shard.set->removeAllocations(newly_removed[i].data(), newly_removed[i].size());
        constexpr size_t texture_flush_threshold = 256u;
        constexpr size_t buffer_flush_threshold = 16384u;
        auto threshold = (i == texture_residency_shard_index) ?
                             texture_flush_threshold :
                             buffer_flush_threshold;
        if (shard.pending_releases.size() >= threshold) {
            shard.set->commit();
            for (auto *alloc : shard.pending_releases) {
                const_cast<MTL::Allocation *>(alloc)->release();
            }
            shard.pending_releases.clear();
            shard.dirty = false;
        } else {
            shard.dirty = true;
            any_dirty = true;
        }
    }
    if (any_dirty) {
        _residency_dirty.store(true, std::memory_order_release);
    }
}

void MetalDevice::commit_residency_if_needed() noexcept {
    if (!_residency_dirty.load(std::memory_order_acquire) || !_residency_enabled) {
        return;
    }
    std::scoped_lock lock{_residency_mutex};
    if (!_residency_dirty.load(std::memory_order_relaxed)) { return; }
    for (auto &shard : _residency_shards) {
        if (!shard.dirty) { continue; }
        shard.set->commit();
        for (auto *alloc : shard.pending_releases) {
            const_cast<MTL::Allocation *>(alloc)->release();
        }
        shard.pending_releases.clear();
        shard.dirty = false;
    }
    _residency_dirty.store(false, std::memory_order_release);
}

void *MetalDevice::native_handle() const noexcept {
    return _handle;
}

uint MetalDevice::compute_warp_size() const noexcept {
    return _builtin_update_bindless_slots->threadExecutionWidth();
}

uint64_t MetalDevice::memory_granularity() const noexcept {
    return 65536ull; // TODO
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
        if (element == Type::of<void>()) {
            auto info = create_device_buffer(_handle, 1u, elem_count, external_memory);
            register_residency(static_cast<MTL::Buffer *>(info.native_handle));
            return info;
        }
        if (element->is_custom()) {
            // special handling of the indirect dispatch buffer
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
        // normal buffer
        auto elem_size = MetalCodegenAST::type_size_bytes(element);
        auto info = create_device_buffer(_handle, elem_size, elem_count, external_memory);
        register_residency(static_cast<MTL::Buffer *>(info.native_handle));
        return info;
    });
}

void MetalDevice::destroy_buffer(uint64_t handle) noexcept {
    with_autorelease_pool([=, this] {
        auto buffer = reinterpret_cast<MetalBufferBase *>(handle);
        if (buffer->is_indirect()) {
            auto indirect = static_cast<MetalIndirectDispatchBuffer *>(buffer);
            unregister_residency(indirect->dispatch_buffer());
            unregister_residency(indirect->command_buffer());
        } else {
            auto normal = static_cast<MetalBuffer *>(buffer);
            unregister_residency(normal->handle());
        }
        delete_with_allocator(buffer);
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
        auto levels = texture->mipmap_level_count();
        luisa::fixed_vector<const MTL::Allocation *, 16u> level_allocations;
        level_allocations.reserve(levels);
        for (auto level = 0u; level < levels; level++) {
            level_allocations.emplace_back(texture->handle(level));
        }
        register_residency(level_allocations, true);
        ResourceCreationInfo info{};
        info.handle = reinterpret_cast<uint64_t>(texture);
        info.native_handle = texture->handle();
        return info;
    });
}

void MetalDevice::destroy_texture(uint64_t handle) noexcept {
    with_autorelease_pool([=, this] {
        auto texture = reinterpret_cast<MetalTexture *>(handle);
        auto levels = texture->mipmap_level_count();
        luisa::fixed_vector<const MTL::Allocation *, 16u> level_allocations;
        level_allocations.reserve(levels);
        for (auto level = 0u; level < levels; level++) {
            level_allocations.emplace_back(texture->handle(level));
        }
        unregister_residency(level_allocations);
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
            this, _inqueue_buffer_limit ? 4u : 0u);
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
        auto image = reinterpret_cast<MetalTexture *>(image_handle);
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
                      "Metal backend only supports SIMD width {}, but the kernel "
                      "requires a subgroup configuration (min={}, max={}, preferred={}).",
                      warp_size, static_cast<uint32_t>(config.min_lanes),
                      static_cast<uint32_t>(config.max_lanes),
                      static_cast<uint32_t>(config.preferred_lanes));
              }
          } else if (config.mode == SubgroupSizeMode::Hint &&
                     config.has_size_request() && !fits) {
              LUISA_WARNING(
                  "Metal backend only supports SIMD width {}; the kernel's requested "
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
      if (kernel.requires_autodiff()) {
#ifdef LUISA_ENABLE_XIR
        auto lowered = backend_detail::lower_autodiff_to_ast(kernel);
        return create_shader(option, lowered->function());
#else
        LUISA_ERROR_WITH_LOCATION("Metal AutoDiff requires XIR support.");
#endif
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

        // codegen
        Clock codegen_clock;
        StringScratch scratch;
        MetalCodegenAST codegen{scratch};
        codegen.emit(kernel, option.native_include);
        auto codegen_ms = codegen_clock.toc();
        metadata.argument_sampled.assign(
            codegen.argument_sampled().begin(), codegen.argument_sampled().end());
        metadata.intersection_functions.assign(
            codegen.intersection_functions().begin(), codegen.intersection_functions().end());

        // kernel printing
        metadata.format_types.reserve(codegen.print_formats().size());
        for (auto &&[name, format] : codegen.print_formats()) {
            metadata.format_types.emplace_back(name, format->description());
        }

        // create shader
        luisa::string source;
        if (option.enable_extended_accel_limits) {
            source = luisa::format("#define LUISA_ENABLE_EXTENDED_LIMITS\n{}", scratch.string_view());
        } else {
            source = luisa::string{scratch.string_view()};
        }
        auto source_line_count = static_cast<size_t>(
            std::count(source.begin(), source.end(), '\n')) +
                                 static_cast<size_t>(!source.empty());
        Clock compile_clock;
        auto pipeline = _compiler->compile(source, option, metadata);
        auto compile_ms = compile_clock.toc();
        auto shader = luisa::new_with_allocator<MetalShader>(
            this, std::move(pipeline),
            std::move(metadata.argument_usages),
            std::move(metadata.argument_sampled),
            std::move(bound_arguments),
            std::move(metadata.format_types),
            kernel.block_size(), metadata.checksum, source.size(),
            source_line_count, codegen_ms, compile_ms);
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
    // TODO: fence not implemented
    with_autorelease_pool([=] {
        auto event = reinterpret_cast<MetalEvent *>(handle);
        auto stream = reinterpret_cast<MetalStream *>(stream_handle);
        stream->signal(event, value);
    });
}

void MetalDevice::wait_event(uint64_t handle, uint64_t stream_handle, uint64_t value) noexcept {
    // TODO: fence not implemented
    with_autorelease_pool([=] {
        auto event = reinterpret_cast<MetalEvent *>(handle);
        auto stream = reinterpret_cast<MetalStream *>(stream_handle);
        stream->wait(event, value);
    });
}

void MetalDevice::synchronize_event(uint64_t handle, uint64_t value) noexcept {
    // TODO: fence not implemented
    with_autorelease_pool([=] {
        auto event = reinterpret_cast<MetalEvent *>(handle);
        event->synchronize(value);
    });
}

bool MetalDevice::is_event_completed(uint64_t handle, uint64_t value) const noexcept {
    // TODO: fence not implemented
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
    if (property == "total_memory") {
        return luisa::format("{}", _handle->recommendedMaxWorkingSetSize());
    }
    if (property == "free_memory") {
        return luisa::format("{}", _handle->recommendedMaxWorkingSetSize());
    }
    LUISA_WARNING_WITH_LOCATION("Device property \"{}\" is not supported on Metal.", property);
    return {};
}

DeviceExtension *MetalDevice::extension(luisa::string_view name) noexcept {
    return with_autorelease_pool([=, this]() noexcept -> DeviceExtension * {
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
        if (name == TexCompressExt::name) {
            std::scoped_lock lock{_ext_mutex};
            if (!_tex_compress_ext) { _tex_compress_ext = luisa::make_unique<MetalTexCompressExt>(this); }
            return _tex_compress_ext.get();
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
                auto texture = reinterpret_cast<MetalTexture *>(resource_handle);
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
                // TODO
                break;
            }
            case Resource::Tag::SWAP_CHAIN: {
                auto swapchain = reinterpret_cast<MetalSwapchain *>(resource_handle);
                swapchain->set_name(name);
                break;
            }
            case Resource::Tag::DEPTH_BUFFER: {
                // TODO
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
            case Resource::Tag::MOTION_INSTANCE: break;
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
        if (auto device = MTL::CreateSystemDefaultDevice()) {
            names.emplace_back(device->name()->utf8String());
            device->release();
        }
#else
        auto all_devices = MTL::CopyAllDevices();
        if (auto n = all_devices->count()) {
            names.reserve(n);
            for (auto i = 0u; i < n; i++) {
                auto device = all_devices->object<MTL::Device>(i);
                names.emplace_back(device->name()->utf8String());
            }
        }
        all_devices->release();
#endif
    });
}

#if defined(LUISA_PLATFORM_IOS)
LUISA_EXPORT_API void
luisa_compute_metal_register_static_backend() noexcept {
    luisa::compute::Context::register_static_backend(
        "metal", create, destroy, backend_device_names);
}
#endif

#include "../common/export_version.inl.h"
