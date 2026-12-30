#include <luisa/core/logging.h>

#include "resource_barrier.h"
#include "resource_barrier_contract.h"
#include "bindless_array.h"
#include "command_buffer_sync.h"
#include "device.h"
#include "submit_profile.h"

namespace lc::vk {
namespace detail {

static constexpr auto kRasterStage = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
static constexpr VkPipelineStageFlagBits2 kBarrierSyncMap[] = {
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,                                                    // kComputeRead,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,                                                    // kComputeAccelRead,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,                                                    // kComputeUAV,
    VK_PIPELINE_STAGE_2_COPY_BIT,                                                              // kCopySource,
    VK_PIPELINE_STAGE_2_COPY_BIT,                                                              // kCopyDest,
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,                                  // kBuildAccel,
    accel_copy_stage,                                                                         // kCopyAccelSrc
    accel_copy_stage,                                                                         // kCopyAccelDst
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,//kDepthRead
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,//kDepthWrite
    VK_PIPELINE_STAGE_2_CLEAR_BIT,                                                             //kDepthClear
    VK_PIPELINE_STAGE_2_CLEAR_BIT,                                                             //kRenderTargetClear
    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,                                                     //IndirectArgs
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,                                            //kVertexRead,
    VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT,                                                       //  kIndexRead,
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,                                           //  RenderTarget
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,                                  // AccelInstanceBuffer
    kRasterStage,                                                                              // kRasterRead
    kRasterStage,                                                                              //RasterAccelRead
    kRasterStage                                                                               //kRasterUAV
};
static constexpr VkAccessFlagBits2 kBarrierAccessMap[] = {
    VK_ACCESS_2_SHADER_READ_BIT,                                               // kComputeRead,
    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,                           // kComputeAccelRead,
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,// kComputeUAV,
    VK_ACCESS_2_TRANSFER_READ_BIT,                                             // kCopySource,
    VK_ACCESS_2_TRANSFER_WRITE_BIT,                                            // kCopyDest,
    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,                          // kBuildAccel,
    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,                           // kCopyAccelSrc
    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,                          // kCopyAccelDst
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,                             //kDepthRead
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, //kDepthWrite
    VK_ACCESS_2_TRANSFER_WRITE_BIT,                                            //kDepthClear
    VK_ACCESS_2_TRANSFER_WRITE_BIT,                                            //kRenderTargetClear
    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,                                     // kIndirectArgs
    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT,                                     //kVertexRead,
    VK_ACCESS_2_INDEX_READ_BIT,                                                //  kIndexRead,
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, //kRenderTarget
    VK_ACCESS_2_SHADER_READ_BIT,                                               //kAccelInstanceBuffer
    VK_ACCESS_2_SHADER_READ_BIT,                                               // kRasterRead
    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,                           // kRasterAccelRead,
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,// kRasterUAV,
};
static constexpr VkImageLayout kBarrierLayoutMap[] = {
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,        // kComputeRead,
    VK_IMAGE_LAYOUT_GENERAL,                         // kComputeAccelRead,
    VK_IMAGE_LAYOUT_GENERAL,                         // kComputeUAV,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,            // kCopySource,
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,            // kCopyDest,
    VK_IMAGE_LAYOUT_GENERAL,                         // kBuildAccel,
    VK_IMAGE_LAYOUT_GENERAL,                         // kCopyAccelSrc
    VK_IMAGE_LAYOUT_GENERAL,                         // kCopyAccelDst
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, //kDepthRead
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,//kDepthWrite
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,            //kDepthClear
    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,            //kRenderTargetClear
    VK_IMAGE_LAYOUT_GENERAL,                         // kIndirectArgs
    VK_IMAGE_LAYOUT_GENERAL,                         //kVertexRead,
    VK_IMAGE_LAYOUT_GENERAL,                         //  kIndexRead,
    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,        //kRenderTarget
    VK_IMAGE_LAYOUT_GENERAL,                         //kAccelInstanceBuffer
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,        // kRasterRead
    VK_IMAGE_LAYOUT_GENERAL,                         // kRasterAccelRead,
    VK_IMAGE_LAYOUT_GENERAL,                         // kRasterUAV,
};
// `kBarrierLayoutMap` is only a *request*: `resolve_texture_barrier_layout`
// turns it into the layout the tracker commits to (GENERAL for backend-owned
// accesses when VK_KHR_unified_image_layouts, or a simultaneous-access image,
// makes that free) and `limit_texture_layout_to_access` demotes it to GENERAL
// when the recorded access no longer fits. Both decisions are pure functions in
// resource_barrier_contract.h, so the enabled and the disabled path stay
// separately testable.
// The write mask itself lives in resource_barrier_contract.h
// (`detail::write_access_mask`) so the bindless memory barrier, the per-resource
// buffer/image barriers and the elision gate share one definition.
}// namespace detail
ResourceBarrier::ResourceBarrier() {}

ResourceBarrier::TextureStates &ResourceBarrier::_texture_state(
    Texture const *texture) {
    LUISA_ASSERT(texture != nullptr,
                 "Vulkan texture barrier received a null wrapper.");
    auto identity = detail::native_image_identity(texture->vk_image());
    auto &state = _texture_frame_states.emplace(identity, texture).value();
    LUISA_ASSERT(
        state.native_state == texture->native_state(),
        "Vulkan image 0x{:016x} does not have one canonical native state.",
        identity);
    return state;
}

// VK_KHR_unified_image_layouts is negotiated once on the owning Device, which
// the tracker only holds as a read-only pointer. `optional_extension_enabled`
// is false for an imported logical device and for a device that switched the
// extension off through VulkanDeviceConfigExt, so both cases fall back to the
// pre-existing per-usage layout choice without a second check here.
bool ResourceBarrier::_unified_image_layouts_enabled() const noexcept {
    return device != nullptr &&
           device->optional_extension_enabled(
               detail::OptionalExtension::UNIFIED_IMAGE_LAYOUTS);
}

detail::ImageLayoutPolicy ResourceBarrier::_layout_policy(
    bool simultaneous_access) const noexcept {
    return detail::plan_unified_image_layout_policy(
        _unified_image_layouts_enabled(), simultaneous_access);
}

void ResourceBarrier::_mark_unified_image_layouts_active() noexcept {
    if (_unified_image_layouts_active) { return; }
    _unified_image_layouts_active = true;
    if (device == nullptr ||
        device->optional_extension_active(
            detail::OptionalExtension::UNIFIED_IMAGE_LAYOUTS)) {
        return;
    }
    // Bookkeeping only: `mark_optional_extension_active` ORs one bit into the
    // Device's "really in use" mask, so the read-only Device pointer this
    // tracker holds is not a promise that it issues device calls. Re-marking is
    // idempotent, and a lost race between two streams self-heals on the next
    // recorded barrier.
    const_cast<Device *>(device)->mark_optional_extension_active(
        detail::OptionalExtension::UNIFIED_IMAGE_LAYOUTS);
}

void ResourceBarrier::record(
    ResourceView const &res,
    Usage usage) {
    _record(
        res,
        detail::kBarrierSyncMap[luisa::to_underlying(usage)],
        detail::kBarrierAccessMap[luisa::to_underlying(usage)],
        detail::kBarrierLayoutMap[luisa::to_underlying(usage)],
        detail::TextureLayoutContract::GENERIC_USAGE);
}

void ResourceBarrier::_mark_non_pure_compute_read(
    detail::NativeBufferIdentity identity, BufferStates &state) {
    if (!state.in_non_pure_compute_read_list) {
        state.in_non_pure_compute_read_list = true;
        _non_pure_compute_read_buffers.emplace_back(identity, &state);
    }
}

static VkPipelineStageFlags2 disabled_graphics_stages(const Device *device) noexcept;
void ResourceBarrier::record_readonly_buffers_cached(
    uint64_t cache_key,
    vstd::span<BufferView const> buffers,
    Usage read_usage) {
    if (buffers.empty()) { return; }
    auto const stage = detail::kBarrierSyncMap[luisa::to_underlying(read_usage)];
    auto const access = detail::kBarrierAccessMap[luisa::to_underlying(read_usage)];
    uint32_t const vendor_id =
        device != nullptr ? device->properties().vendorID : 0u;
    auto const norm = detail::normalize_queue_scope(queue_type, stage, access, disabled_graphics_stages(device));
    bool const allow_cache =
        _saved_buffer_restore_states.empty() &&
        !detail::needs_nvidia_transfer_read_widening(vendor_id, access) &&
        !detail::has_write_access(norm.access);
    if (allow_cache) {
        if (auto iter = _verified_readonly_shader_epoch.find(cache_key);
            iter && iter.value() == _readonly_cache_epoch) {
            return;
        }
    }
    bool all_clean_readonly = allow_cache;
    for (auto const &bv : buffers) {
        auto *state = _record_buffer(bv, stage, access);
        if (all_clean_readonly && state != nullptr) {
            state->referenced_by_readonly_cache = true;
            if (state->before_state_supplied ||
                detail::has_write_access(state->range.before_access) ||
                detail::has_write_access(state->range.after_access)) {
                all_clean_readonly = false;
            }
        }
    }
    if (all_clean_readonly) {
        _verified_readonly_shader_epoch.emplace(
            cache_key, _readonly_cache_epoch).value() = _readonly_cache_epoch;
    }
}

void ResourceBarrier::record_texture_descriptor(
    Texture const *texture, uint32_t base_level,
    bool sampled, bool storage,
    Usage sampled_usage, Usage storage_usage, bool base_only) {
    LUISA_ASSERT(texture != nullptr,
                 "Vulkan texture descriptor barrier received a null texture.");
    LUISA_ASSERT(base_level < texture->mip(),
                 "Vulkan texture descriptor base mip {} is outside [0, {}).",
                 base_level, texture->mip());
    LUISA_ASSERT(sampled || storage,
                 "Vulkan texture descriptor has no sampled or storage role.");
    if (sampled) {
        auto level_count = base_only ? 1u : texture->mip() - base_level;
        for (auto level = base_level; level < base_level + level_count; ++level) {
            record(TexView{texture, level}, sampled_usage);
        }
        auto identity = detail::native_image_identity(texture->vk_image());
        auto &state = _texture_state(texture);
        _current_texture_descriptor_views.emplace_back(
            TextureDescriptorView{
                .identity = identity,
                .state = &state,
                .base_level = base_level,
                .level_count = level_count});
    }
    if (storage) {
        record(TexView{texture, base_level}, storage_usage);
    }
}
void ResourceBarrier::set_res(
    ResourceView const &res,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access,
    VkImageLayout layout) {
    if (res.is_type_of<BufferView>()) {
        auto &buffer_view = res.get<0>();
        // If the buffer is host-visible, should not be recorded by resource-barrier
        if (buffer_view.buffer->flush_host()) { return; }
        auto buffer = buffer_view.buffer->vk_buffer();
        auto identity = detail::native_buffer_identity(buffer);
        auto &state = _buffer_frame_states.emplace(identity, buffer).value();
        LUISA_DEBUG_ASSERT(state.buffer == buffer);
        if (state.referenced_by_readonly_cache) {
            ++_readonly_cache_epoch;
        }
        if (state.before_state_supplied) {
            state.range.before_stage |= stage;
            state.range.before_access |= access;
        } else {
            state.range = BufferRange{
                stage,
                VK_PIPELINE_STAGE_2_NONE,
                access,
                VK_ACCESS_2_NONE};
            state.before_state_supplied = true;
        }
        _mark_non_pure_compute_read(identity, state);
        return;
    }

    auto &tex_view = res.get<1>();
    auto tex = tex_view.tex;
    auto &state = _texture_state(tex);
    LUISA_ASSERT(tex_view.level < state.native_state->mip_levels,
                 "Vulkan texture mip {} is outside [0, {}).",
                 tex_view.level, state.native_state->mip_levels);
    auto &tex_range = state.ranges[tex_view.level];
    tex_range.level_inited = true;
    if (tex_range.before_state_supplied) {
        LUISA_ASSERT(
            tex_range.before_layout == layout,
            "Vulkan before-states for aliases of image 0x{:016x}, mip {} "
            "declare conflicting layouts ({} and {}).",
            detail::native_image_identity(tex->vk_image()), tex_view.level,
            static_cast<uint32_t>(tex_range.before_layout),
            static_cast<uint32_t>(layout));
        tex_range.before_stage |= stage;
        tex_range.before_access |= access;
    } else {
        tex_range.before_stage = stage;
        tex_range.before_access = access;
        tex_range.before_layout = layout;
        tex_range.before_state_supplied = true;
    }
}
void ResourceBarrier::record(
    ResourceView const &res,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access,
    VkImageLayout layout) {
    _record(
        res, stage, access, layout,
        detail::TextureLayoutContract::EXPLICIT_NATIVE);
}

[[nodiscard]] static bool can_skip_readonly_buffer_record(
    ResourceBarrier::BufferStates const &state,
    detail::QueueType queue_type,
    uint32_t vendor_id,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access, const Device *device) noexcept {
    if (state.require_update || state.before_state_supplied ||
        state.range.before_stage == VK_PIPELINE_STAGE_2_NONE) {
        return false;
    }
    if (detail::needs_nvidia_transfer_read_widening(vendor_id, access)) {
        return false;
    }
    auto const norm = detail::normalize_queue_scope(queue_type, stage, access, disabled_graphics_stages(device));
    if (detail::has_write_access(norm.access) ||
        detail::has_write_access(state.range.before_access)) {
        return false;
    }
    return (state.range.before_stage & norm.stages) == norm.stages &&
           (state.range.before_access & norm.access) == norm.access;
}

ResourceBarrier::BufferStates *ResourceBarrier::_record_buffer(
    BufferView const &buffer_view,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access) {
    // If the buffer is host-visible, should not be recorded by resource-barrier
    if (buffer_view.buffer->flush_host()) { return nullptr; }
    auto buffer = buffer_view.buffer->vk_buffer();
    auto identity = detail::native_buffer_identity(buffer);
    auto try_res = _buffer_frame_states.try_emplace(identity, buffer);
    auto &state = try_res.first.value();
    LUISA_DEBUG_ASSERT(state.buffer == buffer);
    if (!try_res.second) {
        uint32_t const vendor_id =
            device != nullptr ? device->properties().vendorID : 0u;
        if (can_skip_readonly_buffer_record(
                state, queue_type, vendor_id, stage, access, device)) {
            return &state;
        }
    }
    if (try_res.second &&
        _bindless_memory_state.before_stage != VK_PIPELINE_STAGE_2_NONE) {
        state.range.before_stage = _bindless_memory_state.before_stage;
        state.range.before_access = _bindless_memory_state.before_access;
    }
    if (!state.require_update) {
        _current_buffer_update_states.emplace_back(identity, &state);
        state.require_update = true;
    }
    auto result = detail::combine_texture_access_layout(
        {state.range.after_access, VK_IMAGE_LAYOUT_GENERAL},
        {access, VK_IMAGE_LAYOUT_GENERAL});
    state.range.after_access = result.access;
    state.range.after_stage |= stage;
    if (state.referenced_by_readonly_cache &&
        detail::has_write_access(state.range.after_access)) {
        ++_readonly_cache_epoch;
    }
    return &state;
}

void ResourceBarrier::_record(
    ResourceView const &res,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access,
    VkImageLayout layout,
    detail::TextureLayoutContract layout_contract) {
    if (res.is_type_of<BufferView>()) {
        static_cast<void>(_record_buffer(res.get<0>(), stage, access));
        return;
    }

    auto &tex_view = res.get<1>();
    auto tex = tex_view.tex;
    auto identity = detail::native_image_identity(tex->vk_image());
    auto &state = _texture_state(tex);
    LUISA_ASSERT(tex_view.level < state.native_state->mip_levels,
                 "Vulkan texture mip {} is outside [0, {}).",
                 tex_view.level, state.native_state->mip_levels);
    if (!state.require_update) {
        _current_texture_update_states.emplace_back(identity, &state);
        state.require_update = true;
    }
    auto &tex_range = state.ranges[tex_view.level];
    if (!tex_range.level_inited) {
        tex_range.level_inited = true;
        tex_range.before_layout = tex->layout(tex_view.level);
        if (_bindless_memory_state.before_stage != VK_PIPELINE_STAGE_2_NONE) {
            tex_range.before_stage = _bindless_memory_state.before_stage;
            tex_range.before_access = _bindless_memory_state.before_access;
        }
    }
    tex_range.level_require_update = true;
    auto layout_policy = _layout_policy(state.native_state->simultaneous_access);
    tex_range.after_stage |= stage;
    // VK_KHR_unified_image_layouts: a *backend-owned* (`GENERIC_USAGE`) access
    // may keep every mip in VK_IMAGE_LAYOUT_GENERAL, so the tracker stops
    // paying for per-resource layout transitions between the usage-specific
    // layouts. The stage/access masks of the barrier are recorded before and
    // after this decision and are identical on both paths; only the layout
    // changes. Native contracts (`EXPLICIT_NATIVE`) and attachment writes keep
    // the exact VkImageLayout they published.
    if (layout_contract == detail::TextureLayoutContract::GENERIC_USAGE &&
        layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL && (tex->get_aspect() & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        // Depth may simultaneously be a read-only attachment or be
        // sampled through the persistent bindless image descriptor.
        layout = VK_IMAGE_LAYOUT_GENERAL;
    }
    auto resolved_layout = detail::resolve_texture_barrier_layout(
        layout_policy, access, layout, layout_contract);
    if (layout_contract == detail::TextureLayoutContract::GENERIC_USAGE &&
        layout_policy.uses_unified_image_layouts &&
        resolved_layout == VK_IMAGE_LAYOUT_GENERAL) {
        // Report the optimization only where it is really selected, not merely
        // because the extension happens to be enabled.
        _mark_unified_image_layouts_active();
    }
    if (layout_contract ==
            detail::TextureLayoutContract::EXPLICIT_NATIVE &&
        tex_range.after_access != 0u) {
        LUISA_ASSERT(
            tex_range.after_layout == resolved_layout,
            "Vulkan native commands in one reorder layer declare "
            "conflicting layouts ({} and {}) for image 0x{:016x}, mip {}.",
            static_cast<int32_t>(tex_range.after_layout),
            static_cast<int32_t>(resolved_layout),
            identity, tex_view.level);
    }
    auto result = detail::combine_texture_access_layout(
        {tex_range.after_access, tex_range.after_layout},
        {access, resolved_layout});
    tex_range.after_access = result.access;
    tex_range.after_layout = result.layout;
}

void ResourceBarrier::remove_resource(Resource const *res) noexcept {
    if (res->tag() == Resource::Tag::kBuffer) {
        auto buffer = static_cast<Buffer const *>(res)->vk_buffer();
        auto identity = detail::native_buffer_identity(buffer);
        for (auto it = _current_buffer_update_states.begin();
             it != _current_buffer_update_states.end();) {
            if (it->first == identity) {
                it = _current_buffer_update_states.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = _non_pure_compute_read_buffers.begin();
             it != _non_pure_compute_read_buffers.end();) {
            if (it->first == identity) {
                it = _non_pure_compute_read_buffers.erase(it);
            } else {
                ++it;
            }
        }
        if (auto iter = _buffer_frame_states.find(identity);
            iter && iter.value().referenced_by_readonly_cache) {
            ++_readonly_cache_epoch;
        }
        _buffer_frame_states.remove(identity);
        _saved_buffer_restore_states.remove(identity);
        return;
    }

    if (res->tag() == Resource::Tag::kTexture) {
        auto texture = static_cast<Texture const *>(res);
        auto identity = detail::native_image_identity(texture->vk_image());
        for (auto it = _current_texture_descriptor_views.begin();
             it != _current_texture_descriptor_views.end();) {
            if (it->identity == identity) {
                it = _current_texture_descriptor_views.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = _current_texture_update_states.begin();
             it != _current_texture_update_states.end();) {
            if (it->first == identity) {
                it = _current_texture_update_states.erase(it);
            } else {
                ++it;
            }
        }
        _texture_frame_states.remove(identity);
        _saved_texture_restore_states.remove(identity);
    }
}

ResourceBarrier::~ResourceBarrier() {
}

void ResourceBarrier::_resolve_texture_descriptor_layouts() {
    // Overlapping sampled views form layout-equivalence groups. A later view
    // may promote a shared mip to GENERAL, so iterate until that promotion has
    // propagated through every transitive overlap. Layouts only move toward
    // GENERAL, which bounds convergence by the number of tracked mip ranges.
    auto changed = false;
    do {
        changed = false;
        for (auto &view : _current_texture_descriptor_views) {
            LUISA_ASSERT(view.state != nullptr && view.level_count != 0u &&
                             view.base_level < view.state->ranges.size() &&
                             view.level_count <=
                                 view.state->ranges.size() - view.base_level,
                         "Vulkan sampled-image descriptor view for image "
                         "0x{:016x} has an invalid mip range [{}, {}).",
                         view.identity, view.base_level,
                         view.base_level + view.level_count);
            auto layout = VK_IMAGE_LAYOUT_UNDEFINED;
            for (auto level = view.base_level;
                 level < view.base_level + view.level_count; ++level) {
                auto &range = view.state->ranges[level];
                LUISA_ASSERT(
                    range.level_require_update &&
                        range.after_layout != VK_IMAGE_LAYOUT_UNDEFINED,
                    "Vulkan sampled-image descriptor view for image "
                    "0x{:016x}, mip {} has no pending layout.",
                    view.identity, level);
                layout = detail::combine_texture_descriptor_view_layout(
                    layout, range.after_layout);
            }
            LUISA_ASSERT(layout != VK_IMAGE_LAYOUT_UNDEFINED);
            for (auto level = view.base_level;
                 level < view.base_level + view.level_count; ++level) {
                auto &range = view.state->ranges[level];
                if (range.after_layout != layout) {
                    LUISA_ASSERT(
                        layout == VK_IMAGE_LAYOUT_GENERAL,
                        "Vulkan sampled-image descriptor layout resolution "
                        "attempted a non-conservative promotion.");
                    range.after_layout = layout;
                    changed = true;
                }
            }
        }
    } while (changed);
}

void ResourceBarrier::_update_state(detail::NativeBufferIdentity identity, BufferStates &state) {
    state.require_update = false;
    auto &range = state.range;
    auto &barrier = _buffer_barriers.emplace_back();
    barrier.srcStageMask = range.before_stage;
    barrier.dstStageMask = range.after_stage;
    barrier.srcAccessMask = range.before_access;
    barrier.dstAccessMask = range.after_access;
    barrier.buffer = state.buffer;
    barrier.offset = 0;
    barrier.size = std::numeric_limits<uint64_t>::max();
    // The workaround predicate is shared with the image path and the host tests
    // (resource_barrier_contract.h); it is decided on the *recorded* destination
    // scope, exactly like before this barrier could be elided.
    auto const widen_for_nvidia =
        device != nullptr &&
        detail::needs_nvidia_transfer_read_widening(
            device->properties().vendorID, range.after_access);
    auto const widen_transfer_write_for_nvidia =
        device != nullptr &&
        detail::needs_nvidia_transfer_write_widening(
            device->properties().vendorID, range.before_access);
    if (widen_for_nvidia) {
        // Workaround for observed NVIDIA Vulkan 1.4.329 behavior: a readback
        // copy whose destination scope is only VK_PIPELINE_STAGE_2_COPY_BIT /
        // VK_ACCESS_2_TRANSFER_READ_BIT can observe the pre-dispatch contents
        // of a buffer written earlier in the same command buffer. This made a
        // batched upload -> dispatch -> download stream lose every kernel
        // result (test_device_math vk read all 244 operations back as 0).
        // Although the narrow dependency is intended to be sufficient, widen
        // the destination scope to the memory domain for copy sources. This
        // only adds stages/accesses, so no hazard is dropped; the source scope
        // retains the exact producer side and all other transitions are
        // unchanged.
        barrier.dstStageMask = range.after_stage | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = range.after_access |
                                VK_ACCESS_2_MEMORY_READ_BIT |
                                VK_ACCESS_2_MEMORY_WRITE_BIT;
    } else if (widen_transfer_write_for_nvidia) {
        // Symmetric workaround for observed NVIDIA Vulkan 1.4.329 behavior:
        // a buffer barrier publishing a transfer write (COPY_BIT /
        // TRANSFER_WRITE_BIT) to a narrow shader read (COMPUTE_SHADER_BIT /
        // SHADER_READ_BIT) can let the consumer dispatch observe pre-copy
        // contents when compute dispatches share the upload's reorder layer.
        // Widen the destination scope to ALL_COMMANDS / MEMORY_READ (adding
        // MEMORY_WRITE only when the consumer itself writes so read-only
        // writeback tracking stays accurate).
        barrier.dstStageMask |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask |= VK_ACCESS_2_MEMORY_READ_BIT;
        if (detail::has_write_access(range.after_access)) {
            barrier.dstAccessMask |= VK_ACCESS_2_MEMORY_WRITE_BIT;
        }
    }
    // Normalize *before* the elision decision (and before the writeback), so the
    // decision, the tracked state and the struct handed to Vulkan are all built
    // from the same masks. `barrier_filter` is idempotent, so the extra call in
    // `update_states` stays a no-op.
    barrier_filter(barrier);
    auto const src_stage = barrier.srcStageMask;
    auto const src_access = barrier.srcAccessMask;
    auto const dst_stage = barrier.dstStageMask;
    auto const dst_access = barrier.dstAccessMask;
    auto const can_elide = detail::can_elide_resource_barrier(
        detail::BarrierElisionInput{
            .src_access = src_access,
            .dst_access = dst_access,
            // A buffer barrier has no layout to transition.
            .layout_unchanged = true,
            .before_state_supplied = state.before_state_supplied,
            .vendor_transfer_read_widened = widen_for_nvidia});
    if (can_elide) {
        // A read/read ordering transaction with nothing to publish: drop the
        // struct (and only the struct), keep the hazard bookkeeping.
        _buffer_barriers.pop_back();
    }
    // What the next layer has to order against: the submitted destination scope
    // when the barrier was kept, or the union of both read scopes when it was
    // elided (`ResourceBarrier::_update_state` never drops that reduction).
    auto const tracked = detail::tracked_after_barrier_scope(
        can_elide, src_stage, src_access, dst_stage, dst_access);
    range.before_stage = tracked.stages;
    range.before_access = tracked.access;
    range.after_stage = VK_PIPELINE_STAGE_2_NONE;
    range.after_access = VK_ACCESS_2_NONE;
    if (state.before_state_supplied ||
        range.before_stage != VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT ||
        range.before_access != VK_ACCESS_2_SHADER_READ_BIT) {
        _mark_non_pure_compute_read(identity, state);
    }
}

void ResourceBarrier::_update_state(TextureStates &state) {
    state.require_update = false;
    for (auto idx : vstd::range((int64_t)state.ranges.size())) {
        auto &range = state.ranges[idx];
        if (!range.level_require_update) continue;
        range.level_require_update = false;
        // `plan_tracked_image_barrier` carries the hazard and the layout pair as
        // two independent decisions: the VK_KHR_unified_image_layouts policy was
        // already applied when the layout was selected in `_record`, so it can
        // never reach these stage/access masks. Whether the resulting barrier is
        // recorded at all is decided *after* `barrier_filter` by the conservative
        // gate below - the layout policy itself never drops a barrier.
        auto plan = detail::plan_tracked_image_barrier(
            range.before_stage, range.before_access, range.before_layout,
            range.after_stage, range.after_access, range.after_layout);
        auto &barrier = _tex_barriers.emplace_back();
        barrier.srcStageMask = plan.src_stage_mask;
        barrier.dstStageMask = plan.dst_stage_mask;
        barrier.srcAccessMask = plan.src_access_mask;
        barrier.dstAccessMask = plan.dst_access_mask;
        barrier.oldLayout = plan.old_layout;
        barrier.newLayout = plan.new_layout;
        barrier.image = state.native_state->image;
        // One mip, one array layer: for a 3D image (with or without
        // VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) baseArrayLayer 0 plus
        // layerCount 1 addresses the whole subresource, which is exactly the
        // range VK_KHR_maintenance9 relaxes. The tracker never addresses a
        // slice subrange, so maintenance9's slice-scoped barrier semantics
        // change nothing here; they only help render-pass attachment views in
        // the raster path.
        barrier.subresourceRange = VkImageSubresourceRange{
            .aspectMask = Texture::get_aspect_from_format(
                state.native_state->format),
            .baseMipLevel = (uint)idx,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1};
        barrier_filter(barrier);
        auto const src_stage = barrier.srcStageMask;
        auto const src_access = barrier.srcAccessMask;
        auto const dst_stage = barrier.dstStageMask;
        auto const dst_access = barrier.dstAccessMask;
        // Same conservative gate as the buffer path: a mip barrier may only be
        // dropped when it neither transitions a layout nor publishes a write,
        // when the caller did not hand in an explicit before-state, and when it
        // is not the NVIDIA copy-source scope. `oldLayout == newLayout` by itself
        // is not enough - that is exactly the availability-only barrier the
        // tracker emits after a write.
        auto const can_elide = detail::can_elide_resource_barrier(
            detail::BarrierElisionInput{
                .src_access = src_access,
                .dst_access = dst_access,
                .layout_unchanged = barrier.oldLayout == barrier.newLayout,
                .before_state_supplied = range.before_state_supplied,
                .vendor_transfer_read_widened =
                    device != nullptr &&
                    detail::needs_nvidia_transfer_read_widening(
                        device->properties().vendorID, range.after_access)});
        if (can_elide) {
            // Drop the struct, keep the bookkeeping: both read scopes survive in
            // the tracked before scope so a later write still orders against
            // every earlier reader.
            _tex_barriers.pop_back();
        }
        // The layout of an elided barrier is authoritative and unchanged
        // (oldLayout == newLayout was required), so only an emitted barrier
        // re-commits `before_layout`.
        auto const tracked = detail::tracked_after_barrier_scope(
            can_elide, src_stage, src_access, dst_stage, dst_access);
        range.before_stage = tracked.stages;
        range.before_access = tracked.access;
        // `plan.new_layout` is what the emitted struct carried; it is only
        // re-committed when the struct survived, because an elided barrier was
        // required to have oldLayout == newLayout already.
        if (!can_elide) { range.before_layout = plan.new_layout; }
        range.after_stage = VK_PIPELINE_STAGE_2_NONE;
        range.after_access = VK_ACCESS_2_NONE;
    }
}
// Coalesce the per-mip image barriers of one update pass in place. The tracker
// records one VkImageMemoryBarrier2 per tracked mip, so a whole-mip-chain access
// (a sampled descriptor view, a bindless texture, a mip upload) would otherwise
// emit N structs whose only difference is `baseMipLevel`. `can_merge_image_barriers`
// only accepts structs that agree on scope, layouts, aspect, array-layer range
// and queue ownership and whose mip ranges are adjacent - a gap is a subresource
// the caller did not synchronize and must stay unmerged.
void ResourceBarrier::_coalesce_tex_barriers() noexcept {
    auto const count = _tex_barriers.size();
    if (count < 2u) { return; }
    // In-place compaction: `write <= read` always holds, so the source is never
    // overwritten before it has been consumed and no temporary buffer (the hot
    // case is one allocation per tracked layer) is needed.
    auto write = size_t{0u};
    for (auto read = size_t{0u}; read < count; ++read) {
        if (write != 0u &&
            detail::can_merge_image_barriers(
                _tex_barriers[write - 1u], _tex_barriers[read])) {
            detail::absorb_image_barrier_range(
                _tex_barriers[write - 1u], _tex_barriers[read]);
            continue;
        }
        if (write != read) { _tex_barriers[write] = _tex_barriers[read]; }
        ++write;
    }
    _tex_barriers.resize(write);
}

VkImageLayout ResourceBarrier::get_layout(Resource const *res, uint level) {
    LUISA_ASSERT(res != nullptr && res->tag() == Resource::Tag::kTexture,
                 "Vulkan image-layout query requires a texture.");
    auto texture = static_cast<Texture const *>(res);
    auto identity = detail::native_image_identity(texture->vk_image());
    auto iter = _texture_frame_states.find(identity);
    LUISA_ASSERT(iter);
    auto &ranges = iter.value().ranges;
    LUISA_ASSERT(ranges.size() > level);
    return ranges[level].before_layout;
}

VkImageLayout ResourceBarrier::get_texture_descriptor_layout(
    Texture const *texture, uint32_t base_level,
    uint32_t level_count) {
    LUISA_ASSERT(texture != nullptr && level_count != 0u,
                 "Vulkan image descriptor layout query requires a nonempty "
                 "texture view.");
    auto identity = detail::native_image_identity(texture->vk_image());
    auto iter = _texture_frame_states.find(identity);
    LUISA_ASSERT(iter);
    auto &ranges = iter.value().ranges;
    LUISA_ASSERT(base_level < ranges.size() &&
                     level_count <= ranges.size() - base_level,
                 "Vulkan image descriptor mip range [{}, {}) is outside "
                 "[0, {}).",
                 base_level, base_level + level_count, ranges.size());
    auto layout = ranges[base_level].before_layout;
    for (auto level = base_level + 1u;
         level < base_level + level_count; ++level) {
        LUISA_ASSERT(
            ranges[level].before_layout == layout,
            "Vulkan sampled-image descriptor for image 0x{:016x} spans "
            "mips with different layouts (mip {} is {}, mip {} is {}).",
            identity, base_level, static_cast<int32_t>(layout), level,
            static_cast<int32_t>(ranges[level].before_layout));
    }
    return layout;
}

void ResourceBarrier::_apply_state(
    ResourceView const &view,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access,
    VkImageLayout layout,
    detail::TextureLayoutContract layout_contract,
    BindlessStateOperation operation) {
    switch (operation) {
        case BindlessStateOperation::RECORD:
            _record(view, stage, access, layout, layout_contract);
            break;
        case BindlessStateOperation::SET_BEFORE:
            set_res(view, stage, access, layout);
            break;
        case BindlessStateOperation::SET_RESTORE:
            set_restore_state(view, stage, access, layout);
            break;
    }
}

void ResourceBarrier::_process_bindless_members(
    BindlessArray const *bdls_arr,
    VkPipelineStageFlagBits2 buffer_stage,
    VkAccessFlagBits2 buffer_access,
    VkPipelineStageFlagBits2 texture_stage,
    VkAccessFlagBits2 texture_access,
    VkImageLayout texture_layout,
    detail::TextureLayoutContract layout_contract,
    BindlessStateOperation operation) {
    LUISA_ASSERT(bdls_arr != nullptr,
                 "Vulkan bindless barrier traversal received a null array.");
    // Snapshot the encoded handles under the lock and release it before
    // invoking `_apply_state` so `_record` never acquires a nested lock when
    // consulting `_layer_bindless_accesses`.
    vstd::vector<uint64_t> encoded_handles;
    {
        std::lock_guard lock{bdls_arr->mtx};
        bdls_arr->traverse_encoded_resources([&](uint64_t handle) noexcept {
            encoded_handles.emplace_back(handle);
        });
    }
    for (auto handle : encoded_handles) {
        auto res = reinterpret_cast<Resource const *>(handle);
        LUISA_ASSERT(
            res != nullptr &&
                (res->tag() == Resource::Tag::kBuffer ||
                 res->tag() == Resource::Tag::kTexture),
            "Vulkan bindless barrier snapshot contains an invalid resource.");
        if (res->tag() == Resource::Tag::kBuffer) {
            auto buffer = static_cast<Buffer const *>(res);
            _apply_state(
                BufferView(buffer, 0u, buffer->byte_size()),
                buffer_stage, buffer_access,
                VK_IMAGE_LAYOUT_UNDEFINED, layout_contract, operation);
        } else if (res->tag() == Resource::Tag::kTexture) {
            LUISA_ASSERT(
                texture_layout != VK_IMAGE_LAYOUT_UNDEFINED,
                "A bindless barrier that reaches textures requires an "
                "explicit destination layout.");
            auto tex = static_cast<Texture const *>(res);
            for (auto level : vstd::range(tex->mip())) {
                _apply_state(
                    TexView(tex, level),
                    texture_stage, texture_access, texture_layout,
                    layout_contract, operation);
            }
        }
    }
}

void ResourceBarrier::_apply_bindless_state(
    BindlessArray const *bdls_arr,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access,
    VkImageLayout texture_layout,
    BindlessStateOperation operation) {
    LUISA_ASSERT(bdls_arr != nullptr,
                 "Vulkan bindless state expansion received a null array.");
    auto &indices = bdls_arr->indices_buffer();
    _apply_state(
        BufferView(&indices, 0u, indices.byte_size()),
        stage, access, VK_IMAGE_LAYOUT_UNDEFINED,
        detail::TextureLayoutContract::EXPLICIT_NATIVE, operation);
    _process_bindless_members(
        bdls_arr,
        stage, access,
        stage, access,
        texture_layout,
        detail::TextureLayoutContract::EXPLICIT_NATIVE,
        operation);
}

void ResourceBarrier::process_bindless(
    BindlessArray const *bdls_arr,
    Usage buffer_dst_usage,
    Usage texture_dst_usage) {
    LUISA_ASSERT(bdls_arr != nullptr,
                 "Vulkan bindless barrier traversal received a null array.");
    auto buf_stage = detail::kBarrierSyncMap[luisa::to_underlying(buffer_dst_usage)];
    auto buf_access = detail::kBarrierAccessMap[luisa::to_underlying(buffer_dst_usage)];
    auto tex_stage = detail::kBarrierSyncMap[luisa::to_underlying(texture_dst_usage)];
    auto tex_access = detail::kBarrierAccessMap[luisa::to_underlying(texture_dst_usage)];
    if (!_saved_buffer_restore_states.empty() ||
        !_saved_texture_restore_states.empty()) {
        // Bindless textures are sampled-only in the shader ABI. Keep their
        // barrier usage separate from writable bindless buffers even when both
        // are reached through the same array argument.
        _process_bindless_members(
            bdls_arr,
            buf_stage, buf_access,
            tex_stage, tex_access,
            VK_IMAGE_LAYOUT_GENERAL,
            detail::TextureLayoutContract::GENERIC_USAGE,
            BindlessStateOperation::RECORD);
        return;
    }

    for (auto &existing : _layer_bindless_accesses) {
        if (existing.bdls_arr == bdls_arr) {
            existing.buffer_stage |= buf_stage;
            existing.buffer_access |= buf_access;
            existing.texture_stage |= tex_stage;
            existing.texture_access |= tex_access;
            return;
        }
    }
    _layer_bindless_accesses.emplace_back(LayerBindlessAccess{
        .bdls_arr = bdls_arr,
        .buffer_stage = buf_stage,
        .buffer_access = buf_access,
        .texture_stage = tex_stage,
        .texture_access = tex_access,
    });
}

void ResourceBarrier::_flush_layer_bindless_accesses() {
    if (_layer_bindless_accesses.empty()) {
        return;
    }
    vstd::fixed_vector<LayerBindlessAccess, 4> pending = std::move(_layer_bindless_accesses);
    _layer_bindless_accesses.clear();
    for (auto const &la : pending) {
        auto *bdls_arr = la.bdls_arr;
        auto buf_stage = la.buffer_stage;
        auto buf_access = la.buffer_access;
        auto tex_stage = la.texture_stage;
        auto tex_access = la.texture_access;
        bool has_buffers = false;
        bool has_textures = false;
        vstd::fixed_vector<std::pair<detail::NativeBufferIdentity, BufferStates *>, 32> matched_buffers;
        vstd::fixed_vector<TextureStates *, 16> matched_tracked_textures;
        vstd::fixed_vector<Texture const *, 8> non_general_textures;

        uint32_t const vendor_id =
            device != nullptr ? device->properties().vendorID : 0u;
        auto const buf_norm =
            detail::normalize_queue_scope(queue_type, buf_stage, buf_access, disabled_graphics_stages(device));
        bool const pure_compute_read_bindless =
            !detail::needs_nvidia_transfer_read_widening(vendor_id, buf_access) &&
            !detail::has_write_access(buf_norm.access) &&
            (buf_norm.stages & ~VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) == 0u &&
            (buf_norm.access & ~VK_ACCESS_2_SHADER_READ_BIT) == 0u;
        {
            std::lock_guard lock{bdls_arr->mtx};
            has_buffers = bdls_arr->has_encoded_buffers();
            has_textures = bdls_arr->has_encoded_textures();
            if (has_buffers && !_buffer_frame_states.empty()) {
                if (pure_compute_read_bindless) {
                    for (auto &entry : _current_buffer_update_states) {
                        if (bdls_arr->contains_encoded_canonical_buffer(entry.first)) {
                            matched_buffers.emplace_back(entry.first, entry.second);
                        }
                    }
                    for (auto &entry : _non_pure_compute_read_buffers) {
                        if (entry.second->require_update) {
                            continue;
                        }
                        if (can_skip_readonly_buffer_record(
                                *entry.second, queue_type, vendor_id,
                                buf_stage, buf_access, device)) {
                            continue;
                        }
                        if (bdls_arr->contains_encoded_canonical_buffer(entry.first)) {
                            matched_buffers.emplace_back(entry.first, entry.second);
                        }
                    }
                } else {
                    for (auto &entry : _buffer_frame_states) {
                        if (can_skip_readonly_buffer_record(
                                entry.second, queue_type, vendor_id,
                                buf_stage, buf_access, device)) {
                            continue;
                        }
                        if (bdls_arr->contains_encoded_canonical_buffer(entry.first)) {
                            matched_buffers.emplace_back(entry.first, &entry.second);
                        }
                    }
                }
            }
            if (has_textures) {
                if (!_texture_frame_states.empty()) {
                    for (auto &entry : _texture_frame_states) {
                        if (bdls_arr->contains_encoded_canonical_texture(entry.first)) {
                            matched_tracked_textures.emplace_back(&entry.second);
                        }
                    }
                }
                const auto instance_id = bdls_arr->instance_id();
                const auto tex_version = bdls_arr->encoded_texture_version();
                const auto scan_epoch = NativeImageState::non_general_transition_epoch();
                auto cached = _verified_bindless_all_general.find(bdls_arr);
                const bool skip_non_general_scan =
                    static_cast<bool>(cached) &&
                    cached.value().instance_id == instance_id &&
                    cached.value().encoded_texture_version == tex_version &&
                    cached.value().non_general_epoch == scan_epoch;
                if (!skip_non_general_scan) {
                    bool any_encoded_non_general = false;
                    bdls_arr->traverse_encoded_textures([&](Texture const *tex) noexcept {
                        if (!tex->native_state()->all_mips_general()) {
                            any_encoded_non_general = true;
                            auto identity = detail::native_image_identity(tex->vk_image());
                            if (!_texture_frame_states.find(identity)) {
                                non_general_textures.emplace_back(tex);
                            }
                        }
                    });
                    if (!any_encoded_non_general) {
                        if (cached) {
                            cached.value() = VerifiedBindlessAllGeneral{
                                instance_id, tex_version, scan_epoch};
                        } else {
                            _verified_bindless_all_general.emplace(
                                bdls_arr,
                                VerifiedBindlessAllGeneral{
                                    instance_id, tex_version, scan_epoch});
                        }
                    } else if (cached) {
                        cached.value() = VerifiedBindlessAllGeneral{};
                    }
                }
            }
        }

        if (!has_buffers && !has_textures) {
            continue;
        }

        for (auto &[identity, state] : matched_buffers) {
            if (!state->require_update) {
                _current_buffer_update_states.emplace_back(identity, state);
                state->require_update = true;
            }
            auto result = detail::combine_texture_access_layout(
                {state->range.after_access, VK_IMAGE_LAYOUT_GENERAL},
                {buf_access, VK_IMAGE_LAYOUT_GENERAL});
            state->range.after_access = result.access;
            state->range.after_stage |= buf_stage;
        }

        for (auto *state : matched_tracked_textures) {
            auto identity = detail::native_image_identity(state->native_state->image);
            if (!state->require_update) {
                _current_texture_update_states.emplace_back(identity, state);
                state->require_update = true;
            }
            auto layout_policy = _layout_policy(state->native_state->simultaneous_access);
            auto resolved_layout = detail::resolve_texture_barrier_layout(
                layout_policy, tex_access, VK_IMAGE_LAYOUT_GENERAL,
                detail::TextureLayoutContract::GENERIC_USAGE);
            if (layout_policy.uses_unified_image_layouts &&
                resolved_layout == VK_IMAGE_LAYOUT_GENERAL) {
                _mark_unified_image_layouts_active();
            }
            for (uint level = 0u; level < state->native_state->mip_levels; ++level) {
                auto &tex_range = state->ranges[level];
                if (!tex_range.level_inited) {
                    tex_range.level_inited = true;
                    tex_range.before_layout = state->native_state->layout(level);
                    if (_bindless_memory_state.before_stage != VK_PIPELINE_STAGE_2_NONE) {
                        tex_range.before_stage = _bindless_memory_state.before_stage;
                        tex_range.before_access = _bindless_memory_state.before_access;
                    }
                }
                tex_range.level_require_update = true;
                tex_range.after_stage |= tex_stage;
                auto result = detail::combine_texture_access_layout(
                    {tex_range.after_access, tex_range.after_layout},
                    {tex_access, resolved_layout});
                tex_range.after_access = result.access;
                tex_range.after_layout = result.layout;
            }
        }

        for (auto const *tex : non_general_textures) {
            for (auto level : vstd::range(tex->mip())) {
                _record(
                    TexView(tex, level),
                    tex_stage, tex_access, VK_IMAGE_LAYOUT_GENERAL,
                    detail::TextureLayoutContract::GENERIC_USAGE);
            }
        }

        if (has_buffers && detail::has_write_access(buf_access)) {
            ++_readonly_cache_epoch;
        }
        _bindless_memory_state.active_in_frame = true;
        _bindless_memory_state.require_update = true;
        if (has_buffers) {
            _bindless_memory_state.after_stage |= buf_stage;
            _bindless_memory_state.after_access |= buf_access;
        }
        if (has_textures) {
            _bindless_memory_state.after_stage |= tex_stage;
            _bindless_memory_state.after_access |= tex_access;
        }
    }
}

void ResourceBarrier::process_bindless(
    BindlessArray const *bdls_arr,
    VkPipelineStageFlagBits2 dst_stage,
    VkAccessFlagBits2 dst_access,
    VkImageLayout texture_layout) {
    // A custom command supplies the native Vulkan access contract directly;
    // apply that exact contract to every member visible through the encoded
    // descriptor snapshot at this command boundary.
    _process_bindless_members(
        bdls_arr,
        dst_stage, dst_access,
        dst_stage, dst_access,
        texture_layout,
        detail::TextureLayoutContract::EXPLICIT_NATIVE,
        BindlessStateOperation::RECORD);
}

void ResourceBarrier::record_bindless(
    BindlessArray const *bdls_arr,
    VkPipelineStageFlagBits2 dst_stage,
    VkAccessFlagBits2 dst_access,
    VkImageLayout texture_layout) {
    _apply_bindless_state(
        bdls_arr, dst_stage, dst_access, texture_layout,
        BindlessStateOperation::RECORD);
}

void ResourceBarrier::set_bindless_before_state(
    BindlessArray const *bdls_arr,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access,
    VkImageLayout texture_layout) {
    _apply_bindless_state(
        bdls_arr, stage, access, texture_layout,
        BindlessStateOperation::SET_BEFORE);
}

void ResourceBarrier::set_bindless_restore_state(
    BindlessArray const *bdls_arr,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access,
    VkImageLayout texture_layout) {
    _apply_bindless_state(
        bdls_arr, stage, access, texture_layout,
        BindlessStateOperation::SET_RESTORE);
}

void ResourceBarrier::clear_restore_states() noexcept {
    _saved_buffer_restore_states.clear();
    _saved_texture_restore_states.clear();
}

void ResourceBarrier::set_restore_state(
    ResourceView const &res,
    VkPipelineStageFlagBits2 stage,
    VkAccessFlagBits2 access,
    VkImageLayout layout) {
    auto state = RestoreStates{
        .after_stage = stage,
        .after_access = access,
        .after_layout = layout};
    if (res.is_type_of<BufferView>()) {
        auto buffer = res.get<0>().buffer->vk_buffer();
        auto identity = detail::native_buffer_identity(buffer);
        if (_saved_buffer_restore_states.empty()) {
            ++_readonly_cache_epoch;
        }
        if (auto iter = _saved_buffer_restore_states.find(identity)) {
            iter.value().after_stage |= stage;
            iter.value().after_access |= access;
        } else {
            _saved_buffer_restore_states.emplace(identity, state);
        }
    } else {
        auto &tex_view = res.get<1>();
        auto &texture_state = _texture_state(tex_view.tex);
        LUISA_ASSERT(tex_view.level < texture_state.native_state->mip_levels,
                     "Vulkan texture restore mip {} is outside [0, {}).",
                     tex_view.level,
                     texture_state.native_state->mip_levels);
        auto identity = detail::native_image_identity(
            texture_state.native_state->image);
        auto &restore_state = _saved_texture_restore_states.emplace(
                                                               identity, texture_state.native_state->mip_levels)
                                  .value();
        LUISA_ASSERT(
            restore_state.ranges.size() ==
            texture_state.native_state->mip_levels);
        auto &range = restore_state.ranges[tex_view.level];
        if (range.valid) {
            LUISA_ASSERT(
                range.state.after_layout == layout,
                "Vulkan after-states for aliases of image 0x{:016x}, mip {} "
                "declare conflicting layouts ({} and {}).",
                identity, tex_view.level,
                static_cast<int32_t>(range.state.after_layout),
                static_cast<int32_t>(layout));
            range.state.after_stage |= stage;
            range.state.after_access |= access;
        } else {
            range = TextureRestoreRange{
                .valid = true,
                .state = state};
        }
    }
}

void ResourceBarrier::update_states(VkCommandBuffer cmd_buffer) {
    _memory_barriers.clear();
    _buffer_barriers.clear();
    _tex_barriers.clear();
    _flush_layer_bindless_accesses();
    _resolve_texture_descriptor_layouts();
    for (auto &i : _current_buffer_update_states) {
        _update_state(i.first, *i.second);
    }
    _current_buffer_update_states.clear();
    for (auto &i : _current_texture_update_states) {
        _update_state(*i.second);
    }
    _current_texture_update_states.clear();
    _current_texture_descriptor_views.clear();
    // Every mip state has been written back by now and the descriptor layouts
    // were resolved before the per-resource pass, so the recorded per-mip image
    // structs can be folded into contiguous subresource ranges. This only shrinks
    // the struct list; the tracker state of each mip was already updated
    // independently above.
    _coalesce_tex_barriers();
    if (_bindless_memory_state.require_update) {
        _bindless_memory_state.require_update = false;
        auto after_stage = _bindless_memory_state.after_stage;
        auto after_access = _bindless_memory_state.after_access;
        _bindless_memory_state.after_stage = VK_PIPELINE_STAGE_2_NONE;
        _bindless_memory_state.after_access = VK_ACCESS_2_NONE;
        if (_bindless_memory_state.before_stage != VK_PIPELINE_STAGE_2_NONE) {
            auto needs_barrier =
                detail::has_write_access(
                    _bindless_memory_state.before_access | after_access);
            if (needs_barrier) {
                auto &barrier = _memory_barriers.emplace_back();
                barrier.srcStageMask = _bindless_memory_state.before_stage;
                barrier.dstStageMask = after_stage;
                barrier.srcAccessMask = _bindless_memory_state.before_access;
                barrier.dstAccessMask = after_access;
                barrier_filter(barrier);
                _bindless_memory_state.before_stage = barrier.dstStageMask;
                _bindless_memory_state.before_access = barrier.dstAccessMask;
            } else {
                auto dst = detail::normalize_queue_scope(
                    queue_type, after_stage, after_access, disabled_graphics_stages(device));
                _bindless_memory_state.before_stage |= dst.stages;
                _bindless_memory_state.before_access |= dst.access;
            }
        } else {
            auto dst = detail::normalize_queue_scope(
                queue_type, after_stage, after_access, disabled_graphics_stages(device));
            _bindless_memory_state.before_stage = dst.stages;
            _bindless_memory_state.before_access = dst.access;
        }
    }
    // A dependency with zero barriers orders nothing, so skip the driver call
    // entirely; the DirectX enhanced-barrier tracker already skips this case.
    // Layers that record no state changes no longer cost a pipeline barrier.
    if (_memory_barriers.empty() && _buffer_barriers.empty() && _tex_barriers.empty()) {
        return;
    }
    VkDependencyInfo info{
        VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    if (!_memory_barriers.empty()) {
        info.memoryBarrierCount = static_cast<uint32_t>(_memory_barriers.size());
        info.pMemoryBarriers = _memory_barriers.data();
    }
    if (!_tex_barriers.empty()) {
        info.imageMemoryBarrierCount = _tex_barriers.size();
        info.pImageMemoryBarriers = _tex_barriers.data();
    }
    if (!_buffer_barriers.empty()) {
        // `_update_state(BufferStates &)` already normalized and decided on the
        // masks of every struct it kept, so this pass is idempotent; it stays as
        // the single funnel that guarantees no unfiltered buffer barrier reaches
        // Vulkan.
        for (auto &i : _buffer_barriers) {
            barrier_filter(i);
        }
        info.bufferMemoryBarrierCount = _buffer_barriers.size();
        info.pBufferMemoryBarriers = _buffer_barriers.data();
    }
    detail::cmd_pipeline_barrier(cmd_buffer, device, &info);
}

void ResourceBarrier::restore_states(VkCommandBuffer cmd_buffer) {
    // Counter-only (plan P0.2, phase-3 gate §5.1): one call per submitted batch,
    // its host duration, the structs it records and the tracker entries it
    // drops. Nothing below reads a counter, so the barrier semantics of this
    // function are exactly the pre-instrumentation ones.
    submit_profile::record_restore_call();
    auto const profile_begin = submit_profile::timing_begin();
    auto tracked_buffers = size_t{0u};
    auto tracked_texture_mips = size_t{0u};
    if (profile_begin != 0) {
        tracked_buffers = _buffer_frame_states.size();
        for (auto const &entry : _texture_frame_states) {
            tracked_texture_mips += entry.second.ranges.size();
        }
    }
    bool const all_updates_flushed = _current_buffer_update_states.empty();
    _current_buffer_update_states.clear();
    _current_texture_update_states.clear();
    _current_texture_descriptor_views.clear();
    _layer_bindless_accesses.clear();
    _memory_barriers.clear();
    _buffer_barriers.clear();
    _tex_barriers.clear();
    // Phase 3B (opt D): the restore of the *ordinary* tracked buffers is coalesced
    // into one whole-memory barrier instead of one whole-buffer
    // VkBufferMemoryBarrier2 per buffer. A decode batch tracks ~300 buffers, and the
    // individual structs all carried the same stage masks
    // (ALL_COMMANDS -> ALL_COMMANDS) and the same destination scope
    // (MEMORY_READ|MEMORY_WRITE), so a VkMemoryBarrier2 with the union of their
    // source access masks publishes exactly the same thing for every one of them and
    // is strictly broader for memory it does not name - which nothing can observe,
    // because the tracker drops every entry at the end of this function.
    //
    // The source access mask is only forwarded when at least one tracked buffer was
    // actually written in this submission (`has_write_access`): with no write there is
    // no data to flush, and an execution-only barrier (srcAccess = dstAccess = NONE
    // with ALL_COMMANDS on both sides) already orders the next submission after every
    // command of this one, which is what makes a later write of these buffers (WAR)
    // and a later read of something they read safe.
    //
    // A buffer with an explicit `_saved_buffer_restore_states` entry keeps its own
    // exact struct: that destination scope is a narrower contract published by
    // `VulkanDeviceConfigExt`, and coalescing it would widen it.
    //
    // The struct itself is emitted only once the bindless memory state is known as
    // well (see `detail::plan_restore_memory_barrier` below), so a batch that
    // touches both an ordinary tracked buffer and a bindless array still records
    // exactly one VkMemoryBarrier2.
    VkAccessFlags2 coalesced_src_access = VK_ACCESS_2_NONE;
    auto coalesced_buffers = size_t{0u};
    if (_saved_buffer_restore_states.empty() && all_updates_flushed) {
        coalesced_buffers = _buffer_frame_states.size();
        if (_buffer_frame_states.size() > _non_pure_compute_read_buffers.size()) {
            coalesced_src_access |= VK_ACCESS_2_SHADER_READ_BIT;
        }
        for (auto const &entry : _non_pure_compute_read_buffers) {
            coalesced_src_access |= entry.second->range.before_access;
        }
    } else {
        for (auto &entry : _buffer_frame_states) {
            auto identity = entry.first;
            auto &state = entry.second;
            if (auto iter = _saved_buffer_restore_states.find(identity)) {
                auto &saved = iter.value();
                auto &barrier = _buffer_barriers.emplace_back();
                barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                barrier.dstStageMask = saved.after_stage;
                barrier.srcAccessMask = state.range.before_access;
                barrier.dstAccessMask = saved.after_access;
                barrier.buffer = state.buffer;
                barrier.offset = 0;
                barrier.size = std::numeric_limits<uint64_t>::max();
                continue;
            }
            coalesced_src_access |= state.range.before_access;
            ++coalesced_buffers;
        }
    }
    // The coalesced struct is emitted only after the texture loop: the bindless
    // memory state is both a second source of that struct and an input of this
    // loop, so emitting one struct per source would record two.
    for (auto &entry : _texture_frame_states) {
        auto identity = entry.first;
        auto &state = entry.second;
        // The restore target is the backend's canonical image state, which is
        // VK_IMAGE_LAYOUT_GENERAL. With VK_KHR_unified_image_layouts enabled,
        // every backend-owned mip already lives there, so this barrier is a pure
        // availability/visibility barrier with oldLayout == newLayout; without
        // the extension the next `record` re-selects a usage-specific layout and
        // pays one transition per direction.
        auto init_layout = VK_IMAGE_LAYOUT_GENERAL;
        auto restore_iter = _saved_texture_restore_states.find(identity);
        for (auto idx : vstd::range((int64_t)state.ranges.size())) {
            auto &range = state.ranges[idx];
            if (!range.level_inited) {
                if (!restore_iter || !restore_iter.value().ranges[idx].valid ||
                    !_bindless_memory_state.active_in_frame) {
                    continue;
                }
                range.before_layout = state.native_state->layout(static_cast<uint>(idx));
                range.before_access = _bindless_memory_state.before_access;
            }
            auto &barrier = _tex_barriers.emplace_back();
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.srcAccessMask = range.before_access;
            barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            barrier.oldLayout = range.before_layout;
            barrier.newLayout = init_layout;
            barrier.image = state.native_state->image;
            barrier.subresourceRange = VkImageSubresourceRange{
                .aspectMask = Texture::get_aspect_from_format(
                    state.native_state->format),
                .baseMipLevel = (uint)idx,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1};
            if (restore_iter) {
                auto &saved = restore_iter.value().ranges[idx];
                if (saved.valid) {
                    barrier.dstStageMask = saved.state.after_stage;
                    barrier.newLayout = saved.state.after_layout;
                    barrier.dstAccessMask = saved.state.after_access;
                }
            }
            barrier_filter(barrier);
            state.native_state->set_layout(
                static_cast<uint>(idx), barrier.newLayout);
        }
    }
    // One struct for both sources: the coalesced tracked buffers and the bindless
    // memory state share their stage pair and their destination scope, so the
    // union of their source scopes publishes exactly what two structs did.
    auto restore_memory_plan = detail::plan_restore_memory_barrier(
        coalesced_buffers != 0u, coalesced_src_access,
        _bindless_memory_state.active_in_frame,
        _bindless_memory_state.before_access);
    if (restore_memory_plan.emit) {
        auto &barrier = _memory_barriers.emplace_back();
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.srcAccessMask = restore_memory_plan.src_access;
        barrier.dstAccessMask = restore_memory_plan.dst_access;
        barrier_filter(barrier);
    }
    if (coalesced_buffers != 0u) {
        submit_profile::record_restore_coalesced_buffers(coalesced_buffers);
    }
    if (_bindless_memory_state.active_in_frame) {
        _bindless_memory_state = {};
    }
    if (!_memory_barriers.empty() || !_buffer_barriers.empty() || !_tex_barriers.empty()) {
        VkDependencyInfo info{
            VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        if (!_memory_barriers.empty()) {
            info.memoryBarrierCount = static_cast<uint32_t>(_memory_barriers.size());
            info.pMemoryBarriers = _memory_barriers.data();
        }
        if (!_tex_barriers.empty()) {
            info.imageMemoryBarrierCount = _tex_barriers.size();
            info.pImageMemoryBarriers = _tex_barriers.data();
        }
        if (!_buffer_barriers.empty()) {
            for (auto &i : _buffer_barriers) {
                barrier_filter(i);
            }
            info.bufferMemoryBarrierCount = _buffer_barriers.size();
            info.pBufferMemoryBarriers = _buffer_barriers.data();
        }
        detail::cmd_pipeline_barrier(cmd_buffer, device, &info);
    }
    _buffer_frame_states.clear();
    _non_pure_compute_read_buffers.clear();
    _texture_frame_states.clear();
    _verified_readonly_shader_epoch.clear();
    ++_readonly_cache_epoch;
    clear_restore_states();
    submit_profile::record_restore_barriers(
        _memory_barriers.size(), _buffer_barriers.size(),
        _tex_barriers.size());
    submit_profile::record_restore_state(tracked_buffers, tracked_texture_mips);
    submit_profile::timing_end_restore(profile_begin);
}
static VkPipelineStageFlags2 disabled_graphics_stages(const Device *device) noexcept {
    if (!device) return 0u;
    auto &features = device->enabled_features();
    return (features.geometryShader ? 0u : VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT) |
           (features.tessellationShader ? 0u : VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT);
}
void ResourceBarrier::barrier_filter(VkMemoryBarrier2 &barrier) const {
    auto src = detail::normalize_queue_scope(
        queue_type, barrier.srcStageMask, barrier.srcAccessMask, disabled_graphics_stages(device));
    auto dst = detail::normalize_queue_scope(
        queue_type, barrier.dstStageMask, barrier.dstAccessMask, disabled_graphics_stages(device));
    barrier.srcStageMask = src.stages;
    barrier.srcAccessMask = src.access;
    barrier.dstStageMask = dst.stages;
    barrier.dstAccessMask = dst.access;
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.pNext = nullptr;
}
void ResourceBarrier::barrier_filter(VkBufferMemoryBarrier2 &barrier) const {
    auto src = detail::normalize_queue_scope(
        queue_type, barrier.srcStageMask, barrier.srcAccessMask, disabled_graphics_stages(device));
    auto dst = detail::normalize_queue_scope(
        queue_type, barrier.dstStageMask, barrier.dstAccessMask, disabled_graphics_stages(device));
    barrier.srcStageMask = src.stages;
    barrier.srcAccessMask = src.access;
    barrier.dstStageMask = dst.stages;
    barrier.dstAccessMask = dst.access;
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.pNext = nullptr;
}
void ResourceBarrier::barrier_filter(VkImageMemoryBarrier2 &barrier) const {
    auto src = detail::normalize_queue_scope(
        queue_type, barrier.srcStageMask, barrier.srcAccessMask, disabled_graphics_stages(device));
    auto dst = detail::normalize_queue_scope(
        queue_type, barrier.dstStageMask, barrier.dstAccessMask, disabled_graphics_stages(device));
    barrier.srcStageMask = src.stages;
    barrier.srcAccessMask = src.access;
    barrier.dstStageMask = dst.stages;
    barrier.dstAccessMask = dst.access;
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    // The tracker never records a queue family ownership transfer: backend-owned
    // images are created in VK_SHARING_MODE_CONCURRENT over the participating
    // families (see queue_family_contract.h), so both indices stay IGNORED.
    // VK_KHR_maintenance8's "src/dst sync scopes work for ownership transfers"
    // and VK_KHR_maintenance9's "ownership transfers are optional for buffers,
    // linear images and listed optimal images" therefore remove API friction
    // that does not exist in this tracker; reaping it would mean switching
    // resource creation to VK_SHARING_MODE_EXCLUSIVE using
    // VkQueueFamilyOwnershipTransferPropertiesKHR, which lives in texture.cpp /
    // buffer.cpp / device.cpp. The extension stays enabled but is never reported
    // as active from here.
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    // VK_KHR_maintenance8 adds VkMemoryBarrierAccessFlags3KHR for access bits
    // beyond VkAccessFlagBits2. The tracker only sets VkAccessFlagBits2 bits, so
    // it keeps the chain empty on both paths.
    barrier.pNext = nullptr;
}

}// namespace lc::vk
