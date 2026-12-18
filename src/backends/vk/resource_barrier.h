#pragma once
#include <volk.h>
#include "buffer.h"
#include "resource_barrier_contract.h"
#include "texture.h"
#include <luisa/vstl/common.h>
namespace lc::vk {
class BindlessArray;
class Buffer;
class Device;
class ResourceBarrier {
public:
    struct BufferRange {
        VkPipelineStageFlagBits2 before_stage{0};
        VkPipelineStageFlagBits2 after_stage{0};
        VkAccessFlagBits2 before_access{0};
        VkAccessFlagBits2 after_access{0};
    };
    struct TextureRange {
        bool level_inited{false};
        bool before_state_supplied{false};
        bool level_require_update{false};
        VkPipelineStageFlagBits2 before_stage{0};
        VkPipelineStageFlagBits2 after_stage{0};
        VkAccessFlagBits2 before_access{0};
        VkAccessFlagBits2 after_access{0};
        VkImageLayout before_layout{VK_IMAGE_LAYOUT_GENERAL};
        VkImageLayout after_layout{VK_IMAGE_LAYOUT_GENERAL};
    };
    struct BufferStates {
        VkBuffer buffer;
        BufferRange range;
        bool before_state_supplied{false};
        bool require_update{false};
        bool referenced_by_readonly_cache{false};
        bool in_non_pure_compute_read_list{false};
        explicit BufferStates(VkBuffer buffer) noexcept
            : buffer{buffer} {}
    };
    struct TextureStates {
        luisa::shared_ptr<NativeImageState> native_state;
        vstd::vector<TextureRange> ranges;
        bool require_update{false};
        explicit TextureStates(Texture const *texture)
            : native_state{texture->native_state()},
              ranges(native_state->mip_levels) {}
    };
    struct TextureDescriptorView {
        detail::NativeImageIdentity identity;
        TextureStates *state;
        uint32_t base_level;
        uint32_t level_count;
    };
    using ResourceView = vstd::variant<
        BufferView,
        TexView>;
private:
    enum class BindlessStateOperation : uint8_t {
        RECORD,
        SET_BEFORE,
        SET_RESTORE,
    };
    struct BindlessMemoryState {
        bool active_in_frame{false};
        bool require_update{false};
        VkPipelineStageFlagBits2 before_stage{VK_PIPELINE_STAGE_2_NONE};
        VkPipelineStageFlagBits2 after_stage{VK_PIPELINE_STAGE_2_NONE};
        VkAccessFlagBits2 before_access{VK_ACCESS_2_NONE};
        VkAccessFlagBits2 after_access{VK_ACCESS_2_NONE};
    };
    struct LayerBindlessAccess {
        BindlessArray const *bdls_arr{nullptr};
        VkPipelineStageFlagBits2 buffer_stage{VK_PIPELINE_STAGE_2_NONE};
        VkAccessFlagBits2 buffer_access{VK_ACCESS_2_NONE};
        VkPipelineStageFlagBits2 texture_stage{VK_PIPELINE_STAGE_2_NONE};
        VkAccessFlagBits2 texture_access{VK_ACCESS_2_NONE};
    };
    struct VerifiedBindlessAllGeneral {
        uint64_t instance_id{0u};
        uint64_t encoded_texture_version{0u};
        uint64_t non_general_epoch{0u};
    };
    vstd::HashMap<detail::NativeBufferIdentity, BufferStates> _buffer_frame_states;
    vstd::vector<std::pair<detail::NativeBufferIdentity, BufferStates *>> _current_buffer_update_states;
    vstd::vector<std::pair<detail::NativeBufferIdentity, BufferStates *>> _non_pure_compute_read_buffers;
    vstd::HashMap<detail::NativeImageIdentity, TextureStates> _texture_frame_states;
    vstd::vector<std::pair<detail::NativeImageIdentity, TextureStates *>> _current_texture_update_states;
    vstd::vector<TextureDescriptorView> _current_texture_descriptor_views;
    BindlessMemoryState _bindless_memory_state;
    vstd::fixed_vector<LayerBindlessAccess, 4> _layer_bindless_accesses;
    vstd::HashMap<BindlessArray const *, VerifiedBindlessAllGeneral> _verified_bindless_all_general;
    vstd::vector<VkMemoryBarrier2> _memory_barriers;
    vstd::vector<VkImageMemoryBarrier2> _tex_barriers;
    vstd::vector<VkBufferMemoryBarrier2> _buffer_barriers;
    TextureStates &_texture_state(Texture const *texture);
    void _mark_non_pure_compute_read(
        detail::NativeBufferIdentity identity, BufferStates &state);
    BufferStates *_record_buffer(
        BufferView const &buffer_view,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access);
    void _update_state(detail::NativeBufferIdentity identity, BufferStates &states);
    void _update_state(TextureStates &states);
    void _resolve_texture_descriptor_layouts();
    void _flush_layer_bindless_accesses();
    // Folds the per-mip VkImageMemoryBarrier2 structs recorded by
    // `_update_state(TextureStates &)` into one struct per contiguous mip run.
    // Called from `update_states` only, after every mip state has been written
    // back and after the descriptor layouts were resolved; `restore_states`
    // keeps recording one struct per mip.
    void _coalesce_tex_barriers() noexcept;
    // VK_KHR_unified_image_layouts is negotiated on the owning Device, which
    // the tracker only holds as a read-only pointer. Both helpers fall back to
    // the pre-existing per-usage layout choice when the extension is
    // unsupported, switched off through VulkanDeviceConfigExt, or the logical
    // device is imported.
    [[nodiscard]] bool _unified_image_layouts_enabled() const noexcept;
    [[nodiscard]] detail::ImageLayoutPolicy _layout_policy(
        bool simultaneous_access) const noexcept;
    void _mark_unified_image_layouts_active() noexcept;
    void _apply_state(
        ResourceView const &view,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access,
        VkImageLayout layout,
        detail::TextureLayoutContract layout_contract,
        BindlessStateOperation operation);
    void _record(
        ResourceView const &res,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access,
        VkImageLayout layout,
        detail::TextureLayoutContract layout_contract);
    void _process_bindless_members(
        BindlessArray const *bdls_arr,
        VkPipelineStageFlagBits2 buffer_stage,
        VkAccessFlagBits2 buffer_access,
        VkPipelineStageFlagBits2 texture_stage,
        VkAccessFlagBits2 texture_access,
        VkImageLayout texture_layout,
        detail::TextureLayoutContract layout_contract,
        BindlessStateOperation operation);
    void _apply_bindless_state(
        BindlessArray const *bdls_arr,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access,
        VkImageLayout texture_layout,
        BindlessStateOperation operation);
public:
    enum class Usage : uint {
        kComputeRead,
        kComputeAccelRead,
        kComputeUAV,
        kCopySource,
        kCopyDest,
        kBuildAccel,
        kCopyAccelSrc,
        kCopyAccelDst,
        kDepthRead,
        kDepthWrite,
        kDepthClear,
        kRenderTargetClear,
        kIndirectArgs,
        kVertexRead,
        kIndexRead,
        kRenderTarget,
        kAccelInstanceBuffer,
        kRasterRead,
        kRasterAccelRead,
        kRasterUAV,
    };
    using QueueType = detail::QueueType;
    QueueType queue_type{QueueType::GRAPHICS};
    // Set by the owning Stream; used to dispatch between sync2 and legacy
    // pipeline barriers.
    Device const *device{nullptr};
    struct RestoreStates {
        VkPipelineStageFlagBits2 after_stage{0};
        VkAccessFlagBits2 after_access{0};
        VkImageLayout after_layout{VK_IMAGE_LAYOUT_GENERAL};
    };
    struct TextureRestoreRange {
        bool valid{false};
        RestoreStates state;
    };
    struct TextureRestoreStates {
        vstd::vector<TextureRestoreRange> ranges;
        explicit TextureRestoreStates(size_t mip_levels)
            : ranges(mip_levels) {}
    };
private:
    vstd::HashMap<detail::NativeBufferIdentity, RestoreStates> _saved_buffer_restore_states;
    vstd::HashMap<detail::NativeImageIdentity, TextureRestoreStates> _saved_texture_restore_states;
    uint64_t _readonly_cache_epoch{1u};
    vstd::HashMap<uint64_t, uint64_t> _verified_readonly_shader_epoch;
    bool _unified_image_layouts_active{false};
public:
    ResourceBarrier();
    ~ResourceBarrier();
    void record(
        ResourceView const &res,
        Usage usage);
    void record_attachment(TexView view, VkPipelineStageFlags2 stages, VkAccessFlags2 access, VkImageLayout layout) {
        _record(view, stages, access, layout, detail::TextureLayoutContract::GENERIC_USAGE);
    }
    void record_readonly_buffers_cached(
        uint64_t cache_key,
        vstd::span<BufferView const> buffers,
        Usage read_usage);
    // A mipmapped sampled descriptor spans every mip at and after base_level, whereas a
    // storage descriptor names only base_level. Record both access roles and
    // retain the sampled view's single-layout constraint until update_states.
    void record_texture_descriptor(
        Texture const *texture, uint32_t base_level,
        bool sampled, bool storage,
        Usage sampled_usage, Usage storage_usage, bool base_only = false);
    void set_res(
        ResourceView const &res,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access,
        VkImageLayout layout);
    void clear_restore_states() noexcept;
    void set_restore_state(
        ResourceView const &res,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access,
        VkImageLayout layout);
    void record(
        ResourceView const &res,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access,
        VkImageLayout layout);
    void remove_resource(Resource const *res) noexcept;
    void update_states(
        VkCommandBuffer cmd_buffer);
    void restore_states(VkCommandBuffer cmd_buffer);
    void barrier_filter(VkMemoryBarrier2 &barrier) const;
    void barrier_filter(VkBufferMemoryBarrier2 &barrier) const;
    void barrier_filter(VkImageMemoryBarrier2 &barrier) const;
    VkImageLayout get_layout(Resource const *res, uint level);
    VkImageLayout get_texture_descriptor_layout(
        Texture const *texture, uint32_t base_level,
        uint32_t level_count);
    // True once this tracker resolved at least one backend-owned texture access
    // through the VK_KHR_unified_image_layouts "GENERAL is free" policy. The
    // same fact is published on the Device through
    // `mark_optional_extension_active`.
    [[nodiscard]] bool unified_image_layouts_in_use() const noexcept {
        return _unified_image_layouts_active;
    }
    // Shader preprocessing records the descriptor-index/metadata buffers
    // separately because their native scopes differ from member resources.
    // These overloads therefore expand only the encoded members.
    void process_bindless(
        BindlessArray const *bdls_arr,
        Usage buffer_dst_usage,
        Usage texture_dst_usage);
    void process_bindless(
        BindlessArray const *bdls_arr,
        VkPipelineStageFlagBits2 dst_stage,
        VkAccessFlagBits2 dst_access,
        VkImageLayout texture_layout);
    // Aggregate native contracts include the descriptor-index buffer and all
    // resources in the exact encoded snapshot; texture state is per mip.
    void record_bindless(
        BindlessArray const *bdls_arr,
        VkPipelineStageFlagBits2 dst_stage,
        VkAccessFlagBits2 dst_access,
        VkImageLayout texture_layout);
    void set_bindless_before_state(
        BindlessArray const *bdls_arr,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access,
        VkImageLayout texture_layout);
    void set_bindless_restore_state(
        BindlessArray const *bdls_arr,
        VkPipelineStageFlagBits2 stage,
        VkAccessFlagBits2 access,
        VkImageLayout texture_layout);
};
}// namespace lc::vk
