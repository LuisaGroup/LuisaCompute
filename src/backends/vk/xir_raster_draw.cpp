#include "xir_raster_draw.h"
#include "device.h"
#include "bindless_array.h"
#include "stream.h"
#include "raster_shader.h"
#include "raster_pipeline.h"
#include "log.h"
#include "../common/shader_abi/raster_draw.h"
#include "../common/shader_print_formatter.h"

namespace lc::vk {

static bool overlaps_attachment(const Argument &arg, uint64_t handle) noexcept {
    auto image = reinterpret_cast<const Texture *>(handle)->vk_image();
    if (arg.tag == Argument::Tag::TEXTURE) {
        return reinterpret_cast<const Texture *>(arg.texture.handle)->vk_image() == image;
    }
    auto array = reinterpret_cast<const BindlessArray *>(arg.bindless_array.handle);
    std::lock_guard lock{array->mtx};
    return array->contains_encoded_canonical_texture(detail::native_image_identity(image));
}

void XIRRasterDraw::preprocess(CommandBuffer &cmd, const RasterShader &shader,
                               const DrawRasterSceneCommand &draw) noexcept {
    auto &layout = shader.abi().layout;
    auto &device = *cmd.device();
    auto &barrier = *cmd.resource_barrier;
    raster::Attachments attachments{};
    auto targets = draw.rtv_texs();
    for (auto i = 0u; i < targets.size(); ++i) {
        auto target = targets[i];
        auto tex = reinterpret_cast<const Texture *>(target.handle);
        LUISA_ASSERT(tex->allows_raster_target() && tex->dimension() == 2u &&
                         tex->get_aspect() == VK_IMAGE_ASPECT_COLOR_BIT && target.level < tex->mip(),
                     "Invalid Vulkan raster color attachment or mip level.");
        raster::Attachments::validate_color(layout, i, tex->format());
        for (auto j = 0u; j < i; ++j) {
            LUISA_ASSERT(targets[j].level != target.level || reinterpret_cast<const Texture *>(targets[j].handle)->vk_image() != tex->vk_image(), "Duplicate raster color subresource.");
        }
        auto size = tex->mip_extent(target.level);
        attachments.add(size.x, size.y);
        barrier.record_attachment(TexView{tex, target.level}, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    }
    if (auto target = draw.dsv_tex(); target.handle != invalid_resource_handle) {
        auto tex = reinterpret_cast<const Texture *>(target.handle);
        LUISA_ASSERT(tex->depth_format() != DepthFormat::None && target.level == 0u,
                     "Invalid Vulkan raster depth attachment.");
        attachments.add(tex->size().x, tex->size().y);
        attachments.depth = tex->depth_format();
        auto read_only = raster::read_only_depth(draw.raster_state());
        auto access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        // STORE may write even with depth/stencil writes disabled.
        if (read_only && !device.store_op_none_enabled()) {
            LUISA_ASSERT(!raster::reads_attachment(draw, shader.captured(), target, overlaps_attachment),
                         "Sampling a read-only depth attachment requires VK_ATTACHMENT_STORE_OP_NONE.");
            read_only = false;
        }
        if (!read_only) { access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT; }
        barrier.record_attachment(TexView{tex, 0u},
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                       access, read_only ? kReadOnlyDepthLayout : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    }
    attachments.validate(layout, draw);
    auto &limits = device.properties().limits;
    auto vp = draw.viewport();
    LUISA_ASSERT(attachments.width <= limits.maxFramebufferWidth && attachments.height <= limits.maxFramebufferHeight &&
                     vp.size.x <= limits.maxViewportDimensions[0] && vp.size.y <= limits.maxViewportDimensions[1] &&
                     vp.start.x + vp.size.x <= INT32_MAX && vp.start.y + vp.size.y <= INT32_MAX &&
                     static_cast<float>(vp.start.x) >= limits.viewportBoundsRange[0] &&
                     static_cast<float>(vp.start.y) >= limits.viewportBoundsRange[0] &&
                     static_cast<float>(vp.start.x + vp.size.x) <= limits.viewportBoundsRange[1] &&
                     static_cast<float>(vp.start.y + vp.size.y) <= limits.viewportBoundsRange[1],
                 "Vulkan raster framebuffer or viewport exceeds device limits.");
    LUISA_ASSERT(!draw.raster_state().conservative || device.conservative_raster_enabled(),
                 "Conservative rasterization is unavailable without VK_EXT_conservative_rasterization.");
    LUISA_ASSERT(draw.raster_state().topology != TopologyType::Triangle ||
                     draw.raster_state().fill_mode == FillMode::Solid || device.enabled_features().fillModeNonSolid,
                 "Vulkan wireframe requires fillModeNonSolid.");
    LUISA_ASSERT(draw.raster_state().depth_clip || device.enabled_features().depthClamp,
                 "Disabling Vulkan depth clipping requires depthClamp.");
    auto draw_layout = raster::draw_mesh_layout(layout.mesh, draw.mesh_format());
    for (auto &mesh : draw.scene()) {
        raster::validate_mesh(draw_layout, mesh, [](uint64_t handle) noexcept {
            return reinterpret_cast<const Buffer *>(handle)->byte_size();
        });
        for (auto &v : mesh.vertex_buffers()) {
            LUISA_ASSERT(v.stride() <= device.properties().limits.maxVertexInputBindingStride,
                         "Vulkan vertex stream stride exceeds maxVertexInputBindingStride.");
            barrier.record(BufferView{reinterpret_cast<const Buffer *>(v.handle()), v.offset(), v.size()},
                           ResourceBarrier::Usage::kVertexRead);
        }
        auto ib = raster::draw_range(mesh);
        if (ib.indexed() && ib.count) {
            barrier.record(BufferView{reinterpret_cast<const Buffer *>(ib.handle), ib.offset, ib.size_bytes()},
                           ResourceBarrier::Usage::kIndexRead);
        }
    }
}

void XIRRasterDraw::_prepare_framebuffer(CommandBuffer &cmd, const DrawRasterSceneCommand &draw,
                                         VkRenderPass pass) noexcept {
    auto colors = draw.rtv_texs();
    auto count = static_cast<uint32_t>(colors.size() + (draw.dsv_tex().handle != invalid_resource_handle));
    auto changed = count != _count;
    for (auto i = 0u; i < count; ++i) {
        auto target = i < colors.size() ? colors[i] : draw.dsv_tex();
        auto &cached = _attachments[i];
        if (i >= _count || cached.handle != target.handle || cached.level != target.level) {
            cached = target;
            changed = true;
        }
    }
    if (!changed) { return; }
    _count = count;
    auto &views = cmd.states()->img_views;
    auto base = views.size();
    auto device = cmd.device()->logic_device();
    for (auto i = 0u; i < count; ++i) {
        auto target = _attachments[i];
        auto tex = reinterpret_cast<const Texture *>(target.handle);
        if (i == 0u) {
            auto size = tex->mip_extent(target.level);
            _extent = {size.x, size.y};
        }
        VkImageViewCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = tex->vk_image(),
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = Texture::to_vk_format(tex->format()),
            .subresourceRange = {tex->get_aspect(), target.level, 1u, 0u, 1u}};
        VK_CHECK_RESULT(vkCreateImageView(device, &info, Device::alloc_callbacks(), &views.emplace_back()));
    }
    VkFramebufferCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = pass,
        .attachmentCount = static_cast<uint32_t>(views.size() - base),
        .pAttachments = views.data() + base,
        .width = _extent.width,
        .height = _extent.height,
        .layers = 1u};
    VK_CHECK_RESULT(vkCreateFramebuffer(device, &info, Device::alloc_callbacks(), &_framebuffer));
    cmd.states()->dispose_pool.emplace_back(_framebuffer, [](Stream *stream, CommandBufferState *, void *ptr) {
        vkDestroyFramebuffer(stream->device()->logic_device(), static_cast<VkFramebuffer>(ptr), Device::alloc_callbacks());
    });
}

void XIRRasterDraw::encode(CommandBuffer &cmd, RasterShader &shader,
                           const DrawRasterSceneCommand &draw) noexcept {
    auto buffer = cmd.cmdbuffer();
    auto markers = cmd.device()->profile_markers_enabled();
    auto label_open = false;
    auto &state = draw.raster_state();
    auto draw_layout = raster::draw_mesh_layout(shader.abi().layout.mesh, draw.mesh_format());
    auto stream_count = draw_layout.stream_count;
    auto layout = shader.pipeline_layout();
    bool first = true;
    auto vp = draw.viewport();
    for (auto &mesh : draw.scene()) {
        auto range = raster::draw_range(mesh);
        if (mesh.instance_count() == 0u || !range.count) { continue; }
        auto vertices = mesh.vertex_buffers();
        bool change_pipeline = first;
        bool bind_vertices = first;
        for (auto i = 0u; i < stream_count; ++i) {
            auto &v = vertices[i];
            auto handle = reinterpret_cast<const Buffer *>(v.handle())->vk_buffer();
            if (_buffers[i] != handle || _offsets[i] != v.offset()) {
                _buffers[i] = handle;
                _offsets[i] = v.offset();
                bind_vertices = true;
            }
            if (_strides[i] != v.stride()) {
                _strides[i] = static_cast<uint32_t>(v.stride());
                change_pipeline = true;
            }
        }
        if (change_pipeline) {
            auto pipe = shader.create_pipeline(draw.rtv_texs(), draw.dsv_tex(), draw.mesh_format(), state,
                                               {_strides.data(), stream_count},
                                               raster_general_layout_mask(*cmd.resource_barrier, draw.rtv_texs(), draw.dsv_tex()),
                                               &draw_layout);
            cmd.states()->retain_pipeline(pipe.pipeline_ref);
            cmd.states()->retain_pipeline(pipe.pass_ref);
            detail::cmd_bind_pipeline(cmd.states()->bind_state, buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                      pipe.pipeline, layout);
            if (first) {
                _prepare_framebuffer(cmd, draw, pipe.render_pass);
                VkRenderPassBeginInfo begin{
                    .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                    .renderPass = pipe.render_pass,
                    .framebuffer = _framebuffer,
                    .renderArea = {{0, 0}, _extent}};
                vkCmdBeginRenderPass(buffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
            }
        }
        if (markers && !label_open) {
            cmd.device()->begin_debug_label(buffer, "XIR raster draw");
            label_open = true;
        }
        if (first) {
            // Preserve RasterExt's Vulkan convention: NDC y = -1 is the top edge.
            VkViewport viewport{static_cast<float>(vp.start.x), static_cast<float>(vp.start.y),
                                static_cast<float>(vp.size.x), static_cast<float>(vp.size.y), 0.f, 1.f};
            VkRect2D scissor{{static_cast<int32_t>(vp.start.x), static_cast<int32_t>(vp.start.y)},
                             {vp.size.x, vp.size.y}};
            vkCmdSetViewport(buffer, 0u, 1u, &viewport);
            vkCmdSetScissor(buffer, 0u, 1u, &scissor);
        }
        if (first && state.stencil_state.enable_stencil) {
            vkCmdSetStencilReference(buffer, VK_STENCIL_FACE_FRONT_AND_BACK, state.stencil_state.reference);
        }
        if (bind_vertices && stream_count) {
            vkCmdBindVertexBuffers(buffer, 0u, stream_count, _buffers.data(), _offsets.data());
        }
        if (first || _object != mesh.object_id() || _base_instance != mesh.base_instance()) {
            _object = mesh.object_id();
            _base_instance = mesh.base_instance();
            auto constants = luisa::make_uint4(_object, _base_instance, 0u, 0u);
            vkCmdPushConstants(buffer, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0u, sizeof(constants), &constants);
        }
        first = false;
        if (range.indexed()) {
            auto handle = reinterpret_cast<const Buffer *>(range.handle)->vk_buffer();
            if (_indices != handle || _index_offset != range.offset) {
                _indices = handle;
                _index_offset = range.offset;
                vkCmdBindIndexBuffer(buffer, _indices, _index_offset, VK_INDEX_TYPE_UINT32);
            }
        }
        if (!range.indexed()) {
            vkCmdDraw(buffer, range.count, mesh.instance_count(), static_cast<uint32_t>(mesh.vertex_offset()), _base_instance);
        } else {
            vkCmdDrawIndexed(buffer, range.count, mesh.instance_count(), 0u, mesh.vertex_offset(), _base_instance);
        }
    }
    if (label_open) { cmd.device()->end_debug_label(buffer); }
    if (!first) {
        vkCmdEndRenderPass(buffer);
        _indices = VK_NULL_HANDLE;
        if (cmd.logger && !shader.printers().empty()) { _read_prints(cmd, shader); }
    }
}

void XIRRasterDraw::bind_printers(CommandBuffer &cmd, VkDescriptorSet set, uint32_t &index) noexcept {
    auto alignment = std::max<size_t>(16u, cmd.device()->properties().limits.minStorageBufferOffsetAlignment);
    auto chunk = cmd.scratch_buffer_alloc->allocate(alignment + raster::kPrintCapacity, alignment);
    auto storage = reinterpret_cast<const Buffer *>(chunk.handle);
    _counter = {storage, chunk.offset, sizeof(uint32_t)};
    _data = {storage, chunk.offset + alignment, raster::kPrintCapacity};
    auto &barrier = *cmd.resource_barrier;
    // vkCmdFillBuffer executes at CLEAR, not COPY, under synchronization2.
    barrier.record(_counter, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED);
    barrier.update_states(cmd.cmdbuffer());
    vkCmdFillBuffer(cmd.cmdbuffer(), storage->vk_buffer(), chunk.offset, sizeof(uint32_t), 0u);
    for (auto &view : {_counter, _data}) {
        auto info = cmd.temp_desc->allocate_memory<VkDescriptorBufferInfo>();
        *info = {storage->vk_buffer(), view.offset, view.size_bytes};
        cmd.write_desc_sets->emplace_back(VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = index++,
            .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = info});
        barrier.record(view, ResourceBarrier::Usage::kRasterUAV);
    }
    barrier.update_states(cmd.cmdbuffer());
}

void XIRRasterDraw::_read_prints(CommandBuffer &cmd, const RasterShader &shader) const noexcept {
    auto &barrier = *cmd.resource_barrier;
    auto bytes = _data.offset - _counter.offset + _data.size_bytes;
    barrier.record(BufferView{_counter.buffer, _counter.offset, bytes}, ResourceBarrier::Usage::kCopySource);
    barrier.update_states(cmd.cmdbuffer());
    auto dest = cmd.states()->readback_alloc.allocate(bytes, 16u);
    VkBufferCopy region{_counter.offset, dest.offset, bytes};
    vkCmdCopyBuffer(cmd.cmdbuffer(), _counter.buffer->vk_buffer(), dest.buffer->vk_buffer(), 1u, &region);
    auto formats = shader.printers();
    luisa::vector<std::pair<luisa::string, const Type *>> printers{formats.begin(), formats.end()};
    cmd.states()->callbacks.emplace_back(
        [dest, start = _data.offset - _counter.offset, printers = std::move(printers), logger = cmd.logger] {
            auto buffer = static_cast<const ReadbackBuffer *>(dest.buffer);
            uint32_t size{};
            // The transfer waits for both stages to complete all reserved records.
            buffer->copy_to(&size, dest.offset, sizeof(size));
            if (size == 0u) { return; }
            LUISA_ASSERT(size <= raster::kPrintCapacity && size % 16u == 0u, "Invalid Vulkan raster print size.");
            luisa::vector<std::byte> data;
            luisa::enlarge_by(data, size);
            buffer->copy_to(data.data(), dest.offset + start, size);
            luisa::vector<ShaderPrintFormatter> formatters;
            formatters.reserve(printers.size());
            for (auto &[format, type] : printers) { formatters.emplace_back(format, type, false); }
            luisa::string result;
            for (size_t offset = 0u; offset < size;) {
                uint32_t index{};
                std::memcpy(&index, data.data() + offset, sizeof(index));
                LUISA_ASSERT(index < printers.size(), "Invalid Vulkan raster print index.");
                auto type = printers[index].second;
                auto header = std::max<size_t>(4u, type->alignment());
                auto bytes = luisa::align(header + type->size(), 16u);
                LUISA_ASSERT(bytes <= size - offset, "Truncated Vulkan raster print record.");
                result.clear();
                formatters[index](result, {data.data() + offset + header, type->size()});
                (*logger)(result);
                offset += bytes;
            }
        });
}

}// namespace lc::vk
