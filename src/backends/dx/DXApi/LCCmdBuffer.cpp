#include <DXApi/LCCmdBuffer.h>
#include <DXApi/LCDevice.h>
#include <luisa/runtime/rhi/command.h>
#include <luisa/runtime/command_list.h>
#include <Shader/ComputeShader.h>
#include <Resource/RenderTexture.h>
#include <Resource/TopAccel.h>
#include <Resource/ClusterAccel.h>
#include <DXApi/LCSwapChain.h>
#include "../../common/command_reorder_visitor.h"
#include "../../common/profile_markers.h"
#include "../../common/texture_transfer.h"
#ifndef LUISA_ENABLE_XIR
#include <Shader/RasterShader.h>
#else
#include <raster_draw.h>
#endif// LUISA_ENABLE_XIR
#include <luisa/core/stl/variant.h>
#include <luisa/core/stl/hash.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/core/logging.h>
#include <luisa/core/host_profiler.h>
#include <luisa/runtime/rtx/aabb.h>
#include <Resource/DepthBuffer.h>
#include <luisa/backends/ext/raster_cmd.h>
#include <luisa/runtime/swapchain.h>
#include <Resource/SparseTexture.h>
#include <luisa/backends/ext/dx_custom_cmd.h>
#ifndef LUISA_ENABLE_XIR
#include <DXApi/native_shader_ext.h>
#endif// LUISA_ENABLE_XIR
#include "../../common/shader_print_formatter.h"
#ifdef LCDX_ENABLE_WINPIX
#include <WinPixEventRuntime/pix3.h>
#endif

namespace lc::dx {
auto get_resource_view(DXCustomCmd::ResourceHandle const &res) {
    return luisa::visit(
        [&]<typename T>(T const &t) -> EnhancedBarrierTracker::ResourceView {
            if constexpr (std::is_same_v<T, Argument::Buffer>) {
                return EnhancedBarrierTracker::ResourceView{
                    BufferView{
                        static_cast<Buffer const *>(reinterpret_cast<Resource const *>(t.handle)),
                        t.offset,
                        t.size}};
            } else if constexpr (std::is_same_v<T, Argument::Texture>) {
                return EnhancedBarrierTracker::ResourceView{
                    EnhancedBarrierTracker::TexView{
                        static_cast<TextureBase const *>(reinterpret_cast<Resource const *>(t.handle)),
                        t.level}};
            } else {
                auto buffer = static_cast<BindlessArray const *>(reinterpret_cast<Resource const *>(t.handle))->BindlessBuffer();
                return EnhancedBarrierTracker::ResourceView{
                    BufferView{
                        buffer,
                        0,
                        buffer->GetByteSize()}};
            }
        },
        res);
};
CmdQueueBase::CmdQueueBase(Device *device, CmdQueueTag tag)
    : Resource{device}, _tag{tag},
      log_callback([](luisa::string_view str) {
          LUISA_INFO("[DEVICE] {}", str);
      }) {}
using Argument = luisa::compute::Argument;
static bool is_device_buffer(Resource const *res) {
    auto tag = res->get_tag();
    return (tag != Resource::Tag::UploadBuffer) && (tag != Resource::Tag::ReadbackBuffer);
}
template<typename Visitor>
void decode_cmd(vstd::span<const Argument> args, Visitor &&visitor) {
    using Tag = Argument::Tag;
    for (auto &&i : args) {
        switch (i.tag) {
            case Tag::BUFFER: {
                visitor(i.buffer);
            } break;
            case Tag::TEXTURE: {
                visitor(i.texture);
            } break;
            case Tag::UNIFORM: {
                visitor(i.uniform);
            } break;
            case Tag::BINDLESS_ARRAY: {
                visitor(i.bindless_array);
            } break;
            case Tag::ACCEL: {
                visitor(i.accel);
            } break;
            default: {
                LUISA_ASSUME(false);
            } break;
        }
    }
}
class LCPreProcessVisitor : public CommandVisitor {
public:
    CommandBufferBuilder *bd{};
    EnhancedBarrierTracker *state_tracker{};
    vstd::vector<std::pair<size_t, size_t>> *arg_vecs{};
    vstd::vector<uint8_t> *arg_buffer{};
    vstd::vector<BottomAccelData> *bottom_accel_datas{};
    vstd::fixed_vector<std::pair<size_t, size_t>, 4> *accel_offset{};
    size_t build_accel_size = 0;
    // Software ray tracing: the queue this pass belongs to (it tells the fallback
    // handles apart from the native ones) and the builds the sizing pass already
    // recorded, visited one build per build command, in submission order.
    LCDevice *lc_device{nullptr};
    luisa::vector<luisa::vector<luisa::unique_ptr<Command>>> *fallback_builds{};
    size_t fallback_build_cursor{0};
    // When set, the pass only records resource states: the uniform arguments of
    // a command were already appended to `arg_buffer` by the preprocessing pass,
    // and the encoding pass re-records the same command to get a barrier emitted
    // *between* the commands of one fallback build (see LCCmdVisitor).
    bool state_only{false};
    // Debug-validation bounds (CallOp::{BUFFER,BYTE_BUFFER,ACCEL}_SIZE answers)
    // are host-injected as `_validate_*` fields that GenerateCBuffer appends
    // AFTER all uniform fields of the `_Args` struct. The dispatch's resource
    // arguments are visited in argument order, so their bounds are collected
    // here and flushed at the end of the dispatch's uniform block; writing them
    // interleaved with the uniform payload (as before) shifted every bound and
    // zeroed the trailing slot whenever a debug-compiled kernel mixed resource
    // arguments with scalar (uniform) arguments.
    luisa::vector<uint> pending_validations;
#ifdef LUISA_ENABLE_XIR
    // Claim a placed subresource once, before collecting the layer's states.
    // A full copy initializes it directly. A partial copy needs the same
    // activation as a UAV write, before any of its pixels are uploaded.
    void prepare_raster_write(TextureBase *rt, uint level, uint3 offset = {}, uint3 size = {}) {
        if (!rt->claim_raster_mip(level)) { return; }
        if (rt->is_full_mip(level, offset, size)) { return; }

        using Access = EnhancedBarrierTracker::Usage;
        auto view = EnhancedBarrierTracker::TexView{rt, level};
        GraphicsCmdlistBarrierCallback callback{*bd};
        if (state_tracker->listType == D3D12_COMMAND_LIST_TYPE_DIRECT) {
            state_tracker->Record(view, Access::RenderTarget);
            state_tracker->UpdateState(&callback);
            D3D12_DISCARD_REGION region{0u, nullptr, level, 1u};
            bd->get_cb()->cmd_list()->DiscardResource(rt->GetResource(), &region);
        } else {
            // Compute and copy queues cannot discard an RTV.
            auto extent = rt->mip_extent(level);
            auto bytes = CommandBufferBuilder::get_copy_texture_buffer_size(rt, extent).alignedBufferSize;
            auto upload = bd->get_cb()->get_alloc()->get_temp_upload_buffer(bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
            std::memset(static_cast<uint8_t *>(static_cast<const UploadBuffer *>(upload.buffer)->MappedPtr()) + upload.offset, 0, bytes);
            state_tracker->Record(view, Access::CopyDest);
            state_tracker->UpdateState(&callback);
            bd->copy_buffer_texture(upload, rt, make_uint3(0u), extent, level, CommandBufferBuilder::BufferTextureCopy::BufferToTexture, false);
        }
    }

    void prepare_textures(const Command &command) {
        using Access = EnhancedBarrierTracker::Usage;
        auto prepare = [&](auto &dispatch, auto bindings, auto args) {
            size_t index = 0u;
            auto visit = [&](const Argument &a) {
                auto &arg = args[index++];
                if (a.tag != Argument::Tag::TEXTURE || !(static_cast<uint>(arg.var_usage) & static_cast<uint>(Usage::WRITE))) { return; }
                auto &bf = a.texture;
                auto rt = reinterpret_cast<TextureBase *>(bf.handle);
                LUISA_ASSERT(rt->AllowUAV(), "Texture not allowed for Unordered-Access.");
                prepare_raster_write(rt, bf.level);
            };
            LUISA_ASSERT(args.size() == bindings.size() + dispatch.arguments().size(), "DX texture argument count mismatch.");
            for (auto &a : bindings) { visit(a); }
            for (auto &a : dispatch.arguments()) { visit(a); }
        };
        if (command.tag() == Command::Tag::EBufferToTextureCopyCommand) {
            auto &copy = static_cast<const BufferToTextureCopyCommand &>(command);
            prepare_raster_write(reinterpret_cast<TextureBase *>(copy.texture()), copy.level(), copy.texture_offset(), copy.size());
        } else if (command.tag() == Command::Tag::ETextureUploadCommand) {
            auto &copy = static_cast<const TextureUploadCommand &>(command);
            prepare_raster_write(reinterpret_cast<TextureBase *>(copy.handle()), copy.level(), copy.offset(), copy.size());
        } else if (command.tag() == Command::Tag::ETextureCopyCommand) {
            auto &copy = static_cast<const TextureCopyCommand &>(command);
            prepare_raster_write(reinterpret_cast<TextureBase *>(copy.dst_handle()), copy.dst_level(), copy.dst_offset(), copy.size());
        } else if (command.tag() == Command::Tag::ECustomCommand &&
                   static_cast<const CustomCommand &>(command).custom_cmd_uuid() == to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY)) {
            auto &copy = static_cast<const BatchBufferToTextureCopyCommand &>(command);
            auto rt = reinterpret_cast<TextureBase *>(copy.texture());
            for (auto &region : copy.regions()) {
                prepare_raster_write(rt, region.mip_level, region.texture_offset, region.texture_extent);
            }
        } else if (command.tag() == Command::Tag::EShaderDispatchCommand) {
            auto &dispatch = static_cast<const ShaderDispatchCommand &>(command);
            auto cs = reinterpret_cast<ComputeShader *>(dispatch.handle());
            prepare(dispatch, cs->arg_bindings(), cs->args());
        } else if (auto draw = raster::as_draw(command)) {
            auto shader = reinterpret_cast<const XIRRasterShader *>(draw->handle());
            auto target_depth = draw->dsv_tex();
            auto read_only = raster::read_only_depth(draw->raster_state());
            if (read_only && target_depth.handle != invalid_resource_handle) {
                auto depth = reinterpret_cast<TextureBase *>(target_depth.handle);
                // A placed DSV must be activated in a writable state. Do this
                // before collecting any simultaneous SRV reads of the same mip.
                if (depth->claim_raster_mip(0u)) {
                    state_tracker->Record(EnhancedBarrierTracker::TexView{depth, 0u}, Access::DepthWrite);
                    GraphicsCmdlistBarrierCallback callback{*bd};
                    state_tracker->UpdateState(&callback);
                    bd->get_cb()->cmd_list()->DiscardResource(depth->GetResource(), nullptr);
                }
            }
            prepare(*draw, shader->bindings(), shader->args());
        }
    }
#endif
    [[nodiscard]] bool owns_fallback_blas(uint64_t handle) const noexcept {
        return lc_device != nullptr && lc_device->owns_fallback_blas(handle);
    }
    [[nodiscard]] bool owns_fallback_accel(uint64_t handle) const noexcept {
        return lc_device != nullptr && lc_device->owns_fallback_accel(handle);
    }
    // Visit the commands of the next fallback build (one call per fallback build
    // command, in submission order).
    void preprocess_fallback_build() {
        LUISA_ASSERT(fallback_builds != nullptr &&
                         fallback_build_cursor < fallback_builds->size(),
                     "A fallback build command has no recorded command list.");
        for (auto &&c : (*fallback_builds)[fallback_build_cursor++]) {
            c->accept(*this);
        }
    }
    void add_build_accel(size_t size) {
        size = CalcAlign(size, 256);
        accel_offset->emplace_back(build_accel_size, size);
        build_accel_size += size;
    }
    void uniform_align(size_t align) const {
        if (state_only) { return; }
        luisa::vector_resize(*arg_buffer, CalcAlign(arg_buffer->size(), align));
    }
    template<typename T>
    void emplace_data(T const &data, size_t alignment) {
        if (state_only) { return; }
        size_t sz = arg_buffer->size();
        alignment -= 1;
        auto aligned_size = (sz + alignment) & (~alignment);
        luisa::enlarge_by(*arg_buffer, sizeof(T) + aligned_size - sz);
        using PlaceHolder = luisa::aligned_storage_t<sizeof(T), 1>;
        *reinterpret_cast<PlaceHolder *>(arg_buffer->data() + aligned_size) =
            *reinterpret_cast<PlaceHolder const *>(&data);
    }
    template<typename T>
    void emplace_data(T const *data, size_t size, size_t alignment) {
        if (state_only) { return; }
        alignment -= 1;
        size_t sz = arg_buffer->size();
        auto aligned_size = (sz + alignment) & (~alignment);
        auto byteSize = size * sizeof(T);
        luisa::enlarge_by(*arg_buffer, byteSize + aligned_size - sz);
        std::memcpy(arg_buffer->data() + aligned_size, data, byteSize);
    }
    struct Visitor {
        LCPreProcessVisitor *self;
        SavedArgument const *arg;
        ShaderDispatchCommandBase const &cmd;
        EnhancedBarrierTracker::Usage uav_usage;
        EnhancedBarrierTracker::Usage read_usage;
        EnhancedBarrierTracker::Usage accel_read_usage;
        uint validation_count = 0;
        /// Only dispatch arguments own `_validate_*` slots; shader-internal
        /// bindings (e.g. printer buffers) contribute nothing.
        bool collect_validation = true;
        bool has_bindless = false;
        bool is_raster;
        Visitor(
            LCPreProcessVisitor *self,
            SavedArgument const *arg,
            ShaderDispatchCommandBase const &cmd,
            bool is_raster,
            uint validation_count = 0,
            bool collect_validation = true)
            : self(self), arg(arg), cmd(cmd),
              validation_count(validation_count),
              collect_validation(collect_validation), is_raster(is_raster) {
            if (is_raster) {
                uav_usage = EnhancedBarrierTracker::Usage::RasterUAV;
                read_usage = EnhancedBarrierTracker::Usage::RasterRead;
                accel_read_usage = EnhancedBarrierTracker::Usage::RasterAccelRead;
            } else {
                uav_usage = EnhancedBarrierTracker::Usage::ComputeUAV;
                read_usage = EnhancedBarrierTracker::Usage::ComputeRead;
                accel_read_usage = EnhancedBarrierTracker::Usage::ComputeAccelRead;
            }
        }
        void operator()(Argument::Buffer const &bf) {
            auto res = reinterpret_cast<Buffer const *>(bf.handle);
            // A custom-tag buffer argument (`IndirectDispatchBuffer`) carries its
            // *slot capacity* in `bf.size` rather than a byte count, so the
            // barrier range must use the real byte size of the resource.
            const size_t view_bytes =
                arg->tag == Type::Tag::CUSTOM ?
                    res->GetByteSize() - bf.offset :
                    static_cast<size_t>(bf.size);
            if (((uint)arg->var_usage & (uint)Usage::WRITE) != 0) {
                LUISA_ASSERT(is_device_buffer(res), "Unordered access buffer can not be host-buffer.");
                self->state_tracker->Record(
                    BufferView{res, bf.offset, view_bytes},
                    uav_usage);
                // self->state_tracker->RecordState(
                //     res,
                //     D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                //     true);
            } else {
                if (is_device_buffer(res))
                    self->state_tracker->Record(
                        BufferView{res, bf.offset, view_bytes},
                        read_usage);
                else {
                    LUISA_ASSERT(res->get_tag() == Resource::Tag::UploadBuffer, "Only upload-buffer allowed as shader's resource.");
                }
            }
            // Collect the buffer validation size (element count) for the
            // trailing `_validate_*` block; flushed by the dispatch visitor.
            if (collect_validation && bf.handle != 0 && validation_count > 0) {
                auto element_size = arg->struct_size;
                self->pending_validations.emplace_back(
                    element_size > 0 ?
                        static_cast<uint>(bf.size / element_size) :
                        static_cast<uint>(bf.size));
            }
            ++arg;
        }
        void operator()(Argument::Texture const &bf) {
            auto rt = reinterpret_cast<TextureBase *>(bf.handle);
            auto usage = static_cast<uint>(arg->var_usage);
            auto read_srv = (usage & static_cast<uint>(Usage::READ)) != 0u;
            if ((usage & static_cast<uint>(Usage::WRITE)) != 0u) {
                if (!rt->AllowUAV()) [[unlikely]] {
                    LUISA_ERROR("Texture not allowed for Unordered-Access.");
                }
                auto view = EnhancedBarrierTracker::TexView{rt, bf.level};
                self->state_tracker->Record(view, uav_usage);
            }
            if (read_srv) {
                auto end = is_raster ? rt->Mip() : bf.level + 1u;
                for (auto level = bf.level; level < end; ++level) {
                    self->state_tracker->Record(EnhancedBarrierTracker::TexView{rt, level}, read_usage);
                }
            }
            if (collect_validation && bf.handle != 0 &&
                validation_count > 0 && arg->has_texture_base_level) {
                self->pending_validations.emplace_back(bf.level);
            }
            ++arg;
        }
        void operator()(Argument::BindlessArray const &bf) {
            has_bindless = true;
            auto arr = reinterpret_cast<BindlessArray *>(bf.handle);
            vstd::fixed_vector<vstd::HashMap<Resource const *, size_t>::Index, 16> writeMap;
            auto &write_state_map = self->state_tracker->WriteStateMap();
            if (!write_state_map.empty()) {
                arr->Lock();
                for (auto iter = write_state_map.begin(); iter != write_state_map.end(); ++iter) {
                    auto &i = *iter;
                    if (arr->IsPtrInBindless(reinterpret_cast<size_t>(i.first))) {
                        writeMap.emplace_back(write_state_map.get_index(iter));
                    }
                }
                arr->Unlock();
            }

            for (auto &&iter : writeMap) {
                self->state_tracker->Record(
                    iter.key(),
                    EnhancedBarrierTracker::Range(0, iter.value()),
                    read_usage);
                write_state_map.remove(iter);
            }
            self->state_tracker->Record(
                BufferView(arr->BindlessBuffer()),
                read_usage);
            ++arg;
            // Collect the bindless array validation size for the trailing
            // `_validate_*` block; flushed by the dispatch visitor.
            if (collect_validation && bf.handle != 0 && validation_count > 0) {
                auto arr = reinterpret_cast<BindlessArray *>(bf.handle);
                self->pending_validations.emplace_back(static_cast<uint>(arr->size()));
            }
        }
        void operator()(Argument::Uniform const &a) {
            auto bf = cmd.uniform(a);
            self->emplace_data(bf.data(), bf.size_bytes(), a.alignment);
            ++arg;
        }
        void operator()(Argument::Accel const &bf) {
            if (self->owns_fallback_accel(bf.handle)) {
                // Software ray tracing: the argument's two views are the shared
                // acceleration buffer (bound from its first uint4, so the whole
                // buffer is live) and the tree's slice of the instance buffer.
                // Both change whenever the storage grows, so they are resolved
                // here, from `binding()`, and never cached.
                auto fallback = self->lc_device->fallback_rtx();
                auto binding = fallback->binding(bf.handle);
                if (!binding.valid()) [[unlikely]] {
                    LUISA_ERROR("A fallback ray-tracing shader was dispatched with an "
                                "acceleration structure that has not been built yet "
                                "(build it with Accel::build() first).");
                }
                // Software ray tracing: the argument binds the TLAS' bindless
                // heap (whose slots hold the regions its traversal resolves),
                // the tree's slice of the instance buffer, and the heap slot of
                // the tree's own region.  The shared acceleration buffer is not
                // a descriptor any more, but it is what the heap reads, so the
                // barrier state still has to cover it.
                auto accel_buffer = reinterpret_cast<Buffer const *>(binding.accel_buffer);
                auto inst_buffer = reinterpret_cast<Buffer const *>(binding.instance_buffer);
                self->state_tracker->Record(
                    BufferView{accel_buffer, 0u,
                               static_cast<uint64>(accel_buffer->GetByteSize())},
                    accel_read_usage);
                auto heap = reinterpret_cast<BindlessArray const *>(binding.accel_heap);
                self->state_tracker->Record(
                    BufferView(heap->BindlessBuffer()),
                    accel_read_usage);
                if (((uint)arg->var_usage & (uint)Usage::WRITE) != 0) {
                    self->state_tracker->Record(
                        BufferView{inst_buffer, binding.instance_offset_bytes,
                                   static_cast<uint64>(inst_buffer->GetByteSize()) -
                                       binding.instance_offset_bytes},
                        uav_usage);
                } else {
                    self->state_tracker->Record(
                        BufferView{inst_buffer, binding.instance_offset_bytes,
                                   static_cast<uint64>(inst_buffer->GetByteSize()) -
                                       binding.instance_offset_bytes},
                        read_usage);
                }
                // Collect the accel validation size (instance count) for the
                // trailing `_validate_*` block: CallOp::ACCEL_SIZE is answered
                // by the host-injected validation slot on both the hardware
                // and the software fallback paths (see resource_size.bytes).
                if (collect_validation && bf.handle != 0 && validation_count > 0) {
                    self->pending_validations.emplace_back(binding.instance_count);
                }
                ++arg;
                return;
            }
            auto accel = reinterpret_cast<TopAccel *>(bf.handle);
            if (accel->GetInstBuffer()) [[likely]] {
                if (((uint)arg->var_usage & (uint)Usage::WRITE) != 0) {
                    self->state_tracker->Record(
                        BufferView{accel->GetInstBuffer(), 0, accel->GetInstBuffer()->GetByteSize()},
                        uav_usage);
                } else {
                    self->state_tracker->Record(
                        BufferView{accel->GetInstBuffer(), 0, accel->GetInstBuffer()->GetByteSize()},
                        read_usage);
                    auto accelBuffer = accel->GetAccelBuffer();
                    self->state_tracker->Record(
                        BufferView{accelBuffer, 0, accelBuffer->GetByteSize()},
                        accel_read_usage);
                }
            } else {
                LUISA_ERROR("Accel not initialized.");
            }
            // Collect the accel validation size (instance count) for the
            // trailing `_validate_*` block (CallOp::ACCEL_SIZE / Accel::size()).
            if (collect_validation && bf.handle != 0 && validation_count > 0) {
                self->pending_validations.emplace_back(accel->Length());
            }
            ++arg;
        }
    };
    void visit(const DXCustomCmd *cmd) noexcept {
        for (auto i : const_cast<DXCustomCmd *>(cmd)->get_resource_usages()) {
            auto res_view = get_resource_view(i.resource);
            state_tracker->Record(res_view, i.required_state);
        }
        for (auto i : const_cast<DXCustomCmd *>(cmd)->get_enhanced_resource_usages()) {
            auto res_view = get_resource_view(i.resource);
            state_tracker->Record(
                res_view,
                i.sync,
                i.access,
                i.texture_layout);
        }
    }
    void visit(const BufferUploadCommand *cmd) noexcept override {
        auto res = reinterpret_cast<Buffer const *>(cmd->handle());
        if (is_device_buffer(res)) {
            state_tracker->Record(
                BufferView(res, cmd->offset(), cmd->size()),
                EnhancedBarrierTracker::Usage::CopyDest);
            // state_tracker->RecordState(res, D3D12_RESOURCE_STATE_COPY_DEST);
        } else {
            LUISA_ERROR("Host-buffer should not be used to upload.");
        }
    }
    void visit(const BufferDownloadCommand *cmd) noexcept override {
        auto res = reinterpret_cast<Buffer const *>(cmd->handle());
        if (is_device_buffer(res)) {
            state_tracker->Record(
                BufferView(res, cmd->offset(), cmd->size()),
                EnhancedBarrierTracker::Usage::CopySource);
        } else {
            LUISA_ERROR("Host-buffer should not be used to download.");
        }
    }
    void visit(const BufferCopyCommand *cmd) noexcept override {
        auto srcBf = reinterpret_cast<Buffer const *>(cmd->src_handle());
        auto dstBf = reinterpret_cast<Buffer const *>(cmd->dst_handle());
        if (is_device_buffer(srcBf)) {
            state_tracker->Record(
                BufferView(srcBf, cmd->src_offset(), cmd->size()),
                EnhancedBarrierTracker::Usage::CopySource);
        } else {
            LUISA_ASSERT(srcBf->get_tag() == Resource::Tag::UploadBuffer, "Only upload-buffer allowed as copy source.");
        }
        if (is_device_buffer(dstBf)) {
            state_tracker->Record(
                BufferView(dstBf, cmd->dst_offset(), cmd->size()),
                EnhancedBarrierTracker::Usage::CopyDest);
        } else {
            LUISA_ASSERT(dstBf->get_tag() == Resource::Tag::ReadbackBuffer, "Only non write-combined-buffer allowed as copy destination.");
        }
    }
    void visit(const BatchBufferToTextureCopyCommand *cmd) noexcept {
        if (cmd->regions().empty()) { return; }
        auto rt = reinterpret_cast<TextureBase *>(cmd->texture());
        auto bf = reinterpret_cast<Buffer *>(cmd->buffer());
        luisa::compute::transfer::validate_batch(*cmd, bf->GetByteSize(), rt->Mip(),
            pixel_format_to_storage(TextureBase::ToPixelFormat(rt->Format())));
        uint32_t visited = 0u;
        for (auto const &r : cmd->regions()) {
            auto bit = 1u << r.mip_level;
            if (visited & bit) { continue; }
            visited |= bit;
            state_tracker->Record(EnhancedBarrierTracker::TexView(rt, r.mip_level),
                                  EnhancedBarrierTracker::Usage::CopyDest);
        }
        if (is_device_buffer(bf)) {
            state_tracker->Record(BufferView(bf, cmd->buffer_range_offset(), cmd->buffer_range_size()),
                                  EnhancedBarrierTracker::Usage::CopySource);
        } else {
            LUISA_ASSERT(bf->get_tag() == Resource::Tag::UploadBuffer, "Expected upload buffer.");
        }
    }

    void visit(const BufferToTextureCopyCommand *cmd) noexcept override {
        auto rt = reinterpret_cast<TextureBase *>(cmd->texture());
        auto bf = reinterpret_cast<Buffer *>(cmd->buffer());
        state_tracker->Record(
            EnhancedBarrierTracker::TexView(rt, cmd->level()),
            EnhancedBarrierTracker::Usage::CopyDest);
        if (is_device_buffer(bf)) {
            state_tracker->Record(
                BufferView(bf, cmd->buffer_offset(), pixel_storage_size(cmd->storage(), cmd->size())),
                EnhancedBarrierTracker::Usage::CopySource);
        } else {
            LUISA_ASSERT(bf->get_tag() == Resource::Tag::UploadBuffer, "Only upload-buffer allowed as copy source.");
        }
    }

    void visit(const TextureUploadCommand *cmd) noexcept override {
        auto rt = reinterpret_cast<TextureBase *>(cmd->handle());
        state_tracker->Record(
            EnhancedBarrierTracker::TexView(rt, cmd->level()),
            EnhancedBarrierTracker::Usage::CopyDest);
    }
    void visit(const ClearDepthCommand *cmd) noexcept {
        auto rt = reinterpret_cast<TextureBase *>(cmd->handle());
        state_tracker->Record(
            EnhancedBarrierTracker::TexView(rt, 0),
            EnhancedBarrierTracker::Usage::DepthWrite);
    }
    void visit(const ClearRenderTargetCommand *cmd) noexcept {
        auto rt = reinterpret_cast<TextureBase *>(cmd->handle());
        state_tracker->Record(
            EnhancedBarrierTracker::TexView(rt, cmd->level()),
            EnhancedBarrierTracker::Usage::RenderTarget);
    }
    void visit(const TextureDownloadCommand *cmd) noexcept override {
        auto rt = reinterpret_cast<TextureBase *>(cmd->handle());
        state_tracker->Record(
            EnhancedBarrierTracker::TexView(rt, cmd->level()),
            EnhancedBarrierTracker::Usage::CopySource);
    }
    void visit(const TextureCopyCommand *cmd) noexcept override {
        auto src = reinterpret_cast<TextureBase *>(cmd->src_handle());
        auto dst = reinterpret_cast<TextureBase *>(cmd->dst_handle());
        state_tracker->Record(
            EnhancedBarrierTracker::TexView(src, cmd->src_level()),
            EnhancedBarrierTracker::Usage::CopySource);
        state_tracker->Record(
            EnhancedBarrierTracker::TexView(dst, cmd->dst_level()),
            EnhancedBarrierTracker::Usage::CopyDest);
    }
    void visit(const TextureToBufferCopyCommand *cmd) noexcept override {
        auto rt = reinterpret_cast<TextureBase *>(cmd->texture());
        auto bf = reinterpret_cast<Buffer *>(cmd->buffer());
        state_tracker->Record(
            EnhancedBarrierTracker::TexView(rt, cmd->level()),
            EnhancedBarrierTracker::Usage::CopySource);
        if (is_device_buffer(bf)) {
            state_tracker->Record(
                BufferView(bf, cmd->buffer_offset(), pixel_storage_size(cmd->storage(), cmd->size())),
                EnhancedBarrierTracker::Usage::CopyDest);
        } else {
            LUISA_ASSERT(bf->get_tag() == Resource::Tag::ReadbackBuffer, "Only non write-combined-buffer allowed as copy destination.");
        }
    }
    void visit(const ShaderDispatchCommand *cmd) noexcept override {
        auto cs = reinterpret_cast<ComputeShader *>(cmd->handle());
        uniform_align(32);
        size_t beforeSize = arg_buffer->size();
        pending_validations.clear();
        Visitor visitor{this, cs->args().data(), *cmd, false, cs->validation_count()};
        if (cs->captured_can_fast_preprocess() &&
            (cs->captured_accels().empty() ||
             !owns_fallback_accel(cs->captured_accels().front().first))) {
            if (!cs->captured_readonly_buffers().empty()) {
                state_tracker->RecordReadonlyBuffersCached(
                    cs->uid(),
                    cs->captured_readonly_buffers(),
                    EnhancedBarrierTracker::Usage::ComputeRead);
            }
            for (auto const &bv : cs->captured_writable_buffers()) {
                state_tracker->Record(bv, EnhancedBarrierTracker::Usage::ComputeUAV);
            }
            for (auto *arr : cs->captured_bindless()) {
                vstd::fixed_vector<vstd::HashMap<Resource const *, size_t>::Index, 16> writeMap;
                auto &write_state_map = state_tracker->WriteStateMap();
                if (!write_state_map.empty()) {
                    arr->Lock();
                    for (auto iter = write_state_map.begin();
                         iter != write_state_map.end(); ++iter) {
                        auto &i = *iter;
                        if (arr->IsPtrInBindless(reinterpret_cast<size_t>(i.first))) {
                            writeMap.emplace_back(write_state_map.get_index(iter));
                        }
                    }
                    arr->Unlock();
                }
                for (auto &&iter : writeMap) {
                    state_tracker->Record(
                        iter.key(),
                        EnhancedBarrierTracker::Range(0, iter.value()),
                        EnhancedBarrierTracker::Usage::ComputeRead);
                    write_state_map.remove(iter);
                }
                state_tracker->Record(
                    BufferView(arr->BindlessBuffer()),
                    EnhancedBarrierTracker::Usage::ComputeRead);
            }
            for (auto [acc_handle, is_write] : cs->captured_accels()) {
                auto *accel = reinterpret_cast<TopAccel *>(acc_handle);
                if (accel->GetInstBuffer()) [[likely]] {
                    if (is_write) {
                        state_tracker->Record(
                            BufferView{accel->GetInstBuffer(), 0,
                                       accel->GetInstBuffer()->GetByteSize()},
                            EnhancedBarrierTracker::Usage::ComputeUAV);
                    } else {
                        state_tracker->Record(
                            BufferView{accel->GetInstBuffer(), 0,
                                       accel->GetInstBuffer()->GetByteSize()},
                            EnhancedBarrierTracker::Usage::ComputeRead);
                        auto *accelBuffer = accel->GetAccelBuffer();
                        state_tracker->Record(
                            BufferView{accelBuffer, 0, accelBuffer->GetByteSize()},
                            EnhancedBarrierTracker::Usage::ComputeAccelRead);
                    }
                } else {
                    LUISA_ERROR("Accel not initialized.");
                }
            }
            visitor.arg += cs->arg_bindings().size();
        } else {
            // Shader-internal bindings own no `_validate_*` slots.
            Visitor bindings_visitor{visitor};
            bindings_visitor.collect_validation = false;
            decode_cmd(cs->arg_bindings(), bindings_visitor);
            visitor.arg = bindings_visitor.arg;
        }
        decode_cmd(cmd->arguments(), visitor);
        // `_validate_*` fields trail all uniform fields in `_Args`
        // (see GenerateCBuffer): append the collected bounds last.
        for (auto bound : pending_validations) {
            emplace_data(bound, /*alignment=*/4);
        }
        size_t afterSize = arg_buffer->size();
        if (!state_only) {
            // In `state_only` mode this command is being re-visited by the encoding
            // pass of the *same* queue (see LCCmdVisitor::splice_fallback_build), and
            // its uniform argument block - and therefore its argument-table entry -
            // was already produced by the preprocessing pass; appending a second one
            // would desynchronize the entry the encoding pass is about to consume.
            arg_vecs->emplace_back(beforeSize, afterSize - beforeSize);
        }
        if (cmd->is_indirect()) {
            auto buffer = reinterpret_cast<Buffer *>(cmd->indirect_dispatch().handle);
            state_tracker->Record(
                BufferView(buffer, cmd->indirect_dispatch().offset / ComputeShader::kDispatchIndirectStride, cmd->indirect_dispatch().max_dispatch_size / ComputeShader::kDispatchIndirectStride), EnhancedBarrierTracker::Usage::IndirectArgs);
        }
    }
    void visit(const AccelBuildCommand *cmd) noexcept override {
        if (owns_fallback_accel(cmd->handle())) {
            // Software ray tracing: the build was already recorded by the sizing
            // pass (`FallbackRtxDevice::build_accel`); its commands take the place
            // of the native build here.
            preprocess_fallback_build();
            return;
        }
        auto accel = reinterpret_cast<TopAccel *>(cmd->handle());
        if (!cmd->update_instance_buffer_only()) {
            add_build_accel(
                accel->PreProcess(
                    *state_tracker,
                    *bd,
                    cmd->instance_count(),
                    cmd->modifications(),
                    cmd->request() == AccelBuildRequest::PREFER_UPDATE));
        } else {
            accel->PreProcessInst(
                *state_tracker,
                *bd,
                cmd->instance_count(),
                cmd->modifications());
        }
    }
    void visit(const MeshBuildCommand *cmd) noexcept override {
        if (cmd->is_cluster_build()) {
            auto accel = reinterpret_cast<ClusterAccel *>(cmd->handle());
            add_build_accel(accel->PreProcessStates(*bd, *state_tracker, cmd));
            return;
        }
        if (owns_fallback_blas(cmd->handle())) {
            preprocess_fallback_build();
            return;
        }
        auto accel = reinterpret_cast<BottomAccel *>(cmd->handle());
        BottomAccel::MeshOptions meshOptions{
            .vHandle = reinterpret_cast<Buffer const *>(cmd->vertex_buffer()),
            .vOffset = cmd->vertex_buffer_offset(),
            .vStride = cmd->vertex_stride(),
            .vSize = cmd->vertex_buffer_size(),
            .iHandle = reinterpret_cast<Buffer const *>(cmd->triangle_buffer()),
            .iOffset = cmd->triangle_buffer_offset(),
            .iSize = cmd->triangle_buffer_size()};
        add_build_accel(
            accel->PreProcessStates(
                *bd,
                *state_tracker,
                cmd->request() == AccelBuildRequest::PREFER_UPDATE,
                meshOptions,
                bottom_accel_datas->emplace_back()));
    }
    void visit(const MotionInstanceBuildCommand *) noexcept override {
        LUISA_NOT_IMPLEMENTED();
    }
    void visit(const ProceduralPrimitiveBuildCommand *cmd) noexcept override {
        auto accel = reinterpret_cast<BottomAccel *>(cmd->handle());
        BottomAccel::AABBOptions aabbOptions{
            .aabbBuffer = reinterpret_cast<Buffer const *>(cmd->aabb_buffer()),
            .offset = cmd->aabb_buffer_offset(),
            .size = cmd->aabb_buffer_size()};
        add_build_accel(
            accel->PreProcessStates(
                *bd,
                *state_tracker,
                cmd->request() == AccelBuildRequest::PREFER_UPDATE,
                aabbOptions,
                bottom_accel_datas->emplace_back()));
    }
    void visit(const CurveBuildCommand *) noexcept override { /* TODO */
    }
    void visit(const BindlessArrayUpdateCommand *cmd) noexcept override {
        // reinterpret_cast<BindlessArray *>(cmd->handle())->Bind(cmd->modifications());
        auto arr = reinterpret_cast<BindlessArray *>(cmd->handle());
        if (!cmd->empty())
            arr->PreProcessStates(
                *bd,
                *state_tracker);
    };

    void visit(const CustomCommand *cmd) noexcept override {
        switch (cmd->custom_cmd_uuid()) {
            case to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY):
                visit(static_cast<BatchBufferToTextureCopyCommand const *>(cmd));
                break;
            case to_underlying(CustomCommandUUID::RASTER_CLEAR_DEPTH):
                visit(static_cast<ClearDepthCommand const *>(cmd));
                break;
            case to_underlying(CustomCommandUUID::RASTER_CLEAR_RENDER_TARGET):
                visit(static_cast<ClearRenderTargetCommand const *>(cmd));
                break;
            case to_underlying(CustomCommandUUID::RASTER_DRAW_SCENE):
                visit(static_cast<DrawRasterSceneCommand const *>(cmd));
                break;
            case to_underlying(CustomCommandUUID::DX_CUSTOM_DISPATCH):
                visit(static_cast<DXCustomCmd const *>(cmd));
                break;
#ifndef LUISA_ENABLE_XIR
            case to_underlying(CustomCommandUUID::NATIVE_SHADER_DISPATCH):
                preprocess_native_shader_dispatch(
                    static_cast<NativeShaderDispatchCommand const *>(cmd));
                break;
#endif// LUISA_ENABLE_XIR
            // A non-DirectX custom command (`VK_CUSTOM_DISPATCH`, the generic
            // `CUSTOM_DISPATCH`) or an unimplemented UUID: reject it here
            // instead of `static_cast`-ing it to `DXCustomCmd`.
            default:
                LUISA_ERROR(
                    "Custom command not supported by this queue: UUID {} "
                    "(0x{:04x}) is not a DirectX custom command.",
                    luisa::to_string(static_cast<CustomCommandUUID>(cmd->custom_cmd_uuid())),
                    cmd->custom_cmd_uuid());
        }
    }

#ifndef LUISA_ENABLE_XIR
    // Native shader dispatch: record the declared resource states so that the
    // enhanced-barrier tracker inserts the right transitions. The declared
    // usages are the same contract the command-reorder pass relies on. Only
    // buffers are supported by the DirectX native-shader route (textures are
    // rejected at load()), so a texture argument is a hard error.
    void preprocess_native_shader_dispatch(
        NativeShaderDispatchCommand const *cmd) noexcept {
        cmd->traverse_arguments([&]<typename T>(T const &argument, Usage usage) noexcept {
            auto is_write = (luisa::to_underlying(usage) &
                             luisa::to_underlying(Usage::WRITE)) != 0u;
            if constexpr (std::is_same_v<T, Argument::Buffer>) {
                LUISA_ASSERT(argument.handle != 0u,
                             "Native shader dispatch contains a null buffer handle.");
                auto buffer = reinterpret_cast<Buffer const *>(argument.handle);
                if (is_write) {
                    LUISA_ASSERT(is_device_buffer(buffer),
                                 "An unordered-access buffer can not be a "
                                 "host buffer.");
                    state_tracker->Record(
                        BufferView{buffer, argument.offset, argument.size},
                        EnhancedBarrierTracker::Usage::ComputeUAV);
                } else if (is_device_buffer(buffer)) {
                    state_tracker->Record(
                        BufferView{buffer, argument.offset, argument.size},
                        EnhancedBarrierTracker::Usage::ComputeRead);
                } else {
                    LUISA_ASSERT(buffer->get_tag() == Resource::Tag::UploadBuffer,
                                 "Only an upload buffer may be read as a host "
                                 "buffer by a native shader dispatch.");
                }
            } else {
                LUISA_ERROR_WITH_LOCATION(
                    "Native shader dispatch arguments other than buffers are "
                    "not supported by the DirectX backend.");
            }
        });
    }

    // Native raster draw: record the declared resource states so that the
    // enhanced-barrier tracker inserts the right transitions. Such a draw has no
    // `RasterShader` saved-argument table to read usages from; the launcher packed
    // one `Usage` per non-uniform resource argument into the command instead
    // (`DrawRasterSceneCommand::argument_usages()`), and that declaration is the
    // synchronization contract. Mirrors `preprocess_native_shader_dispatch` below,
    // with the raster stage's barrier usages.
    void preprocess_native_raster_usages(
        DrawRasterSceneCommand const *cmd) noexcept {
        auto arguments = cmd->arguments();
        auto usages = cmd->argument_usages();
        auto usage_index = size_t{0u};
        for (auto &&argument : arguments) {
            if (argument.tag == Argument::Tag::UNIFORM) { continue; }
            if (usage_index >= usages.size()) {
                LUISA_ERROR_WITH_LOCATION(
                    "A native raster draw carries {} resource argument(s) but "
                    "only {} per-argument usage declaration(s); the command was "
                    "not built by NativeShaderLauncher::draw().",
                    arguments.size(), usages.size());
                return;
            }
            auto is_write = (luisa::to_underlying(usages[usage_index++]) &
                             luisa::to_underlying(Usage::WRITE)) != 0u;
            if (argument.tag == Argument::Tag::BUFFER) {
                LUISA_ASSERT(argument.buffer.handle != 0u,
                             "A native raster draw contains a null buffer handle.");
                auto buffer = reinterpret_cast<Buffer const *>(argument.buffer.handle);
                if (is_write) {
                    LUISA_ASSERT(is_device_buffer(buffer),
                                 "An unordered-access buffer can not be a host "
                                 "buffer.");
                    state_tracker->Record(
                        BufferView{buffer, argument.buffer.offset,
                                   argument.buffer.size},
                        EnhancedBarrierTracker::Usage::RasterUAV);
                } else if (is_device_buffer(buffer)) {
                    state_tracker->Record(
                        BufferView{buffer, argument.buffer.offset,
                                   argument.buffer.size},
                        EnhancedBarrierTracker::Usage::RasterRead);
                } else {
                    LUISA_ASSERT(buffer->get_tag() == Resource::Tag::UploadBuffer,
                                 "Only an upload buffer may be read as a host "
                                 "buffer by a native raster draw.");
                }
            } else {
                // Textures, bindless arrays and acceleration structures are
                // already rejected by `load_raster()`, so a draw that reaches this
                // point was hand-assembled.
                LUISA_ERROR_WITH_LOCATION(
                    "Native raster draws only support buffer arguments on the "
                    "DirectX backend (tag {}); textures, bindless arrays and "
                    "acceleration structures are rejected at load_raster().",
                    luisa::to_underlying(argument.tag));
                return;
            }
        }
        if (usage_index != usages.size()) {
            LUISA_ERROR_WITH_LOCATION(
                "A native raster draw carries {} per-argument usage "
                "declaration(s) for {} resource argument(s).",
                usages.size(), usage_index);
        }
    }

#endif// LUISA_ENABLE_XIR
    void visit(const DrawRasterSceneCommand *cmd) noexcept {
#ifdef LUISA_ENABLE_XIR
        using Access = EnhancedBarrierTracker::Usage;
        LUISA_ASSERT(!cmd->is_native_shader(), "Expected an XIR raster draw.");
        auto shader = reinterpret_cast<const XIRRasterShader *>(cmd->handle());
        LUISA_ASSERT(shader->args().size() == shader->bindings().size() + cmd->arguments().size(),
                     "DX raster argument count mismatch.");
        uniform_align(32u);
        auto offset = arg_buffer->size();
        pending_validations.clear();
        auto target_depth = cmd->dsv_tex();
        auto read_only = raster::read_only_depth(cmd->raster_state());
        Visitor visitor{this, shader->args().data(), *cmd, true, shader->validation_count()};
        decode_cmd(shader->bindings(), visitor);
        decode_cmd(cmd->arguments(), visitor);
        LUISA_ASSERT(pending_validations.size() == shader->validation_count(), "DX raster resource size table mismatch.");
        for (auto bound : pending_validations) { emplace_data(bound, 4u); }
        uniform_align(4u);
        auto size = arg_buffer->size() - offset;
        arg_vecs->emplace_back(offset, size);
        for (auto target : cmd->rtv_texs()) {
            auto texture = reinterpret_cast<TextureBase *>(target.handle);
            auto view = EnhancedBarrierTracker::TexView{texture, target.level};
            state_tracker->Record(view, Access::RenderTarget);
        }
        if (target_depth.handle != invalid_resource_handle) {
            auto view = EnhancedBarrierTracker::TexView{reinterpret_cast<TextureBase *>(target_depth.handle), 0u};
            state_tracker->Record(view, read_only ? Access::DepthRead : Access::DepthWrite);
            // Bindless reads may not have a direct texture argument.
            if (read_only && visitor.has_bindless) { state_tracker->Record(view, Access::RasterRead); }
        }
        auto draw_layout = raster::draw_mesh_layout(shader->layout().mesh, cmd->mesh_format());
        for (auto &mesh : cmd->scene()) {
            raster::validate_mesh(draw_layout, mesh, [](uint64_t handle) noexcept {
                return reinterpret_cast<const Buffer *>(handle)->GetByteSize();
            });
            for (auto &view : mesh.vertex_buffers()) {
                auto buffer = reinterpret_cast<const Buffer *>(view.handle());
                if (is_device_buffer(buffer)) {
                    state_tracker->Record(BufferView{buffer, view.offset(), view.size()}, Access::VertexRead);
                }
            }
            auto index = raster::draw_range(mesh);
            if (index.indexed() && index.count) {
                auto buffer = reinterpret_cast<const Buffer *>(index.handle);
                if (is_device_buffer(buffer)) {
                    state_tracker->Record(BufferView{buffer, index.offset, index.size_bytes()}, Access::IndexRead);
                }
            }
        }
#else
        LUISA_ERROR("DirectX raster draws require the native XIR profile.");
#endif
    }
};
#ifdef LCDX_ENABLE_WINPIX
inline DWORD get_pix_color() {
    return ~0;
}
#endif
struct PendingCopy {
    struct BufferPair {
        ID3D12Resource *src;
        ID3D12Resource *dst;
        bool operator==(BufferPair const &rhs) const noexcept {
            return src == rhs.src && dst == rhs.dst;
        }
        uint64_t hash() const noexcept {
            return luisa::hash_combine({luisa::hash_value(src), luisa::hash_value(dst)});
        }
    };
    struct CopyRegion {
        uint64 src_offset;
        uint64 dst_offset;
        uint64 size;
    };
    vstd::unordered_map<BufferPair, vstd::vector<CopyRegion>> copies;
};

class LCCmdVisitor : public CommandVisitor {
public:
    Device *device{};
    LCDevice *lc_device{nullptr};
    // The preprocessing pass of the same queue, reused - in its `state_only` mode
    // - to record the resource states of one fallback build command right before
    // it is encoded (see `splice_fallback_build`).
    LCPreProcessVisitor *pp_visitor{nullptr};
    luisa::vector<luisa::vector<luisa::unique_ptr<Command>>> *fallback_builds{};
    size_t fallback_build_cursor{0};
    luisa::function<void(luisa::string_view)> *logger{};
    CommandBufferBuilder *bd{};
    EnhancedBarrierTracker *state_tracker{};
    BufferView arg_buffer{};
    Buffer const *accel_scratch_buffer{};
    std::pair<size_t, size_t> *accel_scratch_offsets{};
    std::pair<size_t, size_t> *buffer_vec{};
    vstd::vector<BindProperty> *bind_props{};
    vstd::vector<ButtomCompactCmd> *update_accel{};
    vstd::vector<D3D12_VERTEX_BUFFER_VIEW> *vbv{};
    BottomAccelData *bottom_accel_data{};
    vstd::func_ptr_t<void(Device *, CommandBufferBuilder *)>
        after_custom_cmd{};
    PendingCopy pending_upload;
    PendingCopy pending_download;

    void flush_pending_upload() {
        auto cmdList = bd->get_cb()->cmd_list();
        for (auto &[pair, regions] : pending_upload.copies) {
            for (auto &r : regions) {
                cmdList->CopyBufferRegion(pair.dst, r.dst_offset, pair.src, r.src_offset, r.size);
            }
        }
        pending_upload.copies.clear();
    }
    void flush_pending_download() {
        auto cmdList = bd->get_cb()->cmd_list();
        for (auto &[pair, regions] : pending_download.copies) {
            for (auto &r : regions) {
                cmdList->CopyBufferRegion(pair.dst, r.dst_offset, pair.src, r.src_offset, r.size);
            }
        }
        pending_download.copies.clear();
    }
    void flush_all_pending() {
        flush_pending_upload();
        flush_pending_download();
    }
    [[nodiscard]] bool owns_fallback_blas(uint64_t handle) const noexcept {
        return lc_device != nullptr && lc_device->owns_fallback_blas(handle);
    }
    [[nodiscard]] bool owns_fallback_accel(uint64_t handle) const noexcept {
        return lc_device != nullptr && lc_device->owns_fallback_accel(handle);
    }
    // Encode the next fallback build, in the place of the native build command.
    //
    // The commands were recorded by `FallbackRtxDevice::build_blas` /
    // `build_accel` and their uniforms were already accumulated by the
    // preprocessing pass, in this exact order; what is left here is to encode
    // them and to put a barrier *between* two of them.  The layer the build
    // command sits in was only proven hazard-free for the layer as a whole, and a
    // fallback build is a chain of dispatches over one set of scratch buffers (the
    // radix sort alone ping-pongs four passes through two key buffers), so the
    // states of each command are recorded again here and flushed with an explicit
    // `UpdateState()` before that command is encoded.
    void splice_fallback_build() {
        LUISA_ASSERT(pp_visitor != nullptr && fallback_builds != nullptr &&
                         fallback_build_cursor < fallback_builds->size(),
                     "A fallback build command has no preprocessing pass.");
        auto &&cmds = (*fallback_builds)[fallback_build_cursor++];
        flush_all_pending();
        GraphicsCmdlistBarrierCallback barrier_callback(*bd);
        for (auto &&c : cmds) {
            pp_visitor->state_only = true;
            c->accept(*pp_visitor);
            pp_visitor->state_only = false;
            state_tracker->UpdateState(&barrier_callback);
            c->accept(*this);
        }
        flush_all_pending();
    }

    void visit(const BufferUploadCommand *cmd) noexcept override {
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Buffer upload");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto bf = reinterpret_cast<Buffer const *>(cmd->handle());
        auto alloc = bd->get_cb()->get_alloc();
        auto chunk = alloc->get_temp_upload_buffer(cmd->size(), 16u);
        static_cast<UploadBuffer const *>(chunk.buffer)
            ->CopyData(chunk.offset, {reinterpret_cast<uint8_t const *>(cmd->data()), cmd->size()});
        auto srcRes = chunk.buffer->GetResource();
        auto dstRes = bf->GetResource();
        auto &regions = pending_upload.copies[{srcRes, dstRes}];
        regions.push_back({chunk.offset, cmd->offset(), cmd->size()});
    }

    void visit(const BufferDownloadCommand *cmd) noexcept override {
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Buffer download");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto bf = reinterpret_cast<Buffer const *>(cmd->handle());
        auto alloc = bd->get_cb()->get_alloc();
        auto chunk = alloc->get_temp_readback_buffer(cmd->size(), 16u);
        alloc->execute_after_complete([chunk, data = cmd->data(), size = cmd->size()]() {
            static_cast<ReadbackBuffer const *>(chunk.buffer)
                ->CopyData(chunk.offset, {reinterpret_cast<uint8_t *>(data), size});
        });
        auto srcRes = bf->GetResource();
        auto dstRes = chunk.buffer->GetResource();
        auto &regions = pending_download.copies[{srcRes, dstRes}];
        regions.push_back({cmd->offset(), chunk.offset, cmd->size()});
    }
    void visit(const BufferCopyCommand *cmd) noexcept override {
        flush_all_pending();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Buffer copy");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto srcBf = reinterpret_cast<Buffer const *>(cmd->src_handle());
        auto dstBf = reinterpret_cast<Buffer const *>(cmd->dst_handle());
        bd->copy_buffer(
            srcBf,
            dstBf,
            cmd->src_offset(),
            cmd->dst_offset(),
            cmd->size());
    }
    template<typename Upload>
    void copy_to_texture(const Upload *cmd) noexcept {
        auto rt = reinterpret_cast<TextureBase *>(cmd->texture());
        auto bf = reinterpret_cast<Buffer *>(cmd->buffer());
        auto size = luisa::make_uint3(rt->Width(), rt->Height(), rt->Depth());
        auto list = bd->get_cb()->cmd_list();
        const bool unrestricted = device->feature_check.unrestricted_texture_copy();
        const auto mask = is_block_compressed(cmd->storage()) ? 3u : 0u;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.pResource = rt->GetResource();
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        auto &placed = src.PlacedFootprint;
        BufferView scratch;
        const auto storage = pixel_format_to_storage(TextureBase::ToPixelFormat(rt->Format()));
        luisa::compute::transfer::visit_upload(
            *cmd, bf->GetByteSize(), rt->Mip(), storage, size,
            [&](auto const &r, auto const &l) noexcept {
                const auto p = r.texture_offset;
                const auto e = r.texture_extent;
                dst.SubresourceIndex = r.mip_level;
                // A placed footprint has no independent slice stride. Combine
                // contiguous slices, otherwise place or repack one slice at a time.
                for (uint32_t z = 0u; z < e.z;) {
                    uint32_t depth = 1u;
                    const auto offset = r.buffer_offset + z * l.image_rows * l.row_pitch;
                    auto pitch = l.row_pitch;
                    const bool aligned = !(pitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) &&
                                         !(offset % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                    if ((unrestricted || aligned) && pitch <= UINT32_MAX) {
                        if (l.image_rows == l.rows) { depth = e.z - z; }
                        src.pResource = bf->GetResource();
                        placed.Offset = offset;
                    } else {
                        // Legacy adapters need a 256-byte pitch and 512-byte
                        // offset. Repack only live bytes, entirely on the queue.
                        pitch = CalcAlign(l.row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
                        if (scratch.byteSize < pitch * l.rows) {
                            scratch = bd->get_temp_buffer(pitch * l.rows, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
                        }
                        GraphicsCmdlistBarrierCallback barriers(*bd);
                        state_tracker->Record(scratch, EnhancedBarrierTracker::Usage::CopyDest);
                        state_tracker->UpdateState(&barriers);
                        for (uint64_t y = 0u; y < l.rows; ++y) {
                            bd->copy_buffer(bf, scratch.buffer, offset + y * l.row_pitch,
                                            scratch.offset + y * pitch, l.row_bytes);
                        }
                        state_tracker->Record(scratch, EnhancedBarrierTracker::Usage::CopySource);
                        state_tracker->UpdateState(&barriers);
                        src.pResource = scratch.buffer->GetResource();
                        placed.Offset = scratch.offset;
                    }
                    placed.Footprint = {static_cast<DXGI_FORMAT>(rt->Format()),
                                        (e.x + mask) & ~mask, (e.y + mask) & ~mask, depth,
                                        static_cast<UINT>(pitch)};
                    list->CopyTextureRegion(&dst, p.x, p.y, p.z + z, &src, nullptr);
                    z += depth;
                }
            });
    }

    void visit(const BatchBufferToTextureCopyCommand *cmd) noexcept {
        if (cmd->regions().empty()) { return; }
        copy_to_texture(cmd);
    }

    void visit(const BufferToTextureCopyCommand *cmd) noexcept override {
        flush_all_pending();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Buffer copy to texture");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        copy_to_texture(cmd);
    }

    void visit(const MotionInstanceBuildCommand *) noexcept override {
        LUISA_NOT_IMPLEMENTED();
    }

    struct Visitor {
        LCCmdVisitor *self;
        SavedArgument const *arg;

        void operator()(Argument::Buffer const &bf) {
            auto res = reinterpret_cast<Buffer const *>(bf.handle);
            // A custom-tag buffer (`IndirectDispatchBuffer`) stores its slot
            // capacity in `bf.size`, so the bound UAV view must span the whole
            // buffer in bytes (1 + 7 * capacity elements), never `capacity / 4`.
            const uint64 byte_size =
                arg->tag == Type::Tag::CUSTOM ?
                    (res->GetByteSize() - bf.offset) :
                    (bf.size > 0u ? bf.size :
                                    (res->GetByteSize() - bf.offset));
            self->bind_props->emplace_back(
                BufferView(res, bf.offset, byte_size));
            ++arg;
        }
        void operator()(Argument::Texture const &bf) {
            auto rt = reinterpret_cast<TextureBase *>(bf.handle);
            auto usage = static_cast<uint>(arg->var_usage);
            // Native DXIL declares SRV then UAV for a READ_WRITE texture,
            // matching the legacy two-descriptor binding contract.
            if ((usage & static_cast<uint>(Usage::READ)) != 0u || usage == 0u) {
                self->bind_props->emplace_back(
                    DescriptorHeapView(
                        self->device->global_heap.get(),
                        rt->GetGlobalSRVIndex(bf.level)));
            }
            if ((usage & static_cast<uint>(Usage::WRITE)) != 0u) {
                self->bind_props->emplace_back(
                    DescriptorHeapView(
                        self->device->global_heap.get(),
                        rt->GetGlobalUAVIndex(bf.level)));
            }
            ++arg;
        }
        void operator()(Argument::BindlessArray const &bf) {
            auto arr = reinterpret_cast<BindlessArray *>(bf.handle);
            auto res = arr->BindlessBuffer();
            self->bind_props->emplace_back(
                BufferView(res, 0));
            ++arg;
        }
        void operator()(Argument::Accel const &bf) {
            if (self->owns_fallback_accel(bf.handle)) {
                // Software ray tracing: the two views of the argument plus the
                // tree's region base, in the order the code generator declared
                // them (CodegenProperties):
                //
                //   accel          - the acceleration buffer, bound from its
                //                    first uint4 (the shader addresses the trees
                //                    with absolute uint4 handles)
                //   <argname>Inst  - the tree's slice of the instance buffer
                //   <argname>Base  - the region's absolute uint4 offset
                //
                // They are resolved here, on every dispatch, because the
                // fallback storage grows by reallocating: the buffer handles and
                // the region offsets both change under a cached descriptor.
                auto binding = self->lc_device->fallback_rtx()->binding(bf.handle);
                if (!binding.valid()) [[unlikely]] {
                    LUISA_ERROR("A fallback ray-tracing shader was dispatched with an "
                                "acceleration structure that has not been built yet "
                                "(build it with Accel::build() first).");
                }
                auto inst_buffer = reinterpret_cast<Buffer const *>(binding.instance_buffer);
                if ((static_cast<uint>(arg->var_usage) & static_cast<uint>(Usage::WRITE)) == 0) {
                    // The `accel` argument's first descriptor is the TLAS'
                    // bindless heap: its *slot table* is a stream of `uint`
                    // handles, the shape a `BindlessArray` argument binds (the
                    // buffers the slots name live in the device's global
                    // bindless heap, which the shader metadata binds).
                    auto heap = reinterpret_cast<BindlessArray const *>(binding.accel_heap);
                    self->bind_props->emplace_back(BufferView(heap->BindlessBuffer()));
                }
                self->bind_props->emplace_back(
                    BufferView(inst_buffer, binding.instance_offset_bytes));
                self->bind_props->emplace_back(std::pair<uint, uint4>{
                    1u,
                    make_uint4(binding.accel_slot, 0u, 0u, 0u)});
                ++arg;
                return;
            }
            auto accel = reinterpret_cast<TopAccel *>(bf.handle);
            if ((static_cast<uint>(arg->var_usage) & static_cast<uint>(Usage::WRITE)) == 0) {
                self->bind_props->emplace_back(
                    accel);
            }
            self->bind_props->emplace_back(
                BufferView(accel->GetInstBuffer()));
            ++arg;
        }
        void operator()(Argument::Uniform const &) {
            ++arg;
        }
    };
    struct PrintBuffers {
        BufferView readback_count_buffer;
        BufferView readback_buffer;
        BufferView count_buffer;
        BufferView data_buffer;
        CommandAllocator *alloc{nullptr};
    };

    void bind_printers(PrintBuffers &buffers, EnhancedBarrierTracker::Usage access,
                       GraphicsCmdlistBarrierCallback &barrier_callback) noexcept {
        auto &[readback_count_buffer, readback_buffer, count_buffer, data_buffer, alloc] = buffers;
        alloc = bd->get_cb()->get_alloc();
        static const uint zero = 0;
        auto upload_buffer = alloc->get_temp_upload_buffer(sizeof(uint), 16);
        count_buffer = alloc->get_temp_default_buffer(sizeof(uint), 16);
        if (logger) readback_count_buffer = alloc->get_temp_readback_buffer(sizeof(uint), 16);
        data_buffer = alloc->get_temp_default_buffer(1024ull * 1024ull, 16);
        if (logger) readback_buffer = alloc->get_temp_readback_buffer(1024ull * 1024ull, 16);
        static_cast<UploadBuffer const *>(upload_buffer.buffer)->CopyData(upload_buffer.offset, {reinterpret_cast<uint8_t const *>(&zero), sizeof(uint)});
        state_tracker->Record(
            BufferView(count_buffer.buffer, count_buffer.offset, count_buffer.byteSize),
            EnhancedBarrierTracker::Usage::CopyDest);
        state_tracker->UpdateState(&barrier_callback);
        bd->copy_buffer(upload_buffer.buffer, count_buffer.buffer, upload_buffer.offset, count_buffer.offset, sizeof(uint));
        state_tracker->Record(
            BufferView(count_buffer.buffer, count_buffer.offset, count_buffer.byteSize),
            access);
        state_tracker->Record(
            BufferView(data_buffer.buffer, data_buffer.offset, data_buffer.byteSize),
            access);
        state_tracker->UpdateState(&barrier_callback);
        bind_props->emplace_back(count_buffer);
        bind_props->emplace_back(data_buffer);
    }

    void read_printers(const Shader *shader, const PrintBuffers &buffers,
                       GraphicsCmdlistBarrierCallback &barrier_callback) noexcept {
        auto &[readback_count_buffer, readback_buffer, count_buffer, data_buffer, alloc] = buffers;
        if (logger && data_buffer.buffer != nullptr) [[unlikely]] {
            state_tracker->Record(
                BufferView(count_buffer.buffer, count_buffer.offset, count_buffer.byteSize),
                EnhancedBarrierTracker::Usage::CopySource);
            state_tracker->Record(
                BufferView(data_buffer.buffer, data_buffer.offset, data_buffer.byteSize),
                EnhancedBarrierTracker::Usage::CopySource);
            state_tracker->UpdateState(&barrier_callback);
            bd->copy_buffer(count_buffer.buffer, readback_count_buffer.buffer, count_buffer.offset, readback_count_buffer.offset, sizeof(uint));
            bd->copy_buffer(data_buffer.buffer, readback_buffer.buffer, data_buffer.offset, readback_buffer.offset, data_buffer.byteSize);
            auto shader_printers = shader->printers();
            vstd::vector<std::pair<luisa::string, Type const *>> printers{
                shader_printers.begin(), shader_printers.end()};
            alloc->execute_after_complete([logger = this->logger, printers = std::move(printers), readback_count_buffer, readback_buffer]() {
                uint size{0};
                static_cast<ReadbackBuffer const *>(readback_count_buffer.buffer)
                    ->CopyData(
                        readback_count_buffer.offset,
                        {reinterpret_cast<uint8_t *>(&size), sizeof(uint)});
                if (size == 0) return;
                vstd::vector<std::byte> data;
                luisa::enlarge_by(data, std::min<size_t>(readback_buffer.byteSize, size));
                static_cast<ReadbackBuffer const *>(readback_buffer.buffer)
                    ->CopyData(
                        readback_buffer.offset,
                        {reinterpret_cast<uint8_t *>(data.data()), data.size()});
                size_t offset = 0;
                const auto ptr = data.data();
                const auto end = data.size();
                while (offset + sizeof(uint32_t) <= end) {
                    uint flagTypeIdx = *reinterpret_cast<uint32_t *>(ptr + offset);
                    if (flagTypeIdx >= printers.size()) { break; }
                    auto &type = printers[flagTypeIdx];
                    auto align = std::max<size_t>(4, type.second->alignment());
                    size_t ele_size = align + type.second->size();
                    ele_size = ((ele_size + 15ull) & (~15ull));
                    if (ele_size == 0u || offset + ele_size > end) { break; }
                    ShaderPrintFormatter formatter{type.first, type.second, false};
                    luisa::string result;
                    formatter(result, {ptr + offset + align, type.second->size()});
                    offset += ele_size;
                    (*logger)(result);
                }
            });
        }
    }

    void visit(const ShaderDispatchCommand *cmd) noexcept override {
        flush_all_pending();
        GraphicsCmdlistBarrierCallback barrier_callback(*bd);
#ifdef LCDX_ENABLE_WINPIX
        auto pix_enabled = luisa::compute::detail::profile_markers_enabled();
        auto dispose_pix = vstd::scope_exit([&]() {
            if (pix_enabled) [[unlikely]] {
                PIXEndEvent(bd->get_cb()->cmd_list());
            }
        });
        if (pix_enabled) [[unlikely]] {
            auto shader = reinterpret_cast<ComputeShader const *>(cmd->handle());
            const char *shader_label =
                shader != nullptr ? shader->label_c_str() : nullptr;
            const bool has_shader_label =
                shader_label != nullptr && shader_label[0] != '\0';
            if (lc_device != nullptr && lc_device->capture_scope_label_active()) {
                auto pix_label = lc_device->capture_scope_label();
                pix_label.push_back(':');
                if (has_shader_label) {
                    pix_label.append(shader_label);
                } else {
                    pix_label.append("Shader dispatch");
                }
                PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(),
                              "%s", pix_label.c_str());
            } else if (has_shader_label) {
                PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(),
                              "%s", shader_label);
            } else {
                PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(),
                              "Shader dispatch");
            }
        }
#endif
        bind_props->clear();
        auto shader = reinterpret_cast<ComputeShader const *>(cmd->handle());
        auto &&tempBuffer = *buffer_vec;
        buffer_vec++;
        auto cs = static_cast<ComputeShader const *>(shader);
        PrintBuffers print_buffers{};
        size_t captured_begin = 0u;
        size_t captured_end = 0u;
        vstd::span<const uint8_t> captured_is_dynamic;
        auto BeforeDispatch = [&]() {
            bind_props->emplace_back(DescriptorHeapView(device->sampler_heap.get()));
            if (tempBuffer.second > 0) {
                bind_props->emplace_back(BufferView(arg_buffer.buffer, arg_buffer.offset + tempBuffer.first, tempBuffer.second));
            }
            DescriptorHeapView global_heapView(device->global_heap.get());
            vstd::push_back_func(*bind_props, shader->bindless_count(), [&] { return global_heapView; });
            if (cs->captured_can_fast_bind() &&
                (lc_device == nullptr || lc_device->fallback_rtx() == nullptr ||
                 cs->captured_accel_inst_patches().empty())) {
                captured_begin = bind_props->size();
                auto const cap_props = cs->captured_bind_props();
                bind_props->reserve(captured_begin + cap_props.size());
                for (auto const &p : cap_props) {
                    bind_props->emplace_back(p);
                }
                captured_end = bind_props->size();
                for (auto const &patch : cs->captured_accel_inst_patches()) {
                    auto const *inst_buf = patch.accel->GetInstBuffer();
                    (*bind_props)[captured_begin + patch.prop_offset] =
                        inst_buf != nullptr ? BufferView(inst_buf) : BufferView(nullptr, 0u, 0u);
                }
                captured_is_dynamic = cs->captured_prop_is_dynamic();
                Visitor visitor{this, cs->args().data() + cs->arg_bindings().size()};
                decode_cmd(cmd->arguments(), visitor);
            } else {
                Visitor visitor{this, cs->args().data()};
                decode_cmd(shader->arg_bindings(), visitor);
                decode_cmd(cmd->arguments(), visitor);
            }
            if (!shader->printers().empty()) [[unlikely]] {
                bind_printers(print_buffers, EnhancedBarrierTracker::Usage::ComputeUAV, barrier_callback);
            }
        };
        if (cmd->is_indirect()) {
            auto &&t = cmd->indirect_dispatch();
            auto buffer = reinterpret_cast<Buffer *>(t.handle);
            bind_props->emplace_back();
            BeforeDispatch();
            bd->dispatch_compute_indirect(
                cs, *buffer, t.offset, t.max_dispatch_size, *bind_props,
                captured_begin, captured_end, captured_is_dynamic);
        } else if (cmd->is_multiple_dispatch()) {
            size_t bindCount = bind_props->size();
            bind_props->emplace_back();
            BeforeDispatch();
            auto sizes = cmd->dispatch_sizes();
            bd->dispatch_compute(
                cs,
                sizes,
                bindCount,
                *bind_props,
                captured_begin,
                captured_end,
                captured_is_dynamic);
        } else {
            auto &&t = cmd->dispatch_size();
            bind_props->emplace_back(4, make_uint4(t, 0));
            BeforeDispatch();
            bd->dispatch_compute(
                cs,
                t,
                *bind_props,
                captured_begin,
                captured_end,
                captured_is_dynamic);
        }
        if (print_buffers.alloc) [[unlikely]] { read_printers(shader, print_buffers, barrier_callback); }
    }
    void visit(const TextureUploadCommand *cmd) noexcept override {
        flush_all_pending();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Texture upload");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto rt = reinterpret_cast<TextureBase *>(cmd->handle());
        auto copyInfo = CommandBufferBuilder::get_copy_texture_buffer_size(
            rt,
            cmd->size());
        auto bfView = bd->get_cb()->get_alloc()->get_temp_upload_buffer(copyInfo.alignedBufferSize, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        auto uploadBuffer = static_cast<UploadBuffer const *>(bfView.buffer);
        if (copyInfo.bufferSize == copyInfo.alignedBufferSize) {
            uploadBuffer->CopyData(
                bfView.offset,
                {reinterpret_cast<uint8_t const *>(cmd->data()),
                 bfView.byteSize});
        } else {
            size_t bufferOffset = bfView.offset;
            size_t leftedSize = copyInfo.bufferSize;
            auto dataPtr = reinterpret_cast<uint8_t const *>(cmd->data());
            while (leftedSize > 0) {
                uploadBuffer->CopyData(
                    bufferOffset,
                    {dataPtr, copyInfo.copySize});
                dataPtr += copyInfo.copySize;
                leftedSize -= copyInfo.copySize;
                bufferOffset += copyInfo.stepSize;
            }
        }
        bd->copy_buffer_texture(
            bfView,
            rt,
            cmd->offset(),
            cmd->size(),
            cmd->level(),
            CommandBufferBuilder::BufferTextureCopy::BufferToTexture,
            false);
    }
    // D3D12 copies CPU RTV/DSV descriptors at command recording time. Keep
    // the last view for each slot for the lifetime of this command list.
    struct AttachmentView {
        TextureBase *texture{};
        uint32_t level{};
        D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
    };
    struct AttachmentViews {
        std::array<AttachmentView, 8u> colors{};
        std::array<AttachmentView, 2u> depth{};
    };
    luisa::optional<AttachmentViews> views;

    static void validate_color_target(TextureBase *rt, uint32_t level) noexcept {
        LUISA_ASSERT(rt->get_tag() != Resource::Tag::DepthBuffer && rt->get_tag() != Resource::Tag::ExternalDepth &&
                         level < rt->Mip() && (rt->GetResource()->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
                     "Invalid DX raster color attachment or mip.");
    }
    D3D12_CPU_DESCRIPTOR_HANDLE color_view(TextureBase *rt, uint32_t level, uint32_t slot,
                                           bool clearing = false) noexcept {
        if (!views) { views.emplace(AttachmentViews{}); }
        auto &view = views->colors[slot];
        if (view.texture != rt || view.level != level) {
            validate_color_target(rt, level);
            if (!view.cpu.ptr) {
                auto chunk = bd->get_cb()->get_alloc()->rtv_allocator.allocate(1);
                view.cpu = reinterpret_cast<DescriptorHeap *>(chunk.handle)->hCPU(chunk.offset);
            }
#ifdef LUISA_ENABLE_XIR
            if (rt->claim_raster_mip(level) && !clearing) {
                D3D12_DISCARD_REGION region{0u, nullptr, level, 1u};
                bd->get_cb()->cmd_list()->DiscardResource(rt->GetResource(), &region);
            }
#endif
            auto desc = rt->GetRenderTargetDesc(level);
            device->device->CreateRenderTargetView(rt->GetResource(), &desc, view.cpu);
            view.texture = rt;
            view.level = level;
        }
        return view.cpu;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE depth_view(TextureBase *rt, bool clearing, bool read_only = false) noexcept {
        if (!views) { views.emplace(AttachmentViews{}); }
        auto &view = views->depth[read_only];
        if (view.texture != rt) {
            LUISA_ASSERT(rt->get_tag() == Resource::Tag::DepthBuffer || rt->get_tag() == Resource::Tag::ExternalDepth,
                         "Invalid DX raster depth attachment.");
            if (!view.cpu.ptr) {
                auto chunk = bd->get_cb()->get_alloc()->dsv_allocator.allocate(1);
                view.cpu = reinterpret_cast<DescriptorHeap *>(chunk.handle)->hCPU(chunk.offset);
            }
#ifdef LUISA_ENABLE_XIR
            if (rt->claim_raster_mip(0u) && !clearing) {
                bd->get_cb()->cmd_list()->DiscardResource(rt->GetResource(), nullptr);
            }
#endif
            auto desc = rt->GetDepthDesc();
            if (read_only) {
                desc.Flags = D3D12_DSV_FLAG_READ_ONLY_DEPTH;
                if (desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT || desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT) {
                    desc.Flags |= D3D12_DSV_FLAG_READ_ONLY_STENCIL;
                }
            }
            device->device->CreateDepthStencilView(rt->GetResource(), &desc, view.cpu);
            view.texture = rt;
        }
        return view.cpu;
    }

    void visit(const ClearDepthCommand *cmd) noexcept {
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Clear depth");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        flush_all_pending();
        auto rt = reinterpret_cast<TextureBase *>(cmd->handle());
        auto flags = D3D12_CLEAR_FLAG_DEPTH;
        auto format = DepthBuffer::GFXFormatToDepth(rt->Format());
        if (format == DepthFormat::D24S8 || format == DepthFormat::D32S8A24) { flags |= D3D12_CLEAR_FLAG_STENCIL; }
        bd->get_cb()->cmd_list()->ClearDepthStencilView(depth_view(rt, true), flags, cmd->value(), 0u, 0u, nullptr);
    }
    void visit(const ClearRenderTargetCommand *cmd) noexcept {
        flush_all_pending();
        auto rt = reinterpret_cast<TextureBase *>(cmd->handle());
        auto value = cmd->value();
        bd->get_cb()->cmd_list()->ClearRenderTargetView(color_view(rt, cmd->level(), 0u, true), &value.x, 0u, nullptr);
    }
    void visit(const TextureDownloadCommand *cmd) noexcept override {
        flush_all_pending();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Texture download");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto rt = reinterpret_cast<TextureBase *>(cmd->handle());
        auto copyInfo = CommandBufferBuilder::get_copy_texture_buffer_size(
            rt,
            cmd->size());
        auto alloc = bd->get_cb()->get_alloc();
        auto bfView = alloc->get_temp_readback_buffer(copyInfo.alignedBufferSize, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);

        if (copyInfo.alignedBufferSize == copyInfo.bufferSize) {
            alloc->execute_after_complete(
                [bfView,
                 ptr = cmd->data()] {
                    auto rbBuffer = static_cast<ReadbackBuffer const *>(bfView.buffer);
                    size_t bufferOffset = bfView.offset;
                    rbBuffer->CopyData(
                        bufferOffset,
                        {reinterpret_cast<uint8_t *>(ptr), bfView.byteSize});
                });
        } else {
            auto rbBuffer = static_cast<ReadbackBuffer const *>(bfView.buffer);
            size_t bufferOffset = bfView.offset;
            alloc->execute_after_complete(
                [rbBuffer,
                 bufferOffset,
                 dataPtr = reinterpret_cast<uint8_t *>(cmd->data()),
                 copyInfo]() mutable {
                    while (copyInfo.bufferSize > 0) {

                        rbBuffer->CopyData(
                            bufferOffset,
                            {dataPtr, copyInfo.copySize});
                        dataPtr += copyInfo.copySize;
                        copyInfo.bufferSize -= copyInfo.copySize;
                        bufferOffset += copyInfo.stepSize;
                    }
                });
        }
        bd->copy_buffer_texture(
            bfView,
            rt,
            cmd->offset(),
            cmd->size(),
            cmd->level(),
            CommandBufferBuilder::BufferTextureCopy::TextureToBuffer,
            false);
    }
    void visit(const TextureCopyCommand *cmd) noexcept override {
        flush_all_pending();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Texture copy");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto src = reinterpret_cast<TextureBase *>(cmd->src_handle());
        auto dst = reinterpret_cast<TextureBase *>(cmd->dst_handle());
        bd->copy_texture(src, cmd->src_level(), cmd->src_offset(),
                         dst, cmd->dst_level(), cmd->dst_offset(), cmd->size());
    }
    void visit(const TextureToBufferCopyCommand *cmd) noexcept override {
        flush_all_pending();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Texture copy to buffer");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto rt = reinterpret_cast<TextureBase *>(cmd->texture());
        auto bf = reinterpret_cast<Buffer *>(cmd->buffer());
        bd->copy_buffer_texture(
            BufferView{bf, cmd->buffer_offset()},
            rt,
            cmd->texture_offset(),
            cmd->size(),
            cmd->level(),
            CommandBufferBuilder::BufferTextureCopy::TextureToBuffer,
            true);
    }
    void visit(const AccelBuildCommand *cmd) noexcept override {
        if (owns_fallback_accel(cmd->handle())) {
            splice_fallback_build();
            return;
        }
        flush_all_pending();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Accel build");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto accel = reinterpret_cast<TopAccel *>(cmd->handle());
        vstd::optional<BufferView> scratch;
        if (!cmd->update_instance_buffer_only()) {
            scratch.create(BufferView(accel_scratch_buffer, accel_scratch_offsets->first, accel_scratch_offsets->second));
            if (accel->RequireCompact()) {
                update_accel->emplace_back(ButtomCompactCmd{
                    .accel = accel,
                    .offset = accel_scratch_offsets->first,
                    .size = accel_scratch_offsets->second});
            }
            accel_scratch_offsets++;
        }
        accel->Build(
            *state_tracker,
            *bd,
            scratch.has_value() ? scratch.ptr() : nullptr);
        bd->reset_pipeline_state();
    }
    void bottom_build(uint64 handle) {
        flush_all_pending();
        auto accel = reinterpret_cast<BottomAccel *>(handle);
        accel->UpdateStates(
            *state_tracker,
            *bd,
            BufferView(accel_scratch_buffer, accel_scratch_offsets->first, accel_scratch_offsets->second),
            *bottom_accel_data);
        bd->reset_pipeline_state();
        if (accel->RequireCompact()) {
            update_accel->emplace_back(ButtomCompactCmd{
                .accel = accel,
                .offset = accel_scratch_offsets->first,
                .size = accel_scratch_offsets->second});
        }
        accel_scratch_offsets++;
        bottom_accel_data++;
    }
    void visit(const CurveBuildCommand *) noexcept override { /* TODO */
        LUISA_NOT_IMPLEMENTED();
    }
    void visit(const MeshBuildCommand *cmd) noexcept override {
        if (cmd->is_cluster_build()) {
            flush_all_pending();
            auto accel = reinterpret_cast<ClusterAccel *>(cmd->handle());
            accel->BuildClusters(
                *state_tracker,
                *bd,
                BufferView(accel_scratch_buffer,
                           accel_scratch_offsets->first,
                           accel_scratch_offsets->second),
                cmd);
            bd->reset_pipeline_state();
            accel_scratch_offsets++;
            return;
        }
        if (owns_fallback_blas(cmd->handle())) {
            splice_fallback_build();
            return;
        }
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Mesh build");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        bottom_build(cmd->handle());
    }
    void visit(const ProceduralPrimitiveBuildCommand *cmd) noexcept override {
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Procedural build");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        bottom_build(cmd->handle());
    }
    void visit(const BindlessArrayUpdateCommand *cmd) noexcept override {
        flush_all_pending();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(bd->get_cb()->cmd_list(), get_pix_color(), "Bindless-array update");
        auto dispose_pix = vstd::scope_exit([&]() {
            PIXEndEvent(bd->get_cb()->cmd_list());
        });
#endif
        auto arr = reinterpret_cast<BindlessArray *>(cmd->handle());
        cmd->visit_modifications([&](auto const &t) {
            arr->UpdateStates(
                *bd,
                *state_tracker,
                luisa::span{t});
        });
    }
    void visit(const DXCustomCmd *cmd) noexcept {
        cmd->execute(
            device->adapter.Get(),
            device->dxgi_factory.Get(),
            device->device.Get(),
            bd->get_cb()->cmd_list());
        after_custom_cmd(device, bd);
        bd->reset_pipeline_state();
    }
    void visit(const CustomCommand *cmd) noexcept override {
        flush_all_pending();
        switch (cmd->custom_cmd_uuid()) {
            case to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY):
                visit(static_cast<BatchBufferToTextureCopyCommand const *>(cmd));
                break;
            case to_underlying(CustomCommandUUID::RASTER_CLEAR_DEPTH):
                visit(static_cast<ClearDepthCommand const *>(cmd));
                break;
            case to_underlying(CustomCommandUUID::RASTER_CLEAR_RENDER_TARGET):
                visit(static_cast<ClearRenderTargetCommand const *>(cmd));
                break;
            case to_underlying(CustomCommandUUID::RASTER_DRAW_SCENE):
                visit(static_cast<DrawRasterSceneCommand const *>(cmd));
                break;
            case to_underlying(CustomCommandUUID::DX_CUSTOM_DISPATCH):
                visit(static_cast<DXCustomCmd const *>(cmd));
                break;
#ifndef LUISA_ENABLE_XIR
            case to_underlying(CustomCommandUUID::NATIVE_SHADER_DISPATCH):
                encode_native_shader_dispatch(
                    lc_device, bd,
                    static_cast<NativeShaderDispatchCommand const *>(cmd));
                break;
#endif// LUISA_ENABLE_XIR
            // A non-DirectX custom command (`VK_CUSTOM_DISPATCH`, the generic
            // `CUSTOM_DISPATCH`) or an unimplemented UUID: reject it here
            // instead of `static_cast`-ing it to `DXCustomCmd`.
            default:
                LUISA_ERROR(
                    "Custom command not supported by this queue: UUID {} "
                    "(0x{:04x}) is not a DirectX custom command.",
                    luisa::to_string(static_cast<CustomCommandUUID>(cmd->custom_cmd_uuid())),
                    cmd->custom_cmd_uuid());
        }
    }
#ifdef LUISA_ENABLE_XIR
    void encode_raster(const DrawRasterSceneCommand *cmd) noexcept {
        auto shader = reinterpret_cast<XIRRasterShader *>(cmd->handle());
        auto &layout = shader->layout();
        auto &state = cmd->raster_state();
        auto constants = *buffer_vec++;
        auto list = bd->get_cb()->cmd_list();
#ifdef LCDX_ENABLE_WINPIX
        PIXBeginEvent(list, get_pix_color(), "XIR raster draw");
        auto end_event = vstd::scope_exit([&] { PIXEndEvent(list); });
#endif
        raster::Attachments attachments{};
        XIRRasterShader::PipelineKey key{};
        key.state = raster::pipeline_state(state, layout.color_count);
        std::array<D3D12_CPU_DESCRIPTOR_HANDLE, 8u> colors{};
        D3D12_CPU_DESCRIPTOR_HANDLE depth{};
        auto targets = cmd->rtv_texs();
        LUISA_ASSERT(targets.size() <= colors.size(), "Too many DX raster color targets.");
        for (auto i = 0u; i < targets.size(); ++i) {
            auto rt = reinterpret_cast<TextureBase *>(targets[i].handle);
            auto level = targets[i].level;
            raster::Attachments::validate_color(layout, i, TextureBase::ToPixelFormat(rt->Format()));
            for (auto j = 0u; j < i; ++j) { LUISA_ASSERT(targets[j].level != level || reinterpret_cast<TextureBase *>(targets[j].handle)->GetResource() != rt->GetResource(), "Duplicate raster color subresource."); }
            colors[i] = color_view(rt, level, i);
            key.colors[i] = static_cast<DXGI_FORMAT>(rt->Format());
            attachments.add(std::max(1u, rt->Width() >> level), std::max(1u, rt->Height() >> level));
        }
        if (auto target = cmd->dsv_tex(); target.handle != invalid_resource_handle) {
            auto rt = reinterpret_cast<TextureBase *>(target.handle);
            depth = depth_view(rt, false, raster::read_only_depth(state));
            key.depth = static_cast<DXGI_FORMAT>(rt->Format());
            attachments.add(rt->Width(), rt->Height());
            attachments.depth = DepthBuffer::GFXFormatToDepth(rt->Format());
        }
        attachments.validate(layout, *cmd);
        key.mesh = raster::draw_mesh_layout(layout.mesh, cmd->mesh_format());
        LUISA_ASSERT(!state.conservative || device->feature_check.conservative_raster_supported(),
                     "Conservative rasterization is unavailable on this DX12 adapter.");
        auto meshes = cmd->scene();
        if (!raster::has_primitives(*cmd)) { return; }

        auto draw_constants = [](const RasterMesh &mesh) noexcept {
            return make_uint4(mesh.object_id(), mesh.base_instance(), static_cast<uint32_t>(mesh.vertex_offset()), 0u);
        };
        PrintBuffers print_buffers{};
        GraphicsCmdlistBarrierCallback barrier_callback{*bd};
        bind_props->clear();
        bind_props->reserve(shader->properties().size());
        bind_props->emplace_back(3u, draw_constants(meshes.front()));
        bind_props->emplace_back(DescriptorHeapView(device->sampler_heap.get()));
        if (constants.second) {
            bind_props->emplace_back(BufferView{arg_buffer.buffer, arg_buffer.offset + constants.first, constants.second});
        }
        for (auto i = 0u; i < shader->bindless_count(); ++i) {
            bind_props->emplace_back(DescriptorHeapView(device->global_heap.get()));
        }
        Visitor visitor{this, shader->args().data()};
        decode_cmd(shader->bindings(), visitor);
        decode_cmd(cmd->arguments(), visitor);
        if (!shader->printers().empty()) [[unlikely]] {
            bind_printers(print_buffers, EnhancedBarrierTracker::Usage::RasterUAV, barrier_callback);
        }
        LUISA_ASSERT(bind_props->size() == shader->properties().size(), "DX raster binding count mismatch.");
        bd->set_raster_shader(shader, shader->pipeline(key), *bind_props);
        auto previous = &meshes.front();
        list->OMSetRenderTargets(layout.color_count, colors.data(), false, depth.ptr ? &depth : nullptr);
        if (state.stencil_state.enable_stencil) {
            list->OMSetStencilRef(state.stencil_state.reference);
        }
        auto v = cmd->viewport();
        D3D12_VIEWPORT viewport{static_cast<float>(v.start.x), static_cast<float>(v.start.y),
                                static_cast<float>(v.size.x), static_cast<float>(v.size.y), 0.f, 1.f};
        D3D12_RECT scissor{static_cast<LONG>(v.start.x), static_cast<LONG>(v.start.y),
                           static_cast<LONG>(v.start.x + v.size.x), static_cast<LONG>(v.start.y + v.size.y)};
        list->RSSetViewports(1u, &viewport);
        list->RSSetScissorRects(1u, &scissor);
        switch (state.topology) {
            case TopologyType::Point: list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST); break;
            case TopologyType::Line: list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_LINELIST); break;
            case TopologyType::Triangle: list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST); break;
        }
        std::array<D3D12_VERTEX_BUFFER_VIEW, 4u> vertex_views{};
        D3D12_INDEX_BUFFER_VIEW index_view{};
        for (auto &mesh : meshes) {
            if (previous->object_id() != mesh.object_id() || previous->base_instance() != mesh.base_instance() ||
                previous->vertex_offset() != mesh.vertex_offset()) {
                auto data = draw_constants(mesh);
                list->SetGraphicsRoot32BitConstants(0u, 3u, &data, 0u);
            }
            previous = &mesh;
            auto streams = mesh.vertex_buffers();
            auto changed = false;
            for (auto i = 0u; i < streams.size(); ++i) {
                auto &src = streams[i];
                auto &dst = vertex_views[i];
                auto address = reinterpret_cast<const Buffer *>(src.handle())->GetAddress() + src.offset();
                LUISA_ASSERT(src.size() <= UINT32_MAX && src.stride() <= D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES,
                             "DX vertex view exceeds the input-assembler limits.");
                if (dst.BufferLocation != address || dst.SizeInBytes != src.size() || dst.StrideInBytes != src.stride()) {
                    dst = {address, static_cast<UINT>(src.size()), static_cast<UINT>(src.stride())};
                    changed = true;
                }
            }
            if (changed) { list->IASetVertexBuffers(0u, key.mesh.stream_count, vertex_views.data()); }
            auto range = raster::draw_range(mesh);
            if (range.indexed() && range.count) {
                auto address = reinterpret_cast<const Buffer *>(range.handle)->GetAddress() + range.offset;
                constexpr auto format = DXGI_FORMAT_R32_UINT;
                LUISA_ASSERT(range.size_bytes() <= UINT32_MAX, "DX index view is too large.");
                if (index_view.BufferLocation != address || index_view.SizeInBytes != range.size_bytes() ||
                    index_view.Format != format) {
                    index_view = {address, static_cast<UINT>(range.size_bytes()), format};
                    list->IASetIndexBuffer(&index_view);
                }
            }
            if (!range.indexed()) {
                list->DrawInstanced(range.count, mesh.instance_count(), static_cast<uint32_t>(mesh.vertex_offset()), mesh.base_instance());
            } else if (range.count) {
                list->DrawIndexedInstanced(range.count, mesh.instance_count(), 0u, mesh.vertex_offset(), mesh.base_instance());
            }
        }
        if (print_buffers.alloc) [[unlikely]] { read_printers(shader, print_buffers, barrier_callback); }
    }
#endif

    void visit(const DrawRasterSceneCommand *cmd) noexcept {
#ifdef LUISA_ENABLE_XIR
        flush_all_pending();
        encode_raster(cmd);
#else
        LUISA_ERROR("DirectX raster draws require the native XIR profile.");
#endif
    }
};

LCCmdBuffer::LCCmdBuffer(
    Device *device,
    GpuAllocator *resourceAllocator,
    D3D12_COMMAND_LIST_TYPE type)
    : CmdQueueBase{device, CmdQueueTag::MainCmd},
      reorder({}),
      queue(
          device,
          resourceAllocator,
          type) {
}
void LCCmdBuffer::_execute_chunk(
    vstd::span<const luisa::unique_ptr<Command>> commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs,
    vstd::span<const SwapchainPresent> presents,
    size_t max_alloc) {
        auto _hp = luisa::host_profiler::zone("luisa.dx.stream.execute_chunk");
    if (!commands.empty()) {
        luisa::fixed_vector<HostByteRange, 8u> upload_ranges;
        for (auto &&command : commands) {
            if (const auto ul = command_host_upload_range(command.get()); !ul.empty()) {
                upload_ranges.push_back(ul);
            }
        }
        if (!upload_ranges.empty()) {
            uint64_t max_wait_fence = 0u;
            {
                std::lock_guard dl_lck{_host_download_mtx};
                if (!_pending_host_downloads.empty()) {
                    const auto completed = queue.completed_allocator_frame();
                    luisa::compute::erase_host_transfer_if(
                        _pending_host_downloads,
                        [completed](const PendingHostDownload &entry) noexcept {
                            return entry.fence <= completed;
                        });
                    for (const auto &entry : _pending_host_downloads) {
                        for (const auto &ul : upload_ranges) {
                            if (entry.range.overlaps(ul)) {
                                max_wait_fence = std::max(max_wait_fence, entry.fence);
                                break;
                            }
                        }
                    }
                }
            }
            if (max_wait_fence > 0u) {
                queue.wait_allocator_frame(max_wait_fence);
                const auto completed = queue.completed_allocator_frame();
                std::lock_guard dl_lck{_host_download_mtx};
                luisa::compute::erase_host_transfer_if(
                    _pending_host_downloads,
                    [completed](const PendingHostDownload &entry) noexcept {
                        return entry.fence <= completed;
                    });
            }
        }
    }
    auto allocator = queue.create_allocator(max_alloc);
    auto alloc_type = allocator->type();
    bool cmd_list_is_empty = commands.empty();
    luisa::fixed_vector<std::pair<IDXGISwapChain *, bool>, 4> present_swapchains;
    present_swapchains.reserve(presents.size());
    {
        std::unique_lock lck{mtx};
        LCPreProcessVisitor pp_visitor;
        // Software ray tracing: the fallback builds collected by the sizing pass
        // below, replayed here at the position of their build command.
        fallback_builds.clear();
        pp_visitor.lc_device = lc_device;
        pp_visitor.fallback_builds = &fallback_builds;
        pp_visitor.fallback_build_cursor = 0u;
        pp_visitor.arg_vecs = &argVecs;
        pp_visitor.arg_buffer = &argBuffer;
        pp_visitor.bottom_accel_datas = &bottomAccelDatas;
        pp_visitor.accel_offset = &accelOffset;
        argVecs.clear();
        argBuffer.clear();
        bottomAccelDatas.clear();
        accelOffset.clear();

        LCCmdVisitor visitor;
        if (log_callback) {
            visitor.logger = &log_callback;
        } else {
            visitor.logger = nullptr;
        }
        visitor.bind_props = &bindProps;
        visitor.update_accel = &updateAccel;
        visitor.vbv = &vbv;
        visitor.device = device;
        visitor.lc_device = lc_device;
        visitor.pp_visitor = &pp_visitor;
        visitor.fallback_builds = &fallback_builds;
        visitor.fallback_build_cursor = 0u;
        visitor.after_custom_cmd = [](Device *device, CommandBufferBuilder *bd) {
            ID3D12DescriptorHeap *h[2] = {
                device->global_heap->GetHeap(),
                device->sampler_heap->GetHeap()};
            auto cb = bd->get_cb();
            if (cb->get_alloc()->type() != D3D12_COMMAND_LIST_TYPE_COPY) {
                cb->cmd_list()->SetDescriptorHeaps(vstd::array_count(h), h);
            }
        };
        auto cmd_buffer = allocator->get_buffer();
        auto cmd_builder = cmd_buffer->build();
        GraphicsCmdlistBarrierCallback barrier_callback(cmd_builder);
        if (!tracker) {
            if (device->feature_check.enhanced_barriers_supported()) {
                tracker = luisa::make_unique<EnhancedBarrierTrackerImpl>();
            } else {
                tracker = luisa::make_unique<EnhancedBarrierTrackerBackup>();
            }
        }
        tracker->listType = allocator->type();
        visitor.state_tracker = tracker.get();
        pp_visitor.state_tracker = tracker.get();
        visitor.bd = &cmd_builder;
        pp_visitor.bd = &cmd_builder;
        reorder.clear();
        // Reordering is decided once per batch: the visitor groups resource-safe
        // commands into barrier-free layers, or, when the switch is off, keeps
        // strict submission order so batches can be A/B compared in one process.
        reorder.set_enabled(device->command_reorder_enabled());
        size_t uniform_size = 0;
        // Each command starts on a 32-byte boundary. Charge its trailing
        // padding here too, so layer reordering cannot change the total.
        auto account_uniforms = [&](const ShaderDispatchCommandBase &c, auto bindings, size_t validations) {
            size_t size = 0u;
            auto add_size = [&](const Argument &a) {
                if (a.tag == Argument::Tag::UNIFORM) {
                    size = CalcAlign(size, a.uniform.alignment) + c.uniform(a.uniform).size_bytes();
                }
            };
            for (auto &a : bindings) { add_size(a); }
            for (auto &a : c.arguments()) { add_size(a); }
            size = CalcAlign(size, 4u) + validations * sizeof(uint);
            uniform_size += CalcAlign(size, 32u);
        };
        auto account_size = [&](ShaderDispatchCommandBase const *c) {
            auto cs = reinterpret_cast<ComputeShader const *>(c->handle());
            auto bindings = cs->arg_bindings();
            if (!cs->captured_has_uniforms()) { bindings = {}; }
            account_uniforms(*c, bindings, cs->validation_count());
        };
        // Software ray tracing: a fallback build is recorded here - exactly once,
        // because the build mutates the fallback storage planner - and its
        // commands are replayed by the two passes below, where their build command
        // sits.  Their uniform arguments are accounted for in the same order and
        // with the same alignment the preprocessing pass accumulates them with, so
        // the argument buffer the dispatch is bound to stays exactly the size the
        // sizes here promise.
        auto collect_fallback_build = [&](CommandList &&list) {
            LUISA_ASSERT(list.callbacks().empty() && list.presents().empty(),
                         "A fallback build must only contain commands (no callbacks "
                         "or presents), got {} callbacks and {} presents.",
                         list.callbacks().size(), list.presents().size());
              auto cmds = list.steal_commands();
              for (auto &&c : cmds) {
                  if (c->tag() == Command::Tag::EShaderDispatchCommand) {
                      account_size(static_cast<ShaderDispatchCommand const *>(c.get()));
                  } else if (c->tag() == Command::Tag::EBindlessArrayUpdateCommand) {
                      // The software RTX fallback drives the bindless heap of a
                      // TLAS from inside its own build list: the regions a
                      // traversal resolves live there, so the update has to be
                      // ordered with the build kernels.  That list is replayed at
                      // the build command instead of being submitted by the user,
                      // so the command reorder planner never visits this command -
                      // and `Bind()`, the pass that allocates the descriptors and
                      // publishes them into the heap's slot table, would never run
                      // (the table would stay at its default `n_pos` handles).
                      // Run it here, exactly once per collected build.
                      auto *update =
                          static_cast<BindlessArrayUpdateCommand const *>(c.get());
                      auto *array =
                          reinterpret_cast<BindlessArray *>(update->handle());
                      update->visit_modifications([&](auto const &t) {
                          array->Bind(luisa::span{t});
                      });
                  }
              }
            fallback_builds.emplace_back(std::move(cmds));
        };
        auto build_fallback_blas = [&](MeshBuildCommand const *c) {
            return lc_device->fallback_rtx()->build_blas(
                c->handle(),
                lc::fallback_rtx::FallbackRtxDevice::MeshGeometry{
                    .vertex_buffer = c->vertex_buffer(),
                    .vertex_buffer_offset = c->vertex_buffer_offset(),
                    .vertex_stride = c->vertex_stride(),
                    .vertex_buffer_size = c->vertex_buffer_size(),
                    .triangle_buffer = c->triangle_buffer(),
                    .triangle_buffer_offset = c->triangle_buffer_offset(),
                    .triangle_buffer_size = c->triangle_buffer_size()});
        };
        auto build_fallback_accel = [&](AccelBuildCommand const *c) {
            return lc_device->fallback_rtx()->build_accel(
                c->handle(), c->instance_count(), c->modifications(),
                c->update_instance_buffer_only());
        };
        for (auto &&command : commands) {
            // if (command->tag() == Command::Tag::EBindlessArrayUpdateCommand) {
            //     auto cmd = static_cast<BindlessArrayUpdateCommand const *>(command.get());
            //     reinterpret_cast<BindlessArray *>(cmd->handle())->Bind(cmd->modifications());
            // }
            command->accept(reorder);
            switch (command->tag()) {
                case Command::Tag::EShaderDispatchCommand: {
                    account_size(static_cast<ShaderDispatchCommand const *>(command.get()));
                } break;
                case Command::Tag::EMeshBuildCommand: {
                    auto c = static_cast<MeshBuildCommand const *>(command.get());
                    if (pp_visitor.owns_fallback_blas(c->handle())) {
                        collect_fallback_build(build_fallback_blas(c));
                    }
                } break;
                case Command::Tag::EAccelBuildCommand: {
                    auto c = static_cast<AccelBuildCommand const *>(command.get());
                    if (pp_visitor.owns_fallback_accel(c->handle())) {
                        collect_fallback_build(build_fallback_accel(c));
                    }
                } break;
                case Command::Tag::ECustomCommand: {
                    if (static_cast<CustomCommand const *>(command.get())->custom_cmd_uuid() ==
                        to_underlying(CustomCommandUUID::RASTER_DRAW_SCENE)) {
                        auto c = static_cast<DrawRasterSceneCommand const *>(command.get());
                        // A native raster draw binds its uniforms as root 32-bit
                        // constants, so it stages no `_Args`/uniform bytes at all
                        // (and has no `_validate_*` payload): its only cost is the
                        // size it does not add here.
                        if (!c->is_native_shader()) {
#ifdef LUISA_ENABLE_XIR
                            auto rs = reinterpret_cast<const XIRRasterShader *>(c->handle());
                            account_uniforms(*c, rs->bindings(), rs->validation_count());
#else
                            LUISA_ERROR("DirectX raster draws require the native XIR profile.");
#endif
                        }
                    }
                } break;
            }
        }
        // A compaction sync submits the current list and recycles its upload
        // pages. Offsets in argBuffer are local to that list.
        auto flush_uniforms = [&] {
            if (argBuffer.empty()) { return; }
            static_cast<UploadBuffer const *>(visitor.arg_buffer.buffer)
                ->CopyData(visitor.arg_buffer.offset, {argBuffer.data(), argBuffer.size()});
            uniform_size -= CalcAlign(argBuffer.size(), 32u);
            argBuffer.clear();
            visitor.arg_buffer = {};
        };
        auto cmdLists = reorder.command_lists();
        // Layer accounting decides how many barrier boundaries the batch is recorded
        // with, so make it visible when debugging reorder behaviour.
        size_t used_layers = 0u;
        for (auto *head : cmdLists) {
            if (head != nullptr) used_layers++;
        }
        ID3D12DescriptorHeap *h[2] = {
            device->global_heap->GetHeap(),
            device->sampler_heap->GetHeap()};
        tracker->restoreStates.clear();
        if (device->device_settings) {
            auto after_states = device->device_settings->after_states(reinterpret_cast<uint64_t>(this));
            auto before_states = device->device_settings->before_states(reinterpret_cast<uint64_t>(this));
            for (auto &i : before_states) {
                tracker->SetRes(get_resource_view(i.resource),
                                i.sync, i.access, i.texture_layout);
            }
            for (auto &i : after_states) {
                tracker->restoreStates.emplace(
                    reinterpret_cast<Resource const *>(luisa::visit([](auto &&t) { return t.handle; }, i.resource)),
                    EnhancedBarrierTracker::ResotreStates{
                        get_resource_view(i.resource),
                        i.sync,
                        i.access,
                        i.texture_layout});
            }
        }
        if (alloc_type != D3D12_COMMAND_LIST_TYPE_COPY) {
            cmd_buffer->cmd_list()->SetDescriptorHeaps(vstd::array_count(h), h);
        }
        for (auto &&lst : cmdLists) {
            // Clear caches
            pp_visitor.arg_vecs->clear();
            pp_visitor.accel_offset->clear();
            pp_visitor.bottom_accel_datas->clear();
            pp_visitor.build_accel_size = 0;
#ifdef LUISA_ENABLE_XIR
            for (auto i = lst; i != nullptr; i = i->p_next) {
                if (i->cmd) { pp_visitor.prepare_textures(*i->cmd); }
            }
#endif
            // Preprocess: record resources' states
            for (auto i = lst; i != nullptr; i = i->p_next) {
                if (i->cmd)
                    i->cmd->accept(pp_visitor);
            }
            visitor.bottom_accel_data = pp_visitor.bottom_accel_datas->data();
            DefaultBuffer const *accelScratchBuffer;
            if (pp_visitor.build_accel_size) {
                accelScratchBuffer = allocator->allocate_scratch_buffer(pp_visitor.build_accel_size);
                visitor.accel_scratch_offsets = pp_visitor.accel_offset->data();
                visitor.accel_scratch_buffer = accelScratchBuffer;
                tracker->Record(accelScratchBuffer, EnhancedBarrierTracker::Usage::BuildAccelScratch);
            }

            tracker->UpdateState(
                &barrier_callback);
            if (!argBuffer.empty() && !visitor.arg_buffer.buffer) {
                visitor.arg_buffer = allocator->get_temp_upload_buffer(uniform_size, 32u);
            }
            visitor.buffer_vec = pp_visitor.arg_vecs->data();
            // Execute commands
            for (auto i = lst; i != nullptr; i = i->p_next) {
                i->cmd->accept(visitor);
            }
            visitor.flush_all_pending();
            // command->accept(visitor);

            if (!updateAccel.empty()) {
                tracker->Record(
                    BufferView(accelScratchBuffer),
                    EnhancedBarrierTracker::Usage::CopySource);
                tracker->UpdateState(&barrier_callback);
                for (auto &&i : updateAccel) {
                    i.accel.visit([&](auto &&p) {
                        p->FinalCopy(
                            cmd_builder,
                            BufferView(
                                accelScratchBuffer,
                                i.offset,
                                i.size));
                    });
                }
                tracker->RestoreState(&barrier_callback);
                auto local_update_accel = std::move(updateAccel);
                flush_uniforms();
                lck.unlock();
                queue.force_sync(
                    allocator,
                    *cmd_buffer);
                // Both descriptor allocators and the native list were reset.
                visitor.views.reset();
                cmd_builder.reset_pipeline_state();
                for (auto &&i : local_update_accel) {
                    i.accel.visit([&](auto &&p) {
                        p->CheckAccel(cmd_builder);
                    });
                }
                lck.lock();
                if (alloc_type != D3D12_COMMAND_LIST_TYPE_COPY) {
                    cmd_buffer->cmd_list()->SetDescriptorHeaps(vstd::array_count(h), h);
                }
            }
        }
        flush_uniforms();
        LUISA_DEBUG_ASSERT(uniform_size == 0u);

        for (auto &&present : presents) {
            auto swapchain = reinterpret_cast<LCSwapChain *>(present.chain->handle());
            auto &&rt = &swapchain->render_targets[swapchain->frame_index];
            auto img = reinterpret_cast<TextureBase *>(present.frame.handle());
            auto mip = present.frame.level();
            tracker->Record(
                rt,
                EnhancedBarrierTracker::Range(0, 1),
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COPY_DEST,
                D3D12_BARRIER_LAYOUT_COPY_DEST);
            tracker->Record(
                img,
                EnhancedBarrierTracker::Range(mip, 1),
                D3D12_BARRIER_SYNC_COPY,
                D3D12_BARRIER_ACCESS_COPY_SOURCE,
                D3D12_BARRIER_LAYOUT_COPY_SOURCE);
            // tracker->UpdateState(&barrier_callback);
        }
        if (!presents.empty()) {
            tracker->UpdateState(&barrier_callback);
        }
        for (auto &&present : presents) {
            auto swapchain = reinterpret_cast<LCSwapChain *>(present.chain->handle());
            auto &&rt = &swapchain->render_targets[swapchain->frame_index];
            auto img = reinterpret_cast<TextureBase *>(present.frame.handle());
            auto mip = present.frame.level();
            swapchain->frame_index += 1;
            swapchain->frame_index %= swapchain->frame_count;
            D3D12_TEXTURE_COPY_LOCATION sourceLocation;
            sourceLocation.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            sourceLocation.SubresourceIndex = mip;
            D3D12_TEXTURE_COPY_LOCATION destLocation;
            destLocation.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            destLocation.SubresourceIndex = 0;
            sourceLocation.pResource = img->GetResource();
            destLocation.pResource = rt->GetResource();
            cmd_buffer->cmd_list()->CopyTextureRegion(
                &destLocation,
                0, 0, 0,
                &sourceLocation,
                nullptr);
            tracker->Record(
                rt,
                EnhancedBarrierTracker::Range(0, 1),
                D3D12_BARRIER_SYNC_ALL,
                D3D12_BARRIER_ACCESS_COMMON,
                D3D12_BARRIER_LAYOUT_PRESENT);
            present_swapchains.emplace_back(swapchain->swap_chain.Get(), swapchain->vsync);
        }
        tracker->RestoreState(&barrier_callback);
    }
    const auto submitted_fence = queue.execute(
        std::move(allocator), std::move(funcs),
        luisa::span{present_swapchains}, cmd_list_is_empty);
    if (!cmd_list_is_empty) {
        std::lock_guard dl_lck{_host_download_mtx};
        for (auto &&command : commands) {
            if (const auto dl = command_host_download_range(command.get()); !dl.empty()) {
                _pending_host_downloads.push_back(PendingHostDownload{dl, submitted_fence});
            }
        }
        // Prune after every non-empty submission, including download-only batches.
        // Otherwise event-synchronized readback streams retain every record until
        // an unrelated upload or a full stream synchronization happens.
        const auto completed = queue.completed_allocator_frame();
        luisa::compute::erase_host_transfer_if(
            _pending_host_downloads,
            [completed](const PendingHostDownload &entry) noexcept {
                return entry.fence <= completed;
            });
    }
}
void LCCmdBuffer::Execute(
    vstd::span<const luisa::unique_ptr<Command>> commands,
    luisa::vector<luisa::move_only_function<void()>> &&funcs,
    vstd::span<const SwapchainPresent> presents,
    size_t max_alloc) {
        auto _hp = luisa::host_profiler::zone("luisa.dx.stream.execute");
    if (commands.empty()) {
        _execute_chunk(commands, std::move(funcs), presents, max_alloc);
        return;
    }
    size_t cursor = 0u;
    while (cursor < commands.size()) {
        const auto next = find_next_host_transfer_split(
            luisa::span{commands.data(), commands.size()}, cursor);
        const bool is_last = (next == commands.size());
        _execute_chunk(
            commands.subspan(cursor, next - cursor),
            is_last ? std::move(funcs) : luisa::vector<luisa::move_only_function<void()>>{},
            is_last ? presents : vstd::span<const SwapchainPresent>{},
            max_alloc);
        cursor = next;
    }
}
void LCCmdBuffer::Sync() {
    auto _hp = luisa::host_profiler::zone("luisa.dx.stream.sync");
    queue.complete();
    std::lock_guard dl_lck{_host_download_mtx};
    _pending_host_downloads.clear();
}
void LCCmdBuffer::Present(
    LCSwapChain *swapchain,
    TextureBase *img,
    uint mip,
    size_t max_alloc) {
    auto alloc = queue.create_allocator(max_alloc);
    {
        std::lock_guard lck{mtx};
        // swapchain->frame_index = swapchain->swap_chain->GetCurrentBackBufferIndex();
        auto &&rt = &swapchain->render_targets[swapchain->frame_index];
        swapchain->frame_index += 1;
        swapchain->frame_index %= swapchain->frame_count;
        auto cb = alloc->get_buffer();
        auto bd = cb->build();
        auto cmdList = cb->cmd_list();
        {
            D3D12_RESOURCE_BARRIER barriers[2];
            D3D12_RESOURCE_BARRIER &img_barrier = barriers[0];
            D3D12_RESOURCE_BARRIER &rt_barrier = barriers[1];

            rt_barrier = D3D12_RESOURCE_BARRIER{
                .Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                .Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE};
            img_barrier = D3D12_RESOURCE_BARRIER{
                .Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                .Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE};
            rt_barrier.Transition.pResource = rt->GetResource();
            rt_barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
            rt_barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
            rt_barrier.Transition.Subresource = 0;
            img_barrier.Transition.pResource = img->GetResource();
            img_barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
            img_barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            img_barrier.Transition.Subresource = mip;
            bd.get_cb()->cmd_list()->ResourceBarrier(vstd::array_count(barriers), barriers);
        }
        // tracker->Record(
        //     EnhancedBarrierTracker::ResourceView(rt), EnhancedBarrierTracker::Usage::CopyDest);
        // tracker->Record(
        //     EnhancedBarrierTracker::ResourceView(img), EnhancedBarrierTracker::Usage::CopySource);
        // tracker->UpdateState(bd);
        D3D12_TEXTURE_COPY_LOCATION sourceLocation;
        sourceLocation.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        sourceLocation.SubresourceIndex = mip;
        D3D12_TEXTURE_COPY_LOCATION destLocation;
        destLocation.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        destLocation.SubresourceIndex = 0;
        sourceLocation.pResource = img->GetResource();
        destLocation.pResource = rt->GetResource();
        cmdList->CopyTextureRegion(
            &destLocation,
            0, 0, 0,
            &sourceLocation,
            nullptr);
        {
            D3D12_RESOURCE_BARRIER barriers[2];
            D3D12_RESOURCE_BARRIER &img_barrier = barriers[0];
            D3D12_RESOURCE_BARRIER &rt_barrier = barriers[1];

            rt_barrier = D3D12_RESOURCE_BARRIER{
                .Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                .Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE};
            img_barrier = D3D12_RESOURCE_BARRIER{
                .Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                .Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE};
            rt_barrier.Transition.pResource = rt->GetResource();
            rt_barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            rt_barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
            rt_barrier.Transition.Subresource = 0;
            img_barrier.Transition.pResource = img->GetResource();
            img_barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            img_barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
            img_barrier.Transition.Subresource = mip;
            bd.get_cb()->cmd_list()->ResourceBarrier(vstd::array_count(barriers), barriers);
        }
    }
    std::pair<IDXGISwapChain *, bool> sw{swapchain->swap_chain.Get(), swapchain->vsync};
    queue.execute(std::move(alloc), {}, {&sw, 1}, false);
}
void LCCmdBuffer::CompressBC(
    TextureBase *rt,
    uint level,
    luisa::compute::BufferView<uint> const &result,
    bool is_hdr,
    float alpha_importance,
    GpuAllocator *allocator,
    size_t max_alloc) {
    if (!tracker) {
        if (device->feature_check.enhanced_barriers_supported()) {
            tracker = luisa::make_unique<EnhancedBarrierTrackerImpl>();
        } else {
            tracker = luisa::make_unique<EnhancedBarrierTrackerBackup>();
        }
    }
    alpha_importance = std::max<float>(std::min<float>(alpha_importance, 1), 0);// clamp<float>(alpha_importance, 0, 1);
    struct BCCBuffer {
        uint g_mip_level;
        uint g_tex_width;
        uint g_num_block_x;
        uint g_format;
        uint g_mode_id;
        uint g_start_block_id;
        uint g_num_total_blocks;
        float g_alpha_weight;
    };
    uint width = std::max<uint>(1u, rt->Width() >> level);
    uint height = std::max<uint>(1u, rt->Height() >> level);
    uint x_blocks = std::max<uint>(1u, (width + 3u) >> 2u);
    uint y_blocks = std::max<uint>(1u, (height + 3u) >> 2u);
    uint num_blocks = x_blocks * y_blocks;
    uint num_total_blocks = num_blocks;
    static constexpr size_t BLOCK_SIZE = 16;
    if (result.size_bytes() < BLOCK_SIZE * num_blocks) [[unlikely]] {
        LUISA_ERROR("Texture compress output buffer incorrect size!");
    }
    DefaultBuffer back_buffer(
        device,
        BLOCK_SIZE * num_blocks,
        allocator,
        D3D12_RESOURCE_STATE_COMMON);
    auto out_buffer_ptr = reinterpret_cast<Buffer *>(result.handle());
    BufferView outBuffer{
        out_buffer_ptr,
        result.offset_bytes(),
        BLOCK_SIZE * num_blocks};

    constexpr uint MAX_BLOCK_BATCH = 1024u * 32u;
    // Keep command lists bounded for large textures.
    constexpr uint MAX_BATCH = MAX_BLOCK_BATCH;
    auto batch_num = (num_total_blocks + MAX_BATCH - 1u) / MAX_BATCH;
    uint start_block_id = 0;
    for (uint batch = 0; batch < batch_num; batch++) {
        auto target = (batch + 1u) * MAX_BATCH;
        auto alloc = queue.create_allocator(max_alloc);
        {
            std::lock_guard lck{mtx};
            tracker->listType = alloc->type();
            // auto bufferReadState = tracker->ReadState(ResourceReadUsage::Srv);
            auto cmd_buffer = alloc->get_buffer();
            auto cmd_builder = cmd_buffer->build();
            GraphicsCmdlistBarrierCallback barrier_callback(cmd_builder);
            ID3D12DescriptorHeap *h[2] = {
                device->global_heap->GetHeap(),
                device->sampler_heap->GetHeap()};
            cmd_buffer->cmd_list()->SetDescriptorHeaps(vstd::array_count(h), h);

            BCCBuffer cb_data{
                .g_mip_level = level};
            tracker->Record(
                EnhancedBarrierTracker::TexView(rt, level),
                EnhancedBarrierTracker::Usage::ComputeRead);
            // Builtin BC shaders are serialized with a 64-thread block size, while
            // their dispatch argument below is expressed in thread groups (one
            // group handles one or four BC blocks depending on the shader).  The
            // generic DX command builder expects logical thread count and divides
            // by cs->block_size(), so convert explicitly here.
            auto run_compute_shader = [&](ComputeShader const *cs, uint group_count, BufferView const &in_buffer, BufferView const &outBuffer) {
                auto cbuffer = alloc->get_temp_upload_buffer(sizeof(BCCBuffer), D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
                static_cast<UploadBuffer const *>(cbuffer.buffer)->CopyData(cbuffer.offset, {reinterpret_cast<uint8_t const *>(&cb_data), sizeof(BCCBuffer)});
                tracker->Record(
                    in_buffer,
                    EnhancedBarrierTracker::Usage::ComputeRead);
                tracker->Record(
                    outBuffer,
                    EnhancedBarrierTracker::Usage::ComputeUAV);
                tracker->UpdateState(&barrier_callback);
                BindProperty prop[4];
                prop[0] = cbuffer;
                prop[1] = DescriptorHeapView(device->global_heap.get(), rt->GetGlobalSRVIndex());
                prop[2] = in_buffer;
                prop[3] = outBuffer;
                cmd_builder.dispatch_compute(
                    cs,
                    uint3(group_count * cs->block_size().x, 1, 1),
                    {prop, 4});
            };
            if (is_hdr)//bc6
            {
                BufferView err1_buffer{&back_buffer};
                BufferView err2_buffer{outBuffer};
                auto bc6_try_mode_g10 = device->bc6_try_mode_g10.get(device);
                auto bc6_try_mode_le10 = device->bc6_try_mode_le10.get(device);
                auto bc6Encode = device->bc6_encode_block.get(device);
                while (num_blocks > 0 && start_block_id < target) {
                    uint n = std::min<uint>(num_blocks, MAX_BLOCK_BATCH);
                    uint uThreadGroupCount = n;
                    cb_data.g_tex_width = width;
                    cb_data.g_num_block_x = x_blocks;
                    cb_data.g_format = is_hdr ? DXGI_FORMAT_BC6H_UF16 : DXGI_FORMAT_BC7_UNORM;
                    cb_data.g_start_block_id = start_block_id;
                    cb_data.g_alpha_weight = alpha_importance;
                    cb_data.g_num_total_blocks = num_total_blocks;
                    run_compute_shader(
                        bc6_try_mode_g10,
                        std::max<uint>((uThreadGroupCount + 3) / 4, 1),
                        err2_buffer,
                        err1_buffer);
                    for (auto i : vstd::range(10)) {
                        cb_data.g_mode_id = i;
                        run_compute_shader(
                            bc6_try_mode_le10,
                            std::max<uint>((uThreadGroupCount + 1) / 2, 1),
                            ((i & 1) != 0) ? err2_buffer : err1_buffer,
                            ((i & 1) != 0) ? err1_buffer : err2_buffer);
                    }
                    run_compute_shader(
                        bc6Encode,
                        std::max<uint>((uThreadGroupCount + 1) / 2, 1),
                        err1_buffer,
                        err2_buffer);
                    start_block_id += n;
                    num_blocks -= n;
                }

            } else {
                BufferView err1_buffer{outBuffer};
                BufferView err2_buffer{&back_buffer};
                auto bc7Try137Mode = device->bc7_try_mode_137.get(device);
                auto bc7Try02Mode = device->bc7_try_mode_02.get(device);
                auto bc7Try456Mode = device->bc7_try_mode_456.get(device);
                auto bc7Encode = device->bc7_encode_block.get(device);
                while (num_blocks > 0 && start_block_id < target) {
                    uint n = std::min<uint>(num_blocks, MAX_BLOCK_BATCH);
                    uint uThreadGroupCount = n;
                    cb_data.g_tex_width = width;
                    cb_data.g_num_block_x = x_blocks;
                    cb_data.g_format = is_hdr ? DXGI_FORMAT_BC6H_UF16 : DXGI_FORMAT_BC7_UNORM;
                    cb_data.g_start_block_id = start_block_id;
                    cb_data.g_alpha_weight = alpha_importance;
                    cb_data.g_num_total_blocks = num_total_blocks;
                    run_compute_shader(bc7Try456Mode, std::max<uint>((uThreadGroupCount + 3) / 4, 1), err2_buffer, err1_buffer);
                    //137
                    {
                        uint modes[] = {1, 3, 7};
                        for (auto i : vstd::range(vstd::array_count(modes))) {
                            cb_data.g_mode_id = modes[i];
                            run_compute_shader(
                                bc7Try137Mode,
                                uThreadGroupCount,
                                ((i & 1) != 0) ? err2_buffer : err1_buffer,
                                ((i & 1) != 0) ? err1_buffer : err2_buffer);
                        }
                    }
                    //02
                    {
                        uint modes[] = {0, 2};
                        for (auto i : vstd::range(vstd::array_count(modes))) {
                            cb_data.g_mode_id = modes[i];
                            run_compute_shader(
                                bc7Try02Mode,
                                uThreadGroupCount,
                                ((i & 1) != 0) ? err1_buffer : err2_buffer,
                                ((i & 1) != 0) ? err2_buffer : err1_buffer);
                        }
                    }
                    run_compute_shader(
                        bc7Encode,
                        std::max<uint>((uThreadGroupCount + 3) / 4, 1),
                        err2_buffer,
                        err1_buffer);
                    //TODO
                    start_block_id += n;
                    num_blocks -= n;
                }
            }
            tracker->Record(outBuffer, EnhancedBarrierTracker::Usage::CopySource);
            tracker->RestoreState(&barrier_callback);
        }
        if (batch == batch_num - 1) {
            vstd::vector<vstd::function<void()>> callbacks;
            callbacks.emplace_back([back_buffer = std::move(back_buffer)] {});
            queue.execute(std::move(alloc), std::move(callbacks), {}, false);
        } else {
            queue.execute(std::move(alloc), {}, {}, false);
        }
    }
}
}// namespace lc::dx
