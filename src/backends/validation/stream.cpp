#include "device.h"
#include "event.h"
#include "stream.h"
#include "../common/indirect_dispatch_layout.h"
#include "accel.h"
#include "buffer.h"
#include "texture.h"
#include "depth_buffer.h"
#include "bindless_array.h"
#include "mesh.h"
#include "curve.h"
#include "motion_instance.h"
#include "procedural_primitives.h"
#include "raster_shader.h"
#include "shader.h"
#include "swap_chain.h"
#include <luisa/core/logging.h>
#include <luisa/runtime/raster/raster_scene.h>
#include <luisa/runtime/rtx/aabb.h>
#include <luisa/backends/ext/raster_cmd.h>
#include <luisa/runtime/rhi/dstorage_command.h>
// The complete `DStorageFileControl` (access / committed size / reservation
// frontier / growth failure) is needed to check a write destination against the
// state every `DStorageFile` wrapper shares.
#include <luisa/runtime/dstorage.h>
#include <luisa/backends/ext/batch_copy_cmd.h>
#include "../common/texture_transfer.h"

namespace lc::validation {

Stream::Stream(Device *device, uint64_t handle, StreamTag stream_tag)
    : RWResource{handle, Tag::STREAM, false},
      _device{device}, _stream_tag{stream_tag},
      _waited_stream{}, res_usages{} {}

Stream::~Stream() = default;

void Stream::check_align(uint64_t offset, uint64_t align) const noexcept {
    if (_device->underlying_device()->backend_name() == "vk" && offset % align != 0) [[unlikely]] {
        LUISA_WARNING("Buffer offset {} is not aligned to {}.", offset, align);
    }
}

void Stream::set_dstorage_type(DStorageStreamType type) noexcept {
    _dstorage_type = type;
    _has_dstorage_type = true;
}

static std::recursive_mutex stream_global_lock;

void Stream::signal(Event *evt, uint64_t fence) {
    std::lock_guard lck{stream_global_lock};
    evt->signaled[this] = Event::Signaled{fence, _executed_layer};
}

uint64_t Stream::stream_synced_frame(Stream *stream) const noexcept {
    auto iter = _waited_stream.find(stream);
    if (iter == _waited_stream.end()) {
        return stream->synced_layer();
    } else {
        return iter->second;
    }
}

void Stream::wait(Event *evt, uint64_t fence) {
    std::lock_guard lck{stream_global_lock};
    for (auto &&i : evt->signaled) {
        if (fence >= i.second.event_fence) {
            _waited_stream[i.first] = i.second.stream_fence;
        }
    }
}

namespace detail {

static vstd::string usage_name(Usage usage) {
    switch (usage) {
        case Usage::READ:
            return "read";
        case Usage::READ_WRITE:
            return "read and written";
        case Usage::WRITE:
            return "written";
        default:
            return "none";
    }
}

}// namespace detail

void Stream::check_compete() {
    std::lock_guard lck{stream_global_lock};
    for (auto &&iter : res_usages) {
        auto res = iter.first;
        for (auto &&stream_iter : res->info()) {
                // A resource's usage history can outlive another stream that
                // previously accessed it.  Destroying that stream removes its
                // validation record, so treat the stale handle as absent rather
                // than turning a later, unrelated dispatch into a fatal lookup.
                auto other_stream = RWResource::try_get<Stream>(stream_iter.first);
                if (!other_stream || other_stream == this) continue;
            auto synced_frame = stream_synced_frame(other_stream);
            if (stream_iter.second.last_frame > synced_frame) {
                // Texture type
                if (res->non_simultaneous()) {
                    LUISA_ERROR(
                        "Non simultaneous-accessible resource {} is not allowed to be {} by {} and {} by {} simultaneously.",
                        res->get_name(),
                        detail::usage_name(stream_iter.second.usage),
                        other_stream->get_name(),
                        detail::usage_name(iter.second.usage),
                        get_name());
                } else {
#ifndef NDEBUG
                    switch (res->tag()) {
                        case Resource::Tag::BUFFER:
                        case Resource::Tag::TEXTURE:
                        case Resource::Tag::BINDLESS_ARRAY:
                        case Resource::Tag::MESH:
                        case Resource::Tag::CURVE:
                        case Resource::Tag::PROCEDURAL_PRIMITIVE:
                        case Resource::Tag::MOTION_INSTANCE:
                        case Resource::Tag::ACCEL:
                        case Resource::Tag::SWAP_CHAIN:
                        case Resource::Tag::DEPTH_BUFFER:
                        case Resource::Tag::SPARSE_BUFFER:
                        case Resource::Tag::SPARSE_TEXTURE:
                        case Resource::Tag::SPARSE_BUFFER_HEAP:
                        case Resource::Tag::SPARSE_TEXTURE_HEAP:
                            LUISA_VERBOSE(
                                "Simultaneous-accessible resource {} is used to be {} by {} and {} by {} simultaneously.",
                                res->get_name(),
                                detail::usage_name(stream_iter.second.usage),
                                other_stream->get_name(),
                                detail::usage_name(iter.second.usage),
                                get_name());
                            break;
                        default: break;
                    }
#endif
                }
            }
        }
    }
}

void Stream::dispatch() {
    std::lock_guard lck{stream_global_lock};
    _executed_layer++;
    res_usages.clear();
}

void Stream::mark_shader_dispatch(DeviceInterface *dev, ShaderDispatchCommandBase *cmd, bool contain_bindings) {
    size_t arg_idx = 0;
    auto shader = RWResource::get<RWResource>(cmd->handle(), "shader");
    auto mark_handle = [&](uint64_t &handle, Range range, luisa::string_view name) -> std::pair<RWResource *, Usage> {
        auto res = RWResource::try_get<RWResource>(handle);
        if (!res) {
            LUISA_ERROR("Can not find {} in shader dispatch.", name);
        }
        auto usage = dev->shader_argument_usage(cmd->handle(), arg_idx);
        res->set(this, usage, range);
        return {res, usage};
    };
    auto set_arg = [&](Argument &arg) {
        switch (arg.tag) {
            case Argument::Tag::BUFFER: {
                if (arg.buffer.handle == invalid_resource_handle) [[unlikely]] {
                    LUISA_ERROR("Invalid shader dispatch buffer argument.");
                }
                check_align(arg.buffer.offset);
                mark_handle(arg.buffer.handle, Range{arg.buffer.offset, arg.buffer.size}, "buffer");
            } break;
            case Argument::Tag::TEXTURE: {
                if (arg.texture.handle == invalid_resource_handle) [[unlikely]] {
                    LUISA_ERROR("Invalid shader dispatch texture argument.");
                }
                auto tex_usage = mark_handle(arg.texture.handle, Range{arg.texture.level, 1}, "texture");
                if (tex_usage.first->tag() == Resource::Tag::DEPTH_BUFFER && (luisa::to_underlying(tex_usage.second) & luisa::to_underlying(Usage::WRITE)) != 0) {
                    LUISA_ERROR("{} can not be written by kernel.", tex_usage.first->get_name());
                }
            } break;
            case Argument::Tag::BINDLESS_ARRAY: {
                if (arg.bindless_array.handle == invalid_resource_handle) [[unlikely]] {
                    LUISA_ERROR("Invalid shader dispatch bindless argument.");
                }
                mark_handle(arg.bindless_array.handle, Range{}, "bindless_array");
            } break;
            case Argument::Tag::ACCEL: {
                if (arg.accel.handle == invalid_resource_handle) [[unlikely]] {
                    LUISA_ERROR("Invalid shader dispatch accel argument.");
                }
                mark_handle(arg.accel.handle, Range{}, "accel");
            } break;
            default:
                break;
        }
        ++arg_idx;
    };
    if (contain_bindings) {
        for (auto &&i : static_cast<Shader *>(shader)->bound_arguments()) {
            auto arg = luisa::visit(
                [&]<typename T>(T const &a) -> Argument {
                    Argument arg;
                    if constexpr (std::is_same_v<T, Function::BufferBinding>) {
                        arg.tag = Argument::Tag::BUFFER;
                        arg.buffer = a;
                        check_align(arg.buffer.offset);
                    } else if constexpr (std::is_same_v<T, Function::TextureBinding>) {
                        arg.tag = Argument::Tag::TEXTURE;
                        arg.texture = a;
                    } else if constexpr (std::is_same_v<T, Function::BindlessArrayBinding>) {
                        arg.tag = Argument::Tag::BINDLESS_ARRAY;
                        arg.bindless_array = a;
                    } else if constexpr (std::is_same_v<T, Function::AccelBinding>) {
                        arg.tag = Argument::Tag::ACCEL;
                        arg.accel = a;
                    } else {
                        LUISA_ERROR("Binding Contain unwanted variable.");
                    }
                    return arg;
                },
                i);
            set_arg(arg);
        }
    }
    for (auto &&i : cmd->arguments()) {
        set_arg(const_cast<Argument &>(i));
    }
    Stream::mark_handle(cmd->handle(), Usage::READ, Range{});
}

void Stream::mark_handle(uint64_t v, Usage usage, Range range) {
    if (v != invalid_resource_handle) {
        RWResource::get<RWResource>(v)->set(this, usage, range);
    }
}

void Stream::mark_deferred_handle(uint64_t v, Usage usage, Range range) {
    if (v != invalid_resource_handle) {
        RWResource::get<RWResource>(v)->set_deferred(this, usage, range);
    }
}

class CustomDispatchArgumentVisitor : public CustomDispatchCommand::ArgumentVisitor {

private:
    Stream *_stream;

public:
    explicit CustomDispatchArgumentVisitor(Stream *stream) noexcept : _stream{stream} {}
    void visit(const Argument::Buffer &t, Usage usage) noexcept override {
        _stream->mark_handle(t.handle, usage, Range{t.offset, t.size});
    }
    void visit(const Argument::Texture &t, Usage usage) noexcept override {
        _stream->mark_handle(t.handle, usage, Range{t.level, 1});
    }
    void visit(const Argument::Accel &t, Usage usage) noexcept override {
        _stream->mark_handle(t.handle, usage, Range{});
    }
    void visit(const Argument::BindlessArray &t, Usage usage) noexcept override {
        _stream->mark_handle(t.handle, usage, Range{});
    }
};

void Stream::custom(DeviceInterface *dev, Command *cmd) {
    switch (static_cast<CustomCommand *>(cmd)->custom_cmd_uuid()) {
        case to_underlying(CustomCommandUUID::RASTER_CLEAR_DEPTH): {
            auto c = static_cast<ClearDepthCommand *>(cmd);
            mark_handle(c->handle(), Usage::WRITE, Range{});
        } break;
        case to_underlying(CustomCommandUUID::RASTER_CLEAR_RENDER_TARGET): {
            auto c = static_cast<ClearRenderTargetCommand *>(cmd);
            mark_handle(c->handle(), Usage::WRITE, Range{c->level(), 1});
        } break;
        case to_underlying(CustomCommandUUID::RASTER_DRAW_SCENE): {
            auto c = static_cast<DrawRasterSceneCommand *>(cmd);
            // A DSL raster draw carries a `RasterShader` whose root-argument
            // table names every binding and its usage. A native one has no DSL
            // shader at all - its handle is a backend instance that `load_raster`
            // registered as a plain RWResource - and instead packs one `Usage`
            // per non-uniform resource argument into the command (the launcher
            // declared them). Only the per-argument marking differs; the
            // attachment/index-buffer marking below is shared.
            auto native = c->is_native_shader();
            auto shader = native ? nullptr :
                                   RWResource::get<RasterShader>(c->handle(), "raster shader");
            // Only a DSL raster shader can be compiled under the conservative-AOT
            // contract, which downgrades a depth-buffer write to a read; a native
            // draw makes no such declaration, so its depth writes stay an error.
            auto conservative_aot = shader != nullptr && shader->conservative_aot();
            auto dynamic_arguments = c->arguments();
            auto dynamic_index = 0u;
            auto mark_argument = [&](ShaderDispatchCommandBase::Argument argument,
                                     Usage usage) noexcept {
                switch (argument.tag) {
                    case ShaderDispatchCommandBase::Argument::Tag::BUFFER:
                        check_align(argument.buffer.offset);
                        mark_handle(argument.buffer.handle, usage,
                                    Range{argument.buffer.offset, argument.buffer.size});
                        break;
                    case ShaderDispatchCommandBase::Argument::Tag::TEXTURE: {
                        auto texture = RWResource::get<RWResource>(
                            argument.texture.handle, "raster texture");
                        if (texture->tag() == Resource::Tag::DEPTH_BUFFER &&
                            (luisa::to_underlying(usage) &
                             luisa::to_underlying(Usage::WRITE)) != 0u) {
                            if (conservative_aot) {
                                usage = Usage::READ;
                            } else {
                                LUISA_ERROR("{} can not be written by a raster shader.",
                                            texture->get_name());
                            }
                        }
                        mark_handle(argument.texture.handle, usage,
                                    Range{argument.texture.level, 1});
                        break;
                    }
                    case ShaderDispatchCommandBase::Argument::Tag::BINDLESS_ARRAY:
                        mark_handle(argument.bindless_array.handle, usage, Range{});
                        break;
                    case ShaderDispatchCommandBase::Argument::Tag::ACCEL:
                        mark_handle(argument.accel.handle, usage, Range{});
                        break;
                    case ShaderDispatchCommandBase::Argument::Tag::UNIFORM:
                        break;
                }
            };
            if (native) {
                // One declared usage per non-uniform argument, in
                // `arguments()` order - exactly what
                // `NativeShaderLauncher::_plan()` packed into the command.
                auto usages = c->argument_usages();
                auto usage_index = size_t{0u};
                for (auto &&argument : dynamic_arguments) {
                    if (argument.tag == ShaderDispatchCommandBase::Argument::Tag::UNIFORM) {
                        continue;
                    }
                    if (usage_index >= usages.size()) {
                        LUISA_ERROR(
                            "Native raster draw has {} resource argument(s) but "
                            "only {} per-argument usage declaration(s).",
                            dynamic_arguments.size(), usages.size());
                        return;
                    }
                    mark_argument(argument, usages[usage_index++]);
                }
                LUISA_ASSERT(usage_index == usages.size(),
                             "Native raster draw has {} usage declaration(s) for "
                             "{} resource argument(s).",
                             usages.size(), usage_index);
                // The declaration above consumed every dynamic argument; the
                // shared assertion below checks exactly that.
                dynamic_index = static_cast<uint>(dynamic_arguments.size());
            }
            // A native raster draw has no root-argument table (there is no DSL
            // shader), so this loop only ever runs for a DSL raster shader.
            auto root_arguments = shader != nullptr ?
                                      shader->root_arguments() :
                                      luisa::span<const RasterShader::RootArgument>{};
            for (auto &&root : root_arguments) {
                ShaderDispatchCommandBase::Argument argument{};
                if (root.is_bound) {
                    argument = luisa::visit(
                        []<typename T>(const T &binding) noexcept -> ShaderDispatchCommandBase::Argument {
                            using Binding = std::remove_cvref_t<T>;
                            ShaderDispatchCommandBase::Argument result{};
                            if constexpr (std::is_same_v<Binding, Function::BufferBinding>) {
                                result.tag = ShaderDispatchCommandBase::Argument::Tag::BUFFER;
                                result.buffer = binding;
                            } else if constexpr (std::is_same_v<Binding, Function::TextureBinding>) {
                                result.tag = ShaderDispatchCommandBase::Argument::Tag::TEXTURE;
                                result.texture = binding;
                            } else if constexpr (std::is_same_v<Binding, Function::BindlessArrayBinding>) {
                                result.tag = ShaderDispatchCommandBase::Argument::Tag::BINDLESS_ARRAY;
                                result.bindless_array = binding;
                            } else if constexpr (std::is_same_v<Binding, Function::AccelBinding>) {
                                result.tag = ShaderDispatchCommandBase::Argument::Tag::ACCEL;
                                result.accel = binding;
                            } else {
                                LUISA_ERROR_WITH_LOCATION(
                                    "Invalid implicit raster argument binding.");
                            }
                            return result;
                        },
                        root.binding);
                } else {
                    LUISA_ASSERT(dynamic_index < dynamic_arguments.size(),
                                 "Raster dispatch has too few dynamic arguments.");
                    argument = dynamic_arguments[dynamic_index++];
                }
                mark_argument(argument, root.usage);
            }
            LUISA_ASSERT(dynamic_index == dynamic_arguments.size(),
                         "Raster dispatch has {} unexpected dynamic argument(s).",
                         dynamic_arguments.size() - dynamic_index);
            if (c->_dsv_tex.handle != invalid_resource_handle) {
                mark_handle(c->_dsv_tex.handle, Usage::READ_WRITE, Range{0, 1});
            }
            for (auto i = 0u; i < c->_rtv_count; i++) {
                mark_handle(c->_rtv_texs[i].handle, Usage::READ_WRITE,
                            Range{c->_rtv_texs[i].level, 1});
            }
            for (auto &&mesh : c->_scene) {
                for (auto &&vertex : mesh._vertex_buffers) {
                    mark_handle(vertex._handle, Usage::READ,
                                Range{vertex._offset, vertex._size});
                }
                luisa::visit(
                    [&]<typename T>(T &index) {
                        if constexpr (std::is_same_v<T, BufferView<uint>>) {
                            mark_handle(index._handle, Usage::READ,
                                        Range{index.offset_bytes(), index.size_bytes()});
                        }
                    },
                    mesh._index_buffer);
            }
            mark_handle(c->handle(), Usage::READ, Range{});
        } break;

        // Direct-storage requests are validated by `dispatch_dstorage()`; they are
        // not `CustomCommand`s and can never be recorded into this list.
        case to_underlying(CustomCommandUUID::CUSTOM_DISPATCH):
        case to_underlying(CustomCommandUUID::VK_CUSTOM_DISPATCH):
        case to_underlying(CustomCommandUUID::DX_CUSTOM_DISPATCH):
        case to_underlying(CustomCommandUUID::VK_CUDA_LAUNCH_KERNEL): {
            auto c = static_cast<CustomDispatchCommand *>(cmd);
            CustomDispatchArgumentVisitor visitor{this};
            c->traverse_arguments(visitor);
        } break;
        case to_underlying(CustomCommandUUID::NATIVE_SHADER_DISPATCH): {
            // The declared per-argument usages are the synchronization contract
            // (see the header of native_shader_ext.h); mark every resource with
            // them so that misuse is reported like any other dispatch.
            auto c = static_cast<CustomDispatchCommand *>(cmd);
            CustomDispatchArgumentVisitor visitor{this};
            c->traverse_arguments(visitor);
        } break;
        case to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY): {
            auto c = static_cast<BatchBufferToTextureCopyCommand *>(cmd);
            if (c->regions().empty()) { break; }
            const auto buffer = RWResource::get<Buffer>(c->buffer());
            const auto texture = RWResource::get<Texture>(c->texture());
            // Imported resources may not have a tracked size. Always check
            // storage, the declared source range and block alignment.
            luisa::compute::transfer::validate_batch(
                *c, buffer->size_bytes() ? buffer->size_bytes() : SIZE_MAX,
                texture->mip_levels() ? texture->mip_levels() : 32u,
                pixel_format_to_storage(texture->format()));
            if (texture->size().x != 0u) {
                for (auto const &r : c->regions()) {
                    static_cast<void>(luisa::compute::transfer::layout(*c, r, texture->size()));
                }
            }
            CustomDispatchArgumentVisitor visitor{this};
            c->traverse_arguments(visitor);
        } break;
        default: break;
    }
}

void Stream::_validate_dstorage_dispatch(DStorageCommandList const &list) noexcept {
      // ---- shared direct-storage validation ---------------------------------
      // One helper block for every command of the list, so the single-read form
      // (`DStorageReadCommand`) and the batched form (`DStorageReadBatchCommand`)
      // run exactly the same checks.
    //
    // The source and destination handles must be registered resources
    // of the matching kind, and the addressed range must fit inside the
    // resource.  Byte sizes / mip counts are only checked when the
    // creating call recorded them (see `lc::validation::Buffer` /
    // `lc::validation::Texture`).
    auto require_tag = [&](uint64_t handle, Resource::Tag expected,
                           luisa::string_view what) -> RWResource * {
        if (handle == invalid_resource_handle) { return nullptr; }
        auto *res = RWResource::try_get<RWResource>(handle);
        if (res == nullptr) {
            LUISA_ERROR("DStorage {} handle {} is not a "
                        "registered resource.",
                        what, handle);
        }
        if (res->tag() != expected) {
            LUISA_ERROR("DStorage {} handle {} has resource "
                        "tag {}, but {} is required.",
                        what, handle,
                        luisa::to_underlying(res->tag()),
                        luisa::to_underlying(expected));
        }
        return res;
    };
    auto check_texture_region = [&](Resource::Tag expected, uint64_t handle,
                                    uint level, uint32_t const *offset,
                                    uint32_t const *size, luisa::string_view what) {
        auto *res = require_tag(handle, expected, what);
        if (res == nullptr) { return; }
        auto *tex = static_cast<Texture *>(res);
        auto any_zero = size[0] == 0u || size[1] == 0u || size[2] == 0u;
        if (auto levels = tex->mip_levels(); levels != 0u && !any_zero) {
            if (level >= levels) {
                LUISA_ERROR("DStorage {} handle {} addresses mip "
                            "level {}, but the texture has {} level(s).",
                            what, handle, level, levels);
            }
            auto mip = luisa::max(tex->size() >> level, 1u);
            auto region_offset = uint3{offset[0], offset[1], offset[2]};
            auto region_size = uint3{size[0], size[1], size[2]};
            // Bounds are per-axis `offset > mip || size > mip - offset`: `offset +
            // size` would wrap a hostile `uint32`/`uint` pair into a small value
            // and accept a region that is not inside the mip at all.
            if (region_offset.x > mip.x || region_size.x > mip.x - region_offset.x ||
                region_offset.y > mip.y || region_size.y > mip.y - region_offset.y ||
                region_offset.z > mip.z || region_size.z > mip.z - region_offset.z) {
                LUISA_ERROR("DStorage {} region ({} + {}) exceeds "
                            "mip {} of handle {} (size {}).",
                            what, region_offset, region_size, level, handle, mip);
            }
        }
    };
    // A sparse-tile DStorage request must address a real sparse texture.  Validation
    // registers a sparse texture as a `TEXTURE` (so every existing texture check
    // keeps working) and records `is_sparse()` on it; requiring both keeps a normal
    // texture out of the sparse branches, which the resource tag alone cannot do.
    auto require_sparse_texture = [&](uint64_t handle,
                                      luisa::string_view what) -> Texture * {
        auto *res = require_tag(handle, Resource::Tag::TEXTURE, what);
        if (res == nullptr) { return nullptr; }
        auto *tex = static_cast<Texture *>(res);
        if (!tex->is_sparse()) [[unlikely]] {
            LUISA_ERROR("DStorage {} handle {} is a normal texture, but a "
                        "sparse texture is required.",
                        what, handle);
        }
        return tex;
    };
    // A texture/mip source describes the external bytes of *this* storage; a
    // request for another storage would reinterpret the texels.
    auto check_texture_source_storage = [&](Texture *tex, uint64_t handle,
                                            PixelStorage storage,
                                            luisa::string_view what) {
        if (tex == nullptr) { return; }
        if (auto recorded = pixel_format_to_storage(tex->format());
            recorded != storage) [[unlikely]] {
            LUISA_ERROR("DStorage {} handle {} stores {} but the texture has "
                        "format {} (storage {}).",
                        what, handle, luisa::to_underlying(storage),
                        luisa::to_underlying(tex->format()),
                        luisa::to_underlying(recorded));
        }
    };
    auto check_buffer_range = [&](uint64_t handle, size_t offset, size_t size,
                                  luisa::string_view what) {
        auto *res = require_tag(handle, Resource::Tag::BUFFER, what);
        if (res == nullptr) { return; }
        auto *buffer = static_cast<Buffer *>(res);
        if (auto bytes = buffer->size_bytes(); bytes != 0u) {
            if (offset > bytes || size > bytes - offset) {
                LUISA_ERROR("DStorage {} (handle {}, offset {}, "
                            "size {}) exceeds the buffer size {}.",
                            what, handle, offset, size, bytes);
            }
        }
    };
    // Destination ranges recorded by the command currently being validated.
    // They are merged into `_dstorage_range_check` (the dispatch-wide set) once
    // that command is done, so a *batch* may write the same bytes several
    // times while an `UnorderedDestinations` batch may not (see
    // `validate_dstorage_desc`).
    luisa::vector<std::pair<uint64_t, Range>> dstorage_cmd_ranges;
    auto dstorage_flush_cmd_ranges = [&] {
        for (auto &&r : dstorage_cmd_ranges) {
            _dstorage_range_check.try_emplace(r.first).first->second.emplace_back(r.second);
        }
        dstorage_cmd_ranges.clear();
    };
    auto log_read_conflict = [](uint64_t handle, Range previous, Range current) {
        LUISA_ERROR("Resource {} read conflict from range: ({}, {}) to ({}, {})",
                    RWResource::get<RWResource>(handle)->get_name(),
                    previous.min, previous.max, current.min, current.max);
    };
    // `same_command_overlap_is_error` is true for a single read (which owns one
    // destination range) and for an `UnorderedDestinations` batch; an ordered
    // batch keeps record semantics and may legitimately rewrite earlier bytes.
    auto validate_dstorage_desc = [&](const DStorageReadCommand::Source &source,
                                      const DStorageReadCommand::Request &request,
                                      bool same_command_overlap_is_error) {
        luisa::visit(
            [&](auto const &t) {
                using T = std::remove_cvref_t<decltype(t)>;
                require_tag(t.handle,
                            std::is_same_v<T, DStorageReadCommand::FileSource>
                                ? Resource::Tag::DSTORAGE_FILE
                                : Resource::Tag::DSTORAGE_PINNED_MEMORY,
                            std::is_same_v<T, DStorageReadCommand::FileSource>
                                ? "file source"
                                : "pinned-memory source");
                mark_handle(t.handle, Usage::READ, Range{});
            },
            source);
        auto check_dst_range = [&](uint64_t handle, Range range) {
            // A conflict with an earlier command of this dispatch is always an
            // error: the two would race for the same bytes.
            if (auto iter = _dstorage_range_check.find(handle);
                iter != _dstorage_range_check.end()) {
                for (auto &&i : iter->second) {
                    if (Range::collide(i, range)) {
                        log_read_conflict(handle, i, range);
                    }
                }
            }
            // A conflict inside the command being validated is only an error
            // when the caller promised disjoint destinations.
            if (same_command_overlap_is_error) {
                for (auto &&i : dstorage_cmd_ranges) {
                    if (i.first == handle && Range::collide(i.second, range)) {
                        log_read_conflict(handle, i.second, range);
                    }
                }
            }
            dstorage_cmd_ranges.emplace_back(handle, range);
        };
        luisa::visit(
            [&]<typename T>(T const &t) {
                if constexpr (std::is_same_v<DStorageReadCommand::BufferRequest, T>) {
                    check_buffer_range(t.handle, t.offset_bytes, t.size_bytes,
                                       "buffer destination");
                    mark_handle(t.handle, Usage::WRITE, Range{t.offset_bytes, t.size_bytes});
                    check_dst_range(t.handle, Range{t.offset_bytes, t.size_bytes});
                } else if constexpr (std::is_same_v<DStorageReadCommand::TextureRequest, T>) {
                    check_texture_region(Resource::Tag::TEXTURE, t.handle, t.level,
                                         t.offset, t.size, "texture destination");
                    mark_handle(t.handle, Usage::WRITE, Range{t.level, 1});
                    check_dst_range(t.handle, Range{t.level, 1});
                } else if constexpr (std::is_same_v<DStorageReadCommand::MultiSubresourceTextureRequest, T>) {
                    // A mip chain writes `level_count` whole subresources, one per level.
                    auto *chain = require_tag(t.handle, Resource::Tag::TEXTURE,
                                              "multi-subresource texture destination");
                    auto chain_levels = chain == nullptr ? 0u :
                                                           static_cast<Texture *>(chain)->mip_levels();
                    for (auto i = 0u; i < t.level_count; i++) {
                        auto level = t.first_level + i;
                        if (chain_levels != 0u && level >= chain_levels) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "DStorage mip-chain request covers level {} but the texture "
                                "has {} level(s).",
                                level, chain_levels);
                        }
                        mark_handle(t.handle, Usage::WRITE, Range{level, 1});
                        check_dst_range(t.handle, Range{level, 1});
                    }
                } else if constexpr (std::is_same_v<DStorageReadCommand::SparseTileRequest, T>) {
                    auto *sparse = require_sparse_texture(
                        t.handle, "sparse-tile texture destination");
                    auto sparse_levels = sparse == nullptr ? 0u :
                                                             sparse->mip_levels();
                    if (sparse_levels != 0u && t.level >= sparse_levels) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "DStorage sparse-tile request addresses level {} but the "
                            "texture has {} level(s).",
                            t.level, sparse_levels);
                    }
                    mark_handle(t.handle, Usage::WRITE, Range{t.level, 1});
                    check_dst_range(t.handle, Range{t.level, 1});
                }
            },
            request);
    };

    // ---- shared direct-storage *write* validation --------------------------
    // A write command moves bytes out of the device, so it is validated in two
    // parts: its device source is a read (exact buffer/texture/sparse range) and
    // its destination is a write of the *pre-reservation* data range plus the
    // zero-fill gap a growing request would expose.  The checked arithmetic and
    // the ordered/unordered overlap policy live in `dstorage_write_plan.h`, so
    // validation and the later backend engines reject exactly the same requests.
    //
    // Nothing here reserves, grows or commits: the reservation transaction stays
    // the backend's job, and the validation layer neither locks the device nor
    // participates in it.
    auto dstorage_direction_name = [&]() noexcept -> luisa::string_view {
        if (!_has_dstorage_type) { return "a non-DirectStorage stream"; }
        return _dstorage_type == DStorageStreamType::Download
                   ? luisa::string_view{"a DirectStorage Download stream"}
                   : luisa::string_view{"a DirectStorage Upload stream"};
    };
    auto require_download_direction = [&](luisa::string_view command) {
        if (!_has_dstorage_type ||
            _dstorage_type != DStorageStreamType::Download) [[unlikely]] {
            LUISA_ERROR_WITH_LOCATION(
                "{} may only be submitted to a DirectStorage Download stream, but "
                "this stream is {}.",
                command, dstorage_direction_name());
        }
    };
      // The mirror image of the download guard: a read is only meaningful on an
      // Upload stream, and the frontend must not be the only place that says so.
      auto require_upload_direction = [&](luisa::string_view command) {
          if (!_has_dstorage_type ||
              _dstorage_type != DStorageStreamType::Upload) [[unlikely]] {
              LUISA_ERROR_WITH_LOCATION(
                  "{} may only be submitted to a DirectStorage Upload stream, but "
                  "this stream is {}.",
                  command, dstorage_direction_name());
          }
      };
    auto validate_dstorage_write =
        [&](DStorageWriteCommand::Source const &source,
            DStorageWriteCommand::Destination const &destination,
            DStorageWriteRangeSet &ranges, luisa::string_view command) {
            // ---- source: a device range that is read -----------------------
            // A source that moves bytes must name a real handle: an invalid one is
            // rejected here instead of silently skipping every resource check.  The
            // single exception is a *zero-byte* buffer source, which is a no-op.
            luisa::visit(
                [&]<typename T>(T const &s) {
                    using S = std::remove_cvref_t<T>;
                    if constexpr (std::is_same_v<S, DStorageWriteCommand::BufferSource>) {
                        if (s.handle == invalid_resource_handle) {
                            if (s.size_bytes == 0u) { return; }
                            LUISA_ERROR_WITH_LOCATION(
                                "{} buffer source carries no handle but moves {} "
                                "byte(s).",
                                command, s.size_bytes);
                        }
                        check_buffer_range(s.handle, s.offset_bytes, s.size_bytes,
                                           "buffer source");
                        mark_handle(s.handle, Usage::READ,
                                    Range{s.offset_bytes, s.size_bytes});
                    } else if constexpr (std::is_same_v<S, DStorageWriteCommand::TextureSource>) {
                        if (s.handle == invalid_resource_handle) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "{} texture source carries no handle.", command);
                        }
                        check_texture_region(Resource::Tag::TEXTURE, s.handle,
                                             s.level, s.offset, s.size,
                                             "texture source");
                        auto *tex = RWResource::try_get<RWResource>(s.handle);
                        check_texture_source_storage(
                            tex == nullptr ? nullptr : static_cast<Texture *>(tex),
                            s.handle, s.storage, "texture source");
                        mark_handle(s.handle, Usage::READ, Range{s.level, 1u});
                    } else if constexpr (std::is_same_v<S, DStorageWriteCommand::MultiSubresourceTextureSource>) {
                        if (s.handle == invalid_resource_handle) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "{} multi-subresource texture source carries no "
                                "handle.",
                                command);
                        }
                        // The layout contract is checked *before* any level is
                        // iterated: a hostile `level_count` must never drive the loop.
                        if (auto reject = dstorage_check_multi_subresource_write_layout(s);
                            reject != DStorageWriteReject::None) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "{} multi-subresource texture source is invalid: {}.",
                                command, dstorage_write_reject_name(reject));
                        }
                        auto *res = require_tag(s.handle, Resource::Tag::TEXTURE,
                                                "multi-subresource texture source");
                        auto *chain = res == nullptr ? nullptr : static_cast<Texture *>(res);
                        auto levels = chain == nullptr ? 0u : chain->mip_levels();
                        check_texture_source_storage(
                            chain, s.handle, s.storage,
                            "multi-subresource texture source");
                        for (auto i = 0u; i < s.level_count; i++) {
                            auto level = s.first_level + i;
                            if (levels != 0u && level >= levels) [[unlikely]] {
                                LUISA_ERROR_WITH_LOCATION(
                                    "{} mip chain covers level {} but the texture "
                                    "has {} level(s).",
                                    command, level, levels);
                            }
                            mark_handle(s.handle, Usage::READ, Range{level, 1u});
                        }
                    } else if constexpr (std::is_same_v<S, DStorageWriteCommand::SparseTileSource>) {
                        auto const &r = s.request;
                        if (r.handle == invalid_resource_handle) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "{} sparse-tile source carries no handle.", command);
                        }
                        auto *sparse = require_sparse_texture(r.handle,
                                                              "sparse-tile source");
                        if (sparse != nullptr) {
                            // The source describes the *actual* sparse resource:
                            // storage, tile shape, tile stride, mip and grid must
                            // all agree, otherwise the packed output would not be
                            // the layout the caller was promised.
                            if (pixel_format_to_storage(sparse->format()) != r.storage) [[unlikely]] {
                                LUISA_ERROR_WITH_LOCATION(
                                    "{} sparse-tile source stores {} but the sparse "
                                    "texture has format {} (storage {}).",
                                    command, luisa::to_underlying(r.storage),
                                    luisa::to_underlying(sparse->format()),
                                    luisa::to_underlying(pixel_format_to_storage(sparse->format())));
                            }
                            auto shape = uint3{s.tile_shape[0], s.tile_shape[1],
                                               s.tile_shape[2]};
                            if (luisa::any(shape != sparse->tile_size())) [[unlikely]] {
                                LUISA_ERROR_WITH_LOCATION(
                                    "{} sparse-tile shape ({}, {}, {}) does not match "
                                    "the resource's tile shape ({}, {}, {}).",
                                    command, shape.x, shape.y, shape.z,
                                    sparse->tile_size().x, sparse->tile_size().y,
                                    sparse->tile_size().z);
                            }
                            // The *effective* source stride is compared with a known
                            // resource stride: a source stride of 0 means "the 64 KiB
                            // sparse contract", so it must not silently accept a
                            // resource whose own tile stride is something else.
                            auto resource_stride = sparse->tile_size_bytes();
                            auto source_stride = s.tile_size_bytes != 0u ?
                                                     s.tile_size_bytes :
                                                     dstorage_sparse_tile_size;
                            if (resource_stride != 0u &&
                                resource_stride != source_stride) [[unlikely]] {
                                LUISA_ERROR_WITH_LOCATION(
                                    "{} sparse-tile stride {} does not match the "
                                    "resource's tile size {}.",
                                    command, source_stride, resource_stride);
                            }
                            auto levels = sparse->mip_levels();
                            auto size = sparse->size();
                            if (levels != 0u && luisa::any(size != uint3{0u})) {
                                auto tile_offset = uint3{r.tile_offset[0],
                                                         r.tile_offset[1],
                                                         r.tile_offset[2]};
                                auto tile_count = uint3{r.tile_count[0],
                                                        r.tile_count[1],
                                                        r.tile_count[2]};
                                if (auto reject = dstorage_check_sparse_tile_grid(
                                        size, shape, levels, r.level,
                                        tile_offset, tile_count);
                                    reject != DStorageWriteReject::None) [[unlikely]] {
                                    LUISA_ERROR_WITH_LOCATION(
                                        "{} sparse-tile box (offset {}, count {}) is "
                                        "not inside the tile grid of level {}: {}.",
                                        command, tile_offset, tile_count, r.level,
                                        dstorage_write_reject_name(reject));
                                }
                            }
                        }
                        // DX retains the native sparse resource and its residency
                        // proof until CopyTiles completes.  Record that fact on
                        // this use itself; ordinary commands in the same or a
                        // later frame remain subject to the strict lifetime rule.
                        if (_device->underlying_device()->backend_name() == "dx") {
                            mark_deferred_handle(r.handle, Usage::READ,
                                                 Range{r.level, 1u});
                        } else {
                            mark_handle(r.handle, Usage::READ, Range{r.level, 1u});
                        }
                    }
                },
                source);

            // ---- destination: the checked pre-reservation range ------------
            auto state = DStorageWriteDestinationState{};
            void *dstorage_host_pointer = nullptr;
            if (auto file = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
                auto *res = require_tag(file->handle, Resource::Tag::DSTORAGE_FILE,
                                        "file destination");
                if (res != nullptr && !res->dstorage_writable()) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "{} file destination was created {} and needs write access.",
                        command, dstorage_file_access_name(res->dstorage_access()));
                }
                // A destination without the handle's shared control block cannot
                // be verified (access/growth), so it is fail-closed.
                if (file->control == nullptr ||
                    file->control->handle() != file->handle) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "{} file destination (handle {}) does not carry the "
                        "handle's shared DStorageFileControl, so its access and "
                        "growth state cannot be verified; the request is rejected.",
                        command, file->handle);
                }
                state = dstorage_write_destination_state(*file->control);
            } else if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
                auto *res = require_tag(append->handle, Resource::Tag::DSTORAGE_FILE,
                                        "append destination");
                if (res != nullptr && !res->dstorage_writable()) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "{} append destination was created {} and needs write access.",
                        command, dstorage_file_access_name(res->dstorage_access()));
                }
                if (append->control == nullptr ||
                    append->control->handle() != append->handle) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "{} append destination (handle {}) does not carry the "
                        "handle's shared DStorageFileControl, so its access and "
                        "growth state cannot be verified; the request is rejected.",
                        command, append->handle);
                }
                if (append->receipt == nullptr) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "{} append destination has no receipt; the reservation "
                        "could not be published.",
                        command);
                }
                state = dstorage_write_destination_state(*append->control);
            } else if (luisa::holds_alternative<DStorageWriteCommand::MemoryDestination>(destination)) {
                auto const &memory = luisa::get<DStorageWriteCommand::MemoryDestination>(destination);
                if (memory.handle == invalid_resource_handle) [[unlikely]] {
                    LUISA_ERROR_WITH_LOCATION(
                        "{} host-memory destination carries no handle; a pinned/"
                        "allocated DStorageHostMemory handle is required (raw caller "
                        "memory uses a RawMemoryDestination).",
                        command);
                }
                auto *res = require_tag(memory.handle, Resource::Tag::DSTORAGE_PINNED_MEMORY,
                                        "host-memory destination");
                if (res != nullptr) {
                    if (!dstorage_host_memory_is_cpu_readable(res->dstorage_usage())) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "{} host destination has {} usage; only Download or "
                            "Bidirectional memory can be a download destination.",
                            command, dstorage_host_memory_usage_name(res->dstorage_usage()));
                    }
                    state.known = true;
                    state.handle = memory.handle;
                    state.access = dstorage_host_memory_access(res->dstorage_usage());
                    state.committed_size_bytes = res->dstorage_host_size();
                    state.reserved_size_bytes = res->dstorage_host_size();
                    dstorage_host_pointer = res->dstorage_host_ptr();
                }
            }

            auto plan = DStorageWritePlan{};
            // The plan is checked against the *tentative* frontier this dispatch has
            // planned so far (a second append of one file must start where the first
            // one would end) and, when it grows, only the cursor advances - no
            // `DStorageFileControl` is reserved, zeroed or committed here.
            if (auto reject = _dstorage_write_cursor.plan_write(source, destination, state, plan);
                reject != DStorageWriteReject::None) [[unlikely]] {
                // `plan.data_size_bytes` is only assigned once the source checks
                // passed, so the diagnostic reports the source's own checked size
                // (and whether that size overflowed) instead of a value that was
                // never set.
                auto source_bytes = DStorageWriteCommand::required_source_size_bytes(source);
                LUISA_ERROR_WITH_LOCATION(
                    "{} is rejected before submission: {} (source {} byte(s){}, "
                    "destination offset {}, capacity {}, committed/bound {}).",
                    command, dstorage_write_reject_name(reject), source_bytes,
                    DStorageWriteCommand::source_size_overflow(source) ?
                        ", a size that overflows size_t" :
                        "",
                    plan.data_offset_bytes,
                    DStorageWriteCommand::destination_capacity_bytes(destination),
                    state.committed_size_bytes);
            }
            // A zero-byte buffer request is a no-op: it records no destination
            // range, so it cannot conflict with anything.
            if (plan.no_op) { return; }

            // ---- record the destination ranges -----------------------------
            // The set is the *command's*: `UnorderedDestinations` is a promise about
            // the entries of one batch, never about two separate commands.
            auto record = [&](DStorageWriteRange range) {
                if (range.size_bytes == 0u) { return; }
                if (auto *conflict = ranges.add(range)) {
                    LUISA_ERROR_WITH_LOCATION(
                        "{} destination ranges overlap illegally: the {} range "
                        "({}, {} byte(s)) collides with an earlier {} range "
                        "({}, {} byte(s)) of {} destination {}. An "
                        "UnorderedDestinations batch promises pairwise disjoint "
                        "destinations; ordered writes may overlap.",
                        command, range.zero_fill ? "zero-fill" : "data",
                        range.offset_bytes, range.size_bytes,
                        conflict->zero_fill ? "zero-fill" : "data",
                        conflict->offset_bytes, conflict->size_bytes,
                        conflict->has_address ? "raw host" : "handle",
                        conflict->has_address ? conflict->address : conflict->key);
                }
            };
            auto record_handle = [&](uint64_t key) {
                auto data = DStorageWriteRange{};
                data.key = key;
                data.offset_bytes = plan.data_offset_bytes;
                data.size_bytes = plan.data_size_bytes;
                record(data);
                auto fill = DStorageWriteRange{};
                fill.key = key;
                fill.offset_bytes = plan.zero_fill_offset_bytes;
                fill.size_bytes = plan.zero_fill_size_bytes;
                fill.zero_fill = true;
                record(fill);
            };
            auto record_raw = [&](void *data_pointer) {
                auto push = [&](size_t offset_bytes, size_t size_bytes,
                                bool zero_fill) {
                    if (size_bytes == 0u) { return; }
                    DStorageWriteRange range{};
                    if (!dstorage_write_raw_range(data_pointer, offset_bytes,
                                                  size_bytes, zero_fill,
                                                  range)) [[unlikely]] {
                        LUISA_ERROR_WITH_LOCATION(
                            "{} raw host destination interval ({} + {}) overflows "
                            "the address space.",
                            command, offset_bytes, size_bytes);
                    }
                    record(range);
                };
                push(plan.data_offset_bytes, plan.data_size_bytes, false);
                push(plan.zero_fill_offset_bytes, plan.zero_fill_size_bytes, true);
            };
            auto record_host = [&](uint64_t key, void *base_pointer) {
                auto push = [&](size_t offset_bytes, size_t size_bytes,
                                bool zero_fill) {
                    if (size_bytes == 0u) { return; }
                    DStorageWriteRange range{};
                    if (base_pointer != nullptr) {
                        if (!dstorage_write_raw_range(base_pointer, offset_bytes,
                                                      size_bytes, zero_fill,
                                                      range)) [[unlikely]] {
                            LUISA_ERROR_WITH_LOCATION(
                                "{} registered host destination interval ({} + {}) "
                                "overflows the address space.",
                                command, offset_bytes, size_bytes);
                        }
                        // Keep both identities: another view may use the same
                        // registered handle, a different handle of the same
                        // allocation, or a raw pointer into that allocation.
                        range.key = key;
                    } else {
                        range.key = key;
                        range.offset_bytes = offset_bytes;
                        range.size_bytes = size_bytes;
                        range.zero_fill = zero_fill;
                    }
                    record(range);
                };
                push(plan.data_offset_bytes, plan.data_size_bytes, false);
                push(plan.zero_fill_offset_bytes, plan.zero_fill_size_bytes, true);
            };
            if (auto file = luisa::get_if<DStorageWriteCommand::FileDestination>(&destination)) {
                mark_handle(file->handle, Usage::WRITE,
                            Range{plan.data_offset_bytes, plan.data_size_bytes});
                if (plan.zero_fills()) {
                    mark_handle(file->handle, Usage::WRITE,
                                Range{plan.zero_fill_offset_bytes,
                                      plan.zero_fill_size_bytes});
                }
                record_handle(file->handle);
            } else if (auto append = luisa::get_if<DStorageWriteCommand::AppendFileDestination>(&destination)) {
                mark_handle(append->handle, Usage::WRITE,
                            Range{plan.data_offset_bytes, plan.data_size_bytes});
                record_handle(append->handle);
            } else if (auto memory = luisa::get_if<DStorageWriteCommand::MemoryDestination>(&destination)) {
                mark_handle(memory->handle, Usage::WRITE,
                            Range{plan.data_offset_bytes, plan.data_size_bytes});
                record_host(memory->handle, dstorage_host_pointer);
            } else {
                // Raw host memory has no registered handle: it participates as the
                // absolute address interval `[p, p + size)`, so two *different*
                // pointers that cover the same bytes are still reported.
                record_raw(luisa::get<DStorageWriteCommand::RawMemoryDestination>(destination).data);
            }
        };


      // ---- per-command dispatch ---------------------------------------------
      // The list is a closed variant, so every arm below feeds the same shared
      // checks: no range, format, reservation or overlap rule is
      // re-implemented here.
      for (auto const &command : list.commands()) {
          switch (luisa::compute::dstorage_command_kind(command)) {
              case luisa::compute::DStorageCommandKind::Read: {
                  require_upload_direction("DStorageReadCommand");
                  auto const &c = luisa::get<DStorageReadCommand>(command);
                  validate_dstorage_desc(c.source(), c.request(), true);
                  dstorage_flush_cmd_ranges();
              } break;
              case luisa::compute::DStorageCommandKind::ReadBatch: {
                  require_upload_direction("DStorageReadBatchCommand");
                  auto const &c = luisa::get<DStorageReadBatchCommand>(command);
                  // An `UnorderedDestinations` batch gives the backend permission to
                  // reorder (and, on some paths, re-submit) its transfers, so an
                  // overlapping destination range is a usage error there and has to be
                  // reported immediately; an ordered batch keeps record semantics.
                  auto same_command_overlap_is_error = c.unordered_destinations();
                  for (auto const &desc : c.requests()) {
                      validate_dstorage_desc(desc.source, desc.request,
                                             same_command_overlap_is_error);
                  }
                  dstorage_flush_cmd_ranges();
              } break;
              case luisa::compute::DStorageCommandKind::Write: {
                  require_download_direction("DStorageWriteCommand");
                  auto const &c = luisa::get<DStorageWriteCommand>(command);
                  // One destination, so no overlap is possible: the set only exists to
                  // keep the single and the batched form on the same code path.
                  auto ranges = DStorageWriteRangeSet{/* unordered */ false};
                  validate_dstorage_write(c.source(), c.destination(), ranges,
                                          "DStorageWriteCommand");
              } break;
              case luisa::compute::DStorageCommandKind::WriteBatch: {
                  require_download_direction("DStorageWriteBatchCommand");
                  auto const &c = luisa::get<DStorageWriteBatchCommand>(command);
                  // `UnorderedDestinations` promises pairwise disjoint final
                  // destinations *inside this command*: an overlap of its own entries
                  // (data or newly reserved zero-fill) is a usage error, while an
                  // ordered batch keeps record semantics.  A separate command may
                  // write the same ranges; stream record order then decides the winner.
                  auto ranges = DStorageWriteRangeSet{c.unordered_destinations()};
                  for (auto const &desc : c.requests()) {
                      validate_dstorage_write(desc.source, desc.destination, ranges,
                                              "DStorageWriteBatchCommand");
                  }
              } break;
          }
      }
}

uint64_t Stream::validate_dstorage_dispatch(DStorageCommandList const &list) noexcept {
    std::lock_guard lck{stream_global_lock};
    _executed_layer++;
    res_usages.clear();
    _dstorage_range_check.clear();
    _dstorage_write_cursor.clear();
    _validate_dstorage_dispatch(list);
    return _executed_layer;
}

void Stream::dispatch(DeviceInterface *dev, CommandList &cmd_list) {
    std::lock_guard lck{stream_global_lock};
    _executed_layer++;
    res_usages.clear();
    _dstorage_range_check.clear();
    // Same-stream reservation order spans commands, so the tentative per-file
    // frontiers live for exactly one dispatch.
    _dstorage_write_cursor.clear();
    using CmdTag = luisa::compute::Command::Tag;
    for (auto &&cmd_ptr : cmd_list.commands()) {
        Command *cmd = cmd_ptr.get();
        switch (cmd->tag()) {
            case CmdTag::EBufferUploadCommand: {
                Device::check_stream(handle(), StreamFunc::Copy);
                auto c = static_cast<BufferUploadCommand *>(cmd);
                mark_handle(c->handle(), Usage::WRITE, Range{c->offset(), c->size()});
            } break;
            case CmdTag::EBufferDownloadCommand: {
                Device::check_stream(handle(), StreamFunc::Copy);
                auto c = static_cast<BufferDownloadCommand *>(cmd);
                mark_handle(c->handle(), Usage::READ, Range{c->offset(), c->size()});
            } break;
            case CmdTag::EBufferCopyCommand: {
                Device::check_stream(handle(), StreamFunc::Copy);
                auto c = static_cast<BufferCopyCommand *>(cmd);
                mark_handle(c->src_handle(), Usage::READ, Range{c->src_offset(), c->size()});
                mark_handle(c->dst_handle(), Usage::WRITE, Range{c->dst_offset(), c->size()});
            } break;
            case CmdTag::EBufferToTextureCopyCommand: {
                Device::check_stream(handle(), StreamFunc::Copy);
                auto c = static_cast<BufferToTextureCopyCommand *>(cmd);
                mark_handle(c->buffer(), Usage::READ, Range{c->buffer_offset(), pixel_storage_size(c->storage(), c->size())});
                mark_handle(c->texture(), Usage::WRITE, Range{c->level(), 1});
            } break;
            case CmdTag::EShaderDispatchCommand: {
                Device::check_stream(handle(), StreamFunc::Compute);
                auto c = static_cast<ShaderDispatchCommand *>(cmd);
                if (c->is_indirect()) {
                    auto source = c->indirect_dispatch();
                    if (source.handle == invalid_resource_handle ||
                        source.handle == 0u) [[unlikely]] {
                        LUISA_ERROR(
                            "Invalid indirect-dispatch source buffer handle.");
                    }
                    auto buffer = RWResource::get<Buffer>(
                        source.handle, "indirect dispatch buffer");
                    if (!buffer->is_indirect_dispatch_buffer()) [[unlikely]] {
                        LUISA_ERROR(
                            "Indirect dispatch requires an "
                            "IndirectDispatchBuffer source.");
                    }
                    auto plan = ::lc::plan_indirect_dispatch(
                        buffer->indirect_dispatch_capacity(),
                        source.offset, source.max_dispatch_size);
                    if (!plan) [[unlikely]] {
                        LUISA_ERROR(
                            "Invalid indirect-dispatch range: capacity {}, "
                            "offset {}, maximum count {}, planner error {}.",
                            buffer->indirect_dispatch_capacity(),
                            source.offset, source.max_dispatch_size,
                            static_cast<uint32_t>(plan.error));
                    }
                    if (plan.plan.command_count == 0u) {
                        // Match backend execution: a host-proven empty range
                        // has no source, target-argument, or shader use.
                        break;
                    }
                    // The GPU-authored count and records are a hidden source
                    // of the target shader. Track the whole opaque resource
                    // because its public argument encodes record capacity
                    // rather than a byte range.
                    mark_handle(source.handle, Usage::READ, Range{});
                }
                mark_shader_dispatch(dev, c, true);
            } break;
            case CmdTag::ETextureUploadCommand: {
                Device::check_stream(handle(), StreamFunc::Copy);
                auto c = static_cast<TextureUploadCommand *>(cmd);
                mark_handle(c->handle(), Usage::WRITE, Range{c->level(), 1});
            } break;
            case CmdTag::ETextureDownloadCommand: {
                Device::check_stream(handle(), StreamFunc::Copy);
                auto c = static_cast<TextureDownloadCommand *>(cmd);
                mark_handle(c->handle(), Usage::READ, Range{c->level(), 1});

            } break;
            case CmdTag::ETextureCopyCommand: {
                Device::check_stream(handle(), StreamFunc::Copy);
                auto c = static_cast<TextureCopyCommand *>(cmd);
                mark_handle(c->src_handle(), Usage::READ, Range{c->src_level(), 1});
                mark_handle(c->dst_handle(), Usage::WRITE, Range{c->dst_level(), 1});
            } break;
            case CmdTag::ETextureToBufferCopyCommand: {
                Device::check_stream(handle(), StreamFunc::Copy);
                auto c = static_cast<TextureToBufferCopyCommand *>(cmd);
                mark_handle(c->texture(), Usage::READ, Range{c->level(), 1});
                mark_handle(c->buffer(), Usage::WRITE, Range{c->buffer_offset(), pixel_storage_size(c->storage(), c->size())});
            } break;
            case CmdTag::EAccelBuildCommand: {
                Device::check_stream(handle(), StreamFunc::Compute);
                auto c = static_cast<AccelBuildCommand *>(cmd);
                auto accel = RWResource::get<Accel>(c->handle());
                if (c->update_instance_buffer_only()) {
                    if (!accel->init_build) [[unlikely]] {
                        LUISA_ERROR("Accel should been fully build before any other operations.");
                    }
                } else {
                    accel->init_build = true;
                }
                accel->modify(c->instance_count(), this, c->modifications());
                mark_handle(c->handle(), Usage::WRITE, Range{});
            } break;
            case CmdTag::EMeshBuildCommand: {
                Device::check_stream(handle(), StreamFunc::Compute);
                auto c = static_cast<MeshBuildCommand *>(cmd);
                auto mesh = RWResource::get<Mesh>(c->handle());
                mesh->vert = RWResource::get<Buffer>(c->vertex_buffer());
                mesh->index = RWResource::get<Buffer>(c->triangle_buffer());
                mesh->vert_range = Range{c->vertex_buffer_offset(), c->vertex_buffer_size()};
                mesh->index_range = Range{c->triangle_buffer_offset(), c->triangle_buffer_size()};
                mark_handle(c->handle(), Usage::WRITE, Range{});
            } break;
            case CmdTag::EProceduralPrimitiveBuildCommand: {
                Device::check_stream(handle(), StreamFunc::Compute);
                auto c = static_cast<ProceduralPrimitiveBuildCommand *>(cmd);
                auto prim = RWResource::get<ProceduralPrimitives>(c->handle());
                prim->range = Range{c->aabb_buffer_offset(), c->aabb_buffer_size()};
                prim->bbox = RWResource::get<Buffer>(c->aabb_buffer());
                mark_handle(c->handle(), Usage::WRITE, Range{});
            } break;
            case CmdTag::EBindlessArrayUpdateCommand: {
                Device::check_stream(handle(), StreamFunc::Compute);
                auto c = static_cast<BindlessArrayUpdateCommand *>(cmd);
                // Bindless buffer views are byte-addressed API objects. Backends
                // must preserve arbitrary logical offsets at their descriptor or
                // pointer boundary; reporting Vulkan's old 16-byte assumption
                // here rejects otherwise valid views.
                mark_handle(c->handle(), Usage::WRITE, Range{});
            } break;
            case CmdTag::ECustomCommand: {
                auto custom_cmd = static_cast<CustomCommand *>(cmd);
                switch (custom_cmd->custom_cmd_uuid()) {
                    case to_underlying(CustomCommandUUID::RASTER_DRAW_SCENE):
                    case to_underlying(CustomCommandUUID::RASTER_CLEAR_DEPTH):
                    case to_underlying(CustomCommandUUID::RASTER_CLEAR_RENDER_TARGET):
                        Device::check_stream(handle(), StreamFunc::Graphics, custom_cmd->custom_cmd_uuid());
                        break;
                    case to_underlying(CustomCommandUUID::VK_CUDA_LAUNCH_KERNEL):
                        Device::check_stream(handle(), StreamFunc::Compute, custom_cmd->custom_cmd_uuid());
                        break;
                    case to_underlying(CustomCommandUUID::NATIVE_SHADER_DISPATCH):
                        Device::check_stream(handle(), StreamFunc::Compute, custom_cmd->custom_cmd_uuid());
                        break;
                    case to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY):
                        Device::check_stream(handle(), StreamFunc::Copy, custom_cmd->custom_cmd_uuid());
                        break;
                    case to_underlying(CustomCommandUUID::STREAM_SIGNAL_EVENT): {
                        Device::check_stream(handle(), StreamFunc::Signal, custom_cmd->custom_cmd_uuid());
                        auto *sc = static_cast<StreamSignalEventCommand const *>(custom_cmd);
                        signal(RWResource::get<Event>(sc->event_handle()), sc->fence_value());
                    } break;
                }
                custom(dev, cmd);
            } break;
            case Command::Tag::ECurveBuildCommand: {
                Device::check_stream(handle(), StreamFunc::Compute);
                auto c = static_cast<CurveBuildCommand *>(cmd);
                auto curve = RWResource::get<Curve>(c->handle());
                curve->cp = RWResource::get<Buffer>(c->cp_buffer());
                curve->seg = RWResource::get<Buffer>(c->seg_buffer());
                curve->cp_range = Range{c->cp_buffer_offset(), c->cp_count() * c->cp_stride()};
                curve->seg_range = Range{c->seg_buffer_offset(), c->seg_count()};
                mark_handle(c->handle(), Usage::WRITE, Range{});
            } break;
            case CmdTag::EMotionInstanceBuildCommand: {
                Device::check_stream(handle(), StreamFunc::Compute);
                auto c = static_cast<MotionInstanceBuildCommand *>(cmd);
                auto motion = RWResource::get<MotionInstance>(c->handle());
                motion->child = RWResource::get<RWResource>(c->child());
                mark_handle(c->handle(), Usage::WRITE, Range{});
            } break;
        }
        // TODO: resources record
    }
}

void Stream::sync_layer(uint64_t layer) {
    std::lock_guard lck{stream_global_lock};
    if (_synced_layer >= layer) return;
    _synced_layer = layer;
    if (_waited_stream.empty()) { return; }
    // Detach the pending waiters *before* recursing.  `wait()` records a self edge
    // when a stream waits on an event it signalled itself, so the waiter graph can
    // contain cycles; a nested `sync_layer` on this same stream would then run while
    // this loop is still iterating (and clear) the very map being walked, which
    // invalidates the iterators and hands the loop a dead `Stream *`.
    luisa::vector<std::pair<Stream *, uint64_t>> waiters;
    waiters.reserve(_waited_stream.size());
    for (auto &&i : _waited_stream) {
        // A self edge carries no ordering information: a stream cannot run after
        // itself, and following it only re-enters this function.
        if (i.first != this) { waiters.emplace_back(i.first, i.second); }
    }
    _waited_stream.clear();
    for (auto &&i : waiters) {
        i.first->sync_layer(i.second);
    }
}

void Stream::sync() {
    sync_layer(_executed_layer);
}

std::recursive_mutex &Stream::global_lock() noexcept {
    return stream_global_lock;
}

void Stream::sync_layer_by_handle(uint64_t stream_handle, uint64_t layer) noexcept {
    std::lock_guard lck{stream_global_lock};
    if (auto *stream = RWResource::try_get<Stream>(stream_handle)) {
        stream->sync_layer(layer);
    }
}

void Stream::erase_waiter(Stream *stream) noexcept {
    _waited_stream.erase(stream);
}

void Stream::retire(uint64_t handle) noexcept {
    std::lock_guard lck{stream_global_lock};
    // Drop the stale waiter/signaller entries first: another stream (or a live
    // event) may still remember this one from an earlier wait, and the pointer
    // is about to be invalid.
    if (auto *dead = RWResource::try_get<Stream>(handle)) {
        RWResource::forget_stream(dead);
    }
    RWResource::retire_stream(handle);
}

void Event::sync(uint64_t fence) {
    std::lock_guard lck{stream_global_lock};

    vstd::vector<Stream *> removed_stream;
    for (auto &&i : signaled) {
        if (fence >= i.second.event_fence) {
            i.first->sync_layer(i.second.stream_fence);
            removed_stream.emplace_back(i.first);
        }
    }
    if (removed_stream.size() == signaled.size()) {
        signaled.clear();
    } else {
        for (auto &&i : removed_stream) {
            signaled.erase(i);
        }
    }
}

vstd::string Stream::stream_tag() const {
    switch (_stream_tag) {
        case StreamTag::COMPUTE:
            return "compute";
        case StreamTag::COPY:
            return "copy";
        case StreamTag::GRAPHICS:
            return "graphics";
        case StreamTag::CUSTOM:
            return "custom";
        default:
            return "unknown";
    }
}

}// namespace lc::validation
