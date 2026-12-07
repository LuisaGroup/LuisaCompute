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
#include <luisa/backends/ext/dstorage_cmd.h>
#include <luisa/backends/ext/batch_copy_cmd.h>

namespace lc::validation {

Stream::Stream(Device *device, uint64_t handle, StreamTag stream_tag)
    : RWResource{handle, Tag::STREAM, false},
      _device{device}, _stream_tag{stream_tag},
      waited_stream{}, res_usages{} {}

void Stream::check_align(uint64_t offset, uint64_t align) const noexcept {
    if (_device->underlying_device()->backend_name() == "vk" && offset % align != 0) [[unlikely]] {
        LUISA_WARNING("Buffer offset {} is not aligned to {}.", offset, align);
    }
}

static std::recursive_mutex stream_global_lock;

void Stream::signal(Event *evt, uint64_t fence) {
    std::lock_guard lck{stream_global_lock};
    evt->signaled[this] = Event::Signaled{fence, _executed_layer};
}

uint64_t Stream::stream_synced_frame(Stream *stream) const {
    auto iter = waited_stream.find(stream);
    if (iter == waited_stream.end()) {
        return stream->synced_layer();
    } else {
        return iter->second;
    }
}

void Stream::wait(Event *evt, uint64_t fence) {
    std::lock_guard lck{stream_global_lock};
    for (auto &&i : evt->signaled) {
        if (fence >= i.second.event_fence) {
            waited_stream[i.first] = i.second.stream_fence;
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
            auto other_stream = RWResource::get<Stream>(stream_iter.first);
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

    // ---- shared direct-storage validation ---------------------------------
    // Hoisted out of the UUID switch so the single-read form
    // (`DSTORAGE_READ`) and the batched form (`DSTORAGE_READ_BATCH`) run
    // exactly the same checks.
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
            LUISA_ERROR("DStorageReadCommand {} handle {} is not a "
                        "registered resource.",
                        what, handle);
        }
        if (res->tag() != expected) {
            LUISA_ERROR("DStorageReadCommand {} handle {} has resource "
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
                LUISA_ERROR("DStorageReadCommand {} handle {} addresses mip "
                            "level {}, but the texture has {} level(s).",
                            what, handle, level, levels);
            }
            auto mip = luisa::max(tex->size() >> level, 1u);
            auto region_offset = uint3{offset[0], offset[1], offset[2]};
            auto region_size = uint3{size[0], size[1], size[2]};
            if (luisa::any(region_offset + region_size > mip)) {
                LUISA_ERROR("DStorageReadCommand {} region ({} + {}) exceeds "
                            "mip {} of handle {} (size {}).",
                            what, region_offset, region_size, level, handle, mip);
            }
        }
    };
    auto check_buffer_range = [&](uint64_t handle, size_t offset, size_t size,
                                  luisa::string_view what) {
        auto *res = require_tag(handle, Resource::Tag::BUFFER, what);
        if (res == nullptr) { return; }
        auto *buffer = static_cast<Buffer *>(res);
        if (auto bytes = buffer->size_bytes(); bytes != 0u) {
            if (offset > bytes || size > bytes - offset) {
                LUISA_ERROR("DStorageReadCommand {} (handle {}, offset {}, "
                            "size {}) exceeds the buffer size {}.",
                            what, handle, offset, size, bytes);
            }
        }
    };
    // Destination ranges recorded by the command currently being validated.
    // They are merged into `dstorage_range_check` (the dispatch-wide set) once
    // that command is done, so a *batch* may write the same bytes several
    // times while an `UnorderedDestinations` batch may not (see
    // `validate_dstorage_desc`).
    luisa::vector<std::pair<uint64_t, Range>> dstorage_cmd_ranges;
    auto dstorage_flush_cmd_ranges = [&] {
        for (auto &&r : dstorage_cmd_ranges) {
            dstorage_range_check.try_emplace(r.first).first->second.emplace_back(r.second);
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
            if (auto iter = dstorage_range_check.find(handle);
                iter != dstorage_range_check.end()) {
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
                    auto *sparse = require_tag(t.handle, Resource::Tag::SPARSE_TEXTURE,
                                              "sparse-tile texture destination");
                    auto sparse_levels = sparse == nullptr ? 0u :
                                        static_cast<Texture *>(sparse)->mip_levels();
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

    case to_underlying(CustomCommandUUID::DSTORAGE_READ): {
        auto c = static_cast<DStorageReadCommand *>(cmd);
        validate_dstorage_desc(c->source(), c->request(), true);
        dstorage_flush_cmd_ranges();
    } break;
    case to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH): {
        auto c = static_cast<DStorageReadBatchCommand *>(cmd);
        // An `UnorderedDestinations` batch gives the backend permission to
        // reorder (and, on some paths, re-submit) its transfers, so an
        // overlapping destination range is a usage error there and has to be
        // reported immediately; an ordered batch keeps record semantics.
        auto same_command_overlap_is_error = c->unordered_destinations();
        for (auto &&desc : c->requests()) {
            validate_dstorage_desc(desc.source, desc.request,
                                   same_command_overlap_is_error);
        }
        dstorage_flush_cmd_ranges();
    } break;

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
            auto c = static_cast<CustomDispatchCommand *>(cmd);
            CustomDispatchArgumentVisitor visitor{this};
            c->traverse_arguments(visitor);
        } break;
        default: break;
    }
}

void Stream::dispatch(DeviceInterface *dev, CommandList &cmd_list) {
    std::lock_guard lck{stream_global_lock};
    _executed_layer++;
    res_usages.clear();
    dstorage_range_check.clear();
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
                    case to_underlying(CustomCommandUUID::DSTORAGE_READ):
                    case to_underlying(CustomCommandUUID::DSTORAGE_READ_BATCH):
                        Device::check_stream(handle(), StreamFunc::Custom, custom_cmd->custom_cmd_uuid());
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
    for (auto &&i : waited_stream) {
        i.first->sync_layer(i.second);
    }
    waited_stream.clear();
}

void Stream::sync() {
    sync_layer(_executed_layer);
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
