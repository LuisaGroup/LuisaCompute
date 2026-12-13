#include <luisa/runtime/rhi/device_execution_info.h>
#include "device.h"
#include "event.h"
#include "stream.h"
#include "accel.h"
#include "buffer.h"
#include "texture.h"
#include "bindless_array.h"
#include "mesh.h"
#include "curve.h"
#include "motion_instance.h"
#include "procedural_primitives.h"
#include "shader.h"
#include "sparse_heap.h"
#include "swap_chain.h"
#include <luisa/ast/function_builder.h>
#include "raster_ext_impl.h"
#include "pinned_mem_impl.h"
#include "dx_hdr_ext_impl.h"
#include "dx_cuda_interop_impl.h"
#include "vk_cuda_interop_impl.h"
#include "native_res_ext_impl.h"
#include "native_shader_ext_impl.h"
#include "accel_archive_ext_impl.h"
#include <luisa/core/logging.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/runtime/rhi/command.h>
#include <luisa/backends/ext/batch_copy_cmd.h>
#include <luisa/backends/ext/registry.h>
#include "stats.h"
#include "sparse_tile_allocation_plan.h"

namespace lc::validation {

static vstd::unordered_map<uint64_t, StreamOption> stream_options;
static luisa::spin_mutex stream_mtx;

namespace {
[[nodiscard]] auto unordered_map_key(luisa::string_view key) noexcept {
#ifdef LUISA_USE_SYSTEM_STL
    return luisa::string{key};
#else
    return key;
#endif
}
[[nodiscard]] luisa::string_view stream_func_name(StreamFunc func) noexcept {
    switch (func) {
        case StreamFunc::Signal: return "Signal";
        case StreamFunc::Wait: return "Wait";
        case StreamFunc::Graphics: return "Graphics";
        case StreamFunc::Compute: return "Compute";
        case StreamFunc::Copy: return "Copy";
        case StreamFunc::Custom: return "Custom";
        case StreamFunc::Swapchain: return "Swapchain";
        case StreamFunc::Sync: return "Sync";
        case StreamFunc::All: return "All";
        default: return "Unknown";
    }
}
}// namespace

struct StatsExtImpl : public StatsExt, public vstd::IOperatorNewBase {
    Device *device;
    StatsExtImpl(Device *device) : device(device) {}
    void begin_stats() noexcept override {
        device->device_stats->stats_enabled = true;
        device->device_stats->reset_frame();
    }
    luisa::unordered_map<uint64_t, StreamStats> const &end_stats() noexcept override {
        if (!device->device_stats->stats_enabled) [[unlikely]] {
            LUISA_ERROR("Stats not enabled. call begin_stats() first.");
        }
        device->device_stats->finalize();
        device->device_stats->stats_enabled = false;
        return device->device_stats->stream_stats();
    }
    void set_next_dispatch_name(luisa::string &&name) noexcept override {
        device->device_stats->next_stats_stream_name = std::move(name);
    }

    void registe_external_event(uint64_t handle) noexcept override {
        device->device_stats->create_event(handle);
    }
    void unregiste_external_event(uint64_t handle) noexcept override {
        device->device_stats->destroy_event(handle);
    }
    void registe_external_stream(uint64_t handle, StreamTag stream_tag) noexcept override {
        device->device_stats->create_stream(handle, stream_tag);
    }
    void unregiste_external_stream(uint64_t handle) noexcept override {
        device->device_stats->destroy_stream(handle);
    }
    void signal_external_event(uint64_t event_handle, uint64_t stream_handle, uint64_t fence_index) noexcept override {
        device->device_stats->signal_event(event_handle, stream_handle, fence_index);
    }
    void wait_external_event(uint64_t event_handle, uint64_t stream_handle, uint64_t fence_index) noexcept override {
        device->device_stats->wait_event(event_handle, stream_handle, fence_index);
    }
};

Device::Device(Context &&ctx, luisa::shared_ptr<DeviceInterface> &&native) noexcept
    : DeviceInterface{std::move(ctx)},
      _native{std::move(native)},
      exts{} {
    device_stats = DeviceStats::add_ref();
    auto raster_ext = static_cast<RasterExt *>(_native->extension(RasterExt::name));
    auto pinned_ext = static_cast<PinnedMemoryExt *>(_native->extension(PinnedMemoryExt::name));
    auto native_res_ext = static_cast<NativeResourceExt *>(_native->extension(NativeResourceExt::name));
    auto native_shader_ext = static_cast<NativeShaderExt *>(_native->extension(NativeShaderExt::name));
    auto accel_archive_ext = static_cast<AccelArchiveExt *>(_native->extension(AccelArchiveExt::name));
    auto dx_hdr_ext = static_cast<DXHDRExt *>(_native->extension(DXHDRExt::name));
    auto dx_cuda_interop = static_cast<DxCudaInterop *>(_native->extension(DxCudaInterop::name));
    auto vk_cuda_interop = static_cast<VkCudaInterop *>(_native->extension(VkCudaInterop::name));
    if (dx_cuda_interop) {
        auto impl = new DxCudaInteropImpl();
        impl->device_stats = device_stats;
        impl->impl = dx_cuda_interop;
        exts.try_emplace(
            unordered_map_key(DxCudaInterop::name),
            ExtPtr{
                impl,
                detail::ext_deleter<DeviceExtension>{
                    [](DeviceExtension *ptr) {
                        delete static_cast<DxCudaInteropImpl *>(ptr);
                    }}});
    }
    if (vk_cuda_interop) {
        auto impl = new VkCudaInteropImpl();
        impl->impl = vk_cuda_interop;
        exts.try_emplace(
            unordered_map_key(VkCudaInterop::name),
            ExtPtr{
                impl,
                detail::ext_deleter<DeviceExtension>{
                    [](DeviceExtension *ptr) {
                        delete static_cast<VkCudaInteropImpl *>(ptr);
                    }}});
    }
    if (dx_hdr_ext) {
        auto impl = new DXHDRExtImpl(dx_hdr_ext);
        exts.try_emplace(
            unordered_map_key(DXHDRExt::name),
            ExtPtr{
                impl,
                detail::ext_deleter<DeviceExtension>{
                    [](DeviceExtension *ptr) {
                        delete static_cast<DXHDRExtImpl *>(ptr);
                    }}});
    }
    if (raster_ext) {
        auto raster_impl = new RasterExtImpl(raster_ext);
        exts.try_emplace(
            unordered_map_key(RasterExt::name),
            ExtPtr{
                raster_impl,
                detail::ext_deleter<DeviceExtension>{[](DeviceExtension *ptr) {
                    delete static_cast<RasterExtImpl *>(ptr);
                }}});
    }
    if (pinned_ext) {
        auto pinned_ext_impl = new PinnedMemoryExtImpl(pinned_ext);
        exts.try_emplace(
            unordered_map_key(PinnedMemoryExt::name),
            ExtPtr{
                pinned_ext_impl,
                detail::ext_deleter<DeviceExtension>{[](DeviceExtension *ptr) {
                    delete static_cast<PinnedMemoryExtImpl *>(ptr);
                }}});
    }
    if (native_res_ext) {
        auto native_res_ext_impl = new NativeResourceExtImpl(this, native_res_ext);
        exts.try_emplace(
            unordered_map_key(NativeResourceExt::name),
            ExtPtr{
                native_res_ext_impl,
                detail::ext_deleter<DeviceExtension>{[](DeviceExtension *ptr) {
                    delete static_cast<NativeResourceExtImpl *>(ptr);
                }}});
    }
    if (native_shader_ext) {
        auto native_shader_ext_impl = new NativeShaderExtImpl(this, native_shader_ext);
        exts.try_emplace(
            unordered_map_key(NativeShaderExt::name),
            ExtPtr{
                native_shader_ext_impl,
                detail::ext_deleter<DeviceExtension>{[](DeviceExtension *ptr) {
                    delete static_cast<NativeShaderExtImpl *>(ptr);
                }}});
    }
    if (accel_archive_ext) {
        auto accel_archive_ext_impl = new AccelArchiveExtImpl(this, accel_archive_ext);
        exts.try_emplace(
            unordered_map_key(AccelArchiveExt::name),
            ExtPtr{
                accel_archive_ext_impl,
                detail::ext_deleter<DeviceExtension>{[](DeviceExtension *ptr) {
                    delete static_cast<AccelArchiveExtImpl *>(ptr);
                }}});
    }
    {
        auto stats_impl = new StatsExtImpl(this);
        exts.try_emplace(
            unordered_map_key(StatsExt::name),
            ExtPtr{
                stats_impl,
                detail::ext_deleter<DeviceExtension>{[](DeviceExtension *ptr) {
                    delete static_cast<StatsExtImpl *>(ptr);
                }}});
    }
}
BufferCreationInfo Device::create_buffer(const Type *element,
                                         size_t elem_count,
                                         void *external_memory) noexcept {
    auto buffer = _native->create_buffer(element, elem_count, external_memory);
    auto is_indirect_dispatch =
        element == Type::of<IndirectKernelDispatch>();
      new Buffer{buffer.handle, 0u, is_indirect_dispatch,
                 is_indirect_dispatch ? elem_count : 0u,
                 buffer.total_size_bytes};
    return buffer;
}
void Device::destroy_buffer(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_buffer(handle);
}

// texture
ResourceCreationInfo Device::create_texture(
    PixelFormat format, uint dimension,
    uint width, uint height, uint depth,
    uint mipmap_levels, void *external_native_handle,
    bool simultaneous_access, bool allow_raster_target) noexcept {
    auto tex = _native->create_texture(format, dimension, width, height, depth, mipmap_levels, external_native_handle, simultaneous_access, allow_raster_target);
      new Texture{tex.handle, dimension, simultaneous_access, uint3(0, 0, 0), format, 0u,
                  uint3(width, height, depth), mipmap_levels};
    return tex;
}
void Device::destroy_texture(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_texture(handle);
}

// bindless array
ResourceCreationInfo Device::create_bindless_array(size_t size, BindlessSlotType type) noexcept {
    auto arr = _native->create_bindless_array(size, type);
    // TODO: bindless range check maybe?
    new BindlessArray{arr.handle};
    return arr;
}
void Device::destroy_bindless_array(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_bindless_array(handle);
}
void Device::add_custom_stream(uint64_t handle, StreamOption &&opt) {
    std::lock_guard lck{stream_mtx};
    stream_options[handle] = std::move(opt);
}

// stream
ResourceCreationInfo Device::create_stream(StreamTag stream_tag) noexcept {
    auto str = _native->create_stream(stream_tag);
    new Stream(this, str.handle, stream_tag);
    {
        std::lock_guard lck{stream_mtx};
        auto &opt = stream_options.try_emplace(str.handle).first->second;
        switch (stream_tag) {
            case StreamTag::COMPUTE:
                opt.func = static_cast<StreamFunc>(
                    luisa::to_underlying(StreamFunc::Compute) |
                    luisa::to_underlying(StreamFunc::Copy) |
                    luisa::to_underlying(StreamFunc::Sync) |
                    luisa::to_underlying(StreamFunc::Signal) |
                    luisa::to_underlying(StreamFunc::Wait));
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY));
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::STREAM_SIGNAL_EVENT));
                break;
            case StreamTag::GRAPHICS:
                opt.func = StreamFunc::All;
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::RASTER_DRAW_SCENE));
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::RASTER_CLEAR_DEPTH));
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::RASTER_CLEAR_RENDER_TARGET));
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY));
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::STREAM_SIGNAL_EVENT));
                break;
            case StreamTag::COPY:
                opt.func = static_cast<StreamFunc>(
                    luisa::to_underlying(StreamFunc::Copy) |
                    luisa::to_underlying(StreamFunc::Sync) |
                    luisa::to_underlying(StreamFunc::Signal) |
                    luisa::to_underlying(StreamFunc::Wait));
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::BATCH_BUFFER_TO_TEXTURE_COPY));
                opt.supported_custom.emplace(to_underlying(CustomCommandUUID::STREAM_SIGNAL_EVENT));
                break;
            default:
                break;
        }
    }
    device_stats->create_stream(str.handle, stream_tag);
    return str;
}
void Device::destroy_stream(uint64_t handle) noexcept {
    {
        // A completion callback may be running `sync_layer` for this stream on a
        // backend thread; holding the stream lock across sync + retire + dispose
        // keeps the object alive until that call is done (and makes a later
        // callback find the handle gone instead of a dangling pointer).
        std::lock_guard lck{Stream::global_lock()};
        RWResource::get<Stream>(handle)->sync();
        // Resource histories key usage by the backend handle.  Retire those entries
        // before disposal so a later stream cannot inherit this stream's unfinished
        // frames when the backend recycles the handle value.
        Stream::retire(handle);
        RWResource::dispose(handle);
    }
    {
        std::lock_guard lck{stream_mtx};
        stream_options.erase(handle);
    }
    _native->destroy_stream(handle);
    device_stats->destroy_stream(handle);
}
void Device::synchronize_stream(uint64_t stream_handle) noexcept {
    check_stream(stream_handle, StreamFunc::Sync);
    RWResource::get<::lc::validation::Stream>(stream_handle)->sync();
    _native->synchronize_stream(stream_handle);
}
void Device::dispatch(
    uint64_t stream_handle, CommandList &&list) noexcept {
    auto str = RWResource::get<::lc::validation::Stream>(stream_handle);
    str->dispatch(_native.get(), list);
    str->check_compete();
    luisa::fixed_vector<std::pair<uint64_t, uint64_t>, 4> extra_signals;
    for (auto const &cmd_ptr : list.commands()) {
        if (cmd_ptr->tag() == Command::Tag::ECustomCommand) {
            auto *custom_cmd = static_cast<CustomCommand const *>(cmd_ptr.get());
            if (custom_cmd->custom_cmd_uuid() ==
                luisa::to_underlying(CustomCommandUUID::STREAM_SIGNAL_EVENT)) {
                auto *sc = static_cast<StreamSignalEventCommand const *>(custom_cmd);
                extra_signals.emplace_back(sc->event_handle(), sc->fence_value());
            }
        }
    }
    luisa::move_only_function<void()> func;
    bool requires_tic;
    double *start_time;
    std::lock_guard lck{device_stats->mtx};
    if (device_stats->stats_enabled) {
        if (device_stats->next_stats_stream_name.empty()) {
            device_stats->next_stats_stream_name = "Unknown";
        }
        func = device_stats->dispatch_stream(stream_handle, std::move(device_stats->next_stats_stream_name), requires_tic, start_time);
    }
    // The callback runs on a backend completion thread, possibly after the
    // caller destroyed the stream, so it must not capture a `Stream *`: the
    // handle is resolved under the stream lock (a retired stream is skipped).
    list._callbacks.emplace(
        list._callbacks.begin(),
        [stream_handle, func = std::move(func), executed_layer = str->executed_layer()]() {
            if (func)
                func();
            Stream::sync_layer_by_handle(stream_handle, executed_layer);
        });

    _native->dispatch(stream_handle, std::move(list));
    if (device_stats->stats_enabled) {
        for (auto const &sig : extra_signals) {
            device_stats->signal_event(sig.first, stream_handle, sig.second);
        }
        if (requires_tic) {
            *start_time = 0;
            device_stats->clk.tic();
        } else {
            *start_time = device_stats->clk.toc();
        }
    }
}

void Device::set_stream_log_callback(
    uint64_t stream_handle,
    const StreamLogCallback &callback) noexcept {
    _native->set_stream_log_callback(stream_handle, callback);
}

// swap chain
SwapchainCreationInfo Device::create_swapchain(
    const SwapchainOption &option, uint64_t stream_handle) noexcept {
    check_stream(stream_handle, StreamFunc::Swapchain);
    auto chain = _native->create_swapchain(option, stream_handle);
    new SwapChain(chain.handle);
    return chain;
}
void Device::destroy_swapchain(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_swapchain(handle);
}
void Device::present_display_in_stream(uint64_t stream_handle, uint64_t swapchain_handle, uint64_t image_handle) noexcept {
    check_stream(stream_handle, StreamFunc::Swapchain);
    auto stream = RWResource::get<::lc::validation::Stream>(stream_handle);
    stream->dispatch();
    RWResource::get<Texture>(image_handle)->set(stream, Usage::READ, Range{});
    RWResource::get<SwapChain>(swapchain_handle)->set(stream, Usage::WRITE, Range{});
    RWResource::get<::lc::validation::Stream>(stream_handle)->check_compete();
    _native->present_display_in_stream(stream_handle, swapchain_handle, image_handle);
}

// kernel
ShaderCreationInfo Device::create_shader(const ShaderOption &option, Function kernel) noexcept {
    auto shader = _native->create_shader(option, kernel);
    new Shader(shader.handle, kernel.bound_arguments());
    return shader;
}
ShaderCreationInfo Device::create_tile_kernel(const ShaderOption &option, const tile::Function &kernel,
                                             const tile::CompileOptions &tile_options,
                                             tile::KernelMetadata &metadata) noexcept {
    auto shader = _native->create_tile_kernel(option, kernel, tile_options, metadata);
    if (shader.valid()) { new Shader(shader.handle, {}); }
    return shader;
}
ShaderCreationInfo Device::load_shader(luisa::string_view name, luisa::span<const Type *const> arg_types) noexcept {
    auto shader = _native->load_shader(name, arg_types);
    new Shader(shader.handle, {});
    return shader;
}
void Device::destroy_shader(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_shader(handle);
}
// event
ResourceCreationInfo Device::create_event() noexcept {
    auto evt = _native->create_event();
    new Event(evt.handle);
    device_stats->create_event(evt.handle);
    return evt;
}
void Device::destroy_event(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_event(handle);
    device_stats->destroy_event(handle);
}
void Device::signal_event(uint64_t handle, uint64_t stream_handle, uint64_t fence) noexcept {
    check_stream(stream_handle, StreamFunc::Signal);
    auto evt = RWResource::get<Event>(handle);
    auto stream = RWResource::get<::lc::validation::Stream>(stream_handle);
    stream->signal(evt, fence);
    _native->signal_event(handle, stream_handle, fence);
    if (device_stats->stats_enabled) {
        device_stats->signal_event(handle, stream_handle, fence);
    }
}
void Device::wait_event(uint64_t handle, uint64_t stream_handle, uint64_t fence) noexcept {
    check_stream(stream_handle, StreamFunc::Wait);
    auto evt = RWResource::get<Event>(handle);
    auto stream = RWResource::get<::lc::validation::Stream>(stream_handle);
    stream->wait(evt, fence);
    _native->wait_event(handle, stream_handle, fence);
    if (device_stats->stats_enabled) {
        device_stats->wait_event(handle, stream_handle, fence);
    }
}
bool Device::is_event_completed(uint64_t handle, uint64_t fence) const noexcept {
    return _native->is_event_completed(handle, fence);
}
void Device::synchronize_event(uint64_t handle, uint64_t fence) noexcept {
    auto evt = RWResource::get<Event>(handle);
    evt->sync(fence);
    _native->synchronize_event(handle, fence);
}

// accel
ResourceCreationInfo Device::create_mesh(
    const AccelOption &option) noexcept {
    auto mesh = _native->create_mesh(option);
    new Mesh(mesh.handle);
    return mesh;
}
void Device::destroy_mesh(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_mesh(handle);
}

ResourceCreationInfo Device::create_curve(const AccelOption &option) noexcept {
    auto curve = _native->create_curve(option);
    new Curve(curve.handle);
    return curve;
}

void Device::destroy_curve(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_curve(handle);
}

ResourceCreationInfo Device::create_motion_instance(const AccelMotionOption &option) noexcept {
    auto motion = _native->create_motion_instance(option);
    new MotionInstance(motion.handle);
    return motion;
}

void Device::destroy_motion_instance(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_motion_instance(handle);
}

ResourceCreationInfo Device::create_procedural_primitive(
    const AccelOption &option) noexcept {
    auto prim = _native->create_procedural_primitive(option);
    new ProceduralPrimitives(prim.handle);
    return prim;
}
void Device::destroy_procedural_primitive(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_procedural_primitive(handle);
}

ResourceCreationInfo Device::create_accel(const AccelOption &option) noexcept {
    auto acc = _native->create_accel(option);
    new Accel(acc.handle);
    return acc;
}
void Device::destroy_accel(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_accel(handle);
}
void *Device::native_handle() const noexcept {
    return _native->native_handle();
}
Usage Device::shader_argument_usage(uint64_t handle, size_t index) noexcept {
    return _native->shader_argument_usage(handle, index);
}
// query
luisa::string Device::query(luisa::string_view property) noexcept {
    using Execution = luisa::compute::DeviceExecutionInfo;
    if (property == Execution::query_name) {
        if (auto info = Execution::decode(_native->query(property))) {
            // The validation layer tracks the lifetime of build inputs.
            info->independent_procedural_bounds = false;
            return info->encode();
        }
        return {};
    }
    return _native->query(property);
}
DeviceExtension *Device::extension(luisa::string_view name) noexcept {
    // Do not bypass validation's BLAS lifetime tracking with a native build.
    if (name.starts_with("luisa.accel.build.")) { return nullptr; }
    auto iter = exts.find(name);
    if (iter != exts.end()) return iter->second.get();
    return _native->extension(name);
}
Device::~Device() {
    exts.clear();
    DeviceStats::deref();
}
void Device::set_name(luisa::compute::Resource::Tag resource_tag, uint64_t resource_handle, luisa::string_view name) noexcept {
    RWResource::get<RWResource>(resource_handle)->name = name;
    _native->set_name(resource_tag, resource_handle, name);
}
luisa::string_view Device::get_name(uint64_t resource_handle) const noexcept {
    return RWResource::get<RWResource>(resource_handle)->name;
}
void Device::check_stream(uint64_t stream, StreamFunc func, uint64_t custom_cmd_id) {
    auto stream_ptr = RWResource::get<RWResource>(stream, "stream");
    if (!stream_ptr) {
        LUISA_ERROR("Invalid stream.");
    }
    auto ite = stream_options.find(stream);
    if (ite == stream_options.end()) {
        LUISA_ERROR("Invalid stream.");
    }
    if (!ite->second.check_stream_func(func, custom_cmd_id)) {
        LUISA_ERROR("{} do not support function \"{}\"", stream_ptr->get_name(), stream_func_name(func));
    }
}

LUISA_EXPORT_API void destroy(DeviceInterface *d) {
    delete d;
}

LUISA_EXPORT_API DeviceInterface *create(Context &&ctx, luisa::shared_ptr<DeviceInterface> &&native) {
    return new Device{std::move(ctx), std::move(native)};
}
SparseTextureCreationInfo Device::create_sparse_texture(
    PixelFormat format, uint dimension,
    uint width, uint height, uint depth,
    uint mipmap_levels, bool simultaneous_access) noexcept {
    auto tex = _native->create_sparse_texture(format, dimension, width, height, depth, mipmap_levels, simultaneous_access);
      new Texture{tex.handle, dimension, simultaneous_access,
                  tex.tile_size, format, tex.tile_size_bytes,
                  uint3(width, height, depth), mipmap_levels,
                  /* is_sparse */ true};
    return tex;
}
void Device::destroy_sparse_texture(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_sparse_texture(handle);
}
void Device::update_sparse_resources(
    uint64_t stream_handle,
    luisa::vector<SparseUpdateTile> &&update_cmds) noexcept {
    for (auto &&i : update_cmds) {
        luisa::visit(
            [&]<typename T>(T const &t) {
                if constexpr (std::is_same_v<T, SparseTextureMapOperation>) {
                    auto tex = RWResource::get<Texture>(i.handle);
                    auto allocation = compute::detail::plan_sparse_tile_allocation(
                        tex->dim(), t.tile_count, tex->tile_size_bytes());
                    if (!allocation) {
                        LUISA_ERROR(
                            "Invalid sparse texture map allocation: {}.",
                            compute::detail::sparse_tile_allocation_status_name(
                                allocation.status));
                    }
                    auto heap = RWResource::get<SparseHeap>(t.allocated_heap);
                    if (allocation.byte_size > heap->size()) {
                        LUISA_ERROR("Map size out of range. Required size: {}, heap size: {}", allocation.byte_size, heap->size());
                    }

                } else if constexpr (std::is_same_v<T, SparseBufferMapOperation>) {
                    auto heap = RWResource::get<SparseHeap>(t.allocated_heap);
                    auto buffer = RWResource::get<Buffer>(i.handle);
                    auto allocation = compute::detail::plan_sparse_tile_allocation(
                        1u, uint3{t.tile_count, 1u, 1u},
                        buffer->tile_size());
                    if (!allocation) {
                        LUISA_ERROR(
                            "Invalid sparse buffer map allocation: {}.",
                            compute::detail::sparse_tile_allocation_status_name(
                                allocation.status));
                    }
                    if (allocation.byte_size > heap->size()) {
                        LUISA_ERROR("Map size out of range. Required size: {}, heap size: {}", allocation.byte_size, heap->size());
                    }
                }
            },
            i.operations);
    }
    _native->update_sparse_resources(stream_handle, std::move(update_cmds));
}
SparseBufferCreationInfo Device::create_sparse_buffer(const Type *element, size_t elem_count) noexcept {
    auto buffer = _native->create_sparse_buffer(element, elem_count);
    new Buffer{buffer.handle, buffer.tile_size_bytes};
    return buffer;
}

void Device::destroy_sparse_buffer(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->destroy_sparse_buffer(handle);
}
ResourceCreationInfo Device::allocate_sparse_buffer_heap(size_t byte_size) noexcept {
    auto r = _native->allocate_sparse_buffer_heap(byte_size);
    new SparseHeap(r.handle, byte_size, Resource::Tag::SPARSE_BUFFER_HEAP);
    return r;
}
void Device::deallocate_sparse_buffer_heap(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->deallocate_sparse_buffer_heap(handle);
}
ResourceCreationInfo Device::allocate_sparse_texture_heap(size_t byte_size) noexcept {
    auto r = _native->allocate_sparse_texture_heap(byte_size);
    new SparseHeap(r.handle, byte_size, Resource::Tag::SPARSE_TEXTURE_HEAP);
    return r;
}
void Device::deallocate_sparse_texture_heap(uint64_t handle) noexcept {
    RWResource::dispose(handle);
    _native->deallocate_sparse_texture_heap(handle);
}

// ---------------------------------------------------------------------------
// Direct storage
//
// The validation layer owns one `Stream` record per direct-storage stream (its
// direction plus the shared resource/usage bookkeeping) while every native
// operation goes to the backend through the DeviceInterface DStorage contract.
// The records keep the same deferred-retirement model as the rest of the layer:
// a file or host allocation may be dropped right after a dispatch.
// ---------------------------------------------------------------------------

DStorageCapabilities Device::query_dstorage_capabilities() const noexcept {
    return _native->query_dstorage_capabilities();
}

bool Device::configure_dstorage(const DStorageConfig &config) noexcept {
    return _native->configure_dstorage(config);
}

ResourceCreationInfo Device::create_dstorage_stream(const DStorageStreamOption &option) noexcept {
    // Repeat the frontend capability/option guards: validation forwards straight
    // to the backend, so without them a request that the public API rejects would
    // slip through whenever the layer is enabled.
    auto capabilities = _native->query_dstorage_capabilities();
    if (!dstorage_is_known_stream_type(option.type)) {
        LUISA_ERROR_WITH_LOCATION(
            "Cannot create a DirectStorage stream of unknown direction ({}).",
            static_cast<uint32_t>(option.type));
    }
    auto supported = option.type == DStorageStreamType::Upload ?
                         capabilities.supports_upload :
                         capabilities.supports_download;
    if (!supported) {
        LUISA_ERROR_WITH_LOCATION(
            "A DirectStorage {} stream cannot be created: the wrapped backend "
            "reports supports_upload = {} and supports_download = {}.",
            dstorage_stream_type_name(option.type),
            capabilities.supports_upload, capabilities.supports_download);
    }
    if (auto error = dstorage_stream_option_error(option, capabilities); !error.empty()) {
        LUISA_ERROR_WITH_LOCATION(
            "Cannot create a DirectStorage {} stream: {}.",
            dstorage_stream_type_name(option.type), error);
    }
    auto info = _native->create_dstorage_stream(option);
    if (!info.valid()) { return info; }
    auto *stream = new Stream(this, info.handle, StreamTag::CUSTOM);
    stream->set_dstorage_type(option.type);
    StreamOption opt;
    opt.func = static_cast<StreamFunc>(
        luisa::to_underlying(StreamFunc::Custom) |
        luisa::to_underlying(StreamFunc::Signal) |
        luisa::to_underlying(StreamFunc::Wait) |
        luisa::to_underlying(StreamFunc::Sync));
    add_custom_stream(info.handle, std::move(opt));
    // Same bookkeeping as `create_stream()`: a DirectStorage stream is a stream, so
    // the statistics layer must know it (a dispatch of it is timed and reported by
    // the very same `DeviceStats::dispatch_stream`/`create_stream` records).
    device_stats->create_stream(info.handle, StreamTag::CUSTOM);
    return info;
}

void Device::destroy_dstorage_stream(uint64_t stream_handle) noexcept {
    {
        std::lock_guard lck{Stream::global_lock()};
        if (auto *stream = RWResource::try_get<::lc::validation::Stream>(stream_handle)) {
            stream->sync();
        }
        Stream::retire(stream_handle);
        RWResource::dispose(stream_handle);
    }
    {
        std::lock_guard lck{stream_mtx};
        stream_options.erase(stream_handle);
    }
    _native->destroy_dstorage_stream(stream_handle);
    device_stats->destroy_stream(stream_handle);
}

void Device::synchronize_dstorage_stream(uint64_t stream_handle) noexcept {
    check_stream(stream_handle, StreamFunc::Sync);
    RWResource::get<::lc::validation::Stream>(stream_handle)->sync();
    _native->synchronize_dstorage_stream(stream_handle);
}

void Device::dispatch_dstorage(uint64_t stream_handle, DStorageCommandList &&list) noexcept {
    auto *stream = RWResource::get<::lc::validation::Stream>(stream_handle);
    // Validation only: the list is still the DStorage list that goes to the
    // backend below (it is never converted to a generic `CommandList`).
    auto executed_layer = stream->validate_dstorage_dispatch(list);
    stream->check_compete();
    // ---- generic completion/statistics bookkeeping, ported to the list --------
    // `Device::dispatch()` prepends one internal callback that (a) runs the stats
    // finaliser and (b) advances the layer of this stream from its *handle*.  The
    // DStorage path needs exactly the same two effects; the only difference is the
    // container it prepends to.
    luisa::move_only_function<void()> func;
    bool requires_tic = false;
    double *start_time = nullptr;
    // The statistics mutex is held for the bookkeeping call only.  Unlike the
    // generic path, a DStorage dispatch may complete *synchronously* and run the
    // prepended callback on this very thread; that callback's finaliser locks the
    // same mutex, so holding it across the native call would self-deadlock.
    {
        std::lock_guard lck{device_stats->mtx};
        if (device_stats->stats_enabled) {
            if (device_stats->next_stats_stream_name.empty()) {
                device_stats->next_stats_stream_name = "Unknown";
            }
            func = device_stats->dispatch_stream(stream_handle, std::move(device_stats->next_stats_stream_name),
                                                 requires_tic, start_time);
        }
    }
    // Do not let a synchronous completion observe an uninitialised start time.
    if (start_time != nullptr) { *start_time = 0.0; }
    // Captures the *handle*, never the `Stream *`: the callback runs on a backend
    // completion thread that may outlive a destroyed stream, and
    // `sync_layer_by_handle` resolves (or skips) it under the stream lock.
    list.prepend_callback(
        [stream_handle, func = std::move(func), executed_layer]() {
            if (func) { func(); }
            Stream::sync_layer_by_handle(stream_handle, executed_layer);
        });
    _native->dispatch_dstorage(stream_handle, std::move(list));
    if (start_time != nullptr) {
        // The completion callback also touches `clk` under this mutex. Serialize
        // the tail with it, and use the captured pointer rather than re-reading
        // the atomic enable flag after dispatch may have completed synchronously.
        std::lock_guard lck{device_stats->mtx};
        // Events of a direct-storage list travel through `signal_event()`/
        // `wait_event()` (they are not list commands), so they are already
        // accounted there and must not be counted twice here.
        if (requires_tic) {
            *start_time = 0.0;
            device_stats->clk.tic();
        } else {
            *start_time = device_stats->clk.toc();
        }
    }
}

void Device::set_dstorage_stream_log_callback(
    uint64_t stream_handle, const StreamLogCallback &callback) noexcept {
    _native->set_dstorage_stream_log_callback(stream_handle, callback);
}

DStorageFileCreationInfo Device::open_dstorage_file(
    luisa::string_view path, const DStorageFileOpenOption &option) noexcept {
    auto file = _native->open_dstorage_file(path, option);
    if (file.valid()) {
        // The backend retains the file for every in-flight request, so destroying
        // the wrapper right after a dispatch is legal and non-blocking.
        auto *res = new RWResource(file.handle, RWResource::Tag::DSTORAGE_FILE, false);
        res->set_deferred_retire(true);
        // The *granted* access is authoritative and is never widened here.
        res->set_dstorage_access(file.access);
    }
    return file;
}

DStorageFileCreationInfo Device::create_dstorage_file(
    luisa::string_view path, size_t initial_size_bytes,
    const DStorageFileCreateOption &option) noexcept {
    auto file = _native->create_dstorage_file(path, initial_size_bytes, option);
    if (file.valid()) {
        auto *res = new RWResource(file.handle, RWResource::Tag::DSTORAGE_FILE, false);
        res->set_deferred_retire(true);
        res->set_dstorage_access(file.access);
    }
    return file;
}

void Device::close_dstorage_file(uint64_t file_handle) noexcept {
    _native->close_dstorage_file(file_handle);
    RWResource::dispose(file_handle);
}

DStorageFileInfo Device::query_dstorage_file_info(uint64_t file_handle) const noexcept {
    return _native->query_dstorage_file_info(file_handle);
}

DStoragePinnedMemoryInfo Device::pin_dstorage_memory(
    void *ptr, size_t size_bytes, DStorageHostMemoryUsage usage) noexcept {
    auto info = _native->pin_dstorage_memory(ptr, size_bytes, usage);
    if (info.valid()) {
        auto *res = new RWResource(info.handle, RWResource::Tag::DSTORAGE_PINNED_MEMORY, false);
        // The recorded usage is what keeps a const-originated pin upload-only: a
        // mutable pin may be a download destination, a const one may not.
        res->set_dstorage_usage(usage);
        res->set_dstorage_access(dstorage_host_memory_access(usage));
        res->set_dstorage_host_size(size_bytes);
        res->set_dstorage_host_ptr(ptr);
    }
    return info;
}

void Device::unpin_dstorage_memory(uint64_t handle) noexcept {
    _native->unpin_dstorage_memory(handle);
    RWResource::dispose(handle);
}

DStorageHostMemoryInfo Device::allocate_dstorage_host_memory(
    size_t size_bytes, const DStorageHostMemoryOption &option) noexcept {
    auto info = _native->allocate_dstorage_host_memory(size_bytes, option);
    if (info.valid()) {
        auto *res = new RWResource(info.handle, RWResource::Tag::DSTORAGE_PINNED_MEMORY, false);
        res->set_deferred_retire(true);
        res->set_dstorage_usage(option.usage);
        res->set_dstorage_access(dstorage_host_memory_access(option.usage));
        res->set_dstorage_host_size(size_bytes);
        res->set_dstorage_host_ptr(info.host_ptr);
    }
    return info;
}

void Device::free_dstorage_host_memory(uint64_t handle) noexcept {
    _native->free_dstorage_host_memory(handle);
    RWResource::dispose(handle);
}

void Device::set_dstorage_stream_error_callback(
    uint64_t stream_handle, DStorageErrorCallback callback) noexcept {
    _native->set_dstorage_stream_error_callback(stream_handle, std::move(callback));
}

DStorageErrorRecord Device::poll_dstorage_stream_last_error(uint64_t stream_handle) noexcept {
    return _native->poll_dstorage_stream_last_error(stream_handle);
}

void Device::cancel_dstorage_stream_requests(
    uint64_t stream_handle, uint64_t mask, uint64_t value) noexcept {
    _native->cancel_dstorage_stream_requests(stream_handle, mask, value);
}

DStorageQueueStatus Device::query_dstorage_stream_queue_status(uint64_t stream_handle) const noexcept {
    return _native->query_dstorage_stream_queue_status(stream_handle);
}

DStorageStreamInfo Device::query_dstorage_stream_info(uint64_t stream_handle) const noexcept {
    return _native->query_dstorage_stream_info(stream_handle);
}

void Device::dstorage_compress(const void *data, size_t size_bytes,
                               DStorageCompression algorithm,
                               DStorageCompressionQuality quality,
                               luisa::vector<std::byte> &result) noexcept {
    _native->dstorage_compress(data, size_bytes, algorithm, quality, result);
}

luisa::unique_ptr<DStorageCompressor> Device::create_dstorage_compressor(
    DStorageCompression algorithm, DStorageCompressionQuality quality,
    uint32_t threads) noexcept {
    // Forward the native compressor rather than replacing it with the allocating
    // default: DX codec pools, Vulkan's CPU codec and nvCOMP must survive the layer.
    return _native->create_dstorage_compressor(algorithm, quality, threads);
}

ResourceCreationInfo Device::register_dstorage_buffer(
    uint64_t buffer_handle, size_t size_bytes, DStorageStreamType type) noexcept {
    return _native->register_dstorage_buffer(buffer_handle, size_bytes, type);
}

void Device::unregister_dstorage_buffer(uint64_t registration_handle) noexcept {
    _native->unregister_dstorage_buffer(registration_handle);
}

}// namespace lc::validation
