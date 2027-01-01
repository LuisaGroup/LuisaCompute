#pragma once

#include <atomic>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/hash.h>
#include <luisa/runtime/rhi/pixel.h>

namespace luisa::compute {

class DeviceInterface;
class Device;

namespace detail {
class ShaderInvokeBase;
}// namespace detail

constexpr auto invalid_resource_handle = ~0ull;

struct ResourceCreationInfo {
    uint64_t handle;
    void *native_handle;

    [[nodiscard]] constexpr auto valid() const noexcept { return handle != invalid_resource_handle; }

    void invalidate() noexcept {
        handle = invalid_resource_handle;
        native_handle = nullptr;
    }

    [[nodiscard]] static constexpr auto make_invalid() noexcept {
        return ResourceCreationInfo{invalid_resource_handle, nullptr};
    }
};

struct BufferCreationInfo : public ResourceCreationInfo {
    size_t element_stride;
    size_t total_size_bytes;
    [[nodiscard]] static constexpr auto make_invalid() noexcept {
        BufferCreationInfo info{
            .element_stride = 0,
            .total_size_bytes = 0};
        info.handle = invalid_resource_handle;
        info.native_handle = nullptr;
        return info;
    }
};

struct SwapchainOption {
    uint64_t display;
    uint64_t window;
    uint2 size;
    bool wants_hdr = false;
    bool wants_vsync = true;
    bool wants_transparent = false;
    uint back_buffer_count = 2;
};

struct SwapchainCreationInfo : public ResourceCreationInfo {
    PixelStorage storage;
};

struct ShaderCreationInfo : public ResourceCreationInfo {
    uint3 block_size;
    /// Whether AOT compilation (compile_to) succeeded. Always true for JIT.
    /// False only when DXC/HLSL compilation failed in compile_only mode.
    bool compile_ok{true};

    [[nodiscard]] static auto make_invalid() noexcept {
        ShaderCreationInfo info{};
        info.invalidate();
        return info;
    }
};

struct SparseTextureCreationInfo : public ResourceCreationInfo {
    size_t tile_size_bytes;
    uint3 tile_size;

    [[nodiscard]] static auto make_invalid() noexcept {
        SparseTextureCreationInfo info{};
        info.invalidate();
        return info;
    }
};

struct SparseBufferCreationInfo : public BufferCreationInfo {
    size_t tile_size_bytes;

    [[nodiscard]] static auto make_invalid() noexcept {
        SparseBufferCreationInfo info{};
        info.invalidate();
        return info;
    }
};

// Backend-facing description of one opacity micromap
// (VK_KHR_opacity_micromap / VK_EXT_opacity_micromap). A POD: the frontend owns
// the packed bits in ordinary `Buffer<uint>`s and hands their handles over, so a
// backend never sees a host pointer and the command graph can order the bake
// against the acceleration-structure build.
struct OpacityMicromapOption {
    // 0 = two-state (1 bit per micro triangle), 1 = four-state (2 bits).
    uint32_t format{0u};
    // 0..15; each level quadruples the micro-triangle count.
    uint32_t subdivision_level{0u};
    // Number of micromap triangles, i.e. the number of per-triangle records the
    // backend generates.
    uint32_t triangle_count{0u};
    // 0 = no index buffer, otherwise the byte size of one index (1/2/4).
    uint32_t index_format{0u};
    // Packed micro-triangle opacity bits (a storage buffer of this device).
    uint64_t data_buffer{invalid_resource_handle};
    size_t data_offset{0u};
    size_t data_size{0u};
    // Per-triangle micromap index, only when `index_format != 0`.
    uint64_t index_buffer{invalid_resource_handle};
    size_t index_offset{0u};
    size_t index_size{0u};
};

struct AccelOption {

    enum struct UsageHint : uint32_t {
        FAST_TRACE,// build with best quality
        FAST_BUILD // optimize for frequent rebuild
    };
    // Explicit placement is for a build-once triangle TLAS with fixed BLAS
    // addresses. Use only for traversal; no instance-buffer reads or updates.
    // PREFER_DEVICE allows nonlocal placement if a local allocation is unsafe.
    enum struct Storage : uint8_t {
        DEFAULT,
        HOST,
        PREFER_DEVICE
    };
    enum struct MotionMode : uint8_t {
        MATRIX,
        SRT,
    };

    struct Motion {
        uint keyframe_count{0};         // <= 1 means no motion blur, otherwise the number of keyframes in [time_start, time_end]
        float time_start{0.f};          // the start time of the motion blur effect
        float time_end{1.f};            // the end time of the motion blur effect
        bool should_vanish_start{false};// whether the object should vanish before time_start
        bool should_vanish_end{false};  // whether the object should vanish after time_end

        using Mode = MotionMode;
        Mode mode{};// only valid for motion blur geometry

        [[nodiscard]] constexpr auto is_enabled() const noexcept { return keyframe_count > 1; }
        [[nodiscard]] constexpr explicit operator bool() const noexcept { return is_enabled(); }
    };

    UsageHint hint{UsageHint::FAST_TRACE};
    bool allow_compaction{false};
    bool allow_update{false};

    // motion blur
    Motion motion;
    Storage storage{Storage::DEFAULT};
};

using AccelUsageHint = AccelOption::UsageHint;
using AccelMotionOption = AccelOption::Motion;
using AccelMotionMode = AccelMotionOption::Mode;

/// \brief Options for shader creation.
struct ShaderOption {
    /// \brief Whether to enable shader cache.
    /// \details LuisaCompute uses shader cache to avoid redundant shader
    ///   compilation. Cache read/write behaviors are controlled by the
    ///   `read_shader_cache` and `write_shader_cache` methods in `BinaryIO`
    ///   passed via `class DeviceConfig` to backends on device creation.
    ///   This field has no effects if a user-defined `name` is provided.
    /// \sa DeviceConfig
    /// \sa BinaryIO
    bool enable_cache{true};
    /// \brief Whether to enable fast math.
    bool enable_fast_math{true};
    /// \brief Whether to enable debug info.
    bool enable_debug_info{false};
    /// \brief Whether to create the shader object.
    /// \details No shader object will be created if this field is set to
    ///   `true`. This field is useful for AOT compilation.
    bool compile_only{false};
    /// @brief The maximum number of registers used by the shader.
    /// \details If set to a positive value, the shader will be compiled with
    ///   the specified number of registers. This field has no effect on CPU
    ///   backend.
    uint32_t max_registers{0};
    /// \brief Whether to measure time spent on each compilation phase.
    bool time_trace{false};
    /// \brief Whether to enable extended acceleration structure limits.
    /// \details If set to true, the shader will be compiled with support for
    ///   massive instance counts (>2^24) in acceleration structures. Only has
    ///   effect on the Metal backend; other backends ignore this option.
    bool enable_extended_accel_limits{false};
    /// \brief Whether to enable the XIR scalarizer in the SPIR-V optimization
    ///   pipeline.
    /// \details The scalarizer decomposes vector operations into scalar
    ///   components. It is disabled by default: measurements on the Vulkan
    ///   backend show that keeping vectors intact preserves GVN/CSE
    ///   effectiveness and produces ~10% smaller SPIR-V modules. Only has
    ///   effect on backends compiling through the XIR-to-SPIR-V pipeline.
    ///   The `LUISA_XIR_ENABLE_SCALARIZER` environment variable, when set,
    ///   overrides this field.
    bool enable_scalarizer{false};
    /// \brief Whether XIR backends may outline stateful ray-query loops into
    ///   native ray-query pipelines and intersection functions.
    /// \details This is enabled by default. Disabling it preserves the
    ///   stateful query-loop representation and is primarily useful for
    ///   validation and performance comparisons. When enabled, a backend may
    ///   still retain a stateful loop when its device/capture profitability
    ///   policy prefers that representation. It currently affects the Metal4
    ///   AIR backend; other backends may ignore it.
    bool enable_ray_query_pipeline{true};
    /// \brief Force eligible ray-query loops into native pipelines.
    /// \details This bypasses backend profitability selection but never
    ///   bypasses semantic/ABI rejection (for example procedural candidates
    ///   unsupported by an intersection-function path). It is intended for
    ///   validation and matched performance experiments.
    bool force_ray_query_pipeline{false};
    /// Whether the generated shader is guaranteed not to sample
    /// R10G10B10A2 textures through a bindless array. This is a
    /// semantics-preserving specialization only when the caller has a
    /// complete immutable resource proof; the default retains the generic
    /// packed-texture path.
    bool assume_no_packed_textures{false};
    /// \brief Whether the native driver may run its full optimization
    ///   pipeline while creating the shader.
    /// \details Disabling this option provides a bounded-compilation escape
    ///   hatch for unusually large shaders whose driver optimizer would
    ///   otherwise consume excessive time or memory. It can reduce execution
    ///   performance and currently only affects Vulkan compute pipelines.
    bool enable_driver_optimization{true};
    /// \brief A user-defined name for the shader.
    /// \details If provided, the shader will be read from or written to disk
    ///   via the `BinaryIO` object (passed to backends on device creation)
    ///   through the `read_shader_bytecode` and `write_shader_bytecode` methods.
    ///   The `enable_cache` field will be ignored if this field is not empty.
    /// \sa DeviceConfig
    /// \sa BinaryIO
    luisa::string name;
    /// \brief Include code in the backend's native shader representation.
    /// \details If provided, the backend incorporates this string into the generated
    ///   shader module. The accepted representation is backend-specific (for example,
    ///   source code for source-generating backends and LLVM IR/bitcode for the direct
    ///   LLVM HIP backend). This field is useful for interoperation with external callables.
    /// \sa ExternalCallable
    luisa::string native_include;
    /// \brief Optional output file path for shader cost-model & optimization statistics.
    /// \details Empty by default, which completely disables cost-model analysis
    ///   (zero compile-time overhead and zero file I/O). When non-empty, the backend
    ///   runs read-only static/ISA analysis across compilation stages and writes the
    ///   serialized comprehensive statistics report (JSON) to this path. This option is
    ///   strictly observational: it never alters optimization passes, codegen choices,
    ///   or emitted shader binaries, and is excluded from ShaderOption hashing/cache keys.
    luisa::string stats_file_path;
    /// @brief Cluster launch dimensions in thread blocks (CUDA-only, sm_90+).
    /// @details `{0, 0, 0}` means no cluster launch. Any component must be either
    ///   all zero or all positive; the grid dimensions must be divisible by the
    ///   cluster dimensions (CUDA rejects the launch otherwise). Requests fail
    ///   closed with an error on non-CUDA backends and on devices/drivers below
    ///   the cluster-launch tier.
    uint3 cluster_dim{0u, 0u, 0u};
    /// @brief Portable cluster-size policy for cluster launches (CUDA-only).
    /// @details 0 = default/unset (driver/function default),
    ///   1 = portable (require a portable cluster size),
    ///   2 = non-portable (allow a non-portable cluster size).
    ///   Requires sm_90+ and CUDA 13.5 headers plus driver >= 13.5; fails closed
    ///   below that and on non-CUDA backends.
    uint8_t portable_cluster_size_mode{0u};
    /// @brief Shared-memory mode for the launch (CUDA-only, CUDA 13.5+).
    /// @details 0 = default/unset, 1 = default/normal (portable shared memory),
    ///   2 = oversized/prefer-shared (may fall back to an 8 KiB L1 cache).
    ///   Requires CUDA 13.5 headers plus driver >= 13.5; fails closed below that
    ///   and on non-CUDA backends.
    uint8_t shared_memory_mode{0u};
    /// @brief Dynamic shared-memory bytes per thread block (CUDA-only).
    /// @details Passed to the launch's `sharedMemBytes`. A non-zero value also
    ///   raises `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` on the loaded
    ///   function. Fails closed on non-CUDA backends.
    uint32_t dynamic_shared_memory_bytes{0u};
    /// \brief The caller will always supply the dispatch extent directly.
    /// \details Backends may omit the indirect variant. Leave this unset for
    ///   shaders that can be launched through an IndirectDispatchBuffer.
    bool direct_dispatch_only{false};
};

/// \brief Returns the name of the first CUDA-only ShaderOption launch attribute
///   that is set in `option`, or `nullptr` when none is set.
/// \details Non-CUDA backends call this at shader creation to fail closed with a
///   named error instead of silently dropping a launch attribute.
[[nodiscard]] inline const char *cuda_only_shader_option_attribute(const ShaderOption &option) noexcept {
    if (option.cluster_dim.x != 0u || option.cluster_dim.y != 0u || option.cluster_dim.z != 0u) {
        return "cluster_dim";
    }
    if (option.portable_cluster_size_mode != 0u) { return "portable_cluster_size_mode"; }
    if (option.shared_memory_mode != 0u) { return "shared_memory_mode"; }
    if (option.dynamic_shared_memory_bytes != 0u) { return "dynamic_shared_memory_bytes"; }
    return nullptr;
}

class Resource;

/// \brief Reference-count block shared by all the copies of one `Resource`.
/// \details A resource that is never copied keeps `Resource::_rc == nullptr`, so the
/// plain single-owner path allocates nothing and never touches an atomic: the block
/// is created lazily, only when a copy is actually made, and it holds the number of
/// live handles plus one word of state the handles must agree on.
///
/// The block deliberately carries no teardown hook. A release always runs from inside
/// the destructor body of the concrete class (see `Resource::destroy()`), which is the
/// one context where a plain virtual call still reaches the right override, so a hook
/// would only add an indirection in front of that same virtual call.
///
/// Blocks are recycled through a process-wide `ConcurrentPool`, so promoting a
/// single-owner resource to shared ownership costs one compare-and-swap instead of a
/// call into the general-purpose allocator.
struct ResourceRefCount {
    /// Number of live `Resource` instances sharing the underlying object.
    std::atomic<int64_t> count{1};
    /// \brief Word of state that every handle of the resource shares.
    /// \details A shared object has exactly one device-side identity, so any mutable
    /// frontend state that names a point *on that object* (rather than a per-handle
    /// recording of work to submit) has to live here instead of in one instance --
    /// otherwise two copies would disagree about the same object. `Event` keeps the
    /// fence it has signaled here; every other resource leaves it at zero.
    /// \sa Resource::_init_shared_state
    std::atomic<uint64_t> state{0u};
};

/// \brief Base class of every frontend handle of a device-side object.
/// \details A `Resource` owns a *shared* lifetime: copying it produces another handle
/// to the very same underlying API object, and that object is torn down by the last
/// live handle only. A handle that is never copied stays the only owner and never
/// allocates a `ResourceRefCount`, so the plain move-only usage is allocation free.
///
/// Copies share the device-side object, but *not* the per-instance frontend
/// bookkeeping some subclasses keep next to it (for example `Accel`'s pending
/// modification list or `BindlessArray`'s pending updates), because that state is a
/// property of the handle rather than of the object. Record a mutation and commit it
/// through one handle instead of spreading it over several copies.
class LUISA_RUNTIME_API Resource {

    friend class Device;
    friend class detail::ShaderInvokeBase;

public:
    enum struct Tag : uint32_t {
        BUFFER,
        TEXTURE,
        BINDLESS_ARRAY,
        MESH,
        CURVE,
        PROCEDURAL_PRIMITIVE,
        MOTION_INSTANCE,
        ACCEL,
        STREAM,
        EVENT,
        SHADER,
        RASTER_SHADER,
        SWAP_CHAIN,
        DEPTH_BUFFER,
        DSTORAGE_FILE,
        DSTORAGE_PINNED_MEMORY,
        SPARSE_BUFFER,
        SPARSE_TEXTURE,
        SPARSE_BUFFER_HEAP,
        SPARSE_TEXTURE_HEAP,
        // Hardware opacity micromap (VK_KHR/EXT_opacity_micromap). Deliberately
        // *not* `TEXTURE`: a micromap has no image, format or layout, dies through
        // its own destroy entry point, and cannot be bound to a shader at all.
        OPACITY_MICROMAP,
    };

private:
    luisa::shared_ptr<DeviceInterface> _device{nullptr};
    ResourceCreationInfo _info{};
    Tag _tag{};
    uint64_t _uid{};
    /// Shared-ownership block, or `nullptr` while this instance is the only owner.
    /// Mutable because making a copy of a single-owner resource promotes the *source*
    /// to shared ownership as well; atomic because two threads may copy the *same*
    /// handle concurrently, and the promotion then has to pick a single winner.
    mutable std::atomic<ResourceRefCount *> _rc{nullptr};

private:
    [[noreturn]] static void _error_invalid() noexcept;

protected:
    /// \brief Tear down the underlying API object.
    /// \details Called exactly once, by the last live owner of the resource, from
    /// within `_release()` -- never directly by a C++ destructor.
    ///
    /// The call can only be dispatched correctly from the destructor body of the class
    /// that introduces the override, because only there is the dynamic type still that
    /// class; one frame later the override has been superseded by its base's and would
    /// be skipped silently. Hence the rule: *every class that overrides `destroy()` must
    /// declare a destructor whose body calls `_release()`*. Implementations must be
    /// no-ops on an invalid (`!*this`) resource, because a moved-from or `release()`d
    /// instance still reaches this function.
    virtual void destroy() noexcept = 0;

    static void _check_same_derived_types(const Resource &lhs,
                                          const Resource &rhs) noexcept;

    /// \brief Give up this instance's ownership.
    /// \details Destroys the underlying object when this is the last live owner.
    /// Every derived destructor calls this (see `~Buffer()` and friends) while the
    /// dynamic type is still the concrete class, so `destroy()` dispatches to the right
    /// override whether or not this instance was shared.
    void _release() noexcept;

    /// \brief Adopt a reference to `other`'s underlying object.
    /// \details Allocates the reference-count block through
    /// `luisa::new_with_allocator` when `other` still has a single owner, and makes
    /// `other` shared as well.
    void _share(const Resource &other) noexcept;

    /// \brief The block shared by every handle of this object, or `nullptr` while this
    /// instance is the only owner.
    /// \details Derived classes use it to reach the word every copy shares
    /// (`ResourceRefCount::state`) without exposing the block to callers.
    [[nodiscard]] ResourceRefCount *_shared_block() const noexcept {
        return _rc.load(std::memory_order_acquire);
    }

    /// \brief Seed `ResourceRefCount::state` for the handles that will share this
    /// object.
    /// \details Runs at most once per resource, right before `_share()` publishes the
    /// block it just created, and only for a resource that was a single owner up to
    /// that point -- a block that already exists keeps the state its own seed produced.
    /// It is invoked on the *source* handle of the copy, which is a completely
    /// constructed object there, so a derived override dispatches correctly; calling it
    /// on `*this` would not, because that object is still under construction.
    ///
    /// The default leaves the word at zero, which is all a resource whose copies need to
    /// agree on nothing beyond the lifetime requires.
    virtual void _init_shared_state(ResourceRefCount & /*block*/) const noexcept {}

    void _check_is_valid() const noexcept {
#ifndef NDEBUG
        if (!*this) [[unlikely]] { _error_invalid(); }
#endif
    }

protected:
    // protected constructors for derived classes
    Resource() noexcept { _info.invalidate(); }
    Resource(DeviceInterface *device, Tag tag, const ResourceCreationInfo &info) noexcept;
    Resource(Resource &&) noexcept;
    Resource(const Resource &) noexcept;
    /// \brief Take over the ownership of `rhs`, releasing the current object.
    /// \details Protected, like the copy/move constructors above, because
    /// `Resource` is the common base of *unrelated* handle types: exposing the
    /// assignment would let an implicit upcast pair two different object kinds,
    /// and the only guard available at that level is `Tag`, which several
    /// concrete types share (`Buffer`/`ByteBuffer`/`IndirectDispatchBuffer`,
    /// `Image`/`Volume`, `SparseTexture`/`SparseImage`/`SparseVolume`,
    /// `Event`/`TimelineEvent`). Every concrete subclass exposes its own
    /// type-exact copy/move assignment instead.
    Resource &operator=(Resource &&rhs) noexcept;
    Resource &operator=(const Resource &rhs) noexcept;

    /// \brief Give out the ownership of the resource without destroying it.
    /// \details The caller becomes responsible for the returned handle, so this is
    /// only allowed while the resource is *not* shared: releasing one of several
    /// copies would leave the others owning an object the caller now manages.
    [[nodiscard]] ResourceCreationInfo release() noexcept;

public:
    virtual ~Resource() noexcept;
    [[nodiscard]] auto device() const noexcept { return _device.get(); }
    [[nodiscard]] auto handle() const noexcept { return _info.handle; }
    [[nodiscard]] auto native_handle() const noexcept { return _info.native_handle; }
    [[nodiscard]] auto tag() const noexcept { return _tag; }
    [[nodiscard]] auto uid() const noexcept { return _uid; }
    [[nodiscard]] auto valid() const noexcept { return _info.valid(); }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    /// Number of live instances sharing this resource (always >= 1 for a valid one).
    [[nodiscard]] auto reference_count() const noexcept {
        auto rc = _rc.load(std::memory_order_acquire);
        return rc == nullptr ? int64_t{1} : rc->count.load(std::memory_order_relaxed);
    }
    void set_name(luisa::string_view name) const noexcept;
};

}// namespace luisa::compute

namespace luisa {

template<>
struct hash<compute::ShaderOption> {
    using is_avalanching = void;
    [[nodiscard]] auto operator()(const compute::ShaderOption &option,
                                  uint64_t seed = hash64_default_seed) const noexcept {
        constexpr auto enable_cache_shift = 0u;
        constexpr auto enable_fast_math_shift = 1u;
        constexpr auto enable_debug_info_shift = 2u;
        constexpr auto compile_only_shift = 3u;
        constexpr auto enable_extended_accel_limits_shift = 4u;
        constexpr auto enable_driver_optimization_shift = 5u;
        constexpr auto enable_scalarizer_shift = 6u;
        constexpr auto enable_ray_query_pipeline_shift = 7u;
        constexpr auto force_ray_query_pipeline_shift = 8u;
        constexpr auto assume_no_packed_textures_shift = 9u;
        constexpr auto direct_dispatch_only_shift = 10u;
        auto opt_hash = hash_value((static_cast<uint>(option.enable_cache) << enable_cache_shift) |
                                       (static_cast<uint>(option.enable_fast_math) << enable_fast_math_shift) |
                                       (static_cast<uint>(option.enable_debug_info) << enable_debug_info_shift) |
                                       (static_cast<uint>(option.compile_only) << compile_only_shift) |
                                       (static_cast<uint>(option.enable_extended_accel_limits) << enable_extended_accel_limits_shift) |
                                       (static_cast<uint>(option.enable_driver_optimization) << enable_driver_optimization_shift) |
                                       (static_cast<uint>(option.enable_scalarizer) << enable_scalarizer_shift) |
                                       (static_cast<uint>(option.enable_ray_query_pipeline) << enable_ray_query_pipeline_shift) |
                                       (static_cast<uint>(option.force_ray_query_pipeline) << force_ray_query_pipeline_shift) |
                                       (static_cast<uint>(option.assume_no_packed_textures) << assume_no_packed_textures_shift) |
                                       (static_cast<uint>(option.direct_dispatch_only) << direct_dispatch_only_shift),
                                   seed);
        // `stats_file_path` (like `time_trace`) is intentionally excluded from the
        // hash so shader cache identity and AOT binary keys are unaffected.
        auto name_hash = hash_value(option.name, seed);
        auto native_include_hash = hash_value(option.native_include, seed);
        auto max_registers_hash = hash_value(option.max_registers, seed);
        // CUDA-only launch attributes are part of the shader's cache identity:
        // a cached module is loaded with the same function attributes and
        // launched with the same cluster/shared-memory configuration.
        auto cluster_dim_hash = hash_combine(
            {hash_value(option.cluster_dim.x, seed),
             hash_value(option.cluster_dim.y, seed),
             hash_value(option.cluster_dim.z, seed)},
            seed);
        auto launch_attributes_hash = hash_value(
            (static_cast<uint64_t>(option.portable_cluster_size_mode) << 0u) |
                (static_cast<uint64_t>(option.shared_memory_mode) << 8u) |
                (static_cast<uint64_t>(option.dynamic_shared_memory_bytes) << 16u),
            seed);
        return hash_combine(
            {opt_hash, name_hash, native_include_hash, max_registers_hash,
             cluster_dim_hash, launch_attributes_hash},
            seed);
    }
};

template<>
struct hash<compute::AccelOption> {
    using is_avalanching = void;
    [[nodiscard]] auto operator()(const compute::AccelOption &option,
                                  uint64_t seed = hash64_default_seed) const noexcept {
        constexpr auto hint_shift = 0u;
        constexpr auto allow_compaction_shift = 8u;
        constexpr auto allow_update_shift = 9u;
        constexpr auto storage_shift = 10u;
        return hash_value((static_cast<uint>(option.hint) << hint_shift) |
                              (static_cast<uint>(option.allow_compaction) << allow_compaction_shift) |
                              (static_cast<uint>(option.allow_update) << allow_update_shift) |
                              (static_cast<uint>(option.storage) << storage_shift),
                          seed);
    }
};

}// namespace luisa
