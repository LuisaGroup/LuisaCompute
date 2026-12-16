//
// Created by mike on 3/19/26.
//

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "hip_check.h"
#include "hip_geometry.h"
#include "hip_command_encoder.h"
#include "hip_stream.h"
#include "hip_accel.h"
#include "hip_device.h"
#include "hip_mesh.h"
#include "hip_accel_builder.h"
#include <luisa/core/stl/algorithm.h>

// Use the layout and sizing rules of the HIPRT we build alongside this
// backend. hiprt_math.h defines its vector operators in global scope, so
// isolate its host vector names from those already supplied by the HIP SDK.
#define int2 hiprtInt2
#define int3 hiprtInt3
#define int4 hiprtInt4
#define uint2 hiprtUint2
#define uint3 hiprtUint3
#define uint4 hiprtUint4
#define float2 hiprtFloat2
#define float3 hiprtFloat3
#define float4 hiprtFloat4
#ifndef HIPRT_MATRIX_FRAME
#define HIPRT_MATRIX_FRAME 1
#endif
#include <hiprt/impl/BvhCommon.h>
#undef int2
#undef int3
#undef int4
#undef uint2
#undef uint3
#undef uint4
#undef float2
#undef float3
#undef float4
#include <contrib/Orochi/ParallelPrimitives/RadixSortConfigs.h>

namespace luisa::compute::hip {

namespace {

[[nodiscard]] uint64_t hiprt_instance_handle(const hiprtInstance &instance) noexcept {
    switch (instance.type) {
        case hiprtInstanceTypeGeometry:
            return reinterpret_cast<uint64_t>(instance.geometry);
        case hiprtInstanceTypeScene:
            return reinterpret_cast<uint64_t>(instance.scene);
    }
    LUISA_ERROR_WITH_LOCATION("Invalid HIPRT instance type.");
}

[[nodiscard]] bool same_hiprt_instance(
    const hiprtInstance &lhs, const hiprtInstance &rhs) noexcept {
    return lhs.type == rhs.type &&
           hiprt_instance_handle(lhs) == hiprt_instance_handle(rhs);
}

// ROCm 7.2's pitched-copy implementation can successfully return after
// processing only the first 2^20 rows of a larger transfer. It can also reject
// a large transfer when either endpoint is an interior allocation address.
// Keep every individual transfer well below that implementation boundary.
//
// Formally, iteration k copies the half-open row interval [r_k, r_{k+1}),
// where r_0 = 0 and r_{k+1} = min(r_k + C, height). These intervals are
// pairwise disjoint and their union is [0, height); adding r_k times the pitch
// to both endpoints preserves the original two-dimensional row relation.
constexpr size_t hip_pitched_copy_chunk_rows = 1u << 18u;

void hip_memcpy_2d_async_chunked(
    void *dst, size_t dst_pitch, const void *src, size_t src_pitch,
    size_t width, size_t height, hipMemcpyKind kind,
    hipStream_t stream) noexcept {
    LUISA_ASSERT(width <= dst_pitch && width <= src_pitch,
                 "Pitched-copy width exceeds its row pitch.");
    auto dst_bytes = static_cast<std::byte *>(dst);
    auto src_bytes = static_cast<const std::byte *>(src);
    for (auto row = size_t{0u}; row < height;) {
        auto rows = std::min(hip_pitched_copy_chunk_rows, height - row);
        LUISA_CHECK_HIP(hipMemcpy2DAsync(
            dst_bytes + row * dst_pitch, dst_pitch,
            src_bytes + row * src_pitch, src_pitch,
            width, rows, kind, stream));
        row += rows;
    }
}

}// namespace

HIPAccel::HIPAccel(hiprtContext ctx, const AccelOption &option) noexcept
    : _option{option}, _hiprt_ctx{ctx} {}

HIPAccel::~HIPAccel() noexcept {
    if (_scene || _instance_allocation || _scene_instances ||
        _scene_frames || _scene_masks) {
        // Scene builds and traces are asynchronous, while HIPRT destruction and
        // hipFree below have no stream on which to order their deallocation.
        LUISA_CHECK_HIP(hipDeviceSynchronize());
    }
    if (_static_host_storage) {
        LUISA_CHECK_HIP(hipHostFree(_static_host_storage));
    } else if (_static_device_storage) {
        LUISA_CHECK_HIP(hipFree(_static_device_storage));
    } else if (_scene) {
        LUISA_CHECK_HIPRT(hiprtDestroyScene(_hiprt_ctx, _scene));
    }
    if (_instance_allocation) {
        LUISA_CHECK_HIP(hipFree(
            reinterpret_cast<void *>(_instance_allocation)));
    }
    if (_scene_instances) {
        LUISA_CHECK_HIP(hipFree(reinterpret_cast<void *>(_scene_instances)));
    }
    if (_scene_frames) {
        LUISA_CHECK_HIP(hipFree(reinterpret_cast<void *>(_scene_frames)));
    }
    if (_scene_masks) {
        LUISA_CHECK_HIP(hipFree(reinterpret_cast<void *>(_scene_masks)));
    }
}

hiprtSceneBuildInput HIPAccel::_make_scene_build_input(HIPCommandEncoder &encoder) noexcept {
    LUISA_ASSERT(_instance_count > 0u && _instance_buffer,
                 "Cannot build a HIPRT scene without instance data.");

    auto hip_stream = encoder.stream()->handle();
    auto n = static_cast<uint32_t>(_instance_count);
    auto instance_bytes = _instance_count * sizeof(hiprtInstance);

    if (_scene_build_capacity < _instance_count) {
        auto new_capacity = _instance_count;
        auto new_instance_bytes = new_capacity * sizeof(hiprtInstance);
        auto new_frame_bytes = new_capacity * sizeof(hiprtFrameMatrix);
        auto new_mask_bytes = new_capacity * sizeof(uint32_t);

        // Keep every pitched-copy destination at the base of its own device
        // allocation. ROCm 7.2 rejects otherwise-valid large
        // hipMemcpy2DAsync operations when the destination is an interior
        // pointer into one packed allocation. The transform and mask gathers
        // are independent arrays in HIPRT's input algebra, so separate
        // ownership is also the exact representation rather than a special
        // large-instance path.
        hipDeviceptr_t new_instances{};
        hipDeviceptr_t new_frames{};
        hipDeviceptr_t new_masks{};
        LUISA_CHECK_HIP(hipMallocAsync(
            reinterpret_cast<void **>(&new_instances), new_instance_bytes, hip_stream));
        LUISA_CHECK_HIP(hipMallocAsync(
            reinterpret_cast<void **>(&new_frames), new_frame_bytes, hip_stream));
        LUISA_CHECK_HIP(hipMallocAsync(
            reinterpret_cast<void **>(&new_masks), new_mask_bytes, hip_stream));
        // hiprtFrameMatrix includes a time field and tail padding outside the
        // affine matrix copied below. Initialize the allocation once so every
        // persistent frame remains a zero-time static transform.
        LUISA_CHECK_HIP(hipMemsetAsync(
            reinterpret_cast<void *>(new_frames), 0, new_frame_bytes, hip_stream));
        if (_scene_instances) {
            LUISA_CHECK_HIP(hipFreeAsync(
                reinterpret_cast<void *>(_scene_instances), hip_stream));
        }
        if (_scene_frames) {
            LUISA_CHECK_HIP(hipFreeAsync(
                reinterpret_cast<void *>(_scene_frames), hip_stream));
        }
        if (_scene_masks) {
            LUISA_CHECK_HIP(hipFreeAsync(
                reinterpret_cast<void *>(_scene_masks), hip_stream));
        }
        _scene_build_capacity = new_capacity;
        _scene_instances = new_instances;
        _scene_frames = new_frames;
        _scene_masks = new_masks;
        _hiprt_instances_dirty = true;
    }

    if (_hiprt_instances_dirty) {
        encoder.with_upload_buffer(instance_bytes, [&](auto upload_buffer) noexcept {
            std::memcpy(upload_buffer->address(), _hiprt_instances.data(), instance_bytes);
            LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
                _scene_instances, upload_buffer->address(), instance_bytes, hip_stream));
        });
        _hiprt_instances_dirty = false;
    }

    // GPU-side instance mutations update CodegenInstance directly. Gather the
    // transform and visibility fields from that authoritative device buffer so
    // both HIPRT refits and rebuilds observe all preceding shader writes.
    auto instance_data = reinterpret_cast<const std::byte *>(_instance_buffer);
    hip_memcpy_2d_async_chunked(
        reinterpret_cast<void *>(_scene_frames), sizeof(hiprtFrameMatrix),
        instance_data + offsetof(CodegenInstance, affine), sizeof(CodegenInstance),
        sizeof(CodegenInstance::affine), n, hipMemcpyDeviceToDevice, hip_stream);
    hip_memcpy_2d_async_chunked(
        reinterpret_cast<void *>(_scene_masks), sizeof(uint32_t),
        instance_data + offsetof(CodegenInstance, visibility_mask), sizeof(CodegenInstance),
        sizeof(uint32_t), n, hipMemcpyDeviceToDevice, hip_stream);

    hiprtSceneBuildInput input{};
    input.instanceCount = n;
    input.frameCount = n;
    input.frameType = hiprtFrameTypeMatrix;
    input.instances = reinterpret_cast<hiprtDevicePtr>(_scene_instances);
    input.instanceFrames = reinterpret_cast<hiprtDevicePtr>(_scene_frames);
    input.instanceTransformHeaders = nullptr;
    input.instanceMasks = reinterpret_cast<hiprtDevicePtr>(_scene_masks);
    return input;
}

void HIPAccel::_build(HIPCommandEncoder &encoder) noexcept {
    auto hip_stream = encoder.stream()->handle();

    // HIPRT scene storage is sized by instance count. A compacted allocation
    // has no spare capacity for a fresh full build and must be recreated.
    auto recreate_scene =
        _scene == nullptr || _scene_instance_count != _instance_count ||
        _option.allow_compaction;
    if (_scene && recreate_scene) {
        // Finish earlier same-stream scene use before HIPRT frees the old scene.
        LUISA_CHECK_HIP(hipStreamSynchronize(hip_stream));
        LUISA_CHECK_HIPRT(hiprtDestroyScene(_hiprt_ctx, _scene));
        _scene = nullptr;
    }

    auto build_input = _make_scene_build_input(encoder);

    hiprtBuildOptions build_options{};
    build_options.buildFlags = make_hiprt_build_flags(_option);

    if (!_scene) {
        LUISA_CHECK_HIPRT(hiprtCreateScene(_hiprt_ctx, build_input,
                                           build_options, _scene));
        _scene_instance_count = _instance_count;
    }

    size_t temp_size = 0;
    LUISA_CHECK_HIPRT(hiprtGetSceneBuildTemporaryBufferSize(_hiprt_ctx, build_input, build_options, temp_size));
    auto temp_buffer =
        encoder.stream()->rt_scratch_buffer(temp_size);

    LUISA_CHECK_HIPRT(hiprtBuildScene(_hiprt_ctx, hiprtBuildOperationBuild,
                                      build_input, build_options,
                                      temp_buffer, hip_stream, _scene));

    if (_option.allow_compaction) {
        LUISA_CHECK_HIPRT(hiprtCompactScene(
            _hiprt_ctx, hip_stream, _scene, _scene));
    }
}

void HIPAccel::_update(HIPCommandEncoder &encoder) noexcept {
    auto hip_stream = encoder.stream()->handle();
    auto build_input = _make_scene_build_input(encoder);

    hiprtBuildOptions build_options{};
    build_options.buildFlags = make_hiprt_build_flags(_option);

    LUISA_CHECK_HIPRT(hiprtBuildScene(_hiprt_ctx, hiprtBuildOperationUpdate,
                                      build_input, build_options,
                                      nullptr, hip_stream, _scene));
}

void HIPAccel::build(HIPCommandEncoder &encoder, AccelBuildCommand *command) noexcept {

    std::scoped_lock lock{_mutex};
    LUISA_ASSERT(!_static_host_storage && !_static_device_storage, "A static TLAS cannot be rebuilt.");

    auto hip_stream = encoder.stream()->handle();
    auto instance_count = command->instance_count();
    LUISA_ASSERT(instance_count > 0u &&
                     instance_count <= std::numeric_limits<uint32_t>::max(),
                 "HIP acceleration structures require a nonzero 32-bit instance count.");

    auto old_instance_count = _instance_count;
    auto instance_count_changed = _instance_count != instance_count;
    if (instance_count_changed) {
        _instance_count = instance_count;
        _host_instances.resize(instance_count);
        _hiprt_instances.resize(instance_count);
        _primitives.resize(instance_count);
        _requires_rebuild = true;
    }

    auto required_size = instance_count * sizeof(CodegenInstance);
    if (_instance_buffer_size < required_size) {
        hipDeviceptr_t new_instance_allocation{};
        auto allocation_size = sizeof(CodegenMetadata) + required_size;
        LUISA_CHECK_HIP(hipMallocAsync(
            reinterpret_cast<void **>(&new_instance_allocation),
            allocation_size, hip_stream));
        LUISA_CHECK_HIP(hipMemsetAsync(
            reinterpret_cast<void *>(new_instance_allocation), 0,
            allocation_size, hip_stream));
        auto new_instance_buffer = reinterpret_cast<hipDeviceptr_t>(
            reinterpret_cast<std::byte *>(new_instance_allocation) +
            sizeof(CodegenMetadata));
        if (_instance_allocation) {
            auto copy_count = std::min(old_instance_count, static_cast<size_t>(instance_count));
            // Preserve the monotone opacity certificate across growth before
            // copying the independently indexed instance payload.
            LUISA_CHECK_HIP(hipMemcpyDtoDAsync(
                new_instance_allocation, _instance_allocation,
                sizeof(CodegenMetadata), hip_stream));
            if (copy_count > 0u) {
                LUISA_CHECK_HIP(hipMemcpyDtoDAsync(
                    new_instance_buffer, _instance_buffer,
                    copy_count * sizeof(CodegenInstance), hip_stream));
            }
            LUISA_CHECK_HIP(hipFreeAsync(
                reinterpret_cast<void *>(_instance_allocation), hip_stream));
        }
        _instance_allocation = new_instance_allocation;
        _instance_buffer = new_instance_buffer;
        _instance_buffer_size = required_size;
    } else if (instance_count > old_instance_count) {
        auto tail = reinterpret_cast<std::byte *>(_instance_buffer) +
                    old_instance_count * sizeof(CodegenInstance);
        LUISA_CHECK_HIP(hipMemsetAsync(
            tail, 0,
            (instance_count - old_instance_count) * sizeof(CodegenInstance),
            hip_stream));
    }

    auto mods = command->modifications();
    using Mod = AccelBuildCommand::Modification;
    constexpr auto full_fields = Mod::flag_primitive | Mod::flag_transform |
                                 Mod::flag_visibility | Mod::flag_user_id;
    auto full_replacement = mods.size() == instance_count;
    auto dense_order = true;
    size_t next_index = 0u;
    auto opacity_may_be_present = false;
    for (auto &m : mods) {
        auto idx = m.index;
        LUISA_ASSERT(idx < instance_count, "Modification index out of range.");
        full_replacement &= m.flags == (full_fields | Mod::flag_opaque_on) ||
                            m.flags == (full_fields | Mod::flag_opaque_off);
        dense_order &= idx == next_index;
        ++next_index;
        auto &inst = _host_instances[idx];
        auto &hiprt_inst = _hiprt_instances[idx];

        if (m.flags & AccelBuildCommand::Modification::flag_primitive) {
            _requires_rebuild = true;
            _hiprt_instances_dirty = true;
            auto primitive = reinterpret_cast<const HIPPrimitive *>(m.primitive);
            _primitives[idx] = primitive;
            auto binding = primitive->binding();
            LUISA_ASSERT(hiprt_instance_handle(binding.instance) != 0u,
                         "Cannot bind an unbuilt HIP primitive to an acceleration structure.");
            hiprt_inst = binding.instance;
            inst.sbt_offset = static_cast<uint32_t>(binding.kind);
            inst.mesh_handle = binding.codegen_handle;
            inst.motion_data = binding.motion_data;
        }

        if (m.flags & AccelBuildCommand::Modification::flag_transform) {
            std::memcpy(inst.affine, m.affine, 12 * sizeof(float));
        }

        if (m.flags & AccelBuildCommand::Modification::flag_visibility) {
            inst.visibility_mask =
                (inst.visibility_mask &
                 CodegenInstance::packed_visibility_opaque_bit) |
                (static_cast<uint32_t>(m.vis_mask) &
                 CodegenInstance::visibility_mask_bits);
        }

        if (m.flags & AccelBuildCommand::Modification::flag_user_id) {
            inst.user_id = m.user_id;
        }

        if (m.flags & AccelBuildCommand::Modification::flag_opaque_on) {
            opacity_may_be_present = true;
            inst.flags |= CodegenInstance::flag_opaque;
            inst.visibility_mask |=
                CodegenInstance::packed_visibility_opaque_bit;
        } else if (m.flags & AccelBuildCommand::Modification::flag_opaque_off) {
            inst.flags &= ~CodegenInstance::flag_opaque;
            inst.visibility_mask &=
                ~CodegenInstance::packed_visibility_opaque_bit;
        }
    }

    // Enqueue the certificate transition before the corresponding instance
    // flag uploads on the same stream. It is intentionally never cleared:
    // stale one only rejects an optimization, whereas stale zero would make a
    // semantic proof unsound after device-side opacity mutations.
    if (opacity_may_be_present) {
        encoder.with_upload_buffer(
            sizeof(uint32_t), [&](auto upload_buffer) noexcept {
                constexpr uint32_t present = 1u;
                std::memcpy(upload_buffer->address(), &present,
                            sizeof(present));
                LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
                    _instance_allocation, upload_buffer->address(),
                    sizeof(present), hip_stream));
            });
    }

    // A geometry or nested scene can recreate its HIPRT handle while retaining
    // the same runtime resource. Refresh cached bindings so a TLAS update never
    // retains a destroyed child handle or stale delegated metadata.
    luisa::vector<uint32_t> primitive_metadata_updates;
    for (auto i = 0u; i < instance_count; i++) {
        auto primitive = _primitives[i];
        LUISA_ASSERT(primitive != nullptr,
                     "HIP acceleration structure instance {} has no primitive.", i);
        auto binding = primitive->binding();
        LUISA_ASSERT(hiprt_instance_handle(binding.instance) != 0u,
                     "HIP acceleration structure instance {} refers to an unbuilt primitive.", i);
        if (!same_hiprt_instance(_hiprt_instances[i], binding.instance)) {
            _hiprt_instances[i] = binding.instance;
            _requires_rebuild = true;
            _hiprt_instances_dirty = true;
        }
        auto primitive_kind = static_cast<uint32_t>(binding.kind);
        if (_host_instances[i].sbt_offset != primitive_kind ||
            _host_instances[i].mesh_handle != binding.codegen_handle ||
            _host_instances[i].motion_data != binding.motion_data) {
            _host_instances[i].sbt_offset = primitive_kind;
            _host_instances[i].mesh_handle = binding.codegen_handle;
            _host_instances[i].motion_data = binding.motion_data;
            primitive_metadata_updates.emplace_back(i);
        }
    }

    // Dense commands already enumerate [0, instance_count). For unordered
    // commands reuse the sparse upload's sort to prove exact coverage: a
    // duplicate index must never authorize overwriting an untouched row.
    if (!mods.empty() && !(full_replacement && dense_order)) {
        _sorted_modifications.clear();
        _sorted_modifications.reserve(mods.size());
        for (auto &m : mods) { _sorted_modifications.emplace_back(&m); }
        luisa::sort(_sorted_modifications.begin(), _sorted_modifications.end(),
                    [](auto lhs, auto rhs) noexcept { return lhs->index < rhs->index; });
        if (full_replacement) {
            for (auto i = 0u; i < instance_count; ++i) {
                if (_sorted_modifications[i]->index != i) {
                    full_replacement = false;
                    break;
                }
            }
        }
    }

    // Primitive metadata is not shader-mutable. Full uploads already include
    // any refreshed child handles; partial updates must touch only these fields.
    if (!full_replacement && !primitive_metadata_updates.empty()) {
        auto kind_bytes = primitive_metadata_updates.size() * sizeof(uint32_t);
        auto data_offset = (kind_bytes + alignof(uint64_t) - 1u) &
                           ~(alignof(uint64_t) - 1u);
        auto motion_offset = data_offset +
                             primitive_metadata_updates.size() * sizeof(uint64_t);
        auto upload_size = motion_offset +
                           primitive_metadata_updates.size() * sizeof(uint64_t);
        encoder.with_upload_buffer(upload_size, [&](auto upload_buffer) noexcept {
            auto staging = static_cast<std::byte *>(upload_buffer->address());
            for (auto i = 0u; i < primitive_metadata_updates.size(); i++) {
                auto instance_index = primitive_metadata_updates[i];
                auto &instance = _host_instances[instance_index];
                std::memcpy(staging + i * sizeof(uint32_t),
                            &instance.sbt_offset, sizeof(instance.sbt_offset));
                std::memcpy(staging + data_offset + i * sizeof(uint64_t),
                            &instance.mesh_handle, sizeof(instance.mesh_handle));
                std::memcpy(staging + motion_offset + i * sizeof(uint64_t),
                            &instance.motion_data, sizeof(instance.motion_data));
                auto device_instance = reinterpret_cast<std::byte *>(_instance_buffer) +
                                       instance_index * sizeof(CodegenInstance);
                LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
                    reinterpret_cast<hipDeviceptr_t>(
                        device_instance + offsetof(CodegenInstance, sbt_offset)),
                    staging + i * sizeof(uint32_t), sizeof(uint32_t), hip_stream));
                LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
                    reinterpret_cast<hipDeviceptr_t>(
                        device_instance + offsetof(CodegenInstance, mesh_handle)),
                    staging + data_offset + i * sizeof(uint64_t),
                    sizeof(uint64_t), hip_stream));
                LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
                    reinterpret_cast<hipDeviceptr_t>(
                        device_instance + offsetof(CodegenInstance, motion_data)),
                    staging + motion_offset + i * sizeof(uint64_t),
                    sizeof(uint64_t), hip_stream));
            }
        });
    }

    // Only an explicit replacement of every field of every instance makes
    // the CPU array authoritative. Leave the monotone metadata prefix intact.
    if (full_replacement) {
        encoder.with_upload_buffer(required_size, [&](auto upload_buffer) noexcept {
            std::memcpy(upload_buffer->address(), _host_instances.data(), required_size);
            LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
                _instance_buffer, upload_buffer->address(), required_size, hip_stream));
        });
    } else if (!mods.empty()) {
        // Preserve every field written by an earlier GPU dispatch unless the
        // host explicitly changed it, even when all indices were touched.
        encoder.with_upload_buffer(
            mods.size() * sizeof(CodegenInstance),
            [&](auto upload_buffer) noexcept {
                auto staging = static_cast<std::byte *>(upload_buffer->address());
                auto device_instances = reinterpret_cast<std::byte *>(_instance_buffer);
                for (auto i = 0u; i < _sorted_modifications.size(); i++) {
                    auto m = _sorted_modifications[i];
                    auto &host_instance = _host_instances[m->index];
                    auto staging_instance = staging + i * sizeof(CodegenInstance);
                    std::memcpy(staging_instance, &host_instance, sizeof(CodegenInstance));
                }
                auto upload_field = [&](uint32_t required_flags,
                                        size_t offset, size_t size) noexcept {
                    for (auto begin = 0u; begin < _sorted_modifications.size();) {
                        while (begin < _sorted_modifications.size() &&
                               !(_sorted_modifications[begin]->flags & required_flags)) {
                            begin++;
                        }
                        if (begin == _sorted_modifications.size()) { break; }
                        auto end = begin + 1u;
                        while (end < _sorted_modifications.size() &&
                               (_sorted_modifications[end]->flags & required_flags) &&
                               _sorted_modifications[end]->index == _sorted_modifications[end - 1u]->index + 1u) {
                            end++;
                        }
                        auto device_field = device_instances +
                                            _sorted_modifications[begin]->index * sizeof(CodegenInstance) + offset;
                        auto staging_field = staging + begin * sizeof(CodegenInstance) + offset;
                        if (end == begin + 1u) {
                            LUISA_CHECK_HIP(hipMemcpyHtoDAsync(
                                reinterpret_cast<hipDeviceptr_t>(device_field),
                                staging_field, size, hip_stream));
                        } else {
                            hip_memcpy_2d_async_chunked(
                                device_field, sizeof(CodegenInstance),
                                staging_field, sizeof(CodegenInstance),
                                size, end - begin, hipMemcpyHostToDevice, hip_stream);
                        }
                        begin = end;
                    }
                };
                upload_field(Mod::flag_primitive,
                             offsetof(CodegenInstance, sbt_offset),
                             sizeof(CodegenInstance::sbt_offset));
                upload_field(Mod::flag_primitive,
                             offsetof(CodegenInstance, mesh_handle),
                             sizeof(CodegenInstance::mesh_handle));
                upload_field(Mod::flag_primitive,
                             offsetof(CodegenInstance, motion_data),
                             sizeof(CodegenInstance::motion_data));
                upload_field(Mod::flag_transform,
                             offsetof(CodegenInstance, affine),
                             sizeof(CodegenInstance::affine));
                // Visibility and opacity are independently shader-mutable.
                // Upload only their disjoint packed bytes so a host change to
                // one field cannot overwrite a newer device-side value of the
                // other. The public visibility domain is exactly eight bits;
                // opacity occupies bit 31 (the high byte on HIP's little-
                // endian targets).
                upload_field(Mod::flag_visibility,
                             offsetof(CodegenInstance, visibility_mask),
                             sizeof(uint8_t));
                upload_field(
                    Mod::flag_opaque,
                    offsetof(CodegenInstance, visibility_mask) + 3u,
                    sizeof(uint8_t));
                upload_field(Mod::flag_user_id,
                             offsetof(CodegenInstance, user_id),
                             sizeof(CodegenInstance::user_id));
                upload_field(Mod::flag_opaque,
                             offsetof(CodegenInstance, flags),
                             sizeof(CodegenInstance::flags));
            });
    }

    _requires_rebuild = _requires_rebuild ||
                        command->request() == AccelBuildRequest::FORCE_BUILD ||
                        !_option.allow_update ||
                        _scene == nullptr;

    if (!command->update_instance_buffer_only()) {
        // Device-side motion-key writes target the public frame input, while
        // HIPRT traversal consumes a private copy owned by each nested scene.
        // Refit every distinct motion primitive on the same stream before the
        // outer scene observes its bounds. Static primitives implement this as
        // a no-op.
        luisa::vector<const HIPPrimitive *> prepared_primitives;
        prepared_primitives.reserve(_primitives.size());
        for (auto primitive : _primitives) {
            if (std::find(prepared_primitives.cbegin(),
                          prepared_primitives.cend(), primitive) ==
                prepared_primitives.cend()) {
                primitive->prepare_for_tlas_build(encoder);
                prepared_primitives.emplace_back(primitive);
            }
        }
        if (_requires_rebuild) {
            _build(encoder);
        } else {
            _update(encoder);
        }
        _requires_rebuild = false;
    }
}

HIPAccel::Binding HIPAccel::binding() const noexcept {
    std::scoped_lock lock{_mutex};
    return Binding{
        reinterpret_cast<uint64_t>(_scene),
        reinterpret_cast<uint64_t>(_instance_buffer)};
}

namespace {

// The input is a dense array of static triangles with one matrix per
// instance. FAST_BUILD selects HIPRT's LBVH builder without spatial splits.
[[nodiscard]] hiprtBuildOptions static_build_options() noexcept {
    hiprtBuildOptions options{};
    options.buildFlags = hiprtBuildFlagBitPreferFastBuild;
    return options;
}

[[nodiscard]] hiprtSceneBuildInput static_build_input(uint32_t count) noexcept {
    hiprtSceneBuildInput input{};
    input.instanceCount = input.frameCount = count;
    input.frameType = hiprtFrameTypeMatrix;
    return input;
}

[[nodiscard]] size_t static_align(size_t bytes) noexcept {
    return hiprt::RoundUp(bytes, hiprt::DefaultAlignment);
}

// LbvhBuilder::build reserves the maximum number of boxes. HIPRT's
// Context::compactScenes keeps just the emitted boxes and patches these
// four pointers. The child BLAS addresses themselves are never relocated.
struct StaticSceneLayout {
    size_t boxes, primitives, instances, frames, bytes;
    StaticSceneLayout(uint32_t count, size_t box_count, bool wide) noexcept {
        const auto box_size = wide ? sizeof(hiprt::Box8Node) : sizeof(hiprt::Box4Node);
        const auto leaf_size = wide ? sizeof(hiprt::HwInstanceNode) : sizeof(hiprt::UserInstanceNode);
        boxes = static_align(sizeof(hiprt::SceneHeader));
        primitives = boxes + static_align(box_count * box_size);
        instances = primitives + static_align(count * leaf_size);
        frames = instances + static_align(count * sizeof(hiprt::Instance));
        bytes = hiprt::getSceneStorageBufferSize(
            count, count, box_count, leaf_size, box_size, count, sizeof(hiprt::MatrixFrame));
    }
    [[nodiscard]] size_t mapped_bytes(uint32_t count) const noexcept {
        return bytes + sizeof(HIPAccel::CodegenMetadata) + sizeof(HIPAccel::CodegenInstance) * count;
    }
};

struct StaticScenePlan {
    size_t scene_bytes, workspace, input_bytes, host_bytes;
    [[nodiscard]] static auto query(hiprtContext ctx, uint32_t count) noexcept {
        StaticScenePlan plan{};
        auto input = static_build_input(count);
        if (count == 0u || count >= (1u << hiprt::InstanceIDBits) ||
            hiprtGetSceneBuildTemporaryBufferSize(ctx, input, static_build_options(), plan.workspace) != hiprtSuccess ||
            plan.workspace == 0u) { return StaticScenePlan{}; }
        // RTIP depends on both compiler and driver. Bound both supported
        // layouts here and use the built scene's actual RTIP below.
        for (auto rtip : {20u, 31u}) {
            auto max_boxes = hiprt::getMaxBoxNodeCount(input, rtip, count);
            StaticSceneLayout layout{count, max_boxes, rtip >= 31u};
            plan.scene_bytes = std::max(plan.scene_bytes, layout.bytes);
            plan.host_bytes = std::max(plan.host_bytes, layout.mapped_bytes(count));
        }
        plan.input_bytes = static_align(count * sizeof(hiprtInstance)) +
                           static_align(count * sizeof(hiprtFrameMatrix)) +
                           static_align(count * sizeof(uint32_t));
        return plan;
    }
};

struct StaticMapping {
    void *host{};
    void *device{};
    [[nodiscard]] bool allocate(size_t bytes) noexcept {
        if (hipHostMalloc(&host, bytes, hipHostMallocMapped) != hipSuccess || !host ||
            hipHostGetDevicePointer(&device, host, 0u) != hipSuccess || !device) { return false; }
        constexpr auto alignment = alignof(hiprt::HwInstanceNode);
        return reinterpret_cast<uintptr_t>(device) % alignment == 0u &&
               reinterpret_cast<uintptr_t>(host) % alignment == 0u;
    }
    ~StaticMapping() noexcept {
        if (host) { static_cast<void>(hipHostFree(host)); }
    }
};

struct StaticBuildResources {
    hiprtContext context;
    hipStream_t stream;
    StaticMapping inputs{}, result{};
    hiprtScene scene{};
    void *workspace{};
    void *local{};
    bool pending{};

    [[nodiscard]] bool finish() noexcept {
        if (hipStreamSynchronize(stream) != hipSuccess) { return false; }
        pending = false;
        return true;
    }
    ~StaticBuildResources() noexcept {
        if (pending) { static_cast<void>(hipStreamSynchronize(stream)); }
        if (scene) { static_cast<void>(hiprtDestroyScene(context, scene)); }
        if (local) { static_cast<void>(hipFree(local)); }
        if (workspace) { static_cast<void>(hipFree(workspace)); }
    }
};

}// namespace

StaticAccelSizes HIPAccelBuilder::_sizes(hiprtContext ctx, uint32_t count) const noexcept {
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, _device->device_id()) != hipSuccess ||
        props.integrated || !props.canMapHostMemory) { return {}; }
    auto plan = StaticScenePlan::query(ctx, count);
    if (!plan.host_bytes) { return {}; }
    // Oro::RadixSort::configure creates a byte histogram, a lookback table
    // and two counters outside hiprtGetSceneBuildTemporaryBufferSize.
    constexpr auto sort_bytes = sizeof(uint32_t) * Oro::BIN_SIZE * sizeof(uint32_t) +
                                sizeof(uint64_t) * Oro::BIN_SIZE * Oro::LOOKBACK_TABLE_SIZE +
                                2u * sizeof(uint32_t);
    auto scratch = plan.scene_bytes + plan.workspace + sort_bytes;
    return {.host_bytes = plan.host_bytes, .local_bytes = 0u,
            .scratch_bytes = scratch, .input_bytes = plan.input_bytes,
            .temporary_local_bytes = scratch};
}

StaticAccelBuild HIPAccelBuilder::_build(
    hiprtContext ctx, HIPStream &stream, HIPAccel &accel,
    std::span<const Accel::Modification> instances, uint64_t local_cap) const noexcept {
    std::scoped_lock lock{accel._mutex};
    if (accel._hiprt_ctx != ctx || accel._scene || accel._instance_allocation ||
        accel._instance_count || accel._static_host_storage || accel._static_device_storage) { return {}; }
    const auto count = static_cast<uint32_t>(instances.size());
    const auto plan = StaticScenePlan::query(ctx, count);
    if (!plan.host_bytes || !_sizes(ctx, count).host_bytes) { return {}; }

    StaticBuildResources resources{ctx, stream.handle()};
    if (!resources.inputs.allocate(plan.input_bytes)) { return {}; }
    auto input = static_build_input(count);
    const auto matrix_offset = static_align(count * sizeof(hiprtInstance));
    const auto mask_offset = matrix_offset + static_align(count * sizeof(hiprtFrameMatrix));
    input.instances = resources.inputs.device;
    input.instanceFrames = static_cast<std::byte *>(input.instances) + matrix_offset;
    input.instanceMasks = static_cast<std::byte *>(input.instances) + mask_offset;
    auto host = static_cast<std::byte *>(resources.inputs.host);
    auto meshes = reinterpret_cast<hiprtInstance *>(host);
    auto frames = reinterpret_cast<hiprtFrameMatrix *>(host + matrix_offset);
    auto masks = reinterpret_cast<uint32_t *>(host + mask_offset);
    std::memset(host, 0, plan.input_bytes);
    using Instance = HIPAccel::CodegenInstance;
    HIPAccel::CodegenMetadata metadata{};
    const HIPPrimitive *last = nullptr;
    hiprtGeometry geometry = nullptr;
    for (size_t i = 0u; i < count; ++i) {
        const auto &src = instances[i];
        if (src.primitive == 0u || src.primitive == invalid_resource_handle ||
            src.vis_mask > Instance::visibility_mask_bits || src.user_id >= (1u << 24u)) { return {}; }
        auto primitive = reinterpret_cast<const HIPPrimitive *>(src.primitive);
        if (primitive != last) {
            if (!primitive->is_static_triangle_mesh()) { return {}; }
            auto mesh = static_cast<const HIPMesh *>(primitive);
            if (mesh->hiprt_context() != ctx || !mesh->is_built()) { return {}; }
            geometry = mesh->handle();
            last = primitive;
        }
        meshes[i].type = hiprtInstanceTypeGeometry;
        meshes[i].geometry = geometry;
        for (auto v : src.affine) {
            if (!std::isfinite(v)) { return {}; }
        }
        std::memcpy(frames[i].matrix, src.affine, sizeof(src.affine));
        masks[i] = src.vis_mask;
        if (src.flags & Accel::Modification::flag_opaque_on) {
            metadata.opacity_may_be_present = 1u;
            masks[i] |= Instance::packed_visibility_opaque_bit;
        }
    }

    // HIPRT uses part of the output allocation for atomics during sorting
    // and refit. Build one bank in its native pool, never in PCIe memory.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const auto options = static_build_options();
    if (hipMalloc(&resources.workspace, plan.workspace) != hipSuccess ||
        hiprtCreateScene(ctx, input, options, resources.scene) != hiprtSuccess) { return {}; }
    resources.pending = true;
    if (hiprtBuildScene(ctx, hiprtBuildOperationBuild, input, options, resources.workspace,
                        resources.stream, resources.scene) != hiprtSuccess ||
        !resources.finish()) { return {}; }
    _device->notify_hiprt_build_completed();

    hiprt::SceneHeader header{};
    if (hipMemcpy(&header, resources.scene, sizeof(header), hipMemcpyDeviceToHost) != hipSuccess ||
        header.m_primCount != count || header.m_referenceCount != count ||
        header.m_primNodeCount != count || header.m_frameCount != count ||
        header.m_frameStorageType != hiprt::FrameStorageTypeInternal ||
        (header.m_rtip != 0u && header.m_rtip != 11u && header.m_rtip != 20u && header.m_rtip != 31u)) { return {}; }
    const bool wide = header.m_rtip >= 31u;
    const auto max_boxes = hiprt::getMaxBoxNodeCount(input, header.m_rtip, count);
    const StaticSceneLayout source{count, max_boxes, wide};
    const auto base = reinterpret_cast<uintptr_t>(resources.scene);
    if (!header.m_boxNodeCount || header.m_boxNodeCount > max_boxes ||
        header.m_size != source.bytes || header.m_size > plan.scene_bytes ||
        reinterpret_cast<uintptr_t>(header.m_boxNodes) != base + source.boxes ||
        reinterpret_cast<uintptr_t>(header.m_primNodes) != base + source.primitives ||
        reinterpret_cast<uintptr_t>(header.m_instances) != base + source.instances ||
        reinterpret_cast<uintptr_t>(header.m_frames) != base + source.frames) { return {}; }

    const StaticSceneLayout compact{count, header.m_boxNodeCount, wide};
    const auto bytes = compact.mapped_bytes(count);
    if (bytes > plan.host_bytes) { return {}; }
    if (bytes <= local_cap) {
        auto status = hipMalloc(&resources.local, bytes);
        if (status == hipErrorOutOfMemory) {
            static_cast<void>(hipGetLastError());
            resources.local = nullptr;
        } else if (status != hipSuccess) { return {}; }
    }
    const bool local = resources.local != nullptr;
    // Reuse the mapped destination as CPU staging for host-authored
    // instance metadata. A local TLAS never sends its nodes over PCIe.
    const auto metadata_bytes = bytes - compact.bytes;
    if (!resources.result.allocate(local ? metadata_bytes : bytes)) { return {}; }
    auto mapped = static_cast<std::byte *>(resources.result.host);
    auto gpu = static_cast<std::byte *>(local ? resources.local : resources.result.device);
    auto target = local ? gpu : mapped;
    auto copy_kind = local ? hipMemcpyDeviceToDevice : hipMemcpyDeviceToHost;
    // The box array shrinks. Other arrays retain their order and relative
    // offsets, so the tail can be transferred in one copy.
    resources.pending = true;
    if (hipMemcpyAsync(target + compact.boxes, header.m_boxNodes, compact.primitives - compact.boxes,
                       copy_kind, resources.stream) != hipSuccess ||
        hipMemcpyAsync(target + compact.primitives, header.m_primNodes, compact.bytes - compact.primitives,
                       copy_kind, resources.stream) != hipSuccess ||
        !resources.finish()) { return {}; }
    header.m_boxNodes = gpu + compact.boxes;
    header.m_primNodes = gpu + compact.primitives;
    header.m_instances = reinterpret_cast<hiprt::Instance *>(gpu + compact.instances);
    header.m_frames = gpu + compact.frames;
    header.m_size = compact.bytes;

    // Native HIP ray queries inspect the opacity certificate and can also
    // read per-instance flags. Keep the complete existing shader ABI valid.
    auto offset = compact.bytes + sizeof(HIPAccel::CodegenMetadata);
    auto metadata_dst = local ? mapped : mapped + compact.bytes;
    std::memcpy(metadata_dst, &metadata, sizeof(metadata));
    auto entries = reinterpret_cast<Instance *>(metadata_dst + sizeof(metadata));
    for (size_t i = 0u; i < count; ++i) {
        auto &entry = entries[i];
        std::memcpy(entry.affine, instances[i].affine, sizeof(entry.affine));
        entry.user_id = instances[i].user_id;
        entry.sbt_offset = static_cast<uint32_t>(HIPPrimitive::Kind::TRIANGLE);
        entry.visibility_mask = masks[i];
        entry.flags = (masks[i] & Instance::packed_visibility_opaque_bit) ? Instance::flag_opaque : 0u;
        entry.mesh_handle = reinterpret_cast<uint64_t>(meshes[i].geometry);
        entry.motion_data = 0u;
    }
    if (local) {
        // Both copies complete before the host header and staging are released.
        if (hipMemcpy(gpu, &header, sizeof(header), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(gpu + compact.bytes, metadata_dst, metadata_bytes, hipMemcpyHostToDevice) != hipSuccess) {
            return {};
        }
        accel._static_device_storage = std::exchange(resources.local, nullptr);
    } else {
        std::memcpy(mapped, &header, sizeof(header));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        accel._static_host_storage = std::exchange(resources.result.host, nullptr);
    }
    accel._scene = reinterpret_cast<hiprtScene>(gpu);
    accel._instance_buffer = reinterpret_cast<hipDeviceptr_t>(gpu + offset);
    accel._instance_count = accel._scene_instance_count = count;
    return {.host_bytes = local ? 0u : bytes, .local_bytes = local ? bytes : 0u};
}

}// namespace luisa::compute::hip
