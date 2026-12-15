#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <span>
#include <vector>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>

namespace llvm {
class Function;
class Module;
class StructType;
class Type;
}// namespace llvm

namespace luisa::compute {
class Type;
}// namespace luisa::compute

namespace luisa::compute::fallback::schedule {
class Function;
enum struct ValueClass;
}// namespace luisa::compute::fallback::schedule

namespace luisa::compute::fallback {

inline constexpr size_t fallback_max_cooperative_frame_bytes =
    4u * 1024u * 1024u;
inline constexpr size_t fallback_max_shared_memory_bytes =
    1u * 1024u * 1024u;
inline constexpr size_t fallback_max_private_workspace_bytes =
    16u * 1024u * 1024u;
inline constexpr uint32_t fallback_cooperative_packet_running =
    UINT32_MAX - 2u;
inline constexpr uint32_t fallback_cooperative_packet_complete =
    UINT32_MAX - 1u;
inline constexpr uint32_t fallback_cooperative_packet_inactive =
    UINT32_MAX;

// Host-side buffer descriptor passed through the packet argument buffer. The
// descriptor is intentionally backend-local: a runtime Buffer handle is
// resolved to this plain view immediately before a dispatch.
struct alignas(16) FallbackHostBufferView {
    void *data{nullptr};
    size_t size_bytes{0u};
};

// Bindless resources are resolved by the runtime into a dense host table.
// Keep the slot representation plain and backend-local so JIT code and packet
// callbacks never depend on runtime C++ object layouts.
struct alignas(8) FallbackHostBindlessTextureSlot {
    void *texture{nullptr};
    // Non-null only for BYTE1 mip zero. This lets the JIT lower the common
    // uniform-slot 2D sampling path to target-native fixed-vector IR without
    // depending on FallbackTexture/FallbackTexture C++ object layouts. Other
    // formats and mip paths continue through the packet callback.
    const std::byte *byte1_mip0{nullptr};
    uint64_t metadata{0u};
};

static constexpr auto fallback_bindless_linear_point_mirror_sampler_code =
    (1u << 2u) | 2u;

static constexpr auto fallback_bindless_texture_extent_bits = 20u;
static constexpr auto fallback_bindless_texture_extent_mask =
    (uint64_t{1u} << fallback_bindless_texture_extent_bits) - 1u;
static constexpr auto fallback_bindless_texture_mip0_format_shift = 62u;
static constexpr auto fallback_bindless_texture_mip0_format_byte1 = uint64_t{0u};
static constexpr auto fallback_bindless_texture_mip0_format_byte4 = uint64_t{1u};
static constexpr auto fallback_bindless_texture_mip0_format_float4 = uint64_t{2u};

[[nodiscard]] constexpr uint64_t fallback_bindless_texture_metadata(
    uint32_t sampler_code, uint32_t width,
    uint32_t height, uint32_t depth,
    uint64_t mip0_format = fallback_bindless_texture_mip0_format_byte1) noexcept {
    return (sampler_code & 0x0fu) |
           ((static_cast<uint64_t>(width) &
             fallback_bindless_texture_extent_mask)
            << 4u) |
           ((static_cast<uint64_t>(height) &
             fallback_bindless_texture_extent_mask)
            << 24u) |
           ((static_cast<uint64_t>(depth) &
             fallback_bindless_texture_extent_mask)
            << 44u) |
           ((mip0_format & 0x3u) << fallback_bindless_texture_mip0_format_shift);
}

[[nodiscard]] constexpr uint32_t fallback_bindless_texture_sampler(
    const FallbackHostBindlessTextureSlot &slot) noexcept {
    return static_cast<uint32_t>(slot.metadata & 0x0fu);
}

static_assert(sizeof(FallbackHostBindlessTextureSlot) == 24u);

struct alignas(16) FallbackHostBindlessSlot {
    FallbackHostBufferView buffer{};
    FallbackHostBindlessTextureSlot texture2d{};
    FallbackHostBindlessTextureSlot texture3d{};
};

static_assert(sizeof(FallbackHostBindlessSlot) == 64u);

// Bindless texture callbacks consume one SoA packet. The runtime groups lanes
// that resolve to the same texture/sampler before sampling, while slot_indices
// remain free to diverge. A null sampler_codes pointer selects the sampler
// stored in each slot. For a non-gradient sample, levels is either null (mip
// zero) or an explicit LOD vector. Gradient-derived LOD is computed in JIT
// fixed-vector IR from the immutable slot extent and passed through levels.
// Results contain four (sample/read) or three (size) consecutive component
// vectors.
using FallbackHostBindlessTextureSample = void(
    const FallbackHostBindlessSlot *slots, size_t slot_count,
    uint32_t dimension, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *slot_indices,
    const uint32_t *sampler_codes,
    const float *u, const float *v, const float *w,
    const float *levels, float *values);
using FallbackHostBindlessTextureRead = void(
    const FallbackHostBindlessSlot *slots, size_t slot_count,
    uint32_t dimension, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *slot_indices,
    const uint32_t *x, const uint32_t *y, const uint32_t *z,
    const uint32_t *levels, float *values);
using FallbackHostBindlessTextureSize = void(
    const FallbackHostBindlessSlot *slots, size_t slot_count,
    uint32_t dimension, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *slot_indices,
    const uint32_t *levels, uint32_t *values);

struct alignas(16) FallbackHostBindlessArrayView {
    const FallbackHostBindlessSlot *slots{nullptr};
    size_t size{0u};
    FallbackHostBindlessTextureSample *sample_texture{nullptr};
    FallbackHostBindlessTextureRead *read_texture{nullptr};
    FallbackHostBindlessTextureSize *size_texture{nullptr};
};

// Acceleration-structure callbacks consume an in-place, component-major packet
// with Embree's public RTCRay/RTCHit field order. Direct trace does not expose
// Embree's application-defined ray ID, so the JIT stores Embree-compatible
// -1/0 validity lanes in that packet field. The runtime derives valid from the
// packet instead of round-tripping a packed mask. Each packet field is one
// vector of lane_count 32-bit words. The stable field indices below are shared
// by the target-independent JIT and the runtime; the runtime statically proves
// them against the configured Embree headers. W2 is still padded to Embree's
// W4 ABI, while W1 alone may use the scalar API. W4/W8/W16 pass the scratch and
// its embedded valid array directly to Embree, which writes results in place.
inline constexpr auto fallback_host_accel_ray_tfar_field = 8u;
inline constexpr auto fallback_host_accel_ray_id_field = 10u;
inline constexpr auto fallback_host_accel_ray_packet_field_count = 12u;
inline constexpr auto fallback_host_accel_hit_u_field = 15u;
inline constexpr auto fallback_host_accel_hit_v_field = 16u;
inline constexpr auto fallback_host_accel_hit_prim_field = 17u;
inline constexpr auto fallback_host_accel_hit_geom_field = 18u;
inline constexpr auto fallback_host_accel_hit_inst_field = 19u;
using FallbackHostAccelTraceClosest = void(
    void *accel, uint32_t lane_count, void *ray_hit_packet);
using FallbackHostAccelTraceAny = void(
    void *accel, uint32_t lane_count, void *ray_packet);

enum class FallbackHostRayQueryCandidateKind : uint32_t {
    none = 0u,
    surface = 1u,
    procedural = 2u,
};

struct alignas(8) FallbackHostRayQuerySurfaceHit {
    uint32_t inst{~0u};
    uint32_t prim{~0u};
    float bary[2]{};
    float t{0.0f};
    uint32_t reserved{0u};
};

struct alignas(8) FallbackHostRayQueryCommittedHit {
    uint32_t inst{~0u};
    uint32_t prim{~0u};
    float bary[2]{};
    uint32_t kind{0u};
    float t{0.0f};
};

// Provider-private, field-major packet for a terminal output-only triangle
// query. A fixed sixteen-lane capacity keeps the C++ ABI typed while the JIT
// accesses one native W2/W4/W8/W16 vector at the beginning of every field. The
// two inclusive source bounds retain Luisa's exact candidate domain after the
// Embree-facing tnear value has been stepped outward. No operational cursor,
// callback, candidate, or batch state is present.
struct alignas(64) FallbackHostRayQueryOutputPacket {
    std::array<float, 16u> t_min{};
    std::array<float, 16u> t_max{};
    std::array<uint32_t, 16u> committed_inst{};
    std::array<uint32_t, 16u> committed_prim{};
    std::array<float, 16u> committed_bary_x{};
    std::array<float, 16u> committed_bary_y{};
    std::array<uint32_t, 16u> committed_kind{};
    std::array<float, 16u> committed_t{};
};

struct alignas(64) FallbackHostRayQuerySurfaceExclusionInputPacket {
    std::array<float, 16u> org_x{};
    std::array<float, 16u> org_y{};
    std::array<float, 16u> org_z{};
    std::array<float, 16u> dir_x{};
    std::array<float, 16u> dir_y{};
    std::array<float, 16u> dir_z{};
    std::array<float, 16u> time{};
    std::array<uint32_t, 16u> visibility_mask{};
};

struct alignas(16) FallbackHostRayQueryW1SurfaceExclusionIO {
    float org_x{0.0f};
    float org_y{0.0f};
    float org_z{0.0f};
    float t_min{0.0f};
    float dir_x{0.0f};
    float dir_y{0.0f};
    float dir_z{0.0f};
    float t_max{0.0f};
    float time{0.0f};
    uint32_t visibility_mask{0xffu};
    uint32_t committed_inst{~0u};
    uint32_t committed_prim{~0u};
    float committed_bary_x{0.0f};
    float committed_bary_y{0.0f};
    uint32_t committed_kind{0u};
    float committed_t{0.0f};
};
static_assert(sizeof(FallbackHostRayQueryW1SurfaceExclusionIO) == 64u);

struct alignas(8) FallbackHostRayQueryProceduralHit {
    uint32_t inst{~0u};
    uint32_t prim{~0u};
};

inline constexpr auto fallback_host_ray_query_candidate_batch_capacity = 32u;
inline constexpr auto fallback_host_ray_query_terminated_status_shift = 0u;
inline constexpr auto fallback_host_ray_query_surface_status_shift = 16u;
inline constexpr auto fallback_host_ray_query_procedural_status_shift = 32u;
inline constexpr auto fallback_host_ray_query_valid_status_shift = 48u;

struct FallbackHostRayQueryState;
struct FallbackPacketLaunchConfig;
using FallbackHostAccelRayQueryProceed = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states);
// Materialize the current candidate ray in object space only when a handler
// actually reads it. Keeping this as a packet callback avoids inflating every
// queued candidate with another Ray and leaves the common world-ray-only path
// untouched.
using FallbackHostAccelRayQueryCandidateObjectRay = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states);
using FallbackHostAccelRayQueryProceedStatus = uint64_t(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states);
// The structured W1 pipeline keeps its ordered advance/handler loop resident
// inside one runtime call. The opaque capture layout belongs exclusively to
// the JIT module: its internal thunk reconstructs the existing typed handler
// ABI, so neither the runtime nor the public DSL gains a second convention.
using FallbackHostRayQueryPipelineHandlerW1 = void(
    FallbackHostRayQueryState *state, const void *capture,
    const FallbackPacketLaunchConfig *launch_config,
    uint32_t candidate_kind);
using FallbackHostAccelRayQueryPipelineW1 = void(
    FallbackHostRayQueryState *state, const void *capture,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQueryPipelineHandlerW1 *on_candidate);
// Capture-free, surface-only handlers whose result depends solely on the
// current triangle candidate may execute directly from Embree's packet filter.
// The handler keeps the established internal packet ABI; the runtime owns the
// traversal and invokes it only for the exact candidate-lane mask.
using FallbackHostRayQuerySurfaceFilterHandler = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    const FallbackPacketLaunchConfig *launch_config);
// Specialized W2/W4/W8/W16 form for an audited capture-free surface filter.
// ray_packet and hit_packet point at Embree's native SoA packet fields. W2 is
// physically carried by Embree W4 packets and therefore uses a four-element
// field stride while consuming only physical lanes zero and one;
// committed_mask_bits is OR-ed with the physical packet lanes that executed a
// triangle commit. Keeping this separate from the general handler ABI lets the
// runtime retain the latter as an exact same-module oracle.
using FallbackHostRayQueryDirectSurfaceFilterHandler = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    const void *ray_packet, const void *hit_packet,
    uint64_t *committed_mask_bits);
using FallbackHostAccelRayQuerySurfaceFilterPipeline = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface);
using FallbackHostAccelRayQuerySurfaceFilterPacketPipeline = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    void *ray_packet,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct);
// An audited empty surface handler needs no candidate callback or mutable
// query input. The packet provider receives the accel and a sanitized native
// Embree packet directly. ray_packet_width describes the supplied packet's
// field stride: W2 remains a compact W2 packet and expands to Embree W4 inside
// the runtime, while a sparse logical W16 packet may be compressed to W4/W8
// without changing lane_count. Each compressed ray.id retains its original
// logical lane. The field-major output packet provides the original world-ray
// interval and terminal committed-hit storage; no operational query state is
// materialized when this provider is selected.
using FallbackHostAccelRayQueryEmptySurfaceFilterPacketPipeline = void(
    uint32_t lane_count, uint32_t ray_packet_width,
    uint64_t active_mask_bits,
    void *accel, FallbackHostRayQueryOutputPacket *outputs,
    void *ray_packet, uint32_t terminate_on_first);
// A nonempty audited direct handler may bypass the operational query state
// when the caller observes only the terminal result. ray_packet_width is the
// physical field stride supplied to Embree and to on_surface_direct. It equals
// lane_count in the ordinary path (with logical W2 still padded by the runtime
// to Embree W4), while an audited sparse logical W16 packet may carry W4/W8
// fields and a correspondingly specialized callback. Compressed ray.id fields
// retain logical lane identity. The callback returns physical commit bits and
// the provider writes accepted hits to their logical lanes in one contiguous
// committed-output packet; no FallbackHostRayQueryState is materialized.
using FallbackHostAccelRayQueryDirectOutputSurfaceFilterPacketPipeline = void(
    uint32_t lane_count, uint32_t ray_packet_width,
    uint64_t active_mask_bits,
    void *accel, FallbackHostRayQueryOutputPacket *outputs,
    void *ray_packet, uint32_t terminate_on_first,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct);

// One fixed-size state belongs to each logical lane and simultaneously live
// query object. Noninterfering construction sites may share storage after a
// fail-closed Schedule-IR liveness proof. Embree traversal is still issued
// once per active packet; these AoS records only let the ordinary Fallback CFG
// retain candidate/commit state across divergent handler iterations without a
// second callback-side PC machine.
struct alignas(16) FallbackHostRayQueryState {
    void *accel{nullptr};
    FallbackHostAccelRayQueryProceed *proceed{nullptr};
    float world_ray[8]{};
    float time{0.0f};
    uint32_t visibility_mask{0xffu};
    uint32_t terminate_on_first{0u};
    uint32_t cursor_valid{0u};
    uint32_t cursor_inst{~0u};
    uint32_t cursor_prim{~0u};
    float cursor_t{0.0f};
    uint32_t candidate_kind{0u};
    uint32_t candidate_committed{0u};
    uint32_t terminated{0u};
    uint32_t procedural_cursor_valid{0u};
    uint32_t reserved{0u};
    uint32_t procedural_cursor_inst{~0u};
    uint32_t procedural_cursor_prim{~0u};
    FallbackHostRayQuerySurfaceHit candidate{};
    FallbackHostRayQueryCommittedHit committed{};
    uint32_t candidate_batch_count{0u};
    uint32_t candidate_batch_index{0u};
    uint32_t candidate_batch_has_more{0u};
    uint32_t candidate_batch_initialized{0u};
    FallbackHostRayQuerySurfaceHit
        candidate_batch[fallback_host_ray_query_candidate_batch_capacity]{};
    uint32_t procedural_batch_count{0u};
    uint32_t procedural_batch_index{0u};
    uint32_t procedural_batch_has_more{0u};
    uint32_t procedural_batch_initialized{0u};
    FallbackHostRayQueryProceduralHit
        procedural_batch[fallback_host_ray_query_candidate_batch_capacity]{};
    FallbackHostAccelRayQueryCandidateObjectRay *candidate_object_ray{nullptr};
    float object_ray[8]{};
};

// A capture-free surface-filter pipeline touches only the prefix ending at the
// committed hit. Keeping consecutive logical lanes at this aligned stride
// reduces the hot working set without changing the complete-state ABI used by
// the null-provider fallback.
inline constexpr auto fallback_host_ray_query_hot_state_stride =
    (offsetof(FallbackHostRayQueryState, candidate_batch_count) +
     alignof(FallbackHostRayQueryState) - 1u) /
    alignof(FallbackHostRayQueryState) * alignof(FallbackHostRayQueryState);
static_assert(fallback_host_ray_query_hot_state_stride == 160u);

// The proceed callback has already classified every active lane before it
// returns. Carry that classification back across the host/JIT boundary so a
// proven query owner can retain the three hot predicates in one scalar mask
// instead of gathering candidate_kind/terminated from the large AoS record.
// Each field occupies the physical lane bits [0, 16). The fields intentionally
// remain independent: explicit termination does not clear candidate_kind in
// the public state. Inactive-lane bits are always clear;
// [48, 64) is reserved for JIT-side per-lane initialization validity.
[[nodiscard]] inline uint64_t fallback_host_ray_query_pack_status(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept {
    auto lane_mask = (uint64_t{1u} << lane_count) - 1u;
    auto remaining = active_mask_bits & lane_mask;
    auto status = uint64_t{0u};
    while (remaining != 0u) {
        auto lane = static_cast<uint32_t>(std::countr_zero(remaining));
        auto bit = uint64_t{1u} << lane;
        remaining &= remaining - 1u;
        auto *state = states[lane];
        if (state->terminated != 0u) {
            status |= bit << fallback_host_ray_query_terminated_status_shift;
        }
        if (state->candidate_kind == static_cast<uint32_t>(
                                         FallbackHostRayQueryCandidateKind::surface)) {
            status |= bit << fallback_host_ray_query_surface_status_shift;
        } else if (state->candidate_kind == static_cast<uint32_t>(
                                                FallbackHostRayQueryCandidateKind::procedural)) {
            status |= bit << fallback_host_ray_query_procedural_status_shift;
        }
    }
    return status;
}

// Procedural W16 queries commonly return a fully active cohort. In that
// case a sequential pass is cheaper than repeatedly finding and clearing the
// next set bit. Sparse cohorts retain the baseline packer so inactive entries
// may remain null and are never accessed.
[[nodiscard]] inline uint64_t fallback_host_ray_query_pack_procedural_wide_status(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept {
    auto lane_mask = (uint64_t{1u} << lane_count) - 1u;
    auto active = active_mask_bits & lane_mask;
    if (active != lane_mask) {
        return fallback_host_ray_query_pack_status(
            lane_count, active, states);
    }
    auto terminated = uint64_t{0u};
    auto surface = uint64_t{0u};
    auto procedural = uint64_t{0u};
    auto bit = uint64_t{1u};
    for (auto lane = uint32_t{0u}; lane < lane_count; lane++, bit <<= 1u) {
        auto *state = states[lane];
        auto kind = state->candidate_kind;
        terminated |= state->terminated != 0u ? bit : 0u;
        surface |= kind == static_cast<uint32_t>(
                               FallbackHostRayQueryCandidateKind::surface) ?
                       bit :
                       0u;
        procedural |= kind == static_cast<uint32_t>(
                                  FallbackHostRayQueryCandidateKind::procedural) ?
                          bit :
                          0u;
    }
    return terminated |
           (surface << fallback_host_ray_query_surface_status_shift) |
           (procedural << fallback_host_ray_query_procedural_status_shift);
}

// Status-aware JIT kernels call this side entry. The status entry and the
// construction-selected plain provider form an internal ABI pair: the entry
// dispatches through that provider, which must reject any active state carrying
// a different plain callback, then scans the active lanes once to return the
// packed hot predicates. Proven JIT cohorts can therefore avoid repeating the
// same plain-callback gather without weakening the provider-side check.
[[nodiscard]] uint64_t fallback_host_ray_query_proceed_status(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept;

// A W16 procedural accel selects this entry. Dense cohorts pack
// post-proceed status with one sequential state-pointer pass; sparse cohorts
// retain the bit-scan baseline so inactive/null lanes are never touched.
[[nodiscard]] uint64_t fallback_host_ray_query_proceed_wide_procedural_status(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept;

// Provider-native W16 procedural entry. Unlike the generic paired wrapper,
// this publishes each lane's status while advancing an already cached batch
// or installing a newly scanned Embree batch, so it does not reread the large
// per-lane state in a separate post-proceed pass.
[[nodiscard]] uint64_t
fallback_host_ray_query_proceed_wide_procedural_fused_status(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept;

[[nodiscard]] constexpr bool
fallback_host_ray_query_use_procedural_wide_status(
    uint32_t lane_count,
    bool has_procedural_instances,
    bool enable_procedural_dense_status) noexcept {
    return lane_count == 16u &&
           has_procedural_instances &&
           enable_procedural_dense_status;
}

// Device-side instance metadata reads use this stable plain-data table rather
// than depending on FallbackAccel's C++ object or vector layout. The table object
// itself remains at a fixed address while a build may replace its data pointer.
enum class FallbackHostAccelMotionMode : uint32_t {
    matrix = 0u,
    srt = 1u,
};
inline constexpr size_t fallback_host_accel_motion_frame_size = 64u;

enum class FallbackHostAccelGeometryKind : uint8_t {
    triangle = 0u,
    curve = 1u,
    procedural = 2u,
};

struct alignas(16) FallbackHostAccelInstance {
    float affine[12]{};
    uint32_t user_id{0u};
    uint8_t mask{0xffu};
    uint8_t opaque{1u};
    uint8_t dirty{0u};
    uint8_t geometry_kind{
        static_cast<uint8_t>(FallbackHostAccelGeometryKind::triangle)};
    uint64_t reserved_motion_alignment{0u};
    // Null for a static instance. Motion frames retain the public
    // MotionInstanceTransform 64-byte layout; motion_mode uses
    // AccelMotionMode's MATRIX=0/SRT=1 wire values.
    void *motion_frames{nullptr};
    uint32_t motion_keyframe_count{0u};
    uint32_t motion_mode{0u};
};

struct FallbackHostAccelCommittedInstance {
    uint8_t geometry_kind{
        static_cast<uint8_t>(FallbackHostAccelGeometryKind::triangle)};
    uint8_t opaque{1u};
};
static_assert(sizeof(FallbackHostAccelCommittedInstance) == 2u);

struct alignas(16) FallbackHostAccelInstanceTable {
    FallbackHostAccelInstance *data{nullptr};
    size_t size{0u};
    FallbackHostAccelRayQueryProceedStatus *ray_query_proceed_status{nullptr};
    FallbackHostAccelRayQueryProceedStatus *ray_query_proceed_wide_status{nullptr};
    FallbackHostAccelRayQueryPipelineW1 *ray_query_pipeline_w1{nullptr};
    union {
        FallbackHostAccelRayQuerySurfaceFilterPipeline *
            ray_query_surface_filter_pipeline{nullptr};
        FallbackHostAccelRayQuerySurfaceFilterPacketPipeline *
            ray_query_surface_filter_packet_pipeline;
    };
    // Geometry classification belongs to the last committed Embree scene,
    // not necessarily to the desired public table above. A buffer-only
    // primitive replacement or resize must not reinterpret stale BVH hits
    // using the new primitive kind.
    const FallbackHostAccelCommittedInstance *committed_instances{nullptr};
    size_t committed_size{0u};
    FallbackHostAccelRayQueryEmptySurfaceFilterPacketPipeline *
        ray_query_empty_surface_filter_packet_pipeline{nullptr};
    FallbackHostAccelRayQueryDirectOutputSurfaceFilterPacketPipeline *
        ray_query_direct_output_surface_filter_packet_pipeline{nullptr};
};

using FallbackHostRayQueryLiveCandidateHandler = void(
    uint32_t lane_count, uint64_t active_lane_mask,
    FallbackHostRayQueryState *const *states, const void *capture,
    const FallbackPacketLaunchConfig *launch_config,
    uint32_t candidate_kind);
using FallbackHostRayQueryW1LiveCandidateHandler = void(
    FallbackHostRayQueryState *state, const void *capture,
    const FallbackPacketLaunchConfig *launch_config,
    uint32_t candidate_kind);
using FallbackHostAccelRayQuerySurfaceExclusion = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    const uint32_t *excl_inst0, const uint32_t *excl_prim0,
    const uint32_t *excl_inst1, const uint32_t *excl_prim1,
    uint32_t flags);
using FallbackHostAccelRayQuerySurfaceExclusionSoA = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    void *accel,
    const FallbackHostRayQuerySurfaceExclusionInputPacket *inputs,
    FallbackHostRayQueryOutputPacket *outputs,
    const uint32_t *excl_inst0, const uint32_t *excl_prim0,
    const uint32_t *excl_inst1, const uint32_t *excl_prim1,
    uint32_t flags);
using FallbackHostAccelRayQuerySurfaceExclusionW1 = void(
    void *accel,
    FallbackHostRayQueryW1SurfaceExclusionIO *io,
    uint32_t excl_inst0, uint32_t excl_prim0,
    uint32_t excl_inst1, uint32_t excl_prim1,
    uint32_t flags);
using FallbackHostAccelRayQueryLivePipeline = void(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states, const void *capture,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQueryLiveCandidateHandler *on_candidate,
    uint32_t flags);
using FallbackHostAccelRayQueryLivePipelineW1 = void(
    FallbackHostRayQueryState *state, const void *capture,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQueryW1LiveCandidateHandler *on_candidate,
    uint32_t flags);
inline constexpr uint32_t
    fallback_host_ray_query_live_flag_terminate_on_commit = 1u << 0u;
inline constexpr uint32_t
    fallback_host_ray_query_live_flag_has_procedural = 1u << 1u;
inline constexpr uint32_t
    fallback_host_ray_query_live_flag_query_any = 1u << 2u;

struct alignas(16) FallbackHostAccelRayQueryLiveDispatch {
    FallbackHostAccelRayQuerySurfaceExclusion *surface_exclusion{nullptr};
    FallbackHostAccelRayQueryLivePipeline *live_pipeline{nullptr};
    FallbackHostAccelRayQuerySurfaceExclusionSoA *surface_exclusion_soa{nullptr};
    FallbackHostAccelRayQuerySurfaceExclusionW1 *surface_exclusion_w1{nullptr};
    FallbackHostAccelRayQueryLivePipelineW1 *live_pipeline_w1{nullptr};
};

struct alignas(16) FallbackHostAccelView {
    void *accel{nullptr};
    FallbackHostAccelTraceClosest *trace_closest{nullptr};
    FallbackHostAccelTraceAny *trace_any{nullptr};
    const FallbackHostAccelInstanceTable *instances{nullptr};
    FallbackHostAccelRayQueryProceed *ray_query_proceed{nullptr};
    // W8/W16 provider with runtime dense/sparse cohort selection. Narrow
    // specializations select ray_query_proceed instead.
    FallbackHostAccelRayQueryProceed *ray_query_proceed_wide{nullptr};
    FallbackHostAccelRayQueryCandidateObjectRay *
        ray_query_candidate_object_ray{nullptr};
    const FallbackHostAccelRayQueryLiveDispatch *ray_query_live{nullptr};
};
static_assert(sizeof(FallbackHostAccelTraceClosest *) == sizeof(void *));
static_assert(sizeof(FallbackHostAccelTraceAny *) == sizeof(void *));
static_assert(sizeof(FallbackHostAccelRayQueryProceed *) == sizeof(void *));
static_assert(
    sizeof(FallbackHostAccelRayQueryCandidateObjectRay *) == sizeof(void *));
static_assert(sizeof(FallbackHostAccelRayQueryProceedStatus *) == sizeof(void *));
static_assert(
    sizeof(FallbackHostAccelRayQuerySurfaceFilterPipeline *) == sizeof(void *));
static_assert(
    sizeof(FallbackHostAccelRayQuerySurfaceFilterPacketPipeline *) ==
    sizeof(void *));
static_assert(
    sizeof(FallbackHostAccelRayQueryDirectOutputSurfaceFilterPacketPipeline *) ==
    sizeof(void *));
static_assert(sizeof(FallbackHostRayQuerySurfaceHit) == 24u);
static_assert(sizeof(FallbackHostRayQueryCommittedHit) == 24u);
static_assert(sizeof(FallbackHostRayQueryOutputPacket) == 512u);
static_assert(sizeof(FallbackHostRayQueryProceduralHit) == 8u);
static_assert(sizeof(FallbackHostRayQueryState) == 1248u);
static_assert(offsetof(FallbackHostRayQueryState, world_ray) == 16u);
static_assert(offsetof(FallbackHostRayQueryState, candidate_kind) == 76u);
static_assert(offsetof(FallbackHostRayQueryState, candidate_committed) == 80u);
static_assert(offsetof(FallbackHostRayQueryState, terminated) == 84u);
static_assert(offsetof(FallbackHostRayQueryState, procedural_cursor_valid) == 88u);
static_assert(offsetof(FallbackHostRayQueryState, candidate) == 104u);
static_assert(offsetof(FallbackHostRayQueryState, committed) == 128u);
static_assert(offsetof(FallbackHostRayQueryCommittedHit, inst) == 0u);
static_assert(offsetof(FallbackHostRayQueryCommittedHit, prim) == 4u);
static_assert(offsetof(FallbackHostRayQueryCommittedHit, bary) == 8u);
static_assert(offsetof(FallbackHostRayQueryCommittedHit, kind) == 16u);
static_assert(offsetof(FallbackHostRayQueryCommittedHit, t) == 20u);
static_assert(offsetof(FallbackHostRayQueryOutputPacket, t_min) == 0u);
static_assert(offsetof(FallbackHostRayQueryOutputPacket, t_max) == 64u);
static_assert(offsetof(
                  FallbackHostRayQueryOutputPacket,
                  committed_inst) == 128u);
static_assert(offsetof(
                  FallbackHostRayQueryOutputPacket,
                  committed_prim) == 192u);
static_assert(offsetof(
                  FallbackHostRayQueryOutputPacket,
                  committed_bary_x) == 256u);
static_assert(offsetof(
                  FallbackHostRayQueryOutputPacket,
                  committed_bary_y) == 320u);
static_assert(offsetof(
                  FallbackHostRayQueryOutputPacket,
                  committed_kind) == 384u);
static_assert(offsetof(
                  FallbackHostRayQueryOutputPacket,
                  committed_t) == 448u);
static_assert(offsetof(FallbackHostRayQueryState, candidate_batch_count) == 152u);
static_assert(offsetof(FallbackHostRayQueryState, candidate_batch) == 168u);
static_assert(offsetof(FallbackHostRayQueryState, procedural_batch_count) == 936u);
static_assert(offsetof(FallbackHostRayQueryState, procedural_batch) == 952u);
static_assert(
    offsetof(FallbackHostRayQueryState, candidate_object_ray) == 1208u);
static_assert(offsetof(FallbackHostRayQueryState, object_ray) == 1216u);
static_assert(sizeof(FallbackHostAccelInstance) == 80u);
static_assert(offsetof(FallbackHostAccelInstance, affine) == 0u);
static_assert(offsetof(FallbackHostAccelInstance, user_id) == 48u);
static_assert(offsetof(FallbackHostAccelInstance, mask) == 52u);
static_assert(offsetof(FallbackHostAccelInstance, opaque) == 53u);
static_assert(offsetof(FallbackHostAccelInstance, dirty) == 54u);
static_assert(offsetof(FallbackHostAccelInstance, geometry_kind) == 55u);
static_assert(offsetof(FallbackHostAccelInstance, motion_frames) == 64u);
static_assert(offsetof(FallbackHostAccelInstance, motion_keyframe_count) == 72u);
static_assert(offsetof(FallbackHostAccelInstance, motion_mode) == 76u);
static_assert(sizeof(FallbackHostAccelInstanceTable) == 80u);
static_assert(offsetof(FallbackHostAccelInstanceTable, data) == 0u);
static_assert(offsetof(FallbackHostAccelInstanceTable, size) == sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  ray_query_proceed_status) == 2u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  ray_query_proceed_wide_status) == 3u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  ray_query_pipeline_w1) == 4u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  ray_query_surface_filter_pipeline) ==
              5u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  ray_query_surface_filter_packet_pipeline) ==
              5u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  committed_instances) == 6u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  committed_size) == 7u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  ray_query_empty_surface_filter_packet_pipeline) ==
              8u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelInstanceTable,
                  ray_query_direct_output_surface_filter_packet_pipeline) ==
              9u * sizeof(void *));
static_assert(offsetof(FallbackHostAccelView, accel) == 0u);
static_assert(offsetof(FallbackHostAccelView, trace_closest) == sizeof(void *));
static_assert(offsetof(FallbackHostAccelView, trace_any) == 2u * sizeof(void *));
static_assert(offsetof(FallbackHostAccelView, instances) == 3u * sizeof(void *));
static_assert(offsetof(FallbackHostAccelView, ray_query_proceed) ==
              4u * sizeof(void *));
static_assert(offsetof(FallbackHostAccelView, ray_query_proceed_wide) ==
              5u * sizeof(void *));
static_assert(offsetof(
                  FallbackHostAccelView,
                  ray_query_candidate_object_ray) ==
              6u * sizeof(void *));
static_assert(offsetof(FallbackHostAccelView, ray_query_live) ==
              7u * sizeof(void *));
static_assert(sizeof(FallbackHostAccelView) == 8u * sizeof(void *));

// Texture callbacks operate once per Fallback packet. Coordinates are SoA vectors
// of lane_count elements and values contain four consecutive component
// vectors. inactive_mask_bits uses its low lane_count bits. This keeps the JIT
// ABI target-independent while allowing the runtime to batch coherent texels
// and iterate only set bits for a sparse cohort.
using FallbackHostTextureRead = void(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z, void *values);
using FallbackHostTextureWrite = void(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z, const void *values);
using FallbackHostTextureSize = uint32_t(
    void *texture, uint32_t level, uint32_t axis);
using FallbackHostTextureSample = void(
    void *texture, uint32_t base_level, uint32_t dimension,
    uint32_t lane_count, uint64_t active_mask_bits,
    const uint32_t *sampler_codes, const float *u,
    const float *v, const float *w, const float *levels,
    float *values);

inline constexpr uint32_t
    fallback_host_texture_capability_byte4_float_write = 1u << 0u;
inline constexpr uint32_t
    fallback_host_texture_capability_gathered_native_read = 1u << 1u;
inline constexpr uint32_t
    fallback_host_texture_capability_int1_packet = 1u << 2u;
inline constexpr uint32_t
    fallback_host_texture_capability_half4_float_packet = 1u << 3u;
inline constexpr uint32_t
    fallback_host_texture_capability_byte4_float_read = 1u << 4u;

struct alignas(16) FallbackHostTextureViewABI {
    void *texture{nullptr};
    FallbackHostTextureRead *read_float{nullptr};
    FallbackHostTextureRead *read_uint{nullptr};
    FallbackHostTextureWrite *write_float{nullptr};
    FallbackHostTextureWrite *write_uint{nullptr};
    FallbackHostTextureSize *size{nullptr};
    uint32_t level{0u};
    uint32_t dimension{0u};
    // Appended after the established read/write/size fields. On supported
    // 64-bit hosts this occupies the descriptor's former tail padding, so its
    // offset and every earlier field offset remain unchanged.
    FallbackHostTextureSample *sample_float{nullptr};
    // Direct native packet metadata for the fixed-vector JIT fast path. The
    // data pointer addresses this descriptor's mip level. A null pointer
    // disables the fast path and preserves the callback ABI as the semantic
    // fallback. Native four-channel storage and separately capability-gated
    // INT1 packets are consumed directly.
    void *native_data{nullptr};
    uint32_t native_width{0u};
    uint32_t native_height{0u};
    uint32_t native_depth{0u};
    uint32_t native_storage{0u};
    uint32_t native_capabilities{0u};
};
static_assert(offsetof(FallbackHostTextureViewABI, texture) == 0u);
static_assert(offsetof(FallbackHostTextureViewABI, read_float) == sizeof(void *));
static_assert(offsetof(FallbackHostTextureViewABI, size) == 5u * sizeof(void *));
static_assert(offsetof(FallbackHostTextureViewABI, level) == 6u * sizeof(void *));
static_assert(offsetof(FallbackHostTextureViewABI, dimension) ==
              6u * sizeof(void *) + sizeof(uint32_t));
static_assert(offsetof(FallbackHostTextureViewABI, sample_float) ==
              7u * sizeof(void *));
static_assert(offsetof(FallbackHostTextureViewABI, native_data) ==
              8u * sizeof(void *));
static_assert(offsetof(FallbackHostTextureViewABI, native_width) ==
              9u * sizeof(void *));
static_assert(offsetof(FallbackHostTextureViewABI, native_capabilities) ==
              11u * sizeof(void *));
static_assert(sizeof(FallbackHostTextureViewABI) == 12u * sizeof(void *));

// Per-packet launch state. thread_index is the first linear thread within the
// current block; lane i executes thread_index + i. The generated entry derives
// thread_id and dispatch_id in fixed LLVM vectors and masks threads outside a
// non-divisible dispatch extent.
struct FallbackPacketLaunchConfig {
    uint32_t block_id[3]{};
    uint32_t dispatch_size[3]{};
    uint32_t block_size[3]{1u, 1u, 1u};
    uint32_t thread_index{0u};
    uint32_t kernel_id{0u};
    // Runtime-only block-range batching advances block_id in flattened grid
    // order. Ordinary packet and block-local packet-batch entries ignore this
    // field, so their physical ABI remains unchanged.
    uint32_t grid_size[3]{1u, 1u, 1u};
    // Debug side effects are invoked indirectly through the launch record so
    // the portable JIT module has no backend-private unresolved symbols. The
    // context is immutable for the duration of one synchronous dispatch.
    void *debug_context{nullptr};
    void (*print_callback)(
        void *context, uint64_t format_id,
        const void *arguments) noexcept {nullptr};
    void (*assert_fail_callback)(const char *message) noexcept {nullptr};
    // Cooperative-block kernels append all mutable synchronization state to
    // the established packet record. The runtime callbacks keep coroutine
    // allocation and shared storage out of the portable JIT symbol table.
    // Ordinary kernels leave these fields null and retain the previous ABI
    // prefix unchanged.
    void *shared_memory{nullptr};
    uint32_t *barrier_ids{nullptr};
    // One scalar epoch per packet and per tracked natural loop. The packet
    // coroutine publishes exact enclosing-loop instances before suspension;
    // the block wrapper compares them together with the static barrier ID.
    uint64_t *barrier_loop_epochs{nullptr};
    void *(*cooperative_block_begin)(
        size_t shared_memory_size) noexcept {nullptr};
    void *(*cooperative_frame_alloc)(size_t size) noexcept {nullptr};
    void (*cooperative_frame_free)(void *memory) noexcept {nullptr};
    // The compiler may retain both a compact acyclic surface-filter handler
    // and its independent-PC oracle in one JIT module. Runtime dispatch sets
    // this once so a query call site can select between the two exact
    // same-module functions without changing the host callback ABI. Appending
    // both words preserves every established field offset and avoids
    // indeterminate tail padding in launch-record comparisons.
    uint32_t enable_predicated_acyclic_surface_filter{1u};
    uint32_t reserved_runtime_flags{0u};
    // Optional 64-byte-aligned workspace for a non-cooperative packet's
    // private arrays. Runtime owns one allocation per executing CPU thread;
    // consecutive packets reuse it only after the preceding packet returns.
    void *private_workspace{nullptr};
};
inline constexpr auto
    fallback_packet_launch_flag_compact_surface_filter_state = 1u << 0u;
inline constexpr auto
    fallback_packet_launch_flag_w16_sparse_empty_surface_filter_packet_narrowing =
        1u << 1u;
inline constexpr auto
    fallback_packet_launch_flag_w16_sparse_direct_output_surface_filter_packet_narrowing =
        1u << 2u;
static_assert(
    offsetof(FallbackPacketLaunchConfig, private_workspace) +
        sizeof(void *) ==
    sizeof(FallbackPacketLaunchConfig));

struct LLVMPrintFormat {
    std::string format{};
    std::vector<const Type *> argument_types{};
};

// Internal, width-specialized callback pair for one RayQueryPipelineInst.
// Each function uses the ray-query handler ABI described below and remains
// inside the JIT module; this is not a public runtime ABI.
struct LLVMSIMDRayQueryPipelineHandlers {
    ::llvm::Function *on_surface{nullptr};
    ::llvm::Function *on_procedural{nullptr};
    // W4/W8/W16-only Embree packet specialization. This remains null unless
    // the XIR audit proves the surface handler is capture-free and can only
    // inspect/commit the current triangle candidate.
    ::llvm::Function *on_surface_filter{nullptr};
    // Same direct Embree packet ABI as on_surface_filter, but lowered through
    // the general independent-PC scheduler. This remains null when the
    // compact acyclic lowering was ineligible.
    ::llvm::Function *on_surface_filter_scheduler_oracle{nullptr};
    // Optional physical-width variants of a logical W16 direct filter. These
    // remain null unless the same audited acyclic handler lowers cleanly at W4
    // and W8. They are used only together with a JIT-compressed W16 packet;
    // ray.id preserves the logical output mapping at the runtime boundary.
    ::llvm::Function *on_surface_filter_w4{nullptr};
    ::llvm::Function *on_surface_filter_w8{nullptr};
    // W1-only opaque-capture thunk used by the resident runtime loop. One
    // stable indirect target dispatches both candidate kinds to keep the
    // host/JIT boundary friendly to indirect-branch prediction. Wider
    // pipelines keep this null and retain packet handlers.
    ::llvm::Function *on_candidate_w1{nullptr};
    // True only after an XIR audit proves that the capture-free surface
    // handler reads the current triangle candidate, performs pure control/ALU
    // work, and may only commit that same candidate; the procedural handler
    // must be empty. This permits the private Embree in-filter route without
    // changing observable candidate ordering for stateful handlers.
    bool embree_surface_filter_safe{false};
    // True only when the audited surface handler contains no semantic
    // instruction. This enables the output-only opacity-filter packet ABI;
    // nonempty candidate-local handlers retain the general packet provider.
    bool surface_handler_empty{false};
    ::llvm::Function *on_candidate_live{nullptr};
    ::llvm::Function *on_candidate_live_w1{nullptr};
    std::vector<uint8_t> live_w1_capture_modes{};
    std::vector<::llvm::Type *> live_w1_capture_scalar_types{};
    bool live_embree_safe{false};
    bool handler_reads_object_ray{false};
    bool procedural_handler_empty{true};
    bool surface_exclusion_safe{false};
    bool surface_exclusion_terminate_on_commit{false};
    std::array<uint32_t, 4u> surface_exclusion_capture_indices{
        std::numeric_limits<uint32_t>::max(),
        std::numeric_limits<uint32_t>::max(),
        std::numeric_limits<uint32_t>::max(),
        std::numeric_limits<uint32_t>::max()};
    std::array<uint32_t, 4u> surface_exclusion_constants{
        ~uint32_t{0u}, ~uint32_t{0u}, ~uint32_t{0u}, ~uint32_t{0u}};
};

enum class LocalSoAKind : uint8_t {
    none = 0u,
    varying = 1u,
    uniform = 2u,
};

struct LocalSoAAnalysis {
    std::vector<LocalSoAKind> kind{};
    std::vector<uint8_t> cell_bytes{};
    std::vector<uint32_t> root_value{};
    uint32_t interleaved_allocation_count{0u};
};

[[nodiscard]] uint8_t uniform_leaf_cell_size(const Type *type) noexcept;

[[nodiscard]] LocalSoAAnalysis analyze_local_soa(
    const schedule::Function &function,
    uint32_t width,
    luisa::span<const uint8_t> param_soa_cell_bytes,
    luisa::span<const std::vector<uint8_t>> callee_param_soa_cell_bytes,
    bool enable_interleaved_private_arrays,
    uint32_t soa_stride = 0u) noexcept;

[[nodiscard]] uint32_t fallback_sparse_w1_outlined_max_lanes() noexcept;

struct LLVMSIMDOutlinedCallable {
    ::llvm::Function *entry{nullptr};
    ::llvm::StructType *io_frame_type{nullptr};
    ::llvm::Function *entry_w1{nullptr};
    ::llvm::StructType *io_frame_type_w1{nullptr};
    bool uses_lane_launch_index{false};
    bool prefer_w1_all_lanes{false};
    const Type *return_type{nullptr};
    std::vector<const Type *> parameter_types{};
    std::vector<uint32_t> parameter_argument_tags{};
    std::vector<schedule::ValueClass> parameter_value_classes{};
    std::vector<uint8_t> parameter_soa_cell_bytes{};
};

// Representation-budget diagnostics, not semantic legality or measured cost.
enum class FullPacketSpecializationDecision : uint8_t {
    not_requested,
    disabled,
    ineligible,
    source_budget_exceeded,
    candidate_budget_exceeded,
    legacy_selected,
    simplified_selected,
};

[[nodiscard]] constexpr luisa::string_view full_packet_specialization_decision_name(
    FullPacketSpecializationDecision decision) noexcept {
    switch (decision) {
        case FullPacketSpecializationDecision::not_requested: return "not_requested";
        case FullPacketSpecializationDecision::disabled: return "disabled";
        case FullPacketSpecializationDecision::ineligible: return "ineligible";
        case FullPacketSpecializationDecision::source_budget_exceeded: return "source_budget_exceeded";
        case FullPacketSpecializationDecision::candidate_budget_exceeded: return "candidate_budget_exceeded";
        case FullPacketSpecializationDecision::legacy_selected: return "legacy_selected";
        case FullPacketSpecializationDecision::simplified_selected: return "simplified_selected";
    }
    return "invalid";
}

// Packet ABI:
//   void entry(ptr argument_buffer, ptr return_lanes,
//              ptr launch_config, i32 active_lane_count)
//
// Arguments are packed in declaration order at 16-byte boundaries. Value
// arguments use their Luisa ABI layout and buffer resources use
// FallbackHostBufferView. Scalar returns are written contiguously per lane; runtime
// kernels are normally void and pass a null return_lanes pointer.
struct LLVMScheduleCodegenResult {
    ::llvm::Function *entry{nullptr};
    // Optional runtime-only wrapper with the same physical signature. Its
    // fourth argument is a packet count rather than an active-lane count; it
    // advances launch_config.thread_index by specialization_width and invokes
    // entry once per packet. The packet body becomes internal in this mode:
    // statically small W16 batches construct only an unrolled direct-call
    // shell, while a target-profitable W8 batch may inline one body into the
    // dynamic loop so LLVM can reuse the frame and hoist invariants. LLVM's
    // normal inliner may still inline a sufficiently small internal direct-CFG
    // body. Standalone/direct compilation leaves this null and retains entry
    // as its exported ABI.
    ::llvm::Function *packet_batch_entry{nullptr};
    // Optional runtime-only wrapper around packet_batch_entry. The fourth
    // physical argument is a count of consecutive flattened blocks. The
    // wrapper advances launch_config.block_id in x-major grid order and
    // resets thread_index before issuing each complete block.
    ::llvm::Function *block_batch_entry{nullptr};
    size_t argument_buffer_size{0u};
    size_t private_workspace_size{0u};
    uint32_t interleaved_private_arrays{0u};
    size_t contiguous_private_read_count{0u};
    size_t contiguous_private_write_count{0u};
    std::vector<LLVMPrintFormat> print_formats{};
    size_t schedule_block_count{0u};
    size_t convergence_point_count{0u};
    bool scalar_frame_metadata{false};
    size_t state_slot_count{0u};
    size_t coalesced_state_slot_count{0u};
    size_t general_colored_state_slot_count{0u};
    size_t spilled_instruction_count{0u};
    size_t cold_state_slot_count{0u};
    size_t stack_pinned_state_slot_count{0u};
    size_t ray_query_count{0u};
    size_t ray_query_scratch_slot_count{0u};
    size_t ray_query_scratch_bytes{0u};
    size_t ray_query_status_slot_count{0u};
    size_t ray_query_state_handle_slot_count{0u};
    size_t compact_surface_filter_state_count{0u};
    size_t output_only_empty_surface_filter_state_count{0u};
    size_t direct_output_surface_filter_state_count{0u};
    size_t surface_exclusion_soa_state_count{0u};
    size_t uniform_buffer_broadcast_count{0u};
    size_t contiguous_buffer_read_count{0u};
    size_t contiguous_buffer_write_count{0u};
    size_t transposed_buffer_read_count{0u};
    size_t transposed_buffer_write_count{0u};
    size_t paired_leaf_gather_count{0u};
    size_t biased_narrow_buffer_gather_count{0u};
    size_t interleaved_scalar_buffer_read_group_count{0u};
    size_t interleaved_scalar_buffer_read_count{0u};
    size_t interleaved_scalar_buffer_read_alias_guard_count{0u};
    size_t guarded_native_texture_read_count{0u};
    size_t guarded_gathered_native_texture_read_count{0u};
    size_t guarded_byte4_texture_read_count{0u};
    size_t guarded_int1_texture_read_count{0u};
    size_t guarded_half4_texture_read_count{0u};
    size_t guarded_native_texture_write_count{0u};
    size_t guarded_byte4_texture_write_count{0u};
    size_t guarded_int1_texture_write_count{0u};
    size_t guarded_half4_texture_write_count{0u};
    size_t predicated_memory_diamond_count{0u};
    size_t predicated_memory_instruction_count{0u};
    size_t local_predicated_diamond_count{0u};
    size_t local_predicated_two_sided_diamond_count{0u};
    size_t local_predicated_assignment_diamond_count{0u};
    size_t local_predicated_block_count{0u};
    size_t local_predicated_instruction_count{0u};
    size_t nested_predicated_region_count{0u};
    size_t nested_predicated_block_count{0u};
    size_t nested_predicated_instruction_count{0u};
    size_t chained_predicated_region_count{0u};
    size_t chained_predicated_transition_count{0u};
    size_t chained_predicated_block_count{0u};
    size_t chained_predicated_nested_tail_count{0u};
    size_t chained_predicated_terminal_block_count{0u};
    size_t chained_predicated_terminal_instruction_count{0u};
    size_t predicated_loop_count{0u};
    size_t predicated_loop_block_count{0u};
    size_t predicated_loop_instruction_count{0u};
    size_t predicated_loop_batch_iteration_count{0u};
    size_t structured_early_exit_loop_count{0u};
    size_t structured_early_exit_loop_block_count{0u};
    size_t structured_early_exit_loop_instruction_count{0u};
    size_t structured_early_exit_loop_absorbed_block_count{0u};
    size_t cohort_uniform_loop_branch_count{0u};
    size_t coherent_mask_reuse_count{0u};
    size_t all_on_region_version_count{0u};
    size_t all_on_region_block_count{0u};
    size_t all_on_region_instruction_count{0u};
    size_t convergence_token_guard_count{0u};
    size_t return_frame_guard_count{0u};
    size_t direct_divergent_child_count{0u};
    size_t unit_dimension_mask_elision_count{0u};
    size_t linear_1d_thread_id_count{0u};
    size_t linear_1d_packet_tail_narrowing_count{0u};
    size_t linear_1d_block_coalescing_count{0u};
    // Bounded opt-in full-width body cloning; excludes the generic tail body.
    size_t full_packet_specialization_count{0u};
    // Raw source instructions copied by an accepted candidate, before any
    // local simplification. This preserves the historical counter's meaning.
    size_t full_packet_cloned_instruction_count{0u};
    // Exact counts, not early-exit lower bounds. Source is counted only for an
    // enabled, structurally eligible request; candidate remains zero when no
    // provisional body was made. Helpers and later LLVM optimization are not
    // included. A rejected candidate's count is retained after its deletion.
    size_t full_packet_source_instruction_count{0u};
    size_t full_packet_candidate_instruction_count{0u};
    uint32_t full_packet_simplification_round_count{0u};
    bool full_packet_simplification_requested{false};
    FullPacketSpecializationDecision full_packet_specialization_decision{
        FullPacketSpecializationDecision::not_requested};
    size_t shared_memory_size{0u};
    size_t block_barrier_count{0u};
    size_t block_barrier_loop_epoch_count{0u};
    std::vector<std::vector<uint32_t>> block_barrier_loop_epochs{};
    bool cooperative_block{false};
    bool direct_control_flow{false};
    bool predicated_acyclic_control_flow{false};
    ::llvm::StructType *outlined_io_frame_type{nullptr};
    std::string error{};

    [[nodiscard]] bool succeeded() const noexcept {
        return entry != nullptr && error.empty();
    }
};

// Lowers a supported reducible Schedule IR function to target-independent
// LLVM fixed vectors. No target ISA or hardware Fallback intrinsic is selected
// here; the LLVM target machine owns legalization, instruction selection,
// register allocation, and scheduling.
[[nodiscard]] LLVMScheduleCodegenResult lower_schedule_to_llvm(
    ::llvm::Module &module, const schedule::Function &function,
    uint32_t specialization_width, luisa::string_view entry_name = {},
    bool enable_fast_math = false,
    // A zero dimension selects the generic launch-config path. Nonzero static
    // dimensions must be powers of two and are lowered with shifts and masks.
    std::array<uint32_t, 3u> static_block_size = {},
    bool enable_uniform_buffer_broadcast = true,
    bool enable_lane_affine_buffer = true,
    // Target-unaware callers keep the portable 32-bit leaf path. The runtime
    // compiler enables pairing only after querying the host TargetMachine.
    bool enable_paired_leaf_gather = false,
    // The device-owned worker pool is fixed before shader compilation. It is
    // a profitability input only; generated packet semantics do not depend on
    // this count. Standalone callers conservatively model one worker.
    uint32_t dispatch_worker_count = 1u,
    // Runtime compilation supplies a host-TTI profitability decision. Direct
    // lowering callers default to enabled so target-independent semantic tests
    // can exercise the transformation without pretending to query a host.
    bool enable_native_predicated_loop = true,
    // Runtime kernels may amortize their host/JIT boundary across all packets
    // in one block. Eligible linear 1D kernels may additionally narrow their
    // final packet and coalesce a proven block-agnostic range. Standalone
    // lowering keeps the single-packet ABI only.
    bool enable_packet_batch_entry = false,
    // This is a target-profitability decision supplied by the host JIT. The
    // portable default retains direct packet calls in the batch wrapper; a
    // separate bounded source-shape policy decides whether W16 may use it.
    bool enable_inlined_packet_batch = false,
    // Runtime workers may amortize their JIT boundary across a consecutive
    // block range. This requires a statically known packet count and keeps the
    // block-local packet wrapper internal. A guarded linear-1D refinement may
    // collapse a proven block-agnostic range into one packet loop.
    bool enable_block_batch_entry = false,
    luisa::span<const LLVMSIMDRayQueryPipelineHandlers>
        ray_query_pipeline_handlers = {},
    size_t print_format_id_base = 0u,
    bool enable_native_vector_compress = false,
    bool enable_biased_narrow_buffer_gather = false,
    // Host TTI must prove the exact native W8 packed-gather shape. This is
    // independent of the direct-buffer paired-leaf profitability oracle.
    bool enable_gathered_native_texture_read = false,
    // Host TTI must price W4/W8/W16 float<->half casts as packed operations.
    // The emitted IR remains target-independent and contains no ISA intrinsic.
    bool enable_native_half4_texture_packet = false,
    // Zero retains the standalone stack ABI. Runtime clients may request
    // private-array promotion when their total packet bytes exceed this cap.
    // This does not estimate the complete machine frame or register spills.
    size_t private_stack_budget_bytes = 0u,
    // Scalar private arrays with nonescaping typed element accesses may use
    // [element][lane] storage. This does not coalesce SSA lifetimes or loads.
    bool enable_interleaved_private_arrays = false,
    // Preserve exact active-lane addresses while exposing same-slot private
    // accesses as masked vectors. Independent of the physical layout switch.
    bool enable_contiguous_private_access = true,
    luisa::span<const LLVMSIMDOutlinedCallable> outlined_callables = {});

[[nodiscard]] LLVMScheduleCodegenResult
lower_outlined_callable_schedule_to_llvm(
    ::llvm::Module &module, const schedule::Function &function,
    const Type *return_type,
    uint32_t specialization_width, luisa::string_view entry_name,
    bool enable_fast_math = false,
    std::array<uint32_t, 3u> static_block_size = {},
    bool enable_uniform_buffer_broadcast = true,
    bool enable_lane_affine_buffer = true,
    bool enable_paired_leaf_gather = false,
    uint32_t dispatch_worker_count = 1u,
    bool enable_native_predicated_loop = true,
    size_t print_format_id_base = 0u,
    bool enable_native_vector_compress = false,
    bool enable_biased_narrow_buffer_gather = false,
    bool enable_gathered_native_texture_read = false,
    bool enable_native_half4_texture_packet = false,
    bool enable_interleaved_private_arrays = false,
    bool enable_contiguous_private_access = true,
    luisa::span<const LLVMSIMDOutlinedCallable> outlined_callables = {},
    luisa::span<const uint8_t> outlined_parameter_soa_cell_bytes = {},
    uint32_t outlined_parameter_soa_stride = 0u,
    luisa::span<const LLVMSIMDRayQueryPipelineHandlers>
        ray_query_pipeline_handlers = {});

// Ray-query handler ABI:
//   void handler(i32 lane_count, i64 active_mask_bits,
//                ptr state_pointer_lanes, ptr launch_config,
//                capture_0, capture_1, ...)
//
// state_pointer_lanes points to specialization_width pointers, one per
// physical lane. active_mask_bits may be sparse. Parameter zero is a varying
// reference to LC_RayQueryAll/Any and is materialized as a thread-local lvalue
// backed by this pointer array. Remaining private arguments preserve the
// caller-proven warp/cohort/varying class; captured references use the same
// per-lane local-handle representation as the packet caller.
[[nodiscard]] LLVMScheduleCodegenResult
lower_ray_query_handler_schedule_to_llvm(
    ::llvm::Module &module, const schedule::Function &function,
    uint32_t specialization_width, luisa::string_view entry_name,
    bool enable_fast_math = false,
    std::array<uint32_t, 3u> static_block_size = {},
    bool enable_uniform_buffer_broadcast = true,
    bool enable_lane_affine_buffer = true,
    bool enable_paired_leaf_gather = false,
    uint32_t dispatch_worker_count = 1u,
    bool enable_native_predicated_loop = true,
    size_t print_format_id_base = 0u,
    bool is_surface_handler = false);

// Direct Embree surface-filter handler ABI:
//   void handler(i32 lane_count, i64 active_mask_bits,
//                ptr ray_packet, ptr hit_packet,
//                ptr committed_mask_bits)
//
// This entry is deliberately narrower than the general ray-query handler:
// it accepts one query parameter, reads only the current triangle candidate,
// and may only commit that candidate. Candidate fields stay in Embree's SoA
// packet and never round-trip through FallbackHostRayQueryState.
[[nodiscard]] LLVMScheduleCodegenResult
lower_ray_query_surface_filter_handler_schedule_to_llvm(
    ::llvm::Module &module, const schedule::Function &function,
    uint32_t specialization_width, luisa::string_view entry_name,
    bool enable_fast_math = false,
    std::array<uint32_t, 3u> static_block_size = {},
    bool enable_uniform_buffer_broadcast = true,
    bool enable_lane_affine_buffer = true,
    bool enable_paired_leaf_gather = false,
    uint32_t dispatch_worker_count = 1u,
    bool enable_native_predicated_loop = true,
    size_t print_format_id_base = 0u,
    bool enable_predicated_acyclic_control_flow = true);

}// namespace luisa::compute::fallback
