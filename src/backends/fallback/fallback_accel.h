#pragma once

#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/memory.h>
#include <luisa/runtime/rtx/accel.h>

#include "llvm/llvm_schedule_codegen.h"
#include "fallback_embree.h"

namespace luisa::compute::fallback {

class FallbackPrimitive;
class FallbackMesh;
class FallbackSRTMotionForwarder;

namespace triangle_ray_query {

struct FallbackAccelAccess;
struct SurfaceFilterPipelineAccelAccess;
[[nodiscard]] bool triangle_only_ray_query_enabled() noexcept;
void ray_query_proceed_triangle_only(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept;
void ray_query_proceed_wide_triangle_only(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states) noexcept;
void ray_query_surface_filter_pipeline_triangle_only(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface) noexcept;
void ray_query_surface_filter_packet_pipeline_triangle_only(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    void *ray_packet,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct) noexcept;
void ray_query_surface_filter_packet_pipeline_triangle_only_state_oracle(
    uint32_t lane_count, uint64_t active_mask_bits,
    FallbackHostRayQueryState *const *states,
    void *ray_packet,
    const FallbackPacketLaunchConfig *launch_config,
    FallbackHostRayQuerySurfaceFilterHandler *on_surface,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct) noexcept;
void ray_query_empty_surface_filter_packet_pipeline_triangle_only(
    uint32_t lane_count, uint32_t ray_packet_width,
    uint64_t active_mask_bits,
    void *accel, FallbackHostRayQueryOutputPacket *outputs,
    void *ray_packet, uint32_t terminate_on_first) noexcept;
void ray_query_direct_output_surface_filter_packet_pipeline_triangle_only(
    uint32_t lane_count, uint32_t ray_packet_width,
    uint64_t active_mask_bits,
    void *accel, FallbackHostRayQueryOutputPacket *outputs,
    void *ray_packet, uint32_t terminate_on_first,
    FallbackHostRayQueryDirectSurfaceFilterHandler *on_surface_direct) noexcept;

}// namespace triangle_ray_query

class alignas(16) FallbackAccel {

private:
    using Instance = FallbackHostAccelInstance;

    struct MotionState {
        AccelMotionOption option{};
        luisa::vector<MotionInstanceTransform> keyframes;
        uint64_t source_build_version{0u};
    };

    enum class GeometryRoute : uint8_t {
        instance,
        forwarded_srt,
        direct_triangle,
    };

private:
    RTCScene _scene{nullptr};
    luisa::vector<Instance> _instances;
    // Desired primitive bindings visible through the public instance table.
    // They intentionally remain separate from _geometries: a buffer-only
    // update may consume a primitive modification without touching Embree,
    // and the next ordinary build must still be able to commit that binding.
    luisa::vector<FallbackPrimitive *> _primitives;
    luisa::vector<RTCGeometry> _geometries;
    luisa::vector<GeometryRoute> _geometry_routes;
    luisa::vector<const FallbackMesh *> _direct_meshes;
    luisa::vector<uint64_t> _mesh_revisions;
    // Callback payloads belong to the committed Embree scene rather than the
    // desired public instance table. A buffer-only update must keep the old
    // payload alive until the following ordinary build detaches or replaces
    // its user geometry.
    luisa::vector<std::unique_ptr<FallbackSRTMotionForwarder>>
        _motion_forwarders;
    // Primitive kinds and last-built opacity for the committed Embree scene.
    // This remains at the committed geometry count across buffer-only
    // resize/rebind commands; current in-range opacity still comes directly
    // from the public table.
    luisa::vector<FallbackHostAccelCommittedInstance> _committed_instances;
    luisa::vector<uint8_t> _instance_flags;
    size_t _instance_flags_size{0u};
    bool _instance_flags_valid{false};
    luisa::vector<std::unique_ptr<MotionState>> _motion_states;
    FallbackHostAccelInstanceTable _instance_table{
        .ray_query_proceed_status = fallback_host_ray_query_proceed_status,
        .ray_query_proceed_wide_status = fallback_host_ray_query_proceed_status};
    bool _has_curve_instances{false};
    bool _has_procedural_instances{false};
    bool _has_direct_triangle_instances{false};
    // True when the desired instance topology no longer matches the query
    // provider summary for the last committed Embree scene.
    bool _instance_summary_dirty{true};
    uint32_t _warp_width{8u};
    bool _enable_coherent_w16_direct_trace{true};
    bool _enable_triangle_only_ray_query{true};
    bool _enable_surface_filter_pipeline{true};
    bool _enable_surface_filter_ray_packet{true};
    bool _embree_native_ray_packet{true};
    bool _enable_direct_surface_filter_candidate{true};
    bool _enable_output_only_empty_surface_filter{true};
    bool _enable_direct_output_surface_filter{true};
    bool _enable_narrow_shared_status{true};
    bool _enable_w8_wide_shared_status{true};
    bool _enable_procedural_dense_status{true};
    bool _enable_procedural_fused_status{true};
    bool _enable_live_ray_query_pipeline{true};

    friend struct triangle_ray_query::FallbackAccelAccess;
    friend struct triangle_ray_query::SurfaceFilterPipelineAccelAccess;
    friend uint64_t
    fallback_host_ray_query_proceed_wide_procedural_fused_status(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states) noexcept;

private:
    [[nodiscard]] static uint64_t _ray_query_proceed_narrow_shared(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states,
        bool publish_status) noexcept;
    static void _trace_closest(
        void *accel, uint32_t lane_count,
        void *ray_hit_packet) noexcept;
    static void _trace_any(
        void *accel, uint32_t lane_count,
        void *ray_packet) noexcept;
    static void _ray_query_proceed(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states) noexcept;
    [[nodiscard]] static uint64_t _ray_query_proceed_status(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states) noexcept;
    [[nodiscard]] static uint64_t _ray_query_proceed_wide_shared(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states,
        bool publish_status) noexcept;
    static void _ray_query_proceed_wide(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states) noexcept;
    static void _ray_query_candidate_object_ray(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states) noexcept;
    [[nodiscard]] static uint64_t _ray_query_proceed_wide_status(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states) noexcept;
    static void _ray_query_pipeline_w1(
        FallbackHostRayQueryState *state, const void *capture,
        const FallbackPacketLaunchConfig *launch_config,
        FallbackHostRayQueryPipelineHandlerW1 *on_candidate) noexcept;
    static void _ray_query_surface_exclusion(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states,
        const uint32_t *excl_inst0, const uint32_t *excl_prim0,
        const uint32_t *excl_inst1, const uint32_t *excl_prim1,
        uint32_t flags) noexcept;
    static void _ray_query_surface_exclusion_soa(
        uint32_t lane_count, uint64_t active_mask_bits,
        void *accel,
        const FallbackHostRayQuerySurfaceExclusionInputPacket *inputs,
        FallbackHostRayQueryOutputPacket *outputs,
        const uint32_t *excl_inst0, const uint32_t *excl_prim0,
        const uint32_t *excl_inst1, const uint32_t *excl_prim1,
        uint32_t flags) noexcept;
    static void _ray_query_surface_exclusion_w1(
        void *accel,
        FallbackHostRayQueryW1SurfaceExclusionIO *io,
        uint32_t excl_inst0, uint32_t excl_prim0,
        uint32_t excl_inst1, uint32_t excl_prim1,
        uint32_t flags) noexcept;
    static void _ray_query_live_pipeline(
        uint32_t lane_count, uint64_t active_mask_bits,
        FallbackHostRayQueryState *const *states, const void *capture,
        const FallbackPacketLaunchConfig *launch_config,
        FallbackHostRayQueryLiveCandidateHandler *on_candidate,
        uint32_t flags) noexcept;
    static void _ray_query_live_pipeline_w1(
        FallbackHostRayQueryState *state, const void *capture,
        const FallbackPacketLaunchConfig *launch_config,
        FallbackHostRayQueryW1LiveCandidateHandler *on_candidate,
        uint32_t flags) noexcept;
    static const FallbackHostAccelRayQueryLiveDispatch _live_dispatch;
    static LUISA_FORCE_INLINE void _ray_query_proceed_wide_lane(
        FallbackHostRayQueryState *state, uint32_t lane,
        uint64_t bit, uint64_t &pending) noexcept;

public:
    FallbackAccel(
        RTCDevice device, const AccelOption &option,
        uint32_t warp_width) noexcept;
    ~FallbackAccel() noexcept;

    void build(const AccelBuildCommand &command) noexcept;
    void mark_shader_instance_write() noexcept { _instance_flags_valid = false; }
    [[nodiscard]] auto native_handle() const noexcept { return _scene; }
    [[nodiscard]] FallbackHostAccelView host_view() noexcept {
        auto use_triangle_only_provider =
            !_has_procedural_instances && !_has_curve_instances &&
            _enable_triangle_only_ray_query;
        return {
            .accel = this,
            .trace_closest = _trace_closest,
            .trace_any = _trace_any,
            .instances = &_instance_table,
            .ray_query_proceed = use_triangle_only_provider ?
                                     triangle_ray_query::ray_query_proceed_triangle_only :
                                     _ray_query_proceed,
            .ray_query_proceed_wide = use_triangle_only_provider ?
                                          triangle_ray_query::ray_query_proceed_wide_triangle_only :
                                          _ray_query_proceed_wide,
            .ray_query_candidate_object_ray =
                _ray_query_candidate_object_ray,
            .ray_query_live = _enable_live_ray_query_pipeline ?
                                  &_live_dispatch :
                                  nullptr,
        };
    }
};

}// namespace luisa::compute::fallback
