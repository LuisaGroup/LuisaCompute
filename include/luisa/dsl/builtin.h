#pragma once

#include <luisa/core/constants.h>
#include <luisa/dsl/var.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/operators.h>
#include <luisa/dsl/expr_traits.h>
#include <luisa/dsl/local.h>

namespace luisa::compute {

namespace detail {
LUISA_DSL_API void luisa_compute_validate_block_size(uint x, uint y, uint z) noexcept;
LUISA_DSL_API void luisa_compute_validate_warp_size(uint8_t warp_size) noexcept;
    LUISA_DSL_API void luisa_compute_validate_warp_size_range(uint8_t min_lanes, uint8_t max_lanes, uint8_t preferred_lanes) noexcept;
    LUISA_DSL_API void luisa_compute_validate_cluster_size(uint cluster_size, bool allow_zero) noexcept;
LUISA_DSL_API void luisa_compute_validate_local_array_backward_types(const Type *x, const Type *grad) noexcept;
}// namespace detail

inline namespace dsl {

/**
 * @brief Cast a DSL expression to a different type.
 * @tparam Dest Target type.
 * @tparam Src Source expression type.
 * @param s Source expression.
 * @return A new DSL expression of type Dest.
 *
 * Performs a value conversion (like static_cast in C++).
 * Supported conversions include:
 * - Between numeric types (int <-> float)
 * - Between vector types of same dimension
 *
 * Example:
 * @code
 * Float f = 3.7f;
 * Int i = cast<int>(f);  // i = 3 (truncated)
 *
 * Float3 f3 = make_float3(1.5f, 2.5f, 3.5f);
 * Int3 i3 = cast<int>(f3);  // (1, 2, 3)
 * @endcode
 *
 * @see as() for bitwise reinterpretation
 */
template<typename Dest, typename Src>
    requires is_dsl_v<Src>
[[nodiscard]] inline auto cast(Src &&s) noexcept {
    Expr expr{std::forward<Src>(s)};
    return expr.template cast<expr_value_t<Dest>>();
}

template<typename Dest, typename Src>
    requires std::negation_v<is_dsl<Src>>
[[nodiscard]] inline auto cast(Src &&s) noexcept {
    return static_cast<Dest>(std::forward<Src>(s));
}

/**
 * @brief Bitwise reinterpret a DSL expression as a different type.
 * @tparam Dest Target type (must have same size as source).
 * @tparam Src Source expression type.
 * @param s Source expression.
 * @return A new DSL expression of type Dest with the same bit pattern.
 *
 * Performs a bitwise reinterpretation (like bit_cast/std::bit_cast in C++).
 * The source and destination types must have the same size.
 *
 * Example:
 * @code
 * Float f = 1.0f;
 // Reinterpret float bits as uint
 * UInt bits = as<uint>(f);  // bits = 0x3f800000
 *
 * Float2 f2 = make_float2(1.0f, 2.0f);
 * UInt2 u2 = as<uint2>(f2);  // Reinterpret as uints
 * @endcode
 *
 * @see cast() for value conversion
 */
template<typename Dest, typename Src>
    requires is_dsl_v<Src>
[[nodiscard]] inline auto as(Src &&s) noexcept {
    Expr expr{std::forward<Src>(s)};
    return expr.template as<Dest>();
}

template<typename Dest, typename Src>
    requires std::negation_v<is_dsl<Src>>
[[nodiscard]] inline auto as(Src &&s) noexcept {
    return luisa::bit_cast<Dest>(std::forward<Src>(s));
}

/**
 * @brief Provide a boolean assumption hint to the compiler.
 * @param pred Boolean expression that is assumed to be true.
 *
 * The assume statement tells the optimizer that the condition is always
 * true, allowing it to generate more efficient code. Use with caution -
 * if the assumption is violated, undefined behavior occurs.
 *
 * Example:
 * @code
 * Var<int> index = ...;
 assume(index >= 0 && index < buffer_size);
 * // Compiler can now optimize knowing index is in bounds
 * Float value = buffer.read(index);
 * @endcode
 *
 * @see unreachable() for marking unreachable code
 */
  inline void assume(Expr<bool> pred) noexcept {
      detail::FunctionBuilder::current()->call(
          CallOp::ASSUME, {pred.expression()});
  }

  /**
   * @brief Provide a probability hint to the compiler.
   * @param value The value expression.
   * @param expected The most likely value of @p value.
   *
   * Always returns @p value verbatim (never substitutes @p expected). Only
   * scalar or vector boolean/integer values are accepted, matching the SPIR-V
   * OpExpectKHR contract.
   */
  template<typename T, typename E>
      requires is_dsl_v<T> && is_same_expr_v<T, E> &&
               (is_boolean_or_vector_expr_v<T> ||
                is_integral_or_vector_expr_v<T>)
  [[nodiscard]] inline auto expect(T &&value, E &&expected) noexcept {
      using V = expr_value_t<T>;
      return def<V>(detail::FunctionBuilder::current()->call(
          Type::of<V>(), CallOp::EXPECT,
          {detail::extract_expression(std::forward<T>(value)),
           detail::extract_expression(std::forward<E>(expected))}));
  }

  /// Hint that @p cond is likely to be true.
  [[nodiscard]] inline auto likely(Expr<bool> cond) noexcept {
      return expect(cond, true);
  }

  /// Hint that @p cond is likely to be false.
  [[nodiscard]] inline auto unlikely(Expr<bool> cond) noexcept {
      return expect(cond, false);
  }

/**
 * @brief Mark code as unreachable.
 *
 * Tells the compiler that this code path should never be executed.
 * Useful after branches that always return/exit or for switch defaults
 * that should never be hit.
 *
 * Example:
 * @code
 * $switch (value) {
 *     $case (0) { result = "zero"; };
 *     $case (1) { result = "one"; };
 *     $default {
 *         unreachable();  // Should never reach here
 *     };
 * };
 * @endcode
 *
 * @param msg Optional message for debugging
 * @see assume() for providing optimization hints
 */
inline void unreachable() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::UNREACHABLE, {});
}

inline void unreachable(luisa::string_view msg) noexcept {
    auto message = detail::FunctionBuilder::current()->string_id(luisa::string{msg});
    detail::FunctionBuilder::current()->call(CallOp::UNREACHABLE, {message});
}

inline ULong device_clock() noexcept {
    return def<ulong>(detail::FunctionBuilder::current()->call(
        Type::of<ulong>(), CallOp::CLOCK, {}));
}

/// Call assert in device code
inline void device_assert(Expr<bool> pred) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::ASSERT, {pred.expression()});
}

inline void device_assert(Expr<bool> pred, luisa::string_view msg) noexcept {
    auto message = detail::FunctionBuilder::current()->string_id(luisa::string{msg});
    detail::FunctionBuilder::current()->call(CallOp::ASSERT, {pred.expression(), message});
}

/**
 * @brief Get the thread index within its block.
 * @return uint3 containing (x, y, z) thread coordinates within the block.
 *
 * The thread_id identifies a thread's position within its thread block.
 * It ranges from (0, 0, 0) to block_size() - 1.
 *
 * Example:
 * @code
 * Kernel1D kernel = [&]() noexcept {
 *     UInt tid = thread_id().x;  // 0 to block_size().x - 1
 *     // Use tid for shared memory indexing...
 * };
 * @endcode
 *
 * @see block_id() for block position in the grid
 * @see dispatch_id() for global thread position
 */
[[nodiscard]] inline const auto thread_id() noexcept {
    return def<uint3>(detail::FunctionBuilder::current()->thread_id());
}

/// Get thread_id.x
[[nodiscard]] inline auto thread_x() noexcept {
    return thread_id().x;
}

/// Get thread_id.y
[[nodiscard]] inline auto thread_y() noexcept {
    return thread_id().y;
}

/// Get thread_id.z
[[nodiscard]] inline auto thread_z() noexcept {
    return thread_id().z;
}

/**
 * @brief Get the block index within the dispatch grid.
 * @return uint3 containing (x, y, z) block coordinates.
 *
 * The block_id identifies which thread block this thread belongs to.
 * It ranges from (0, 0, 0) to (grid_dim - 1).
 *
 * @see thread_id() for position within the block
 * @see dispatch_id() for global thread position
 */
[[nodiscard]] inline const auto block_id() noexcept {
    return def<uint3>(detail::FunctionBuilder::current()->block_id());
}

/// Get block_id.x
[[nodiscard]] inline auto block_x() noexcept {
    return block_id().x;
}

/// Get block_id.y
[[nodiscard]] inline auto block_y() noexcept {
    return block_id().y;
}

/// Get block_id.z
[[nodiscard]] inline auto block_z() noexcept {
    return block_id().z;
}

/**
 * @brief Get the global thread index in the dispatch grid.
 * @return uint3 containing (x, y, z) global coordinates.
 *
 * The dispatch_id is the global thread identifier, computed as:
 * dispatch_id = block_id * block_size + thread_id
 *
 * This is the most commonly used coordinate for indexing into
 * buffers and images.
 *
 * Example:
 * @code
 * Kernel2D process_image = [&](ImageFloat img) noexcept {
 *     UInt2 coord = dispatch_id().xy();  // Pixel coordinate
 *     Float4 color = img.read(coord);
 *     img.write(coord, color);
 * };
 * stream << shader(image).dispatch(width, height);
 * @endcode
 *
 * @see dispatch_size() for total grid dimensions
 * @see thread_id() for local thread position
 */
[[nodiscard]] inline const auto dispatch_id() noexcept {
    return def<uint3>(detail::FunctionBuilder::current()->dispatch_id());
}
[[nodiscard]] inline auto kernel_id() noexcept {
    return def<uint>(detail::FunctionBuilder::current()->kernel_id());
}
/// Get the per-draw object identifier in a raster stage.
[[nodiscard]] inline auto raster_object_id() noexcept {
    return def<uint>(detail::FunctionBuilder::current()->raster_object_id());
}
/// Return whether the current fragment belongs to a front-facing primitive.
[[nodiscard]] inline auto raster_is_front_face() noexcept {
    return def<bool>(detail::FunctionBuilder::current()->raster_is_front_face());
}
/// Return the first instance selected by the current raster draw.
[[nodiscard]] inline auto raster_base_instance() noexcept {
    return def<uint>(detail::FunctionBuilder::current()->raster_base_instance());
}
/// Get perspective-correct triangle barycentric coordinates in a fragment stage.
[[nodiscard]] inline auto raster_barycentrics() noexcept {
    return def<float3>(detail::FunctionBuilder::current()->raster_barycentrics());
}
/// Discard the current fragment without writing render targets or depth.
inline void raster_discard() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::RASTER_DISCARD, {});
}
/// Write an arbitrary fragment depth. This may disable early depth testing.
inline void raster_set_z_depth(Expr<float> depth) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::RASTER_SET_Z_DEPTH, {depth.expression()});
}
/// Write fragment depth while promising it is no less than interpolated depth.
inline void raster_set_z_depth_greater_equal(Expr<float> depth) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL, {depth.expression()});
}
/// Write fragment depth while promising it is no greater than interpolated depth.
inline void raster_set_z_depth_less_equal(Expr<float> depth) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::RASTER_SET_Z_DEPTH_LESS_EQUAL, {depth.expression()});
}
[[nodiscard]] inline auto warp_lane_count() noexcept {
    return def<uint>(detail::FunctionBuilder::current()->warp_lane_count());
}
[[nodiscard]] inline auto warp_lane_id() noexcept {
    return def<uint>(detail::FunctionBuilder::current()->warp_lane_id());
}
/// Number of subgroups in the current workgroup (uniform across the group).
[[nodiscard]] inline auto subgroup_count() noexcept {
    return def<uint>(detail::FunctionBuilder::current()->subgroup_count());
}
/// Index of the current subgroup within the workgroup (subgroup-uniform).
[[nodiscard]] inline auto subgroup_id() noexcept {
    return def<uint>(detail::FunctionBuilder::current()->subgroup_id());
}
/// 128-bit mask of lanes whose lane index equals this lane's index.
/// Lanes at or beyond warp_lane_count() are always zero.
[[nodiscard]] inline auto warp_lane_mask_eq() noexcept {
    return def<uint4>(detail::FunctionBuilder::current()->warp_lane_mask_eq());
}
/// 128-bit mask of lanes whose lane index is greater than or equal to this lane's index.
[[nodiscard]] inline auto warp_lane_mask_ge() noexcept {
    return def<uint4>(detail::FunctionBuilder::current()->warp_lane_mask_ge());
}
/// 128-bit mask of lanes whose lane index is greater than this lane's index.
[[nodiscard]] inline auto warp_lane_mask_gt() noexcept {
    return def<uint4>(detail::FunctionBuilder::current()->warp_lane_mask_gt());
}
/// 128-bit mask of lanes whose lane index is less than or equal to this lane's index.
[[nodiscard]] inline auto warp_lane_mask_le() noexcept {
    return def<uint4>(detail::FunctionBuilder::current()->warp_lane_mask_le());
}
/// 128-bit mask of lanes whose lane index is less than this lane's index.
[[nodiscard]] inline auto warp_lane_mask_lt() noexcept {
    return def<uint4>(detail::FunctionBuilder::current()->warp_lane_mask_lt());
}
/// Get dispatch_id.x
[[nodiscard]] inline auto dispatch_x() noexcept {
    return dispatch_id().x;
}

/// Get dispatch_id.y
[[nodiscard]] inline auto dispatch_y() noexcept {
    return dispatch_id().y;
}

/// Get dispatch.z
[[nodiscard]] inline auto dispatch_z() noexcept {
    return dispatch_id().z;
}

/**
 * @brief Get the total dispatch grid size.
 * @return uint3 containing (width, height, depth) of the dispatch grid.
 *
 * The dispatch_size represents the total number of threads in each dimension.
 * Useful for normalizing coordinates or computing global indices.
 *
 * Example:
 * @code
 * Kernel2D render = [&](ImageFloat image) noexcept {
 *     UInt2 coord = dispatch_id().xy();
 *     UInt2 size = dispatch_size().xy();
 *     Float2 uv = (make_float2(coord) + 0.5f) / make_float2(size);
 *     // uv is now in [0, 1] range...
 * };
 * @endcode
 *
 * @see dispatch_id() for current thread position
 * @see set_block_size() for configuring block dimensions
 */
[[nodiscard]] inline const auto dispatch_size() noexcept {
    return def<uint3>(detail::FunctionBuilder::current()->dispatch_size());
}

/// Get dispatch_size.x
[[nodiscard]] inline auto dispatch_size_x() noexcept {
    return dispatch_size().x;
}

/// Get dispatch_size.y
[[nodiscard]] inline auto dispatch_size_y() noexcept {
    return dispatch_size().y;
}

/// Get dispatch_size.z
[[nodiscard]] inline auto dispatch_size_z() noexcept {
    return dispatch_size().z;
}

/**
 * @brief Get the thread block size.
 * @return uint3 containing (x, y, z) dimensions of each thread block.
 *
 * The block_size represents how many threads are in each block.
 * Use this for computing local indices or shared memory offsets.
 *
 * @see set_block_size() for configuring block dimensions at compile time
 */
[[nodiscard]] inline const auto block_size() noexcept {
    auto builder = detail::FunctionBuilder::current();
    LUISA_ASSERT(builder->tag() == detail::FunctionBuilder::Tag::KERNEL,
                 "block_size() is a kernel launch property and cannot be "
                 "queried while recording a Callable. Pass the enclosing "
                 "kernel's block size explicitly when callable logic needs "
                 "that invocation context.");
    return builder->block_size();
}

/// Get block_size.x
[[nodiscard]] inline auto block_size_x() noexcept {
    return block_size().x;
}

/// Get block_size.y
[[nodiscard]] inline auto block_size_y() noexcept {
    return block_size().y;
}

/// Get block_size.z
[[nodiscard]] inline auto block_size_z() noexcept {
    return block_size().z;
}

/// Set current function block size as (x, y, z)
inline void set_block_size(uint x, uint y = 1u, uint z = 1u) noexcept {
    detail::luisa_compute_validate_block_size(x, y, z);
    detail::FunctionBuilder::current()->set_block_size(
        uint3{std::max(x, 1u), std::max(y, 1u), std::max(z, 1u)});
}

inline void set_warp_size(uint8_t warp_size) noexcept {
    detail::luisa_compute_validate_warp_size(warp_size);
    detail::FunctionBuilder::current()->set_allowed_warp_size(warp_size);
}

// Strict version of set_warp_size(): shader creation fails if the device
// cannot honor the requested subgroup/warp size exactly.
inline void set_required_warp_size(uint8_t warp_size) noexcept {
    detail::luisa_compute_validate_warp_size(warp_size);
    auto builder = detail::FunctionBuilder::current();
    auto config = builder->subgroup_config();
    config.mode = SubgroupSizeMode::Required;
    config.min_lanes = warp_size;
    config.max_lanes = warp_size;
    config.preferred_lanes = warp_size;
    builder->set_subgroup_config(config);
}

// Request a subgroup/warp size range [min_lanes, max_lanes]. When required is
// false (the default), the range is a hint and the backend may run at its
// native subgroup size.
inline void set_warp_size_range(uint8_t min_lanes, uint8_t max_lanes,
                                uint8_t preferred_lanes = 0u,
                                bool required = false) noexcept {
    detail::luisa_compute_validate_warp_size_range(min_lanes, max_lanes, preferred_lanes);
    auto builder = detail::FunctionBuilder::current();
    auto config = builder->subgroup_config();
    config.mode = required ? SubgroupSizeMode::Required : SubgroupSizeMode::Hint;
    config.min_lanes = min_lanes;
    config.max_lanes = max_lanes;
    config.preferred_lanes = preferred_lanes;
    builder->set_subgroup_config(config);
}

// Require every subgroup in the compute workgroup to be fully populated.
// Block thread count must be a multiple of the effective subgroup size.
// On Vulkan, the device must also enable computeFullSubgroups via
// VulkanDeviceConfigExt::enable_compute_full_subgroups().
inline void set_require_full_subgroups(bool required = true) noexcept {
    detail::FunctionBuilder::current()->set_require_full_subgroups(required);
}

inline void set_block_size(uint3 size) noexcept {
    set_block_size(size.x, size.y, size.z);
}

inline void set_block_size(uint2 size) noexcept {
    set_block_size(size.x, size.y, 1u);
}

inline void set_name(luisa::string_view name) noexcept {
    detail::FunctionBuilder::current()->set_name(name);
}

inline void require_curve_basis(CurveBasis basis) noexcept {
    detail::FunctionBuilder::current()->mark_required_curve_basis(basis);
}

inline void require_curve_basis_set(CurveBasisSet bs) noexcept {
    detail::FunctionBuilder::current()->mark_required_curve_basis_set(bs);
}

template<typename... T>
    requires std::conjunction_v<std::is_same<T, CurveBasis>...>
void require_curve_bases(T... bases) noexcept {
    require_curve_basis_set(CurveBasisSet::make(bases...));
}

}// namespace dsl

inline namespace dsl {

/// Define a var of type T and construct params args
template<typename T, typename... Args>
    requires std::negation_v<std::disjunction<std::is_pointer<std::remove_cvref_t<Args>>...>>
[[nodiscard]] auto def(Args &&...args) noexcept {
    // TODO: generate default initializer list?
    return Var<expr_value_t<T>>{std::forward<Args>(args)...};
}

/// Define a var using rvalue
template<typename T>
[[nodiscard]] auto def(T &&x) noexcept -> Var<expr_value_t<T>> {
    return Var{Expr{std::forward<T>(x)}};
}

/// Define a var using expression
template<typename T>
[[nodiscard]] auto def(const Expression *expr) noexcept -> Var<expr_value_t<T>> {
    return Var{Expr<expr_value_t<T>>{expr}};
}

}// namespace dsl

namespace detail {

/// Return make_vector CallOp according to given type
template<typename T>
[[nodiscard]] constexpr auto make_vector_tag() noexcept {
    if constexpr (std::is_same_v<T, bool2>) {
        return CallOp::MAKE_BOOL2;
    } else if constexpr (std::is_same_v<T, bool3>) {
        return CallOp::MAKE_BOOL3;
    } else if constexpr (std::is_same_v<T, bool4>) {
        return CallOp::MAKE_BOOL4;
    } else if constexpr (std::is_same_v<T, int2>) {
        return CallOp::MAKE_INT2;
    } else if constexpr (std::is_same_v<T, int3>) {
        return CallOp::MAKE_INT3;
    } else if constexpr (std::is_same_v<T, int4>) {
        return CallOp::MAKE_INT4;
    } else if constexpr (std::is_same_v<T, uint2>) {
        return CallOp::MAKE_UINT2;
    } else if constexpr (std::is_same_v<T, uint3>) {
        return CallOp::MAKE_UINT3;
    } else if constexpr (std::is_same_v<T, uint4>) {
        return CallOp::MAKE_UINT4;
    } else if constexpr (std::is_same_v<T, float2>) {
        return CallOp::MAKE_FLOAT2;
    } else if constexpr (std::is_same_v<T, float3>) {
        return CallOp::MAKE_FLOAT3;
    } else if constexpr (std::is_same_v<T, float4>) {
        return CallOp::MAKE_FLOAT4;
    } else if constexpr (std::is_same_v<T, double2>) {
        return CallOp::MAKE_DOUBLE2;
    } else if constexpr (std::is_same_v<T, double3>) {
        return CallOp::MAKE_DOUBLE3;
    } else if constexpr (std::is_same_v<T, double4>) {
        return CallOp::MAKE_DOUBLE4;
    } else if constexpr (std::is_same_v<T, half2>) {
        return CallOp::MAKE_HALF2;
    } else if constexpr (std::is_same_v<T, half3>) {
        return CallOp::MAKE_HALF3;
    } else if constexpr (std::is_same_v<T, half4>) {
        return CallOp::MAKE_HALF4;
    } else if constexpr (std::is_same_v<T, bfloat162>) {
        return CallOp::MAKE_BFLOAT16_2;
    } else if constexpr (std::is_same_v<T, bfloat163>) {
        return CallOp::MAKE_BFLOAT16_3;
    } else if constexpr (std::is_same_v<T, bfloat164>) {
        return CallOp::MAKE_BFLOAT16_4;
    } else if constexpr (std::is_same_v<T, short2>) {
        return CallOp::MAKE_SHORT2;
    } else if constexpr (std::is_same_v<T, short3>) {
        return CallOp::MAKE_SHORT3;
    } else if constexpr (std::is_same_v<T, short4>) {
        return CallOp::MAKE_SHORT4;
    } else if constexpr (std::is_same_v<T, ushort2>) {
        return CallOp::MAKE_USHORT2;
    } else if constexpr (std::is_same_v<T, ushort3>) {
        return CallOp::MAKE_USHORT3;
    } else if constexpr (std::is_same_v<T, ushort4>) {
        return CallOp::MAKE_USHORT4;
    } else if constexpr (std::is_same_v<T, slong2>) {
        return CallOp::MAKE_LONG2;
    } else if constexpr (std::is_same_v<T, slong3>) {
        return CallOp::MAKE_LONG3;
    } else if constexpr (std::is_same_v<T, slong4>) {
        return CallOp::MAKE_LONG4;
    } else if constexpr (std::is_same_v<T, ulong2>) {
        return CallOp::MAKE_ULONG2;
    } else if constexpr (std::is_same_v<T, ulong3>) {
        return CallOp::MAKE_ULONG3;
    } else if constexpr (std::is_same_v<T, ulong4>) {
        return CallOp::MAKE_ULONG4;
    } else {
        static_assert(always_false_v<T>);
    }
}

#define LUISA_EXPR(value) \
    detail::extract_expression(std::forward<decltype(value)>(value))

/// Make vector2 (s, s)
template<typename Ts>
    requires is_dsl_v<Ts> && is_scalar_expr_v<Ts>
[[nodiscard]] inline auto make_vector2(Ts &&s) noexcept {
    using V = Vector<expr_value_t<Ts>, 2>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(), {LUISA_EXPR(s)}));
}

/// Make vector2 (x, y)
template<typename Tx, typename Ty>
    requires any_dsl_v<Tx, Ty> &&
             is_scalar_expr_v<Tx> &&
             is_scalar_expr_v<Ty> &&
             is_same_expr_v<Tx, Ty>
[[nodiscard]] inline auto make_vector2(Tx &&x, Ty &&y) noexcept {
    using V = Vector<expr_value_t<Tx>, 2>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(x), LUISA_EXPR(y)}));
}

/// Make vector2 from vector.
/// Only first two values will be taken if vector's length is larger than 2.
template<typename T, typename Tv>
    requires is_dsl_v<Tv> && is_vector_expr_v<Tv>
[[nodiscard]] inline auto make_vector2(Tv &&v) noexcept {
    using V = Vector<T, 2>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(v)}));
}

/// Make vector3 (s, s, s)
template<typename Ts>
    requires is_dsl_v<Ts> && is_scalar_expr_v<Ts>
[[nodiscard]] inline auto make_vector3(Ts &&s) noexcept {
    using V = Vector<expr_value_t<Ts>, 3>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(s)}));
}

/// Make vector3 (x, y, z)
template<typename Tx, typename Ty, typename Tz>
    requires any_dsl_v<Tx, Ty, Tz> &&
             is_scalar_expr_v<Tx> &&
             is_scalar_expr_v<Ty> &&
             is_scalar_expr_v<Tz> &&
             is_same_expr_v<Tx, Ty, Tz>
[[nodiscard]] inline auto make_vector3(Tx &&x, Ty &&y, Tz &&z) noexcept {
    using V = Vector<expr_value_t<Tx>, 3>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(x), LUISA_EXPR(y), LUISA_EXPR(z)}));
}

/// Make vector3 from vector
/// Only first three values will be taken if vector's length is larger than 3.
template<typename T, typename Tv>
    requires is_dsl_v<Tv> &&
             std::disjunction_v<
                 is_vector3_expr<Tv>,
                 is_vector4_expr<Tv>>
[[nodiscard]] inline auto make_vector3(Tv &&v) noexcept {
    using V = Vector<T, 3>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(), {LUISA_EXPR(v)}));
}

/// Make vector3 (x, y, z) from (x, y) and z
template<typename Txy, typename Tz>
    requires any_dsl_v<Txy, Tz> &&
             is_vector2_expr_v<Txy> &&
             is_scalar_expr_v<Tz> &&
             std::same_as<
                 vector_expr_element_t<Txy>,
                 expr_value_t<Tz>>
[[nodiscard]] inline auto make_vector3(Txy &&xy, Tz &&z) noexcept {
    using V = Vector<expr_value_t<Tz>, 3>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(xy), LUISA_EXPR(z)}));
}

/// Make vector3 (x, y, z) from x and (y, z)
template<typename Tx, typename Tyz>
    requires any_dsl_v<Tx, Tyz> &&
             is_scalar_expr_v<Tx> &&
             is_vector2_expr_v<Tyz> &&
             std::same_as<
                 expr_value_t<Tx>,
                 vector_expr_element_t<Tyz>>
[[nodiscard]] inline auto make_vector3(Tx &&x, Tyz &&yz) noexcept {
    using V = Vector<expr_value_t<Tx>, 3>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(x), LUISA_EXPR(yz)}));
}

/// Make vector4 (s, s, s, s)
template<typename Ts>
    requires is_dsl_v<Ts> && is_scalar_expr_v<Ts>
[[nodiscard]] inline auto make_vector4(Ts &&s) noexcept {
    using V = Vector<expr_value_t<Ts>, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(), {LUISA_EXPR(s)}));
}

/// Make vector4 (x, y, z, w)
template<typename Tx, typename Ty, typename Tz, typename Tw>
    requires any_dsl_v<Tx, Ty, Tz, Tw> &&
             is_scalar_expr_v<Tx> &&
             is_scalar_expr_v<Ty> &&
             is_scalar_expr_v<Tz> &&
             is_scalar_expr_v<Tw> &&
             is_same_expr_v<Tx, Ty, Tz, Tw>
[[nodiscard]] inline auto make_vector4(Tx &&x, Ty &&y, Tz &&z, Tw &&w) noexcept {
    using V = Vector<expr_value_t<Tx>, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(x), LUISA_EXPR(y), LUISA_EXPR(z), LUISA_EXPR(w)}));
}

/// Make vector4 from vector4
template<typename T, typename Tv>
    requires is_dsl_v<Tv> && is_vector4_expr_v<Tv>
[[nodiscard]] inline auto make_vector4(Tv &&v) noexcept {
    using V = Vector<T, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(), {LUISA_EXPR(v)}));
}

/// Make vector4 (x, y, z, w) from (x, y), z and w
template<typename Txy, typename Tz, typename Tw>
    requires any_dsl_v<Txy, Tz, Tw> &&
             is_vector2_expr_v<Txy> &&
             is_scalar_expr_v<Tz> &&
             is_scalar_expr_v<Tw> &&
             concepts::same<
                 vector_expr_element_t<Txy>,
                 expr_value_t<Tz>,
                 expr_value_t<Tw>>
[[nodiscard]] inline auto make_vector4(Txy &&xy, Tz &&z, Tw &&w) noexcept {
    using V = Vector<expr_value_t<Tz>, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(xy), LUISA_EXPR(z), LUISA_EXPR(w)}));
}

/// Make vector4 (x, y, z, w) from x, (y, z) and w
template<typename Tx, typename Tyz, typename Tw>
    requires any_dsl_v<Tx, Tyz, Tw> &&
             is_scalar_expr_v<Tx> &&
             is_vector2_expr_v<Tyz> &&
             is_scalar_expr_v<Tw> &&
             concepts::same<
                 expr_value_t<Tx>,
                 vector_expr_element_t<Tyz>,
                 expr_value_t<Tw>>
[[nodiscard]] inline auto make_vector4(Tx &&x, Tyz &&yz, Tw &&w) noexcept {
    using V = Vector<expr_value_t<Tx>, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(x), LUISA_EXPR(yz), LUISA_EXPR(w)}));
}

/// Make vector4 (x, y, z, w) from x, y and (z, w)
template<typename Tx, typename Ty, typename Tzw>
    requires any_dsl_v<Tx, Ty, Tzw> &&
             is_scalar_expr_v<Tx> &&
             is_scalar_expr_v<Ty> &&
             is_vector2_expr_v<Tzw> &&
             concepts::same<
                 expr_value_t<Tx>,
                 expr_value_t<Ty>,
                 vector_expr_element_t<Tzw>>
[[nodiscard]] inline auto make_vector4(Tx &&x, Ty &&y, Tzw &&zw) noexcept {
    using V = Vector<expr_value_t<Tx>, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(x), LUISA_EXPR(y), LUISA_EXPR(zw)}));
}

/// Make vector4 (x, y, z, w) from (x, y) and (z, w)
template<typename Txy, typename Tzw>
    requires any_dsl_v<Txy, Tzw> &&
             is_vector2_expr_v<Txy> &&
             is_vector2_expr_v<Tzw> &&
             std::same_as<
                 vector_expr_element_t<Txy>,
                 vector_expr_element_t<Tzw>>
[[nodiscard]] inline auto make_vector4(Txy &&xy, Tzw &&zw) noexcept {
    using V = Vector<vector_expr_element_t<Txy>, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(xy), LUISA_EXPR(zw)}));
}

/// Make vector4 (x, y, z, w) from (x, y, z) and w
template<typename Txyz, typename Tw>
    requires any_dsl_v<Txyz, Tw> &&
             is_vector3_expr_v<Txyz> &&
             is_scalar_expr_v<Tw> &&
             std::same_as<
                 vector_expr_element_t<Txyz>,
                 expr_value_t<Tw>>
[[nodiscard]] inline auto make_vector4(Txyz &&xyz, Tw &&w) noexcept {
    using V = Vector<expr_value_t<Tw>, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(xyz), LUISA_EXPR(w)}));
}

/// Make vector4 (x, y, z, w) from x and (y, z, w)
template<typename Tx, typename Tyzw>
    requires any_dsl_v<Tx, Tyzw> &&
             is_scalar_expr_v<Tx> &&
             is_vector3_expr_v<Tyzw> &&
             std::same_as<
                 expr_value_t<Tx>,
                 vector_expr_element_t<Tyzw>>
[[nodiscard]] inline auto make_vector4(Tx &&x, Tyzw &&yzw) noexcept {
    using V = Vector<expr_value_t<Tx>, 4>;
    return def<V>(
        FunctionBuilder::current()->call(
            Type::of<V>(), make_vector_tag<V>(),
            {LUISA_EXPR(x), LUISA_EXPR(yzw)}));
}

template<typename T, size_t N>
struct vectorized {
    using type = Vector<T, N>;
};

template<typename T>
struct vectorized<T, 1u> {
    using type = T;
};

template<typename T, size_t N>
using vectorized_t = typename vectorized<T, N>::type;

/// Make vectorN of scalar x
template<size_t N, typename T>
    requires is_scalar_expr_v<T>
[[nodiscard]] inline auto vectorize(T &&x) noexcept {
    if constexpr (N == 1u) {
        return Expr{std::forward<T>(x)};
    } else if constexpr (N == 2u) {
        return make_vector2(Expr{std::forward<T>(x)});
    } else if constexpr (N == 3u) {
        return make_vector3(Expr{std::forward<T>(x)});
    } else if constexpr (N == 4u) {
        return make_vector4(Expr{std::forward<T>(x)});
    } else {
        static_assert(always_false_v<T>);
    }
}

/// Make vectorN of vectorN x
template<size_t N, typename T>
    requires is_vector_expr_v<T>
[[nodiscard]] inline auto vectorize(T &&x) noexcept {
    static_assert(vector_expr_dimension_v<T> == N);
    return Expr{std::forward<T>(x)};
}

template<typename... T>
struct vectorized_dimension {
    static constexpr size_t value = 0u;
};

template<typename T>
struct vectorized_dimension<T> {
    static constexpr auto value = vector_expr_dimension_v<T>;
};

template<typename First, typename... Other>
struct vectorized_dimension<First, Other...> {
    static constexpr auto value = std::max(
        vector_expr_dimension_v<First>,
        vectorized_dimension<Other...>::value);
};

template<typename... T>
constexpr auto vectorized_dimension_v = vectorized_dimension<T...>::value;

template<size_t max, typename T>
using is_dimension_compatible = std::disjunction<
    std::bool_constant<vector_expr_dimension_v<T> == max>,
    std::bool_constant<vector_expr_dimension_v<T> == 1u>>;

template<typename... T>
concept vector_expr_compatible = std::conjunction<
    is_dimension_compatible<
        vectorized_dimension_v<T...>, T>...>::value;

/// Vectorized call
template<typename Scalar, typename... T>
    requires vector_expr_compatible<T...>
[[nodiscard]] inline auto make_vector_call(CallOp op, T &&...x) noexcept {
    constexpr auto N = vectorized_dimension_v<T...>;
    using V = vectorized_t<Scalar, N>;
    return def<V>(
        detail::FunctionBuilder::current()->call(
            Type::of<V>(), op,
            {vectorize<N>(std::forward<T>(x)).expression()...}));
}

}// namespace detail

inline namespace dsl {// to avoid conflicts

using namespace luisa;

using luisa::make_bool2;
using luisa::make_bool3;
using luisa::make_bool4;
using luisa::make_float2;
using luisa::make_float2x2;
using luisa::make_half2x2;
using luisa::make_double2x2;
using luisa::make_float3;
using luisa::make_double3x3;
using luisa::make_half3x3;
using luisa::make_float4;
using luisa::make_float4x4;
using luisa::make_double4x4;
using luisa::make_half4x4;
using luisa::make_half2;
using luisa::make_half3;
using luisa::make_half4;
using luisa::make_bfloat162;
using luisa::make_bfloat163;
using luisa::make_bfloat164;
using luisa::make_double2;
using luisa::make_double3;
using luisa::make_double4;
using luisa::make_int2;
using luisa::make_int3;
using luisa::make_int4;
using luisa::make_short2;
using luisa::make_short3;
using luisa::make_short4;
using luisa::make_slong2;
using luisa::make_slong3;
using luisa::make_slong4;
using luisa::make_uint2;
using luisa::make_uint3;
using luisa::make_uint4;
using luisa::make_ulong2;
using luisa::make_ulong3;
using luisa::make_ulong4;
using luisa::make_ushort2;
using luisa::make_ushort3;
using luisa::make_ushort4;

#define LUISA_MAKE_VECTOR(type)                                  \
    template<typename S>                                         \
        requires is_dsl_v<S> && is_same_expr_v<S, type>          \
    [[nodiscard]] inline auto make_##type##2(S && s) noexcept {  \
        return detail::make_vector2(std::forward<S>(s));         \
    }                                                            \
    template<typename X, typename Y>                             \
        requires any_dsl_v<X, Y> &&                              \
                 is_same_expr_v<X, type> &&                      \
                 is_same_expr_v<Y, type>                         \
    [[nodiscard]] inline auto make_##type##2(                    \
        X && x, Y && y) noexcept {                               \
        return detail::make_vector2(                             \
            std::forward<X>(x),                                  \
            std::forward<Y>(y));                                 \
    }                                                            \
    template<typename V>                                         \
        requires is_dsl_v<V> && is_same_expr_v<V, type##3>       \
    [[nodiscard]] inline auto make_##type##2(V && v) noexcept {  \
        return detail::make_vector2<type>(std::forward<V>(v));   \
    }                                                            \
    template<typename V>                                         \
        requires is_dsl_v<V> && is_same_expr_v<V, type##4>       \
    [[nodiscard]] inline auto make_##type##2(V && v) noexcept {  \
        return detail::make_vector2<type>(std::forward<V>(v));   \
    }                                                            \
    template<typename Tv>                                        \
        requires is_dsl_v<Tv> && is_vector2_expr_v<Tv>           \
    [[nodiscard]] inline auto make_##type##2(Tv && v) noexcept { \
        return detail::make_vector2<type>(std::forward<Tv>(v));  \
    }                                                            \
                                                                 \
    template<typename X, typename Y, typename Z>                 \
        requires any_dsl_v<X, Y, Z> &&                           \
                 is_same_expr_v<X, type> &&                      \
                 is_same_expr_v<Y, type> &&                      \
                 is_same_expr_v<Z, type>                         \
    [[nodiscard]] inline auto make_##type##3(                    \
        X && x, Y && y, Z && z) noexcept {                       \
        return detail::make_vector3(                             \
            std::forward<X>(x),                                  \
            std::forward<Y>(y),                                  \
            std::forward<Z>(z));                                 \
    }                                                            \
    template<typename S>                                         \
        requires is_dsl_v<S> && is_same_expr_v<S, type>          \
    [[nodiscard]] inline auto make_##type##3(S && s) noexcept {  \
        return detail::make_vector3(std::forward<S>(s));         \
    }                                                            \
    template<typename V, typename Z>                             \
        requires any_dsl_v<V, Z> &&                              \
                 is_same_expr_v<V, type##2> &&                   \
                 is_same_expr_v<Z, type>                         \
    [[nodiscard]] inline auto make_##type##3(                    \
        V && v, Z && z) noexcept {                               \
        return detail::make_vector3(                             \
            std::forward<V>(v),                                  \
            std::forward<Z>(z));                                 \
    }                                                            \
    template<typename X, typename V>                             \
        requires any_dsl_v<X, V> &&                              \
                 is_same_expr_v<X, type> &&                      \
                 is_same_expr_v<V, type##2>                      \
    [[nodiscard]] inline auto make_##type##3(                    \
        X && x, V && v) noexcept {                               \
        return detail::make_vector3(                             \
            std::forward<X>(x),                                  \
            std::forward<V>(v));                                 \
    }                                                            \
    template<typename V>                                         \
        requires is_dsl_v<V> && is_same_expr_v<V, type##4>       \
    [[nodiscard]] inline auto make_##type##3(V && v) noexcept {  \
        return detail::make_vector3<type>(std::forward<V>(v));   \
    }                                                            \
    template<typename Tv>                                        \
        requires is_dsl_v<Tv> && is_vector3_expr_v<Tv>           \
    [[nodiscard]] inline auto make_##type##3(Tv && v) noexcept { \
        return detail::make_vector3<type>(std::forward<Tv>(v));  \
    }                                                            \
                                                                 \
    template<typename S>                                         \
        requires is_dsl_v<S> && is_same_expr_v<S, type>          \
    [[nodiscard]] inline auto make_##type##4(S && s) noexcept {  \
        return detail::make_vector4(std::forward<S>(s));         \
    }                                                            \
    template<typename X, typename Y, typename Z, typename W>     \
        requires any_dsl_v<X, Y, Z, W> &&                        \
                 is_same_expr_v<X, type> &&                      \
                 is_same_expr_v<Y, type> &&                      \
                 is_same_expr_v<Z, type> &&                      \
                 is_same_expr_v<W, type>                         \
    [[nodiscard]] inline auto make_##type##4(                    \
        X && x, Y && y, Z && z, W && w) noexcept {               \
        return detail::make_vector4(                             \
            std::forward<X>(x),                                  \
            std::forward<Y>(y),                                  \
            std::forward<Z>(z),                                  \
            std::forward<W>(w));                                 \
    }                                                            \
    template<typename V, typename Z, typename W>                 \
        requires any_dsl_v<V, Z, W> &&                           \
                 is_same_expr_v<V, type##2> &&                   \
                 is_same_expr_v<Z, type> &&                      \
                 is_same_expr_v<W, type>                         \
    [[nodiscard]] inline auto make_##type##4(                    \
        V && v, Z && z, W && w) noexcept {                       \
        return detail::make_vector4(                             \
            std::forward<V>(v),                                  \
            std::forward<Z>(z),                                  \
            std::forward<W>(w));                                 \
    }                                                            \
    template<typename X, typename YZ, typename W>                \
        requires any_dsl_v<X, YZ, W> &&                          \
                 is_same_expr_v<X, type> &&                      \
                 is_same_expr_v<YZ, type##2> &&                  \
                 is_same_expr_v<W, type>                         \
    [[nodiscard]] inline auto make_##type##4(                    \
        X && x, YZ && yz, W && w) noexcept {                     \
        return detail::make_vector4(                             \
            std::forward<X>(x),                                  \
            std::forward<YZ>(yz),                                \
            std::forward<W>(w));                                 \
    }                                                            \
    template<typename X, typename Y, typename ZW>                \
        requires any_dsl_v<X, Y, ZW> &&                          \
                 is_same_expr_v<X, type> &&                      \
                 is_same_expr_v<Y, type> &&                      \
                 is_same_expr_v<ZW, type##2>                     \
    [[nodiscard]] inline auto make_##type##4(                    \
        X && x, Y && y, ZW && zw) noexcept {                     \
        return detail::make_vector4(                             \
            std::forward<X>(x),                                  \
            std::forward<Y>(y),                                  \
            std::forward<ZW>(zw));                               \
    }                                                            \
    template<typename XY, typename ZW>                           \
        requires any_dsl_v<XY, ZW> &&                            \
                 is_same_expr_v<XY, type##2> &&                  \
                 is_same_expr_v<ZW, type##2>                     \
    [[nodiscard]] inline auto make_##type##4(                    \
        XY && xy, ZW && zw) noexcept {                           \
        return detail::make_vector4(                             \
            std::forward<XY>(xy),                                \
            std::forward<ZW>(zw));                               \
    }                                                            \
    template<typename XYZ, typename W>                           \
        requires any_dsl_v<XYZ, W> &&                            \
                 is_same_expr_v<XYZ, type##3> &&                 \
                 is_same_expr_v<W, type>                         \
    [[nodiscard]] inline auto make_##type##4(                    \
        XYZ && xyz, W && w) noexcept {                           \
        return detail::make_vector4(                             \
            std::forward<XYZ>(xyz),                              \
            std::forward<W>(w));                                 \
    }                                                            \
    template<typename X, typename YZW>                           \
        requires any_dsl_v<X, YZW> &&                            \
                 is_same_expr_v<X, type> &&                      \
                 is_same_expr_v<YZW, type##3>                    \
    [[nodiscard]] inline auto make_##type##4(                    \
        X && x, YZW && yzw) noexcept {                           \
        return detail::make_vector4(                             \
            std::forward<X>(x),                                  \
            std::forward<YZW>(yzw));                             \
    }                                                            \
    template<typename Tv>                                        \
        requires is_dsl_v<Tv> && is_vector4_expr_v<Tv>           \
    [[nodiscard]] inline auto make_##type##4(Tv && v) noexcept { \
        return detail::make_vector4<type>(std::forward<Tv>(v));  \
    }

LUISA_MAKE_VECTOR(bool)
LUISA_MAKE_VECTOR(int)
LUISA_MAKE_VECTOR(uint)
LUISA_MAKE_VECTOR(float)
LUISA_MAKE_VECTOR(double)
LUISA_MAKE_VECTOR(short)
LUISA_MAKE_VECTOR(ushort)
LUISA_MAKE_VECTOR(slong)
LUISA_MAKE_VECTOR(ulong)
LUISA_MAKE_VECTOR(half)
LUISA_MAKE_VECTOR(bfloat16)

#undef LUISA_MAKE_VECTOR

// make float2x2

/// Make float2x2 from 2 column vector float2
template<typename C0, typename C1>
    requires any_dsl_v<C0, C1> &&
             is_same_expr_v<C0, float2> &&
             is_same_expr_v<C1, float2>
[[nodiscard]] inline auto make_float2x2(
    C0 &&c0, C1 &&c1) noexcept {
    return def<float2x2>(
        detail::FunctionBuilder::current()->call(
            Type::of<float2x2>(), CallOp::MAKE_FLOAT2X2,
            {LUISA_EXPR(c0), LUISA_EXPR(c1)}));
}

/// Make float2x2 [ [M00, M10], [M01, M11] ]
template<typename M00, typename M01, typename M10, typename M11>
    requires any_dsl_v<M00, M01, M10, M11> &&
             is_floating_point_expr_v<M00> &&
             is_floating_point_expr_v<M01> &&
             is_floating_point_expr_v<M10> &&
             is_floating_point_expr_v<M11>
[[nodiscard]] inline auto make_float2x2(
    M00 &&m00, M01 &&m01,
    M10 &&m10, M11 &&m11) noexcept {
    return make_float2x2(
        make_float2(m00, m01),
        make_float2(m10, m11));
}

/// Make float2x2 from matrix.
/// Submatrix will be taken if matrix is larger than 2x2.
template<typename M>
    requires is_dsl_v<M> && is_matrix_expr_v<M>
[[nodiscard]] inline auto make_float2x2(M &&m) noexcept {
    return make_float2x2(
        make_float2(m[0]),
        make_float2(m[1]));
}

/// Make float3x3 from 3 column vector float3
template<typename C0, typename C1, typename C2>
    requires any_dsl_v<C0, C1, C2> &&
             is_same_expr_v<C0, float3> &&
             is_same_expr_v<C1, float3> &&
             is_same_expr_v<C2, float3>
[[nodiscard]] inline auto make_float3x3(C0 &&c0, C1 &&c1, C2 &&c2) noexcept {
    return def<float3x3>(
        detail::FunctionBuilder::current()->call(
            Type::of<float3x3>(), CallOp::MAKE_FLOAT3X3,
            {LUISA_EXPR(c0), LUISA_EXPR(c1), LUISA_EXPR(c2)}));
}

/// Make float3x3 [ [M00, M10, M20], [M01, M11, M21], [M02, M12, M22] ]
template<typename M00, typename M01, typename M02,
         typename M10, typename M11, typename M12,
         typename M20, typename M21, typename M22>
    requires any_dsl_v<M00, M01, M02, M10, M11, M12, M20, M21, M22> &&
             is_same_expr_v<M00, float> && is_same_expr_v<M01, float> && is_same_expr_v<M02, float> &&
             is_same_expr_v<M10, float> && is_same_expr_v<M11, float> && is_same_expr_v<M12, float> &&
             is_same_expr_v<M20, float> && is_same_expr_v<M21, float> && is_same_expr_v<M22, float>
[[nodiscard]] inline auto make_float3x3(
    M00 &&m00, M01 &&m01, M02 &&m02,
    M10 &&m10, M11 &&m11, M12 &&m12,
    M20 &&m20, M21 &&m21, M22 &&m22) noexcept {
    return make_float3x3(
        make_float3(m00, m01, m02),
        make_float3(m10, m11, m12),
        make_float3(m20, m21, m22));
}

/// Make float3x3 from float2x2 [ [M, 0], [0, 1] ]
template<typename M>
    requires is_dsl_v<M> && is_matrix2_expr_v<M>
[[nodiscard]] inline auto make_float3x3(M &&m) noexcept {
    return make_float3x3(
        make_float3(m[0], 0.f),
        make_float3(m[1], 0.f),
        luisa::make_float3(0.f, 0.f, 1.f));
}

/// Make float3x3 from float3x3/float4x4
/// Submatrix will be taken if matrix is larger than 3x3.
template<typename M>
    requires is_dsl_v<M> && std::disjunction_v<is_matrix3_expr<M>, is_matrix4_expr<M>>
[[nodiscard]] inline auto make_float3x3(M &&m) noexcept {
    return make_float3x3(
        make_float3(m[0]),
        make_float3(m[1]),
        make_float3(m[2]));
}

/// Make float4x4 from 4 column vector float4
template<typename C0, typename C1, typename C2, typename C3>
    requires any_dsl_v<C0, C1, C2, C3> &&
             is_same_expr_v<C0, float4> &&
             is_same_expr_v<C1, float4> &&
             is_same_expr_v<C2, float4> &&
             is_same_expr_v<C3, float4>
[[nodiscard]] inline auto make_float4x4(
    C0 &&c0, C1 &&c1, C2 &&c2, C3 &&c3) noexcept {
    return def<float4x4>(
        detail::FunctionBuilder::current()->call(
            Type::of<float4x4>(), CallOp::MAKE_FLOAT4X4,
            {LUISA_EXPR(c0), LUISA_EXPR(c1), LUISA_EXPR(c2), LUISA_EXPR(c3)}));
}

/// Make float4x4 [ [M00, M10, M20, M30], [M01, M11, M21, M31], [M02, M12, M22, M32], [M03, M13, M23, M33] ]
template<
    typename M00, typename M01, typename M02, typename M03,
    typename M10, typename M11, typename M12, typename M13,
    typename M20, typename M21, typename M22, typename M23,
    typename M30, typename M31, typename M32, typename M33>
    requires any_dsl_v<
                 M00, M01, M02, M03,
                 M10, M11, M12, M13,
                 M20, M21, M22, M23,
                 M30, M31, M32, M33> &&
             is_same_expr_v<M00, float> && is_same_expr_v<M01, float> && is_same_expr_v<M02, float> && is_same_expr_v<M03, float> &&
             is_same_expr_v<M10, float> && is_same_expr_v<M11, float> && is_same_expr_v<M12, float> && is_same_expr_v<M13, float> &&
             is_same_expr_v<M20, float> && is_same_expr_v<M21, float> && is_same_expr_v<M22, float> && is_same_expr_v<M23, float> &&
             is_same_expr_v<M30, float> && is_same_expr_v<M31, float> && is_same_expr_v<M32, float> && is_same_expr_v<M33, float>
[[nodiscard]] inline auto make_float4x4(
    M00 &&m00, M01 &&m01, M02 &&m02, M03 &&m03,
    M10 &&m10, M11 &&m11, M12 &&m12, M13 &&m13,
    M20 &&m20, M21 &&m21, M22 &&m22, M23 &&m23,
    M30 &&m30, M31 &&m31, M32 &&m32, M33 &&m33) noexcept {
    return make_float4x4(
        make_float4(m00, m01, m02, m03),
        make_float4(m10, m11, m12, m13),
        make_float4(m20, m21, m22, m23),
        make_float4(m30, m31, m32, m33));
}

/// Make float4x4 from float2x2 [ [M, 0], [0, I] ]
template<typename M>
    requires is_dsl_v<M> && is_matrix2_expr_v<M>
[[nodiscard]] inline auto make_float4x4(M &&m) noexcept {
    return make_float4x4(
        make_float4(m[0], 0.f, 0.f),
        make_float4(m[1], 0.f, 0.f),
        luisa::make_float4(0.f, 0.f, 1.f, 0.f),
        luisa::make_float4(0.f, 0.f, 0.f, 1.f));
}

/// Make float4x4 from float3x3 [ [M, 0], [0, 1] ]
template<typename M>
    requires is_dsl_v<M> && is_matrix3_expr_v<M>
[[nodiscard]] inline auto make_float4x4(M &&m) noexcept {
    return make_float4x4(
        make_float4(m[0], 0.f),
        make_float4(m[1], 0.f),
        make_float4(m[2], 0.f),
        luisa::make_float4(0.f, 0.f, 0.f, 1.f));
}

/// Make float4x4 from float4x4
template<typename M>
    requires is_dsl_v<M> && is_matrix4_expr_v<M>
[[nodiscard]] inline auto make_float4x4(M &&m) noexcept {
    return def(std::forward<M>(m));
}

/// Call function all on bool vector.
/// Test if all bools are true.
template<typename Tx>
    requires is_dsl_v<Tx> && is_boolean_vector_expr_v<Tx>
[[nodiscard]] inline auto all(Tx &&x) noexcept {
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::ALL,
            {LUISA_EXPR(x)}));
}

/// Call function any on bool vector.
/// Test if any bool is true
template<typename Tx>
    requires is_dsl_v<Tx> && is_boolean_vector_expr_v<Tx>
[[nodiscard]] inline auto any(Tx &&x) noexcept {
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::ANY,
            {LUISA_EXPR(x)}));
}

/// Call function none on bool vector.
/// Test if none bool is true
template<typename Tx>
    requires is_dsl_v<Tx> && is_boolean_vector_expr_v<Tx>
[[nodiscard]] inline auto none(Tx &&x) noexcept {
    return !any(std::forward<Tx>(x));
}

/// Select function. p ? t : f.
/// Tf: scalar or vector, Tt: scalar or vector, Tp: bool scalar or vector, vectorize
template<typename Tf, typename Tt, typename Tp>
    requires any_dsl_v<Tf, Tt, Tp> &&
             is_boolean_or_vector_expr_v<Tp> &&
             std::disjunction_v<is_scalar_expr<Tf>, is_vector_expr<Tf>> &&
             std::disjunction_v<is_scalar_expr<Tt>, is_vector_expr<Tt>> &&
             is_vector_expr_same_element_v<Tf, Tt>
[[nodiscard]] inline auto select(Tf &&f, Tt &&t, Tp &&p) noexcept {
    return detail::make_vector_call<vector_expr_element_t<Tf>>(
        CallOp::SELECT,
        std::forward<Tf>(f),
        std::forward<Tt>(t),
        std::forward<Tp>(p));
}

/// Select function. p ? t : f.
/// Tf == Tt: non-scalar and non-vector, Tp: bool scalar, no vectorization
template<typename Tf, typename Tt, typename Tp>
    requires any_dsl_v<Tf, Tt, Tp> &&
             is_boolean_expr_v<Tp> &&
             is_same_expr_v<Tf, Tt> &&
             std::negation_v<
                 std::disjunction<
                     is_scalar_expr<Tf>,
                     is_vector_expr<Tf>>>
[[nodiscard]] inline auto select(Tf &&f, Tt &&t, Tp &&p) noexcept {
    using T = expr_value_t<Tf>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::SELECT,
            {LUISA_EXPR(f), LUISA_EXPR(t), LUISA_EXPR(p)}));
}

/// If-then-else. If p then t else f.
template<typename Tp, typename Tt, typename Tf>
    requires any_dsl_v<Tp, Tt, Tf> &&
             is_boolean_or_vector_expr_v<Tp> &&
             std::disjunction_v<is_dsl<Tt>, is_basic<Tt>> &&
             std::disjunction_v<is_dsl<Tf>, is_basic<Tf>>
[[nodiscard]] inline auto ite(Tp &&p, Tt &&t, Tf &&f) noexcept {
    return select(std::forward<Tf>(f),
                  std::forward<Tt>(t),
                  std::forward<Tp>(p));
}

/// Clamp v in lower bound l and upper bound u
template<typename Tv, typename Tl, typename Tu>
    requires any_dsl_v<Tv, Tl, Tu> && is_vector_expr_same_element_v<Tv, Tl, Tu>
[[nodiscard]] inline auto clamp(Tv &&v, Tl &&l, Tu &&u) noexcept {
    return detail::make_vector_call<vector_expr_element_t<Tv>>(
        CallOp::CLAMP,
        std::forward<Tv>(v),
        std::forward<Tl>(l),
        std::forward<Tu>(u));
}

/// Lerp in [a, b] with param t
template<typename Ta, typename Tb, typename Tt>
    requires any_dsl_v<Ta, Tb, Tt> && is_floating_point_or_vector_expr_v<Ta> && is_vector_expr_same_element_v<Ta, Tb, Tt>
[[nodiscard]] inline auto lerp(Ta &&a, Tb &&b, Tt &&t) noexcept {
    return detail::make_vector_call<vector_expr_element_t<Ta>>(
        CallOp::LERP,
        std::forward<Ta>(a),
        std::forward<Tb>(b),
        std::forward<Tt>(t));
}

/// Fma. Calcs x * y + z
template<typename X, typename Y, typename Z>
    requires any_dsl_v<X, Y, Z> && is_floating_point_or_vector_expr_v<X> && is_floating_point_or_vector_expr_v<Y> && is_floating_point_or_vector_expr_v<Z>
[[nodiscard]] inline auto fma(X &&x, Y &&y, Z &&z) noexcept {
    return detail::make_vector_call<vector_expr_element_t<X>>(
        CallOp::FMA,
        std::forward<X>(x),
        std::forward<Y>(y),
        std::forward<Z>(z));
}

/// Mixed-precision dot product with accumulation: a.x * b.x + a.y * b.y + acc.
/// The only supported shape is (half2, half2, float) -> float, the HLSL
/// `dot2add` intrinsic. On a Vulkan device that negotiated
/// VK_VALVE_shader_mixed_float_dot_product the fused VALVE form
/// (OpFDot2MixAcc32VALVE) rounds exactly once; without the extension the
/// fallback follows DXC's semantics: the two products are rounded to half,
/// then widened and accumulated in FP32 (several roundings).
template<typename A, typename B, typename Acc>
    requires any_dsl_v<A, B, Acc> &&
             is_same_expr_v<A, half2> && is_same_expr_v<B, half2> &&
             is_same_expr_v<Acc, float>
[[nodiscard]] inline Float dot2add(A &&a, B &&b, Acc &&acc) noexcept {
    return def<float>(detail::FunctionBuilder::current()->call(
        Type::of<float>(), CallOp::DOT2ADD,
        {LUISA_EXPR(a), LUISA_EXPR(b), LUISA_EXPR(acc)}));
}

/// Integer dot product of four packed 8-bit lanes with a 32-bit accumulator:
/// acc + a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3], evaluated
/// exactly and wrapped in 32 bits. `a` and `b` each carry four signed int8
/// lanes packed little-endian in one uint32 word (the DP4A layout).
/// Vulkan lowers this to OpSDot with PackedVectorFormat4x8Bit when the device
/// enabled VK_KHR_shader_integer_dot_product, CUDA to __dp4a, HLSL to
/// dot4add_i8packed, and every other target to an exact bitfield-extract
/// multiply-accumulate, so the 32-bit result is bit-identical everywhere.
template<typename A, typename B, typename Acc>
    requires any_dsl_v<A, B, Acc> &&
             is_same_expr_v<A, uint> && is_same_expr_v<B, uint> &&
             is_same_expr_v<Acc, int>
[[nodiscard]] inline Int dot4x8(A &&a, B &&b, Acc &&acc) noexcept {
    return def<int>(detail::FunctionBuilder::current()->call(
        Type::of<int>(), CallOp::DOT4X8,
        {LUISA_EXPR(a), LUISA_EXPR(b), LUISA_EXPR(acc)}));
}

/// Unsigned integer dot product of four packed uint8 lanes with a uint32
/// accumulator: acc + sum_i a[i] * b[i], wrapped in 32 bits.
template<typename A, typename B, typename Acc>
    requires any_dsl_v<A, B, Acc> &&
             is_same_expr_v<A, uint> && is_same_expr_v<B, uint> &&
             is_same_expr_v<Acc, uint>
[[nodiscard]] inline UInt dot4x8_u(A &&a, B &&b, Acc &&acc) noexcept {
    return def<uint>(detail::FunctionBuilder::current()->call(
        Type::of<uint>(), CallOp::DOT4X8_U,
        {LUISA_EXPR(a), LUISA_EXPR(b), LUISA_EXPR(acc)}));
}

/// Mixed-sign integer dot product: four int8 lanes of `a` times four uint8
/// lanes of `b`, accumulated into a signed 32-bit accumulator and wrapped in
/// 32 bits.
template<typename A, typename B, typename Acc>
    requires any_dsl_v<A, B, Acc> &&
             is_same_expr_v<A, uint> && is_same_expr_v<B, uint> &&
             is_same_expr_v<Acc, int>
[[nodiscard]] inline Int dot4x8_su(A &&a, B &&b, Acc &&acc) noexcept {
    return def<int>(detail::FunctionBuilder::current()->call(
        Type::of<int>(), CallOp::DOT4X8_SU,
        {LUISA_EXPR(a), LUISA_EXPR(b), LUISA_EXPR(acc)}));
}

/// Saturate. Equals to clamp(v, 0, 1)
template<typename Tv>
    requires is_dsl_v<Tv> && is_floating_point_or_vector_expr_v<Tv>
[[nodiscard]] inline auto saturate(Tv &&v) noexcept {
    return detail::make_vector_call<vector_expr_element_t<Tv>>(
        CallOp::SATURATE, std::forward<Tv>(v));
}

/// Step. x < step ? 0 : 1
template<typename E, typename X>
    requires any_dsl_v<E, X> && is_floating_point_or_vector_expr_v<E> && is_floating_point_or_vector_expr_v<X>
[[nodiscard]] inline auto step(E &&edge, X &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<E>>(
        CallOp::STEP,
        std::forward<E>(edge),
        std::forward<X>(x));
}

/// Smooth step.
/// Reference https://en.wikipedia.org/wiki/Smoothstep
template<typename L, typename R, typename T>
    requires any_dsl_v<L, R, T> && is_floating_point_or_vector_expr_v<L> && is_floating_point_or_vector_expr_v<R> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto smoothstep(L &&left, R &&right, T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<L>>(
        CallOp::SMOOTHSTEP,
        std::forward<L>(left),
        std::forward<R>(right),
        std::forward<T>(x));
}

/// Abs of float or vector.
template<typename Tx>
    requires is_dsl_v<Tx> && is_floating_point_or_vector_expr_v<Tx>
[[nodiscard]] inline auto abs(Tx &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<Tx>>(
        CallOp::ABS, std::forward<Tx>(x));
}

/// Abs of int or vector.
template<typename Tx>
    requires is_dsl_v<Tx> && is_signed_integral_or_vector_expr_v<Tx>
[[nodiscard]] inline auto abs(Tx &&x) noexcept {
    return detail::make_vector_call<int>(
        CallOp::ABS, std::forward<Tx>(x));
}

/// Mod. x - y * floor(x/y)
template<typename X, typename Y>
    requires any_dsl_v<X, Y> && is_floating_point_or_vector_expr_v<X> && is_floating_point_or_vector_expr_v<Y>
[[nodiscard]] inline auto mod(X &&x_in, Y &&y_in) noexcept {
    auto x = def(std::forward<X>(x_in));
    auto y = def(std::forward<Y>(y_in));
    return x - y * floor(x / y);
}

/// Floating-point remainder with the sign of x, equivalent to std::fmod.
///
/// This must remain a primitive remainder operation in the recorded AST.
/// Expanding it to x - y * trunc(x / y) is only equivalent over the reals:
/// forming a large floating-point quotient can discard every bit needed to
/// recover the remainder.
template<typename X, typename Y>
    requires any_dsl_v<X, Y> && is_floating_point_or_vector_expr_v<X> && is_floating_point_or_vector_expr_v<Y>
[[nodiscard]] inline auto fmod(X &&x_in, Y &&y_in) noexcept {
    using Lhs = expr_value_t<X>;
    using Rhs = expr_value_t<Y>;
    auto [ret, lhs_cast, rhs_cast] =
        detail::dsl_binary_op_return_type_helper<
            BinaryOp::DIV, Lhs, Rhs>();
    using Ret = decltype(ret);
    using LhsCast = decltype(lhs_cast);
    using RhsCast = decltype(rhs_cast);
    auto lhs_expr = detail::extract_expression(
        std::forward<X>(x_in));
    auto rhs_expr = detail::extract_expression(
        std::forward<Y>(y_in));
    auto fb = detail::FunctionBuilder::current();
    if constexpr (!std::is_same_v<LhsCast, Lhs>) {
        lhs_expr = fb->cast(
            Type::of<LhsCast>(), CastOp::STATIC, lhs_expr);
    }
    if constexpr (!std::is_same_v<RhsCast, Rhs>) {
        rhs_expr = fb->cast(
            Type::of<RhsCast>(), CastOp::STATIC, rhs_expr);
    }
    return def<Ret>(fb->binary(
        Type::of<Ret>(), BinaryOp::MOD, lhs_expr, rhs_expr));
}

/// Min.
template<typename X, typename Y>
    requires any_dsl_v<X, Y> && is_vector_expr_same_element_v<X, Y>
[[nodiscard]] inline auto min(X &&x, Y &&y) noexcept {
    return detail::make_vector_call<vector_expr_element_t<X>>(
        CallOp::MIN,
        std::forward<X>(x),
        std::forward<Y>(y));
}

/// Max.
template<typename X, typename Y>
    requires any_dsl_v<X, Y> && is_vector_expr_same_element_v<X, Y>
[[nodiscard]] inline auto max(X &&x, Y &&y) noexcept {
    return detail::make_vector_call<vector_expr_element_t<X>>(
        CallOp::MAX,
        std::forward<X>(x),
        std::forward<Y>(y));
}

/// Reduce sum.
template<typename T>
    requires is_dsl_v<T> && is_vector_expr_v<T>
[[nodiscard]] inline auto reduce_sum(T &&x) noexcept {
    using E = vector_expr_element_t<T>;
    return def<E>(detail::FunctionBuilder::current()->call(
        Type::of<E>(), CallOp::REDUCE_SUM, {LUISA_EXPR(x)}));
}

/// Reduce product.
template<typename T>
    requires is_dsl_v<T> && is_vector_expr_v<T>
[[nodiscard]] inline auto reduce_prod(T &&x) noexcept {
    using E = vector_expr_element_t<T>;
    return def<E>(detail::FunctionBuilder::current()->call(
        Type::of<E>(), CallOp::REDUCE_PRODUCT, {LUISA_EXPR(x)}));
}

/// Reduce min.
template<typename T>
    requires is_dsl_v<T> && is_vector_expr_v<T>
[[nodiscard]] inline auto reduce_min(T &&x) noexcept {
    using E = vector_expr_element_t<T>;
    return def<E>(detail::FunctionBuilder::current()->call(
        Type::of<E>(), CallOp::REDUCE_MIN, {LUISA_EXPR(x)}));
}

/// Reduce max.
template<typename T>
    requires is_dsl_v<T> && is_vector_expr_v<T>
[[nodiscard]] inline auto reduce_max(T &&x) noexcept {
    using E = vector_expr_element_t<T>;
    return def<E>(detail::FunctionBuilder::current()->call(
        Type::of<E>(), CallOp::REDUCE_MAX, {LUISA_EXPR(x)}));
}

/// Clz. Count leading zeros.
template<typename X>
    requires is_dsl_v<X> && is_unsigned_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto clz(X &&x) noexcept {
    return detail::make_vector_call<uint>(
        CallOp::CLZ, std::forward<X>(x));
}

/// Ctz. Coount trailing zeros
template<typename X>
    requires is_dsl_v<X> && is_unsigned_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto ctz(X &&x) noexcept {
    return detail::make_vector_call<uint>(
        CallOp::CTZ, std::forward<X>(x));
}

/// Popcount. Count number of 1 bits in x's binary representation
template<typename X>
    requires is_dsl_v<X> && is_unsigned_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto popcount(X &&x) noexcept {
    return detail::make_vector_call<uint>(
        CallOp::POPCOUNT, std::forward<X>(x));
}

/// Reverse. Reverse bits in x
template<typename X>
    requires is_dsl_v<X> && is_unsigned_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto reverse(X &&x) noexcept {
    return detail::make_vector_call<uint>(
        CallOp::REVERSE, std::forward<X>(x));
}

/// Is x infinity.
template<typename X>
    requires is_dsl_v<X> && is_floating_point_or_vector_expr_v<X>
[[nodiscard]] inline auto isinf(X &&x) noexcept {
    return detail::make_vector_call<bool>(
        CallOp::ISINF, std::forward<X>(x));
}

/// Is x nan.
template<typename X>
    requires is_dsl_v<X> && is_floating_point_or_vector_expr_v<X>
[[nodiscard]] inline auto isnan(X &&x) noexcept {
    return detail::make_vector_call<bool>(
        CallOp::ISNAN, std::forward<X>(x));
}

/// arccos
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto acos(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ACOS, std::forward<T>(x));
}

/// arccosh
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto acosh(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ACOSH, std::forward<T>(x));
}

/// arcsin
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto asin(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ASIN, std::forward<T>(x));
}

/// arcsinh
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto asinh(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ASINH, std::forward<T>(x));
}

/// arctan
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto atan(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ATAN, std::forward<T>(x));
}

/// arctan2
template<typename Y, typename X>
    requires any_dsl_v<Y, X> && is_floating_point_or_vector_expr_v<Y> && is_floating_point_or_vector_expr_v<X>
[[nodiscard]] inline auto atan2(Y &&y, X &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<X>>(
        CallOp::ATAN2,
        std::forward<Y>(y),
        std::forward<X>(x));
}

/// arctanh
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto atanh(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ATANH, std::forward<T>(x));
}

/// cos
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto cos(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::COS, std::forward<T>(x));
}

/// cosh
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto cosh(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::COSH, std::forward<T>(x));
}

/// sin
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto sin(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::SIN, std::forward<T>(x));
}

/// sinh
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto sinh(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::SINH, std::forward<T>(x));
}

/// tan
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto tan(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::TAN, std::forward<T>(x));
}

/// tanh
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto tanh(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::TANH, std::forward<T>(x));
}

/// erf. Error function of x.
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto erf(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ERF, std::forward<T>(x));
}

/// erfc. Complementary error function of x, 1 - erf(x).
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto erfc(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ERFC, std::forward<T>(x));
}

/// expm1. e^x - 1, accurate for small |x|.
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto expm1(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::EXPM1, std::forward<T>(x));
}

/// exp. e^x
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto exp(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::EXP, std::forward<T>(x));
}

/// exp2. 2^x
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto exp2(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::EXP2, std::forward<T>(x));
}

/// exp10. 10^x
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto exp10(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::EXP10, std::forward<T>(x));
}

/// log. ln(x)
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto log(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::LOG, std::forward<T>(x));
}

/// log2. log_2(x)
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto log2(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::LOG2, std::forward<T>(x));
}

/// log10. log_10(x)
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto log10(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::LOG10, std::forward<T>(x));
}

/// pow. x^a
template<typename X, typename A>
    requires any_dsl_v<X, A> && is_floating_point_or_vector_expr_v<X> && is_floating_point_or_vector_expr_v<A>
[[nodiscard]] inline auto pow(X &&x, A &&a) noexcept {
    return detail::make_vector_call<vector_expr_element_t<X>>(
        CallOp::POW,
        std::forward<X>(x),
        std::forward<A>(a));
}

/// ldexp. x * 2^n, with an integral exponent `n` (the POW_INT mix).
template<typename X, typename N>
    requires any_dsl_v<X, N> && is_floating_point_or_vector_expr_v<X> && is_integral_or_vector_expr_v<N>
[[nodiscard]] inline auto ldexp(X &&x, N &&n) noexcept {
    return detail::make_vector_call<vector_expr_element_t<X>>(
        CallOp::LDEXP,
        std::forward<X>(x),
        std::forward<N>(n));
}

/// sqrt. Square root of x.
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto sqrt(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::SQRT, std::forward<T>(x));
}

/// rsqrt. 1/sqrt(x)
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto rsqrt(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::RSQRT, std::forward<T>(x));
}

/// ceil. Return the smallest integer bigger than x.
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto ceil(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::CEIL, std::forward<T>(x));
}

/// floor. Return the biggest integer smaller than x.
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto floor(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::FLOOR, std::forward<T>(x));
}

/// fract. Return x - floor(x)
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto fract(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::FRACT, std::forward<T>(x));
}

/// trunc. Round x to 0.
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto trunc(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::TRUNC, std::forward<T>(x));
}

/// round.
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto round(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::ROUND, std::forward<T>(x));
}

/// Round to the nearest integral value, with halfway cases rounded to even.
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto rint(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(
        CallOp::RINT, std::forward<T>(x));
}

/// Radian to degree
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto degrees(T &&x) noexcept {
    return std::forward<T>(x) * (180.0f * constants::inv_pi);
}

/// Degree to radian
template<typename T>
    requires is_dsl_v<T> && is_floating_point_or_vector_expr_v<T>
[[nodiscard]] inline auto radians(T &&x) noexcept {
    return std::forward<T>(x) * (constants::pi / 180.0f);
}

/// Copy y's sign to x
template<typename X, typename Y>
    requires any_dsl_v<X, Y> &&
             is_floating_point_or_vector_expr_v<X> &&
             is_floating_point_or_vector_expr_v<Y>
[[nodiscard]] inline auto copysign(X &&x, Y &&y) noexcept {
    return detail::make_vector_call<vector_expr_element_t<X>>(
        CallOp::COPYSIGN,
        std::forward<X>(x),
        std::forward<Y>(y));
}

/// Return sgn(x)
template<typename X>
    requires is_dsl_v<X> && is_floating_point_or_vector_expr_v<X>
[[nodiscard]] inline auto sign(X &&x) noexcept {
    using value_type = expr_value_t<decltype(x)>;
    auto zero = value_type(0);
    auto value = def<value_type>(std::forward<X>(x));
    return ite(value > zero, value_type(1), ite(value < zero, value_type(-1), zero));
}

template<typename X>
    requires is_dsl_v<X> && (is_scalar_v<expr_value_t<X>> || is_matrix_v<expr_value_t<X>> || is_vector_v<expr_value_t<X>>)
[[nodiscard]] inline auto ddx(X &&x) noexcept {
    using value_type = expr_value_t<X>;
    return def<value_type>(
        detail::FunctionBuilder::current()->call(
            Type::of<value_type>(), CallOp::DDX,
            {LUISA_EXPR(x)}));
}
template<typename X>
    requires is_dsl_v<X> && (is_scalar_v<expr_value_t<X>> || is_matrix_v<expr_value_t<X>> || is_vector_v<expr_value_t<X>>)
[[nodiscard]] inline auto ddy(X &&x) noexcept {
    using value_type = expr_value_t<X>;
    return def<value_type>(
        detail::FunctionBuilder::current()->call(
            Type::of<value_type>(), CallOp::DDY,
            {LUISA_EXPR(x)}));
}

/// Cross product.
template<typename X, typename Y>
    requires any_dsl_v<X, Y> && is_same_expr_v<X, Y, float3>
[[nodiscard]] inline auto cross(X &&x, Y &&y) noexcept {
    return def<float3>(
        detail::FunctionBuilder::current()->call(
            Type::of<float3>(), CallOp::CROSS,
            {LUISA_EXPR(x), LUISA_EXPR(y)}));
}

template<typename X, typename Y>
    requires any_dsl_v<X, Y> && is_same_expr_v<X, Y, bfloat163>
[[nodiscard]] inline auto cross(X &&x, Y &&y) noexcept {
    return def<bfloat163>(
        detail::FunctionBuilder::current()->call(
            Type::of<bfloat163>(), CallOp::CROSS,
            {LUISA_EXPR(x), LUISA_EXPR(y)}));
}

/// Dot product.
template<typename X, typename Y>
    requires any_dsl_v<X, Y> &&
             is_floating_point_vector_expr_v<X> &&
             is_floating_point_vector_expr_v<Y> &&
             is_vector_expr_same_dimension_v<X, Y>
[[nodiscard]] inline auto dot(X &&x, Y &&y) noexcept {
    return def<vector_expr_element_t<X>>(
        detail::FunctionBuilder::current()->call(
            Type::of<vector_expr_element_t<X>>(), CallOp::DOT,
            {LUISA_EXPR(x), LUISA_EXPR(y)}));
}

/// L2 norm of vector
template<typename Tx>
    requires is_dsl_v<Tx> && is_floating_point_vector_expr_v<Tx>
[[nodiscard]] inline auto length(Tx &&x) noexcept {
    return def<vector_expr_element_t<Tx>>(
        detail::FunctionBuilder::current()->call(
            Type::of<vector_expr_element_t<Tx>>(), CallOp::LENGTH,
            {LUISA_EXPR(x)}));
}

/// Squared L2 norm
template<typename Tx>
    requires is_dsl_v<Tx> && is_floating_point_vector_expr_v<Tx>
[[nodiscard]] inline auto length_squared(Tx &&x) noexcept {
    return def<vector_expr_element_t<Tx>>(
        detail::FunctionBuilder::current()->call(
            Type::of<vector_expr_element_t<Tx>>(), CallOp::LENGTH_SQUARED,
            {LUISA_EXPR(x)}));
}

/// L2 norm of (x - y)
template<typename X, typename Y>
    requires any_dsl_v<X, Y> &&
             is_floating_point_vector_expr_v<X> &&
             is_floating_point_vector_expr_v<Y> &&
             is_vector_expr_same_dimension_v<X, Y>
[[nodiscard]] inline auto distance(X &&x, Y &&y) noexcept {
    return length(std::forward<X>(x) - std::forward<Y>(y));
}

/// Squared L2 norm of (x - y)
template<typename X, typename Y>
    requires any_dsl_v<X, Y> &&
             is_floating_point_vector_expr_v<X> &&
             is_floating_point_vector_expr_v<Y> &&
             is_vector_expr_same_dimension_v<X, Y>
[[nodiscard]] inline auto distance_squared(X &&x, Y &&y) noexcept {
    return length_squared(std::forward<X>(x) - std::forward<Y>(y));
}

/// Normalize vector
template<typename T>
    requires is_dsl_v<T> && is_floating_point_vector_expr_v<T>
[[nodiscard]] inline auto normalize(T &&x) noexcept {
    return detail::make_vector_call<vector_expr_element_t<T>>(CallOp::NORMALIZE, std::forward<T>(x));
}

/// Reflect i about n, returns i - 2 * dot(n, i) * n.
template<typename I, typename N>
    requires any_dsl_v<I, N> &&
             std::same_as<expr_value_t<I>, float3> &&
             std::same_as<expr_value_t<N>, float3>
[[nodiscard]] inline auto reflect(I &&i, N &&n) noexcept {
    return detail::make_vector_call<vector_expr_element_t<I>>(
        CallOp::REFLECT, std::forward<I>(i), std::forward<N>(n));
}

template<typename I, typename N>
    requires any_dsl_v<I, N> &&
             std::same_as<expr_value_t<I>, bfloat163> &&
             std::same_as<expr_value_t<N>, bfloat163>
[[nodiscard]] inline auto reflect(I &&i, N &&n) noexcept {
    return detail::make_vector_call<vector_expr_element_t<I>>(
        CallOp::REFLECT, std::forward<I>(i), std::forward<N>(n));
}

/// Return face forward vector.
/// faceforward orients a vector to point away from a surface as defined by its normal.
/// If dot(Nref, I) < 0 faceforward returns N, otherwise it returns -N.
template<typename N, typename I, typename NRef>
    requires any_dsl_v<N, I, NRef> && is_same_expr_v<N, I, NRef, float3>
[[nodiscard]] inline auto faceforward(N &&n, I &&i, NRef &&n_ref) noexcept {
    return def<float3>(
        detail::FunctionBuilder::current()->call(
            Type::of<float3>(), CallOp::FACEFORWARD,
            {LUISA_EXPR(n), LUISA_EXPR(i), LUISA_EXPR(n_ref)}));
}

template<typename N, typename I, typename NRef>
    requires any_dsl_v<N, I, NRef> && is_same_expr_v<N, I, NRef, bfloat163>
[[nodiscard]] inline auto faceforward(N &&n, I &&i, NRef &&n_ref) noexcept {
    return def<bfloat163>(
        detail::FunctionBuilder::current()->call(
            Type::of<bfloat163>(), CallOp::FACEFORWARD,
            {LUISA_EXPR(n), LUISA_EXPR(i), LUISA_EXPR(n_ref)}));
}

/// Determinant of metrix
template<typename Tm>
    requires is_dsl_v<Tm> && is_matrix_expr_v<Tm>
[[nodiscard]] inline auto determinant(Tm &&m) noexcept {
    return def<float>(
        detail::FunctionBuilder::current()->call(
            Type::of<float>(), CallOp::DETERMINANT,
            {LUISA_EXPR(m)}));
}

/// Transpose of matrix
template<typename Tm>
    requires is_dsl_v<Tm> && is_matrix_expr_v<Tm>
[[nodiscard]] inline auto transpose(Tm &&m) noexcept {
    using T = expr_value_t<Tm>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::TRANSPOSE,
            {LUISA_EXPR(m)}));
}

/// Inverse of matrix
template<typename Tm>
    requires is_dsl_v<Tm> && is_matrix_expr_v<Tm>
[[nodiscard]] inline auto inverse(Tm &&m) noexcept {
    using T = expr_value_t<Tm>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::INVERSE,
            {LUISA_EXPR(m)}));
}

template<typename T>
[[nodiscard]] auto zero() noexcept {
    using X = expr_value_t<T>;
    return def<X>(detail::FunctionBuilder::current()->call(
        Type::of<X>(), CallOp::ZERO, {}));
}

/// Creates an arbitrary value of T. Every component must be overwritten on
/// every path before it is observed. This is useful for marking the beginning
/// of a fresh aggregate lifetime without materializing a zero initialization.
template<typename T>
[[nodiscard]] auto undefined() noexcept {
    using X = expr_value_t<T>;
    return def<X>(detail::FunctionBuilder::current()->call(
        Type::of<X>(), CallOp::UNDEFINED, {}));
}

template<typename T>
[[nodiscard]] auto one() noexcept {
    using X = expr_value_t<T>;
    return def<X>(detail::FunctionBuilder::current()->call(
        Type::of<X>(), CallOp::ONE, {}));
}

/// Mark that a variable requires gradient
template<typename... T>
    requires any_dsl_or_local_array_v<T...>
void requires_grad(T &&...args) noexcept {
    auto builder = detail::FunctionBuilder::current();
    auto do_requires_grad = [builder]<typename X>(X &&x) noexcept {
        builder->call(CallOp::REQUIRES_GRADIENT, {LUISA_EXPR(x)});
    };
    (do_requires_grad(std::forward<T>(args)), ...);
}

/// Mark that a variable does not require gradient
template<typename T>
    requires is_dsl_or_local_array_v<T>
auto detach(T &&x) noexcept {
    if constexpr (is_dsl_local_array_v<T>) {
        using A = std::remove_cvref_t<T>;
        A arr{x.size()};
        auto builder = detail::FunctionBuilder::current();
        auto result = builder->call(x.type(), CallOp::DETACH, {x.expression()});
        builder->assign(arr.expression(), result);
        return arr;
    } else {
        using X = expr_value_t<T>;
        return def<X>(detail::FunctionBuilder::current()->call(
            Type::of<X>(), CallOp::DETACH, {LUISA_EXPR(x)}));
    }
}

/// Back-propagate gradient from the variable with the given gradient
template<typename T, typename G>
    requires is_dsl_v<T> && is_dsl_v<G> && is_same_expr_v<T, G>
void backward(T &&x, G &&grad) noexcept {
    auto b = detail::FunctionBuilder::current();
    auto expr_x = LUISA_EXPR(x);
    b->call(CallOp::GRADIENT_MARKER, {expr_x, LUISA_EXPR(grad)});
    b->call(CallOp::BACKWARD, {});
}

/// Back-propagate gradient from the variable
template<typename T>
    requires is_dsl_v<T>
void backward(T &&x) noexcept {
    backward(std::forward<T>(x), dsl::one<T>());
}

template<typename T>
void backward(const Local<T> &x, const Local<T> &grad) noexcept {
    detail::luisa_compute_validate_local_array_backward_types(x.type(), grad.type());
    auto b = detail::FunctionBuilder::current();
    b->call(CallOp::GRADIENT_MARKER, {x.expression(), grad.expression()});
    b->call(CallOp::BACKWARD, {});
}

template<typename T>
void backward(const Local<T> &x) noexcept {
    auto b = detail::FunctionBuilder::current();
    auto one = b->call(x.type(), CallOp::ONE, {});
    b->call(CallOp::GRADIENT_MARKER, {x.expression(), one});
    b->call(CallOp::BACKWARD, {});
}

/// Get the back-propagated gradient of the variable
template<typename T>
    requires is_dsl_v<T>
[[nodiscard]] inline auto grad(T &&x) noexcept {
    return def<expr_value_t<T>>(
        detail::FunctionBuilder::current()->call(
            Type::of<expr_value_t<T>>(), CallOp::GRADIENT,
            {LUISA_EXPR(x)}));
}

template<typename T>
[[nodiscard]] inline auto grad(const Local<T> &x) noexcept {
    auto b = detail::FunctionBuilder::current();
    auto result = b->call(x.type(), CallOp::GRADIENT, {x.expression()});
    Local<T> grad{x.size()};
    b->assign(grad.expression(), result);
    return grad;
}

// barriers
/// Synchronize thread block.
inline void sync_block() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::SYNCHRONIZE_BLOCK, {});
}

/// Arrive half of a split workgroup barrier (Vulkan only:
/// VK_EXT_shader_split_barrier / SPV_EXT_split_barrier, compute stages).
/// Execution and memory scope are Workgroup, and the arrive carries the
/// Release memory order: shared-memory writes issued before it become
/// visible to the other invocations after their matching
/// split_barrier_wait().  The arrive does not wait for other invocations, so
/// independent work that does not read another invocation's shared-memory
/// writes may run between the arrive and the wait.  Every invocation of
/// the group must execute the arrive and the wait exactly once, in uniform
/// control flow, with the wait dominated by the arrive; the pairing is the
/// programmer's responsibility and is not validated.  Devices without the
/// extension (and every non-Vulkan backend, including DXIL) reject the
/// operation instead of silently degrading it to sync_block() or a no-op.
inline void split_barrier_arrive() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::SPLIT_BARRIER_ARRIVE, {});
}

/// Wait half of a split workgroup barrier; see split_barrier_arrive().
/// Execution and memory scope are Workgroup with the Acquire memory order:
/// after it, shared-memory writes published by the other invocations
/// before their arrive are visible to this invocation.
inline void split_barrier_wait() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::SPLIT_BARRIER_WAIT, {});
}

// CUDA graph device control (CUDA device runtime)
//
// These wrappers expose the device-side CUDA graph API (see
// src/backends/cuda/cuda_builtin/cuda_device_graph.h for the device ABI and the
// toolkit version gates). They are CUDA-only: the CUDA AST backend lowers them
// to the device runtime entry points, and every other backend rejects them the
// same way it rejects the other CUDA-only operations.
//
// All handles are the raw device-side values: the graph exec token returned by
// `current_graph_exec()` (or a `uint64` kernel argument filled by the host), a
// `cudaGraphConditionalHandle` value and a `cudaGraphDeviceNode_t` value, both
// passed in as `uint64` kernel arguments created on the host.

/// Destination stream of a device-side graph launch.
enum class GraphLaunchMode : uint {
    FIRE_AND_FORGET = 0u,
    TAIL = 1u,
    SIBLING = 2u,
};

/// Set the condition value of the conditional node owning `handle` (CUDA >= 12.3).
inline void set_graph_conditional(Expr<uint64_t> handle, Expr<uint> value) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::GRAPH_SET_CONDITIONAL,
        {handle.expression(), value.expression()});
}

/// Launch the graph execution `exec_token` from device code (CUDA >= 12.0).
inline void graph_device_launch(Expr<uint64_t> exec_token, Expr<uint> mode) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::GRAPH_LAUNCH,
        {exec_token.expression(), mode.expression()});
}

/// Launch the graph execution `exec_token` into the given target stream
/// (CUDA >= 12.0).
inline void graph_device_launch(Expr<uint64_t> exec_token, GraphLaunchMode mode) noexcept {
    graph_device_launch(std::move(exec_token), static_cast<uint>(mode));
}

/// The graph exec token of the device-side graph execution that launched the
/// current grid, or zero when the kernel was not launched from a graph.
[[nodiscard]] inline Expr<uint64_t> current_graph_exec() noexcept {
    return def<uint64_t>(detail::FunctionBuilder::current()->call(
        Type::of<uint64_t>(), CallOp::GET_CURRENT_GRAPH_EXEC, {}));
}

/// Update the parameters of graph node `node` (CUDA >= 12.4); `src_address` is
/// the 64-bit device address of the new parameter data.
inline void graph_node_set_param(Expr<uint64_t> node, Expr<uint64_t> offset,
                                 Expr<uint64_t> src_address, Expr<uint64_t> size) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::GRAPH_NODE_SET_PARAM,
        {node.expression(), offset.expression(),
         src_address.expression(), size.expression()});
}

/// Update the grid dimensions of kernel node `node` (CUDA >= 12.4).
inline void graph_node_set_grid_dim(Expr<uint64_t> node, Expr<uint> x,
                                    Expr<uint> y, Expr<uint> z) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::GRAPH_NODE_SET_GRID_DIM,
        {node.expression(), x.expression(),
         y.expression(), z.expression()});
}

/// Enable or disable kernel node `node` (CUDA >= 12.4).
inline void graph_node_set_enabled(Expr<uint64_t> node, Expr<bool> enabled) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::GRAPH_NODE_SET_ENABLED,
        {node.expression(), enabled.expression()});
}

/// Block the calling thread until all direct grid dependencies have completed
/// (CUDA >= 12.0).
///
/// The wait must be executed by *every* thread of every block before that thread
/// reads anything a programmatic predecessor wrote: the trigger carries no
/// memory-visibility guarantee of its own, so the ordering comes from this call.
/// The CUDA backend treats the presence of this call in a kernel as the kernel's
/// opt-in to relaxed stream serialization (it launches it with
/// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` on sm_90+), so a
/// conditional wait would relax the launch without ordering the reads.
inline void grid_dependency_synchronize() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::GRID_DEPENDENCY_SYNCHRONIZE, {});
}

/// Signal that the dependent grids of this grid may be scheduled (CUDA >= 12.0).
inline void trigger_programmatic_launch_completion() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION, {});
}

// Cyclic trig, L2 prefetch and warpgroup register reallocation
//
// sin_2pi/cos_2pi/sincos_2pi are portable: they compute
// sin(2*pi*x)/cos(2*pi*x)/{sin,cos}(2*pi*x) with the angle measured in turns
// (cycles of 2*pi), so a backend never has to reconstruct the angle by
// multiplying by 2*pi. A target with a native 2pi form uses it (the CUDA AST
// backend lowers the AST call to the CUDA 13.5
// __sin2pif/__cos2pif/__sincos2pif intrinsics when NVRTC provides them); every
// other backend lowers the portable sin/cos(2*pi*x) sequence. The wrappers may
// therefore be recorded on any device.
//
// prefetch_l2/setmaxnreg_* are CUDA-only: the CUDA AST backend lowers them to
// inline PTX (prefetch.global.L2 / setmaxnreg), the CUDA XIR-to-LLVM path
// rejects them explicitly, and every other backend rejects them as CUDA-only
// instead of silently degrading them; a non-CUDA device must never record
// them.
//
// sincos_2pi returns {sin(2*pi*x), cos(2*pi*x)} from one range reduction on
// targets that fuse the two (CUDA 13.5+, and `sincos` in the LLVM backends).
/// sin(2*pi*x) for float or float2/3/4.
template<typename T>
    requires is_dsl_v<T> && (is_same_expr_v<T, float> || is_same_expr_v<T, float2> ||
                             is_same_expr_v<T, float3> || is_same_expr_v<T, float4>)
[[nodiscard]] inline auto sin_2pi(T &&x) noexcept {
    return detail::make_vector_call<float>(
        CallOp::SIN_2PI, std::forward<T>(x));
}

/// cos(2*pi*x) for float or float2/3/4.
template<typename T>
    requires is_dsl_v<T> && (is_same_expr_v<T, float> || is_same_expr_v<T, float2> ||
                             is_same_expr_v<T, float3> || is_same_expr_v<T, float4>)
[[nodiscard]] inline auto cos_2pi(T &&x) noexcept {
    return detail::make_vector_call<float>(
        CallOp::COS_2PI, std::forward<T>(x));
}

/// {sin(2*pi*x), cos(2*pi*x)} for float.
template<typename T>
    requires is_dsl_v<T> && is_same_expr_v<T, float>
[[nodiscard]] inline auto sincos_2pi(T &&x) noexcept {
    return def<float2>(
        detail::FunctionBuilder::current()->call(
            Type::of<float2>(), CallOp::SINCOS_2PI,
            {LUISA_EXPR(x)}));
}

/// CUDA-only: prefetch the cache line at a 64-bit device address into L2.
/// `addr` is a raw device address (for example `buffer.device_address() +
/// byte_offset`). Lowered to inline PTX `prefetch.global.L2` on every arch.
inline void prefetch_l2(Expr<uint64_t> addr) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::CUDA_PREFETCH_L2, {addr.expression()});
}

/// CUDA-only: increase the per-warpgroup register allocation to `count`
/// registers per thread (sm_90+, `setmaxnreg.inc.sync.aligned.u32`).
/// `count` must be a multiple of 8 in [24, 256] and is embedded as an
/// instruction immediate, so it must be a compile-time constant at the call
/// site; the argument is validated when the AST is recorded and lowered.
inline void setmaxnreg_inc(uint32_t count) noexcept {
    auto fb = detail::FunctionBuilder::current();
    fb->call(CallOp::CUDA_SET_MAX_NREG,
             {fb->literal(Type::of<uint32_t>(), count),
              fb->literal(Type::of<bool>(), true)});
}

/// CUDA-only: decrease the per-warpgroup register allocation to `count`
/// registers per thread (sm_90+, `setmaxnreg.dec.sync.aligned.u32`).
/// `count` has the same compile-time constant contract as setmaxnreg_inc().
inline void setmaxnreg_dec(uint32_t count) noexcept {
    auto fb = detail::FunctionBuilder::current();
    fb->call(CallOp::CUDA_SET_MAX_NREG,
             {fb->literal(Type::of<uint32_t>(), count),
              fb->literal(Type::of<bool>(), false)});
}

// async copy (CUDA cp.async, CC 8.0+)

/// Initiate an async copy from global to shared memory (CUDA: cp.async).
/// `dst` is an lvalue of the shared-memory destination (e.g. `shared_array[i]`)
/// and `src` is the 64-bit device address of the global source (e.g.
/// `buffer.device_address() + byte_offset`). `elem_bytes * num` must be 4, 8,
/// or 16 on CUDA. `scope`, `stride`, and `event` are reserved for the SPIR-V
/// OpGroupAsyncCopyKHR semantics and are ignored on CUDA.
/// Signature: async_copy(scope, dst_lvalue, src_addr, elem_bytes, num, stride, event)
template<typename Dst, typename Src>
inline void async_copy(Expr<uint> scope, Dst &&dst, Src &&src,
                       Expr<uint> elem_bytes, Expr<uint> num,
                       Expr<uint> stride, Expr<uint> event) noexcept {
    auto f = detail::FunctionBuilder::current();
    f->call(CallOp::ASYNC_COPY,
            {scope.expression(),
             detail::extract_expression(std::forward<Dst>(dst)),
             detail::extract_expression(std::forward<Src>(src)),
             elem_bytes.expression(), num.expression(),
             stride.expression(), event.expression()});
}

/// Commit pending async copies in the pipeline (CUDA).
inline void pipeline_commit() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::PIPELINE_COMMIT, {});
}

/// Wait for all but the last N pipeline stages (CUDA).
inline void pipeline_wait_prior(Expr<uint> prior) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::PIPELINE_WAIT_PRIOR, {prior.expression()});
}

// cluster launch control (CUDA Blackwell, SM 10.0+)

/// Initialize mbarrier in shared memory (call from thread 0 only).
inline void mbarrier_init(const Shared<ulong> &bar, Expr<uint> count) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::MBARRIER_INIT, {bar.expression(), count.expression()});
}

/// Arrive on mbarrier with expected transaction bytes.
inline void mbarrier_arrive_expect_tx(const Shared<ulong> &bar, Expr<uint> tx_bytes) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::MBARRIER_ARRIVE_EXPECT_TX,
        {bar.expression(), tx_bytes.expression()});
}

/// Try-wait on mbarrier parity. Returns true when barrier phase matches.
inline Bool mbarrier_try_wait_parity(const Shared<ulong> &bar, Expr<int> phase) noexcept {
    return def<bool>(detail::FunctionBuilder::current()->call(
        Type::of<bool>(), CallOp::MBARRIER_TRY_WAIT_PARITY,
        {bar.expression(), phase.expression()}));
}

/// Proxy fence acquire (before cancel request).
inline void fence_proxy_async_acquire() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::FENCE_PROXY_ASYNC_ACQUIRE, {});
}

/// Proxy fence release (after reading cancel result).
inline void fence_proxy_async_release() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::FENCE_PROXY_ASYNC_RELEASE, {});
}

/// Submit cluster launch control try_cancel (from thread 0 via invoke_one equivalent).
inline void clc_try_cancel(const Shared<uint4> &result, const Shared<ulong> &bar) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL,
        {result.expression(), bar.expression()});
}

/// Submit cluster launch control try_cancel multicast (cluster-wide).
inline void clc_try_cancel_multicast(const Shared<uint4> &result, const Shared<ulong> &bar) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::CLUSTER_LAUNCH_CONTROL_TRY_CANCEL_MULTICAST,
        {result.expression(), bar.expression()});
}

/// Query if cancellation succeeded.
inline Bool clc_query_is_canceled(const Shared<uint4> &result) noexcept {
    return def<bool>(detail::FunctionBuilder::current()->call(
        Type::of<bool>(), CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_IS_CANCELED,
        {result.expression()}));
}

/// Get the x-index of cancelled thread block.
inline Int clc_query_get_ctaid_x(const Shared<uint4> &result) noexcept {
    return def<int>(detail::FunctionBuilder::current()->call(
        Type::of<int>(), CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_X,
        {result.expression()}));
}

/// Get the y-index of cancelled thread block.
inline Int clc_query_get_ctaid_y(const Shared<uint4> &result) noexcept {
    return def<int>(detail::FunctionBuilder::current()->call(
        Type::of<int>(), CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Y,
        {result.expression()}));
}

/// Get the z-index of cancelled thread block.
inline Int clc_query_get_ctaid_z(const Shared<uint4> &result) noexcept {
    return def<int>(detail::FunctionBuilder::current()->call(
        Type::of<int>(), CallOp::CLUSTER_LAUNCH_CONTROL_QUERY_GET_CTAD_Z,
        {result.expression()}));
}

/// Arrive on mbarrier (optionally with count).
inline void mbarrier_arrive(const Shared<ulong> &bar, Expr<uint> count) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::MBARRIER_ARRIVE, {bar.expression(), count.expression()});
}

/// Arrive-drop on mbarrier without completing the phase.
inline void mbarrier_arrive_no_complete(const Shared<ulong> &bar, Expr<uint> count) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::MBARRIER_ARRIVE_NO_COMPLETE, {bar.expression(), count.expression()});
}

/// Bump the mbarrier transaction count (before the async response lands).
inline void mbarrier_expect_tx(const Shared<ulong> &bar, Expr<uint> tx_bytes) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::MBARRIER_EXPECT_TX, {bar.expression(), tx_bytes.expression()});
}

/// Non-blocking test-wait on mbarrier parity. Returns true when the phase matches.
inline Bool mbarrier_test_wait_parity(const Shared<ulong> &bar, Expr<int> phase) noexcept {
    return def<bool>(detail::FunctionBuilder::current()->call(
        Type::of<bool>(), CallOp::MBARRIER_TEST_WAIT_PARITY,
        {bar.expression(), phase.expression()}));
}

/// Fence mbarrier initialization for cluster visibility.
inline void fence_mbarrier_init() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::FENCE_MBARRIER_INIT, {});
}

/// Plain async-proxy fence (generic-proxy smem writes visible to async proxy).
inline void fence_proxy_async() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::FENCE_PROXY_ASYNC, {});
}

/// Async-proxy generic fence acquire.
inline void fence_proxy_async_generic_acquire() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::FENCE_PROXY_ASYNC_GENERIC_ACQUIRE, {});
}

/// Async-proxy generic fence release.
inline void fence_proxy_async_generic_release() noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::FENCE_PROXY_ASYNC_GENERIC_RELEASE, {});
}

/// Cluster barrier arrive (release semantics).
inline void cluster_barrier_arrive() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::BARRIER_CLUSTER_ARRIVE, {});
}

/// Cluster barrier arrive (relaxed semantics).
inline void cluster_barrier_arrive_relaxed() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::BARRIER_CLUSTER_ARRIVE_RELAXED, {});
}

/// Cluster barrier wait.
inline void cluster_barrier_wait() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::BARRIER_CLUSTER_WAIT, {});
}

/// Cluster barrier wait (acquire semantics).
inline void cluster_barrier_wait_acquire() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::BARRIER_CLUSTER_WAIT_ACQUIRE, {});
}

// warp intrinsics
/// True only for the lowest-numbered active lane of the warp.
/// The CUDA backend uses `elect.sync` on sm_90+ and
/// `__ffs(__activemask()) - 1` on older targets.
[[nodiscard]] inline auto warp_is_first_active_lane() noexcept {
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::WARP_IS_FIRST_ACTIVE_LANE,
            {}));
}

[[nodiscard]] inline auto warp_first_active_lane() noexcept {
    return def<uint>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint>(), CallOp::WARP_FIRST_ACTIVE_LANE,
            {}));
}

/// True (per element) if all active lanes hold the same value.
/// Floating-point equality follows each platform's native contract: CUDA
/// sm_70+ uses bitwise `__match_all_sync` (so -0.0 and +0.0, or different NaN
/// encodings, compare unequal), whereas DXIL/HLSL/SPIR-V/HIP/Metal/SIMD use
/// value equality (so -0.0 == +0.0 and NaN != NaN). Cross-backend parity tests
/// should use finite non-negative-zero inputs.
template<typename X>
    requires is_scalar_expr_v<X> || is_vector_expr_v<X>
[[nodiscard]] inline auto warp_active_all_equal(X &&value) noexcept {
    using T = expr_value_t<X>;
    if constexpr (vector_dimension_v<T> == 1) {
        return def<bool>(
            detail::FunctionBuilder::current()->call(
                Type::of<bool>(), CallOp::WARP_ACTIVE_ALL_EQUAL,
                {LUISA_EXPR(value)}));
    } else {
        using Ret = Vector<bool, vector_dimension_v<T>>;
        return def<Ret>(
            detail::FunctionBuilder::current()->call(
                Type::of<Ret>(), CallOp::WARP_ACTIVE_ALL_EQUAL,
                {LUISA_EXPR(value)}));
    }
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_active_bit_and(X &&value) noexcept {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_ACTIVE_BIT_AND,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_active_bit_or(X &&value) noexcept {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_ACTIVE_BIT_OR,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_active_bit_xor(X &&value) noexcept {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_ACTIVE_BIT_XOR,
            {LUISA_EXPR(value)}));
}

[[nodiscard]] inline auto warp_active_count_bits(Expr<bool> value) noexcept {
    return def<uint>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint>(), CallOp::WARP_ACTIVE_COUNT_BITS,
            {LUISA_EXPR(value)}));
}

[[nodiscard]] inline auto warp_prefix_count_bits(Expr<bool> value) noexcept {
    return def<uint>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint>(), CallOp::WARP_PREFIX_COUNT_BITS,
            {LUISA_EXPR(value)}));
}

[[nodiscard]] inline auto warp_active_all(Expr<bool> value) noexcept {
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::WARP_ACTIVE_ALL,
            {LUISA_EXPR(value)}));
}

[[nodiscard]] inline auto warp_active_any(Expr<bool> value) noexcept {
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::WARP_ACTIVE_ANY,
            {LUISA_EXPR(value)}));
}

[[nodiscard]] inline auto warp_active_bit_mask(Expr<bool> value) noexcept {
    return def<uint4>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint4>(), CallOp::WARP_ACTIVE_BIT_MASK,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_active_min(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_ACTIVE_MIN,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_active_max(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_ACTIVE_MAX,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_active_product(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_ACTIVE_PRODUCT,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_active_sum(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_ACTIVE_SUM,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_prefix_product(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_PREFIX_PRODUCT,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_prefix_sum(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_PREFIX_SUM,
            {LUISA_EXPR(value)}));
}

/// Read `value` from lane `index`.
/// If `index` refers to an inactive or out-of-range lane, the result is
/// undefined/unspecified on GPU backends; the SIMD backend deterministically
/// returns 0 (while preserving its invalid-lane diagnostics).
template<typename X, typename Y>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>) &&
            is_integral_expr_v<Y>
[[nodiscard]] inline auto warp_read_lane(X &&value, Y &&index) {
    using T = expr_value_t<X>;
    auto lane_index = cast<uint>(std::forward<Y>(index));
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_READ_LANE,
            {LUISA_EXPR(value), LUISA_EXPR(lane_index)}));
}

template<typename X>
    requires is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>
[[nodiscard]] inline auto warp_read_first_active_lane(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_READ_FIRST_ACTIVE_LANE,
            {LUISA_EXPR(value)}));
}

// Tier 1 subgroup / warp intrinsics.
/// Broadcast `value` from `lane` to all active lanes of the subgroup.
/// `lane` should be subgroup-uniform. Reading an inactive or out-of-range lane
/// yields an undefined/unspecified value on GPU backends; SIMD returns 0.
template<typename X, typename Y>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>) &&
            is_integral_expr_v<Y>
[[nodiscard]] inline auto warp_broadcast(X &&value, Y &&lane) {
    using T = expr_value_t<X>;
    auto lane_index = cast<uint>(std::forward<Y>(lane));
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_BROADCAST,
            {LUISA_EXPR(value), LUISA_EXPR(lane_index)}));
}

/// Exchange `value` with the lane whose index is `warp_lane_id() ^ lane_mask`.
/// Reading an inactive or out-of-range source lane is undefined/unspecified
/// on GPU backends; SIMD returns 0 deterministically.
template<typename X, typename Y>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>) &&
            is_integral_expr_v<Y>
[[nodiscard]] inline auto warp_shuffle_xor(X &&value, Y &&lane_mask) {
    using T = expr_value_t<X>;
    auto mask = cast<uint>(std::forward<Y>(lane_mask));
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_SHUFFLE_XOR,
            {LUISA_EXPR(value), LUISA_EXPR(mask)}));
}

/// Read `value` from lane `warp_lane_id() - delta` (or the caller's own value
/// when `warp_lane_id() < delta`). Reading an inactive or out-of-range source
/// lane is undefined/unspecified on GPU backends; SIMD returns 0 deterministically.
template<typename X, typename Y>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>) &&
            is_integral_expr_v<Y>
[[nodiscard]] inline auto warp_shuffle_up(X &&value, Y &&delta) {
    using T = expr_value_t<X>;
    auto offset = cast<uint>(std::forward<Y>(delta));
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_SHUFFLE_UP,
            {LUISA_EXPR(value), LUISA_EXPR(offset)}));
}

/// Read `value` from lane `warp_lane_id() + delta` (or the caller's own value
/// when `warp_lane_id() + delta >= warp_lane_count()`). Reading an inactive or
/// out-of-range source lane is undefined/unspecified on GPU backends; SIMD
/// returns 0 deterministically.
template<typename X, typename Y>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>) &&
            is_integral_expr_v<Y>
[[nodiscard]] inline auto warp_shuffle_down(X &&value, Y &&delta) {
    using T = expr_value_t<X>;
    auto offset = cast<uint>(std::forward<Y>(delta));
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_SHUFFLE_DOWN,
            {LUISA_EXPR(value), LUISA_EXPR(offset)}));
}

/// Inclusive prefix count of true predicates among active lanes up to and
/// including the current lane.
[[nodiscard]] inline auto warp_prefix_count_bits_inclusive(Expr<bool> value) noexcept {
    return def<uint>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint>(), CallOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE,
            {LUISA_EXPR(value)}));
}

/// Inclusive prefix sum among active lanes up to and including the current lane.
template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_prefix_sum_inclusive(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_PREFIX_SUM_INCLUSIVE,
            {LUISA_EXPR(value)}));
}

/// Inclusive prefix product among active lanes up to and including the current lane.
template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_prefix_product_inclusive(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_PREFIX_PRODUCT_INCLUSIVE,
            {LUISA_EXPR(value)}));
}

/// Highest-numbered active lane of the subgroup (0 when none active).
[[nodiscard]] inline auto warp_last_active_lane() noexcept {
    return def<uint>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint>(), CallOp::WARP_LAST_ACTIVE_LANE, {}));
}

/// Highest set bit (0..127) in a 128-bit subgroup ballot mask.
[[nodiscard]] inline auto warp_ballot_find_msb(Expr<uint4> mask) noexcept {
    return def<uint>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint>(), CallOp::WARP_BALLOT_FIND_MSB,
            {LUISA_EXPR(mask)}));
}

/// True if `lane`'s bit is set in the 128-bit subgroup ballot mask.
template<typename Y>
    requires is_integral_expr_v<Y>
[[nodiscard]] inline auto warp_ballot_bit_extract(Expr<uint4> mask, Y &&lane) {
    auto lane_index = cast<uint>(std::forward<Y>(lane));
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::WARP_BALLOT_BIT_EXTRACT,
            {LUISA_EXPR(mask), LUISA_EXPR(lane_index)}));
}

/// True if this lane's bit is set in the 128-bit subgroup ballot mask.
[[nodiscard]] inline auto warp_inverse_ballot(Expr<uint4> mask) noexcept {
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::WARP_INVERSE_BALLOT,
            {LUISA_EXPR(mask)}));
}

/// Explicit subgroup barrier (synchronizes the active lanes of the subgroup).
/// Note: on DirectX (HLSL/DXIL) where no wave-only barrier instruction exists,
/// this lowers to an execution/reconvergence marker without a subgroup memory fence.
inline void sync_subgroup() noexcept {
    detail::FunctionBuilder::current()->call(CallOp::SYNCHRONIZE_SUBGROUP, {});
}

// Tier 2 subgroup / warp intrinsics.
/// 128-bit mask of active lanes whose value equals the caller's `value`.
template<typename X>
    requires is_scalar_expr_v<X> || is_vector_expr_v<X>
[[nodiscard]] inline auto warp_match_any(X &&value) {
    return def<uint4>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint4>(), CallOp::WARP_MATCH_ANY,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_multi_prefix_sum(X &&value, Expr<uint4> mask) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_MULTI_PREFIX_SUM,
            {LUISA_EXPR(value), LUISA_EXPR(mask)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_multi_prefix_product(X &&value, Expr<uint4> mask) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_MULTI_PREFIX_PRODUCT,
            {LUISA_EXPR(value), LUISA_EXPR(mask)}));
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_multi_prefix_bit_and(X &&value, Expr<uint4> mask) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_MULTI_PREFIX_BIT_AND,
            {LUISA_EXPR(value), LUISA_EXPR(mask)}));
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_multi_prefix_bit_or(X &&value, Expr<uint4> mask) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_MULTI_PREFIX_BIT_OR,
            {LUISA_EXPR(value), LUISA_EXPR(mask)}));
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_multi_prefix_bit_xor(X &&value, Expr<uint4> mask) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_MULTI_PREFIX_BIT_XOR,
            {LUISA_EXPR(value), LUISA_EXPR(mask)}));
}

[[nodiscard]] inline auto warp_multi_prefix_count_bits(Expr<bool> value, Expr<uint4> mask) noexcept {
    return def<uint>(
        detail::FunctionBuilder::current()->call(
            Type::of<uint>(), CallOp::WARP_MULTI_PREFIX_COUNT_BITS,
            {LUISA_EXPR(value), LUISA_EXPR(mask)}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_clustered_sum(X &&value, uint cluster_size) {
    detail::luisa_compute_validate_cluster_size(cluster_size, false);
    using T = expr_value_t<X>;
    auto fb = detail::FunctionBuilder::current();
    auto size = fb->literal(Type::of<uint>(), cluster_size);
    return def<T>(
        fb->call(Type::of<T>(), CallOp::WARP_CLUSTERED_SUM,
                 {LUISA_EXPR(value), size}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_clustered_product(X &&value, uint cluster_size) {
    detail::luisa_compute_validate_cluster_size(cluster_size, false);
    using T = expr_value_t<X>;
    auto fb = detail::FunctionBuilder::current();
    auto size = fb->literal(Type::of<uint>(), cluster_size);
    return def<T>(
        fb->call(Type::of<T>(), CallOp::WARP_CLUSTERED_PRODUCT,
                 {LUISA_EXPR(value), size}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_clustered_min(X &&value, uint cluster_size) {
    detail::luisa_compute_validate_cluster_size(cluster_size, false);
    using T = expr_value_t<X>;
    auto fb = detail::FunctionBuilder::current();
    auto size = fb->literal(Type::of<uint>(), cluster_size);
    return def<T>(
        fb->call(Type::of<T>(), CallOp::WARP_CLUSTERED_MIN,
                 {LUISA_EXPR(value), size}));
}

template<typename X>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X>) &&
            (!is_boolean_or_vector_expr_v<X>)
[[nodiscard]] inline auto warp_clustered_max(X &&value, uint cluster_size) {
    detail::luisa_compute_validate_cluster_size(cluster_size, false);
    using T = expr_value_t<X>;
    auto fb = detail::FunctionBuilder::current();
    auto size = fb->literal(Type::of<uint>(), cluster_size);
    return def<T>(
        fb->call(Type::of<T>(), CallOp::WARP_CLUSTERED_MAX,
                 {LUISA_EXPR(value), size}));
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_clustered_bit_and(X &&value, uint cluster_size) {
    detail::luisa_compute_validate_cluster_size(cluster_size, false);
    using T = expr_value_t<X>;
    auto fb = detail::FunctionBuilder::current();
    auto size = fb->literal(Type::of<uint>(), cluster_size);
    return def<T>(
        fb->call(Type::of<T>(), CallOp::WARP_CLUSTERED_BIT_AND,
                 {LUISA_EXPR(value), size}));
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_clustered_bit_or(X &&value, uint cluster_size) {
    detail::luisa_compute_validate_cluster_size(cluster_size, false);
    using T = expr_value_t<X>;
    auto fb = detail::FunctionBuilder::current();
    auto size = fb->literal(Type::of<uint>(), cluster_size);
    return def<T>(
        fb->call(Type::of<T>(), CallOp::WARP_CLUSTERED_BIT_OR,
                 {LUISA_EXPR(value), size}));
}

template<typename X>
    requires is_integral_or_vector_expr_v<X>
[[nodiscard]] inline auto warp_clustered_bit_xor(X &&value, uint cluster_size) {
    detail::luisa_compute_validate_cluster_size(cluster_size, false);
    using T = expr_value_t<X>;
    auto fb = detail::FunctionBuilder::current();
    auto size = fb->literal(Type::of<uint>(), cluster_size);
    return def<T>(
        fb->call(Type::of<T>(), CallOp::WARP_CLUSTERED_BIT_XOR,
                 {LUISA_EXPR(value), size}));
}

template<typename X, typename Y>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>) &&
            is_integral_expr_v<Y>
[[nodiscard]] inline auto quad_read_lane_at(X &&value, Y &&lane_in_quad) {
    using T = expr_value_t<X>;
    auto lane = cast<uint>(std::forward<Y>(lane_in_quad));
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::QUAD_READ_LANE_AT,
            {LUISA_EXPR(value), LUISA_EXPR(lane)}));
}

template<typename X>
    requires is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>
[[nodiscard]] inline auto quad_swap_x(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::QUAD_SWAP_X,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>
[[nodiscard]] inline auto quad_swap_y(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::QUAD_SWAP_Y,
            {LUISA_EXPR(value)}));
}

template<typename X>
    requires is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>
[[nodiscard]] inline auto quad_swap_diagonal(X &&value) {
    using T = expr_value_t<X>;
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::QUAD_SWAP_DIAGONAL,
            {LUISA_EXPR(value)}));
}

[[nodiscard]] inline auto quad_all(Expr<bool> value) noexcept {
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::QUAD_ALL,
            {LUISA_EXPR(value)}));
}

[[nodiscard]] inline auto quad_any(Expr<bool> value) noexcept {
    return def<bool>(
        detail::FunctionBuilder::current()->call(
            Type::of<bool>(), CallOp::QUAD_ANY,
            {LUISA_EXPR(value)}));
}

/// Rotate `value` across the subgroup lanes by `delta` (full-subgroup rotate).
template<typename X, typename Y>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>) &&
            is_integral_expr_v<Y>
[[nodiscard]] inline auto warp_rotate(X &&value, Y &&delta) {
    using T = expr_value_t<X>;
    auto offset = cast<uint>(std::forward<Y>(delta));
    return def<T>(
        detail::FunctionBuilder::current()->call(
            Type::of<T>(), CallOp::WARP_ROTATE,
            {LUISA_EXPR(value), LUISA_EXPR(offset)}));
}

/// Rotate `value` within clusters of `cluster_size` lanes (`cluster_size` must
/// be 0 or a compile-time power of two in [1, 128]).
template<typename X, typename Y>
    requires(is_scalar_expr_v<X> || is_vector_expr_v<X> || is_matrix_expr_v<X>) &&
            is_integral_expr_v<Y>
[[nodiscard]] inline auto warp_rotate(X &&value, Y &&delta, uint cluster_size) {
    detail::luisa_compute_validate_cluster_size(cluster_size, true);
    using T = expr_value_t<X>;
    auto offset = cast<uint>(std::forward<Y>(delta));
    auto fb = detail::FunctionBuilder::current();
    auto size = fb->literal(Type::of<uint>(), cluster_size);
    return def<T>(
        fb->call(Type::of<T>(), CallOp::WARP_ROTATE,
                 {LUISA_EXPR(value), LUISA_EXPR(offset), size}));
}

// shader execution reordering
inline void reorder_shader_execution(Expr<uint> hint, Expr<uint> hint_bits) noexcept {
    detail::FunctionBuilder::current()->call(
        CallOp::SHADER_EXECUTION_REORDER,
        {LUISA_EXPR(hint), LUISA_EXPR(hint_bits)});
}

inline void reorder_shader_execution() noexcept {
    reorder_shader_execution(0u, 0u);
}

#undef LUISA_EXPR

  }// namespace dsl

  namespace dsl_detail {
  // $if_assume / $elif_assume condition helper: wraps the condition in
  // expect(cond, expected) so branch layout is guided without the UB contract
  // of OpAssumeTrueKHR (which would let the optimizer delete $elif_assume and
  // $else). Defaults to expecting true when no second argument is given.
  template<typename C>
  [[nodiscard]] inline auto assume_branch_cond(C &&cond) noexcept {
      auto value = dsl::def<bool>(std::forward<C>(cond));
      return dsl::expect(value, true);
  }

  template<typename C, typename E>
  [[nodiscard]] inline auto assume_branch_cond(C &&cond, E &&expected) noexcept {
      auto value = dsl::def<bool>(std::forward<C>(cond));
      auto expected_value = dsl::def<bool>(std::forward<E>(expected));
      return dsl::expect(value, expected_value);
  }
  }// namespace dsl_detail

  template<typename T>
  void Local<T>::requires_grad() const noexcept {
    dsl::requires_grad(*this);
}

template<typename T>
void Local<T>::backward() const noexcept {
    dsl::backward(*this);
}

template<typename T>
void Local<T>::backward(const Local<T> &grad) const noexcept {
    dsl::backward(*this, grad);
}

template<typename T>
Local<T> Local<T>::grad() const noexcept {
    return dsl::grad(*this);
}

template<typename T>
Local<T> Local<T>::detach() const noexcept {
    return dsl::detach(*this);
}

}// namespace luisa::compute
