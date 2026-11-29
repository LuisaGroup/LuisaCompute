#include "emit.h"

#include <array>

#include <luisa/core/stl/format.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/thread_group.h>

// M3b: the compute-shader thread-group surface.
//
// `dx.op.wave*` intrinsics take and return *scalars*, so every collective is
// scalarized first: a vector value is split into its lanes (and a matrix into its
// columns, then their lanes) and reassembled afterwards, exactly like the M2c math
// surface. The shapes the DXIL operations really have are:
//
//   WaveIsFirstLane()                -> i1
//   WaveGetLaneIndex() / Count()     -> i32
//   WaveActiveBallot(i1)             -> { i32, i32, i32, i32 }
//   WaveAllTrue / WaveAnyTrue(i1)    -> i1
//   WaveActiveAllEqual(T)            -> i1
//   WaveActiveBit(T, i8 kind)        -> T
//   WaveActiveOp(T, i8, i8)          -> T
//   WavePrefixOp(T, i8, i8)          -> T
//   WaveAllBitCount(i1) / Prefix(i1) -> i32
//   WaveReadLaneAt(T, i32)           -> T
//   WaveReadLaneFirst(T)             -> T
//   QuadOp(T, i8)                    -> T
//
// `WARP_FIRST_ACTIVE_LANE` has no direct intrinsic in any shader model below 6.9,
// so it is the ballot of `true` followed by a cascading `firstbitLo` over the four
// result words - the standard portable formulation of "index of the lowest active
// lane".
namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

// `dx.op.waveActiveOp` / `dx.op.wavePrefixOp` kind tables (`hlsl::DXIL::WaveOpKind`).
constexpr auto kWaveOpSum = 0u;
constexpr auto kWaveOpProduct = 1u;
constexpr auto kWaveOpMin = 2u;
constexpr auto kWaveOpMax = 3u;

// `hlsl::DXIL::WaveBitOpKind`.
constexpr auto kWaveBitAnd = 0u;
constexpr auto kWaveBitOr = 1u;
constexpr auto kWaveBitXor = 2u;

// `hlsl::DXIL::SignedOpKind`: floating-point and signed integer operands use
// `Signed`, unsigned integers use `Unsigned`.
constexpr auto kSignedOpSigned = 0u;
constexpr auto kSignedOpUnsigned = 1u;

// `hlsl::DXIL::QuadOpKind`.
constexpr auto kQuadOpAcrossX = 0u;
constexpr auto kQuadOpAcrossY = 1u;

}// namespace

bool DxilCodegenContext::has_uav_resources() const noexcept {
    for (auto &&entry : _resources.resources) {
        if (entry.kind == DxilResourceKind::BufferUAV ||
            entry.kind == DxilResourceKind::TextureUAV) {
            return true;
        }
    }
    return false;
}

luisa::dxil::ValueId DxilCodegenContext::emit_wave_scalar_op(
    luisa::dxil::DxilOpCode op, luisa::dxil::TypeId overload_type,
    luisa::span<const luisa::dxil::ValueId> args) noexcept {
    // Every emitted `dx.op.wave*`/`quadOp` intrinsic is a real dependency on the
    // device wave-operation capability.
    _required_features |= DxilTargetFeatureMask::WaveOps;
    auto value = _builder.create_wave_op(op, overload_type, args);
    if (!value) {
        add_error("codegen",
                  luisa::format("failed to emit the DXIL wave operation {}",
                                luisa::dxil::to_uint(op)));
    }
    return value;
}

luisa::dxil::ValueId DxilCodegenContext::emit_clock(
    const xir::Instruction *instruction) noexcept {
    // `dx.op.cycleCounterLegacy` returns `{ i32, i32 }` (lo, hi); the Luisa clock is
    // the unsigned 64-bit `(hi << 32) | lo`, i.e. the same value a native 64-bit
    // cycle counter would report as long as the counter itself does not wrap.
    auto void_type = _builder.make_void_type();
    auto counter = _builder.create_dxil_op(luisa::dxil::DxilOpCode::CycleCounterLegacy,
                                           void_type, {});
    if (!counter) {
        add_error_at(instruction, "failed to emit the DXIL cycle counter");
        return {};
    }
    auto lo = extract_value_at(counter, 0u);
    auto hi = extract_value_at(counter, 1u);
    if (!lo || !hi) {
        add_error_at(instruction, "failed to read the DXIL cycle counter words");
        return {};
    }
    auto i64 = _builder.make_int_type(64u);
    auto lo64 = _builder.create_cast(luisa::dxil::CastOp::ZExt, lo, i64);
    auto hi64 = _builder.create_cast(luisa::dxil::CastOp::ZExt, hi, i64);
    if (!lo64 || !hi64) {
        add_error_at(instruction, "failed to widen the DXIL cycle counter");
        return {};
    }
    auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl, hi64,
                                          _builder.make_int_constant(64u, 32u));
    if (!shifted) {
        add_error_at(instruction, "failed to assemble the DXIL cycle counter");
        return {};
    }
    return _builder.create_bin_op(luisa::dxil::BinaryOp::Or, lo64, shifted);
}

luisa::dxil::ValueId DxilCodegenContext::emit_thread_group_op(
    const xir::Instruction *instruction) noexcept {
    auto *group = static_cast<const xir::ThreadGroupInst *>(instruction);
    auto op = group->op();
    auto *result_type = group->type();
    auto void_type = _builder.make_void_type();
    auto i32 = _builder.make_int_type(32u);
    auto i8 = _builder.make_int_type(8u);
    auto i1 = _builder.make_bool_type();

    // Applies `scalar_op` to every scalar leaf of `value` and rebuilds the shape of
    // `result_type`. `operand_type` drives the decomposition, so a collective that
    // returns one bool per lane (WARP_ACTIVE_ALL_EQUAL) can assemble a `boolN` from
    // `i1` lanes.
    auto map_value = [&](auto &&self, luisa::dxil::ValueId value,
                         const Type *operand_type, const Type *shape_type,
                         auto &&scalar_op) -> luisa::dxil::ValueId {
        if (!value || operand_type == nullptr || shape_type == nullptr) { return {}; }
        if (operand_type->is_scalar()) { return scalar_op(value); }
        if (operand_type->is_vector()) {
            auto lanes = operand_type->dimension();
            luisa::vector<luisa::dxil::ValueId> mapped;
            mapped.reserve(lanes);
            for (auto i = 0u; i < lanes; ++i) {
                auto lane = _builder.create_extract_element(
                    value, _builder.make_int_constant(32u, i));
                if (!lane) { return {}; }
                auto lane_result = scalar_op(lane);
                if (!lane_result) { return {}; }
                mapped.emplace_back(lane_result);
            }
            auto vector_type = _types.register_type(shape_type);
            if (!vector_type) { return {}; }
            return assemble_lanes(vector_type,
                                  luisa::span<const luisa::dxil::ValueId>{mapped.data(),
                                                                         mapped.size()});
        }
        if (operand_type->is_matrix()) {
            auto columns = operand_type->dimension();
            auto *column_type = Type::vector(operand_type->element(), columns);
            auto array_type = _types.register_type(shape_type);
            if (!array_type || column_type == nullptr) { return {}; }
            auto result = _builder.make_undef(array_type);
            for (auto i = 0u; i < columns; ++i) {
                auto column = extract_value_at(value, i);
                if (!column) { return {}; }
                auto mapped = self(self, column, column_type, column_type, scalar_op);
                if (!mapped) { return {}; }
                result = insert_value_at(result, mapped, i);
                if (!result) { return {}; }
            }
            return result;
        }
        return {};
    };

    // One scalar cross-lane operation on `lane`.
    auto wave = [&](luisa::dxil::DxilOpCode wave_op, luisa::dxil::TypeId overload_type,
                    std::initializer_list<luisa::dxil::ValueId> args) noexcept {
        return emit_wave_scalar_op(
            wave_op, overload_type,
            luisa::span<const luisa::dxil::ValueId>{args.begin(), args.size()});
    };
    auto operand = [&](size_t index) noexcept {
        return index < group->operand_count() ? emit_value(group->operand(index)) :
                                                luisa::dxil::ValueId{};
    };
    auto operand_type = [&](size_t index) noexcept -> const Type * {
        auto *value = index < group->operand_count() ? group->operand(index) : nullptr;
        return value == nullptr ? nullptr : value->type();
    };
    auto i8_constant = [&](uint32_t value) noexcept {
        return _builder.make_int_constant(8u, value);
    };

    switch (op) {
        case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER:
            // `dx.op.maybeReorderThread` is only legal in library/ray-generation
            // stages, so the compute profile lowers the hint as a semantic no-op:
            // dropping it preserves every defined result (plan 04 §3.6).
            return {};
        case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK: {
            // A block-wide barrier always publishes the thread-group writes; a
            // block-level UAV write additionally needs the UAV fence of the same
            // group, otherwise the other invocations may still observe the old
            // value through the resource view.
            auto mode = luisa::dxil::BarrierMode::SyncThreadGroup |
                        luisa::dxil::BarrierMode::TGSMFence;
            if (has_uav_resources()) {
                mode |= luisa::dxil::BarrierMode::UAVFenceThreadGroup;
            }
            _builder.create_barrier(mode);
            return {};
        }
        case xir::ThreadGroupOp::RASTER_QUAD_DDX:
        case xir::ThreadGroupOp::RASTER_QUAD_DDY: {
            // `dFdx(x) = x - ddx(x)`, where `ddx` is the neighbour lane's value in the
            // horizontal (`QuadOp` 0) or vertical (`QuadOp` 1) direction of the quad.
            auto value = operand(0u);
            auto *type = operand_type(0u);
            auto *element = type == nullptr ? nullptr : dxil_scalar_element(type);
            if (!value || element == nullptr) {
                add_error_at(instruction, "the quad derivative operand is not available");
                return {};
            }
            auto scalar_type = _types.register_type(element);
            if (!scalar_type) {
                add_error_at(instruction,
                             luisa::format("the quad derivative element '{}' has no DXIL "
                                           "register type",
                                           element->description()));
                return {};
            }
            auto neighbour_kind = i8_constant(op == xir::ThreadGroupOp::RASTER_QUAD_DDX ?
                                                  kQuadOpAcrossX :
                                                  kQuadOpAcrossY);
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane) noexcept {
                                 auto neighbour = wave(luisa::dxil::DxilOpCode::QuadOp,
                                                       scalar_type, {lane, neighbour_kind});
                                 if (!neighbour) { return luisa::dxil::ValueId{}; }
                                 return _builder.create_bin_op(luisa::dxil::BinaryOp::FSub,
                                                               lane, neighbour);
                             });
        }
        case xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE: {
            auto result = wave(luisa::dxil::DxilOpCode::WaveIsFirstLane, void_type, {});
            if (!result) { return {}; }
            return result;
        }
        case xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE: {
            // The ballot of `true` is the mask of every active lane; the first set bit
            // of the four words is the lowest active lane index.
            auto active = _builder.make_bool_constant(true);
            auto ballot = wave(luisa::dxil::DxilOpCode::WaveActiveBallot, void_type,
                               {active});
            if (!ballot) { return {}; }
            std::array<luisa::dxil::ValueId, 4u> words{};
            for (auto i = 0u; i < 4u; ++i) {
                words[i] = extract_value_at(ballot, i);
                if (!words[i]) {
                    add_error_at(instruction, "failed to read the wave ballot word");
                    return {};
                }
            }
            auto first_bit = [&](luisa::dxil::ValueId word) noexcept {
                return _builder.create_dxil_op(
                    luisa::dxil::DxilOpCode::FirstbitLo, i32,
                    luisa::span<const luisa::dxil::ValueId>{&word, 1u});
            };
            // Cascade from the highest word down: `word != 0 ? base + ctz(word) : next`.
            auto result = luisa::dxil::ValueId{};
            for (auto i = 4u; i-- > 0u;) {
                auto bit = first_bit(words[i]);
                if (!bit) {
                    add_error_at(instruction, "failed to locate the first active lane");
                    return {};
                }
                auto offset = static_cast<uint32_t>(i * 32u);
                auto index = offset == 0u ?
                                 bit :
                                 _builder.create_bin_op(luisa::dxil::BinaryOp::Add, bit,
                                                        _builder.make_int_constant(32u,
                                                                                   offset));
                if (!index) { return {}; }
                if (!result) {
                    result = index;
                    continue;
                }
                auto non_zero = _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, words[i],
                                                    _builder.make_int_constant(32u, 0u));
                if (!non_zero) { return {}; }
                result = _builder.create_select(non_zero, index, result);
                if (!result) { return {}; }
            }
            return result;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL:
        case xir::ThreadGroupOp::WARP_ACTIVE_ANY: {
            auto predicate = operand(0u);
            if (!predicate) {
                add_error_at(instruction, "the wave vote predicate is not available");
                return {};
            }
            return wave(op == xir::ThreadGroupOp::WARP_ACTIVE_ALL ?
                            luisa::dxil::DxilOpCode::WaveAllTrue :
                            luisa::dxil::DxilOpCode::WaveAnyTrue,
                        void_type, {predicate});
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            if (!value || type == nullptr) {
                add_error_at(instruction, "the wave all-equal operand is not available");
                return {};
            }
            auto scalar_type = _types.register_type(dxil_scalar_element(type));
            if (!scalar_type) { return {}; }
            return map_value(map_value, value, type, result_type,
                             [&](luisa::dxil::ValueId lane) noexcept {
                                 return wave(luisa::dxil::DxilOpCode::WaveActiveAllEqual,
                                             scalar_type, {lane});
                             });
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK: {
            auto predicate = operand(0u);
            if (!predicate) {
                add_error_at(instruction, "the wave ballot predicate is not available");
                return {};
            }
            auto ballot = wave(luisa::dxil::DxilOpCode::WaveActiveBallot, void_type,
                               {predicate});
            if (!ballot) { return {}; }
            std::array<luisa::dxil::ValueId, 4u> words{};
            for (auto i = 0u; i < 4u; ++i) {
                words[i] = extract_value_at(ballot, i);
                if (!words[i]) {
                    add_error_at(instruction, "failed to read the wave ballot word");
                    return {};
                }
            }
            auto vector_type = _types.register_type(result_type);
            if (!vector_type) { return {}; }
            return assemble_lanes(vector_type,
                                  luisa::span<const luisa::dxil::ValueId>{words.data(),
                                                                         words.size()});
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS: {
            auto predicate = operand(0u);
            if (!predicate) {
                add_error_at(instruction, "the wave bit-count predicate is not "
                                          "available");
                return {};
            }
            return wave(op == xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS ?
                            luisa::dxil::DxilOpCode::WaveAllBitCount :
                            luisa::dxil::DxilOpCode::WavePrefixBitCount,
                        void_type, {predicate});
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR:
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            if (!value || type == nullptr) {
                add_error_at(instruction, "the wave bitwise operand is not available");
                return {};
            }
            auto scalar_type = _types.register_type(dxil_scalar_element(type));
            if (!scalar_type) { return {}; }
            auto kind = i8_constant(op == xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND ?
                                        kWaveBitAnd :
                                    op == xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR ?
                                        kWaveBitOr :
                                        kWaveBitXor);
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane) noexcept {
                                 return wave(luisa::dxil::DxilOpCode::WaveActiveBit,
                                             scalar_type, {lane, kind});
                             });
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
        case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
        case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
        case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
        case xir::ThreadGroupOp::WARP_PREFIX_SUM:
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            auto *element = type == nullptr ? nullptr : dxil_scalar_element(type);
            if (!value || element == nullptr) {
                add_error_at(instruction, "the wave arithmetic operand is not "
                                          "available");
                return {};
            }
            auto scalar_type = _types.register_type(element);
            if (!scalar_type) { return {}; }
            auto kind = i8_constant(
                op == xir::ThreadGroupOp::WARP_ACTIVE_SUM ||
                        op == xir::ThreadGroupOp::WARP_PREFIX_SUM ?
                    kWaveOpSum :
                op == xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT ||
                        op == xir::ThreadGroupOp::WARP_PREFIX_PRODUCT ?
                    kWaveOpProduct :
                op == xir::ThreadGroupOp::WARP_ACTIVE_MIN ?
                    kWaveOpMin :
                    kWaveOpMax);
            // Floating-point and signed integer operands use `SignedOpKind::Signed`;
            // an unsigned integer must use `Unsigned`, otherwise a min/max would
            // compare the operands as signed values.
            auto signedness = i8_constant(
                element->is_uint() ? kSignedOpUnsigned : kSignedOpSigned);
            auto is_prefix = op == xir::ThreadGroupOp::WARP_PREFIX_SUM ||
                             op == xir::ThreadGroupOp::WARP_PREFIX_PRODUCT;
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane) noexcept {
                                 return wave(is_prefix ?
                                                 luisa::dxil::DxilOpCode::WavePrefixOp :
                                                 luisa::dxil::DxilOpCode::WaveActiveOp,
                                             scalar_type, {lane, kind, signedness});
                             });
        }
        case xir::ThreadGroupOp::WARP_READ_LANE: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            auto lane_index = operand(1u);
            if (!value || type == nullptr || !lane_index) {
                add_error_at(instruction, "the wave lane-read operands are not "
                                          "available");
                return {};
            }
            auto scalar_type = _types.register_type(dxil_scalar_element(type));
            if (!scalar_type) { return {}; }
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane) noexcept {
                                 return wave(luisa::dxil::DxilOpCode::WaveReadLaneAt,
                                             scalar_type, {lane, lane_index});
                             });
        }
        case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            if (!value || type == nullptr) {
                add_error_at(instruction, "the wave lane-read operand is not "
                                          "available");
                return {};
            }
            auto scalar_type = _types.register_type(dxil_scalar_element(type));
            if (!scalar_type) { return {}; }
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane) noexcept {
                                 return wave(luisa::dxil::DxilOpCode::WaveReadLaneFirst,
                                             scalar_type, {lane});
                             });
        }
        default: break;
    }
    auto info = classify_thread_group_op(op);
    add_error_at(instruction,
                 info.known() ?
                     luisa::format("thread-group operation '{}' is not supported by the "
                                   "native DXIL profile: {}",
                                   xir::to_string(op), info.reason) :
                     luisa::format("unknown thread-group operation {}",
                                   static_cast<uint32_t>(op)));
    return {};
}

}// namespace lc::dxil