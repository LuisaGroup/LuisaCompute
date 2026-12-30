#include "emit.h"

#include <array>

#include <luisa/core/stl/format.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/thread_group.h>

// M3b: the compute and raster-stage thread-group surface.
//
// Stage legality (DXIL `OP::GetMinShaderModelAndMask` in the vendored
// `DxilOperations.cpp`):
//  * `dx.op.wave*` (WaveGetLaneIndex/Count, WaveIsFirstLane/Active*, WavePrefix*,
//    WaveReadLane*, WaveActiveBallot) and the SM 6.5 WaveMatch/WaveMultiPrefix*
//    intrinsics are legal in vertex, pixel and compute stages from SM 6.0.
//  * `dx.op.quadReadLaneAt` / `dx.op.quadOp` and the SM 6.7 `dx.op.quadVote`
//    are legal in pixel and compute stages, never in a vertex shader.
//  * `dx.op.getGroupWaveIndex/Count` (SM 6.10) and the thread-group barrier are
//    compute/mesh/amplification/node-only; the raster pipelines reject them.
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
//   QuadReadLaneAt(T, i32)           -> T
//   QuadVote(i1, i8)                 -> i1          (SM 6.7+)
//   WaveMatch(T)                     -> { i32, i32, i32, i32 } (SM 6.5+)
//   WaveMultiPrefixOp(T, i32 x4, i8, i8) -> T       (SM 6.5+)
//   WaveMultiPrefixBitCount(i1, i32 x4)  -> i32     (SM 6.5+)
//   GetGroupWaveIndex() / Count()    -> i32          (SM 6.10+)
//
// `WARP_FIRST_ACTIVE_LANE` has no direct intrinsic in any shader model below 6.9,
// so it is the ballot of `true` followed by a cascading `firstbitLo` over the four
// result words - the standard portable formulation of "index of the lowest active
// lane". `WARP_LAST_ACTIVE_LANE` / `WARP_BALLOT_FIND_MSB` use the mirror cascading
// `firstbitHi` (which is the leading-zero count for a non-zero word and reports
// `0xffffffff` for a zero word, so the candidate index is `32 * w + 31 - clz`).
//
// Extended element types (`int8`/`uint8` and `bfloat16`) are widened before the
// scalar intrinsic and narrowed afterwards: 8-bit integers through the canonical
// `sext`/`zext` 32-bit image (`widen_8bit_to_word`), BF16 payloads through the
// exact binary32 conversion pair (`emit_bf16_to_f32` / `emit_f32_to_bf16`) for the
// arithmetic/comparison collectives. Bit-preserving collectives (`WaveReadLaneAt`,
// `QuadReadLaneAt`, `QuadOp`, rotate, match) keep the 16-bit BF16 payload in its
// `i16` register. Sub-byte quantized types (`int4`/`fp4`) and FP8 stay rejected by
// the dialect validator.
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
constexpr auto kQuadOpDiagonal = 2u;

// `hlsl::DXIL::WaveMultiPrefixOpKind`.
constexpr auto kWaveMultiPrefixSum = 0u;
constexpr auto kWaveMultiPrefixAnd = 1u;
constexpr auto kWaveMultiPrefixOr = 2u;
constexpr auto kWaveMultiPrefixXor = 3u;
constexpr auto kWaveMultiPrefixProduct = 4u;

[[nodiscard]] luisa::dxil::ValueId dxil_int_constant(luisa::dxil::Builder &builder,
                                                     uint32_t bit_width, uint64_t value) noexcept {
    return builder.make_int_constant(bit_width, value);
}

[[nodiscard]] luisa::dxil::ValueId dxil_firstbit_hi(luisa::dxil::Builder &builder,
                                                    luisa::dxil::TypeId i32,
                                                    luisa::dxil::ValueId word) noexcept {
    return builder.create_dxil_op(luisa::dxil::DxilOpCode::FirstbitHi, i32,
                                  luisa::span<const luisa::dxil::ValueId>{&word, 1u});
}

// Extracts the four 32-bit words of a `{ i32, i32, i32, i32 }` ballot struct.
[[nodiscard]] std::array<luisa::dxil::ValueId, 4u>
ballot_words_from_struct(luisa::dxil::Builder &builder,
                         luisa::dxil::ValueId ballot) noexcept {
    std::array<luisa::dxil::ValueId, 4u> words{};
    for (auto i = 0u; i < 4u; ++i) {
        auto indices = std::array<uint32_t, 1u>{i};
        words[i] = builder.create_extract_value(
            ballot, luisa::span<const uint32_t>{indices.data(), indices.size()});
        if (!words[i]) { return {}; }
    }
    return words;
}

// Extracts the four lanes of a `<4 x i32>` (Luisa `uint4`) register value.
[[nodiscard]] std::array<luisa::dxil::ValueId, 4u>
vector_words_from_value(luisa::dxil::Builder &builder,
                        luisa::dxil::ValueId value) noexcept {
    std::array<luisa::dxil::ValueId, 4u> words{};
    for (auto i = 0u; i < 4u; ++i) {
        words[i] = builder.create_extract_element(
            value, builder.make_int_constant(32u, i));
        if (!words[i]) { return {}; }
    }
    return words;
}

// One bit of a 128-bit ballot value whose four words are already extracted. A
// lane index outside [0, 128) yields false (the caller's bounds check).
[[nodiscard]] luisa::dxil::ValueId
ballot_bit_from_words(luisa::dxil::Builder &builder,
                      const std::array<luisa::dxil::ValueId, 4u> &words,
                      luisa::dxil::ValueId lane) noexcept {
    if (!lane || !words[0] || !words[1] || !words[2] || !words[3]) { return {}; }
    auto word_index = builder.create_bin_op(luisa::dxil::BinaryOp::LShr, lane,
                                            dxil_int_constant(builder, 32u, 5u));
    auto bit_index = builder.create_bin_op(luisa::dxil::BinaryOp::And, lane,
                                           dxil_int_constant(builder, 32u, 31u));
    if (!word_index || !bit_index) { return {}; }
    auto select_word = [&](uint32_t target, luisa::dxil::ValueId next) noexcept {
        auto is_target = builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, word_index,
                                            dxil_int_constant(builder, 32u, target));
        return builder.create_select(is_target, words[target], next);
    };
    auto word = select_word(2u, words[3]);
    if (!word) { return {}; }
    word = select_word(1u, word);
    if (!word) { return {}; }
    word = select_word(0u, word);
    if (!word) { return {}; }
    auto shifted = builder.create_bin_op(luisa::dxil::BinaryOp::LShr, word, bit_index);
    if (!shifted) { return {}; }
    auto bit = builder.create_cmp(luisa::dxil::CmpPred::ICmpNE,
                                  builder.create_bin_op(luisa::dxil::BinaryOp::And, shifted,
                                                        dxil_int_constant(builder, 32u, 1u)),
                                  dxil_int_constant(builder, 32u, 0u));
    if (!bit) { return {}; }
    auto in_bounds = builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, word_index,
                                        dxil_int_constant(builder, 32u, 4u));
    if (!in_bounds) { return {}; }
    return builder.create_select(in_bounds, bit, builder.make_bool_constant(false));
}

// Index (0..127) of the highest set bit of a 128-bit mask held as four 32-bit
// words; zero when the mask is empty. `firstbithi` is the *leading-zero* count
// (0xffffffff for a zero word), so the highest set bit is `31 - clz`.
[[nodiscard]] luisa::dxil::ValueId
highest_bit_from_words(luisa::dxil::Builder &builder, luisa::dxil::TypeId i32,
                       const std::array<luisa::dxil::ValueId, 4u> &words) noexcept {
    auto result = dxil_int_constant(builder, 32u, 0u);
    for (auto i = 0u; i < 4u; ++i) {
        if (!words[i]) { return {}; }
        auto clz = dxil_firstbit_hi(builder, i32, words[i]);
        if (!clz) { return {}; }
        auto candidate = builder.create_bin_op(
            luisa::dxil::BinaryOp::Sub,
            dxil_int_constant(builder, 32u, 32u * i + 31u), clz);
        if (!candidate) { return {}; }
        auto non_zero = builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, clz,
                                           dxil_int_constant(builder, 32u, 0xffffffffu));
        if (!non_zero) { return {}; }
        result = builder.create_select(non_zero, candidate, result);
        if (!result) { return {}; }
    }
    return result;
}

// Bits `[base, base + 32)` whose lane index is `< count` (`count` is a 32-bit
// unsigned lane count or index). The shift is clamped to 31 and the all-ones
// word is selected separately, so no shift amount ever reaches the 32-bit
// width (which would be undefined behaviour in LLVM/DXIL).
[[nodiscard]] luisa::dxil::ValueId
prefix_word_mask(luisa::dxil::Builder &builder, luisa::dxil::ValueId count,
                 uint32_t base) noexcept {
    if (!count) { return {}; }
    auto c = [&](uint64_t v) noexcept {
        return dxil_int_constant(builder, 32u, v);
    };
    auto le_base = builder.create_cmp(luisa::dxil::CmpPred::ICmpULE, count, c(base));
    auto diff = builder.create_bin_op(luisa::dxil::BinaryOp::Sub, count, c(base));
    auto ge_32 = builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE, diff, c(32u));
    if (!le_base || !diff || !ge_32) { return {}; }
    auto shift = builder.create_select(ge_32, c(31u), diff);
    if (!shift) { return {}; }
    auto shifted = builder.create_bin_op(luisa::dxil::BinaryOp::Shl, c(1u), shift);
    if (!shifted) { return {}; }
    auto partial = builder.create_bin_op(luisa::dxil::BinaryOp::Sub, shifted, c(1u));
    if (!partial) { return {}; }
    auto full_or_partial = builder.create_select(ge_32, c(0xffffffffu), partial);
    if (!full_or_partial) { return {}; }
    return builder.create_select(le_base, c(0u), full_or_partial);
}

// The one-hot word of a lane index `lid` (bits in `[base, base + 32)`).
[[nodiscard]] luisa::dxil::ValueId
eq_word_mask(luisa::dxil::Builder &builder, luisa::dxil::ValueId lid,
             uint32_t base) noexcept {
    if (!lid) { return {}; }
    auto c = [&](uint64_t v) noexcept {
        return dxil_int_constant(builder, 32u, v);
    };
    auto word_index = builder.create_bin_op(luisa::dxil::BinaryOp::LShr, lid, c(5u));
    auto bit_index = builder.create_bin_op(luisa::dxil::BinaryOp::And, lid, c(31u));
    if (!word_index || !bit_index) { return {}; }
    auto one_hot = builder.create_bin_op(luisa::dxil::BinaryOp::Shl, c(1u), bit_index);
    if (!one_hot) { return {}; }
    auto is_target_word = builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, word_index,
                                             c(base / 32u));
    if (!is_target_word) { return {}; }
    return builder.create_select(is_target_word, one_hot, c(0u));
}

template<typename Predicate>
[[nodiscard]] luisa::dxil::ValueId
make_lane_mask_words(luisa::dxil::Builder &builder, luisa::dxil::ValueId lid,
                     luisa::dxil::ValueId lane_count, Predicate &&skip_word) noexcept {
    auto i32 = builder.make_int_type(32u);
    auto c = [&](uint64_t v) noexcept {
        return dxil_int_constant(builder, 32u, v);
    };
    std::array<luisa::dxil::ValueId, 4u> words{};
    for (auto i = 0u; i < 4u; ++i) {
        auto base = i * 32u;
        auto word = skip_word(lid, base);
        if (!word) { return {}; }
        auto valid = prefix_word_mask(builder, lane_count, base);
        if (!valid) { return {}; }
        words[i] = builder.create_bin_op(luisa::dxil::BinaryOp::And, word, valid);
        if (!words[i]) { return {}; }
    }
    auto vector_type = builder.make_vector_type(i32, 4u);
    auto result = builder.make_undef(vector_type);
    if (!result) { return {}; }
    for (auto i = 0u; i < 4u; ++i) {
        result = builder.create_insert_element(result, words[i], c(i));
        if (!result) { return {}; }
    }
    return result;
}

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
    // device wave-operation capability. The dialect validator rejects a wave op
    // on a target with `enable_wave_ops == false`; fail closed here too so a
    // direct emission path (including the native raster stages) can never build
    // an unsupported wave module.
    if (!_target.enable_wave_ops) {
        add_error("codegen",
                  luisa::format("the DXIL wave operation {} requires wave-operation support, "
                                "but the native XIR-to-DXIL target has enable_wave_ops == false",
                                luisa::dxil::to_uint(op)));
        return {};
    }
    _required_features |= DxilTargetFeatureMask::WaveOps;
    auto value = _builder.create_wave_op(op, overload_type, args);
    if (!value) {
        add_error("codegen",
                  luisa::format("failed to emit the DXIL wave operation {}",
                                luisa::dxil::to_uint(op)));
    }
    return value;
}

luisa::dxil::ValueId DxilCodegenContext::emit_ballot_bit_extract(
    luisa::dxil::ValueId mask_words, luisa::dxil::ValueId lane) noexcept {
    auto words = vector_words_from_value(_builder, mask_words);
    if (!words[0]) {
        add_error("codegen", "failed to read the wave ballot mask words");
        return {};
    }
    return ballot_bit_from_words(_builder, words, lane);
}

luisa::dxil::ValueId DxilCodegenContext::emit_warp_lane_mask_lt(
    luisa::dxil::ValueId lid, luisa::dxil::ValueId lane_count) noexcept {
    return make_lane_mask_words(
        _builder, lid, lane_count,
        [&](luisa::dxil::ValueId v, uint32_t base) noexcept {
            return prefix_word_mask(_builder, v, base);
        });
}

luisa::dxil::ValueId DxilCodegenContext::emit_warp_lane_mask(
    xir::DerivedSpecialRegisterTag tag, luisa::dxil::ValueId lid,
    luisa::dxil::ValueId lane_count) noexcept {
    if (!lid || !lane_count) {
        add_error("codegen", "the wave lane index/count is not available");
        return {};
    }
    auto i32 = _builder.make_int_type(32u);
    auto c = [&](uint64_t v) noexcept {
        return dxil_int_constant(_builder, 32u, v);
    };
    auto le_count = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, lid, c(1u));
    if (!le_count) {
        add_error("codegen", "failed to compute the inclusive lane bound");
        return {};
    }
    auto less_than = [&]() noexcept {
        return make_lane_mask_words(
            _builder, lid, lane_count,
            [&](luisa::dxil::ValueId v, uint32_t base) noexcept {
                return prefix_word_mask(_builder, v, base);
            });
    };
    auto less_equal = [&]() noexcept {
        return make_lane_mask_words(
            _builder, lid, lane_count,
            [&](luisa::dxil::ValueId, uint32_t base) noexcept {
                return prefix_word_mask(_builder, le_count, base);
            });
    };
    auto complement_masked = [&](luisa::dxil::ValueId source) noexcept -> luisa::dxil::ValueId {
        if (!source) { return {}; }
        auto words = vector_words_from_value(_builder, source);
        if (!words[0]) { return {}; }
        std::array<luisa::dxil::ValueId, 4u> out{};
        for (auto i = 0u; i < 4u; ++i) {
            auto inverted = _builder.create_unary_op(luisa::dxil::UnaryOp::Not, words[i]);
            auto valid = prefix_word_mask(_builder, lane_count, i * 32u);
            if (!inverted || !valid) { return {}; }
            out[i] = _builder.create_bin_op(luisa::dxil::BinaryOp::And, inverted, valid);
            if (!out[i]) { return {}; }
        }
        auto vector_type = _builder.make_vector_type(i32, 4u);
        auto result = _builder.make_undef(vector_type);
        if (!result) { return {}; }
        for (auto i = 0u; i < 4u; ++i) {
            result = _builder.create_insert_element(result, out[i], c(i));
            if (!result) { return {}; }
        }
        return result;
    };
    switch (tag) {
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ:
            return make_lane_mask_words(
                _builder, lid, lane_count,
                [&](luisa::dxil::ValueId v, uint32_t base) noexcept {
                    return eq_word_mask(_builder, v, base);
                });
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LT:
            return less_than();
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LE:
            return less_equal();
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GT:
            return complement_masked(less_equal());
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GE:
            return complement_masked(less_than());
        default:
            add_error("codegen", "unexpected special register in the lane-mask builder");
            return {};
    }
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
    auto f32 = _builder.make_float_type(32u);

    // Applies `scalar_op` to every scalar leaf of `value` and rebuilds the shape of
    // `result_type`. `operand_type` drives the decomposition, so a collective that
    // returns one bool per lane (WARP_ACTIVE_ALL_EQUAL) can assemble a `boolN` from
    // `i1` lanes. Arrays, cooperative vectors and structures are walked recursively
    // so `WARP_READ_LANE*` never silently drops an aggregate operand.
    auto map_value = [&](auto &&self, luisa::dxil::ValueId value,
                         const Type *operand_type, const Type *shape_type,
                         auto &&scalar_op) -> luisa::dxil::ValueId {
        if (!value || operand_type == nullptr || shape_type == nullptr) { return {}; }
        if (operand_type->is_scalar()) { return scalar_op(value, operand_type); }
        if (operand_type->is_vector()) {
            auto lanes = operand_type->dimension();
            auto *element_type = operand_type->element();
            if (element_type == nullptr) { return {}; }
            luisa::vector<luisa::dxil::ValueId> mapped;
            mapped.reserve(lanes);
            for (auto i = 0u; i < lanes; ++i) {
                auto lane = _builder.create_extract_element(
                    value, _builder.make_int_constant(32u, i));
                if (!lane) { return {}; }
                auto lane_result = scalar_op(lane, element_type);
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
        if (operand_type->is_array() || operand_type->is_cooperative_vector()) {
            auto count = operand_type->dimension();
            auto *element_type = operand_type->element();
            if (!(shape_type->is_array() || shape_type->is_cooperative_vector() ||
                  shape_type->is_vector() || shape_type->is_matrix() ||
                  shape_type->is_scalar() || shape_type->is_structure())) {
                return {};
            }
            auto *shape_element_type = shape_type->is_structure() ? nullptr : shape_type->element();
            if (element_type == nullptr || shape_element_type == nullptr) { return {}; }
            auto result_type = _types.register_type(shape_type);
            if (!result_type) { return {}; }
            auto result = _builder.make_undef(result_type);
            for (auto i = 0u; i < count; ++i) {
                auto element = extract_value_at(value, i);
                if (!element) { return {}; }
                auto mapped = self(self, element, element_type, shape_element_type, scalar_op);
                if (!mapped) { return {}; }
                result = insert_value_at(result, mapped, i);
                if (!result) { return {}; }
            }
            return result;
        }
        if (operand_type->is_structure()) {
            auto members = operand_type->members();
            if (!shape_type->is_structure()) { return {}; }
            auto shape_members = shape_type->members();
            if (shape_members.size() != members.size()) { return {}; }
            auto result_type = _types.register_type(shape_type);
            if (!result_type) { return {}; }
            auto result = _builder.make_undef(result_type);
            for (auto i = 0u; i < members.size(); ++i) {
                auto member = extract_value_at(value, i);
                if (!member) { return {}; }
                auto mapped = self(self, member, members[i], shape_members[i], scalar_op);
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
    auto dx_op = [&](luisa::dxil::DxilOpCode code, luisa::dxil::TypeId overload_type,
                     std::initializer_list<luisa::dxil::ValueId> args) noexcept {
        auto value = _builder.create_dxil_op(
            code, overload_type,
            luisa::span<const luisa::dxil::ValueId>{args.begin(), args.size()});
        if (!value) {
            add_error_at(instruction,
                         luisa::format("failed to emit the DXIL operation {}",
                                       luisa::dxil::to_uint(code)));
        }
        return value;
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
    auto u32_constant = [&](uint32_t value) noexcept {
        return _builder.make_int_constant(32u, value);
    };
    auto bool_constant = [&](bool value) noexcept {
        return _builder.make_bool_constant(value);
    };
    auto wave_lane_index = [&]() noexcept {
        return wave(luisa::dxil::DxilOpCode::WaveGetLaneIndex, void_type, {});
    };
    auto wave_lane_count = [&]() noexcept {
        return wave(luisa::dxil::DxilOpCode::WaveGetLaneCount, void_type, {});
    };
    auto active_ballot_words = [&]() noexcept {
        auto ballot = wave(luisa::dxil::DxilOpCode::WaveActiveBallot, void_type,
                           {bool_constant(true)});
        if (!ballot) {
            add_error_at(instruction, "failed to emit the active-lane ballot");
            return std::array<luisa::dxil::ValueId, 4u>{};
        }
        auto words = ballot_words_from_struct(_builder, ballot);
        if (!words[0]) {
            add_error_at(instruction, "failed to read the active-lane ballot words");
        }
        return words;
    };
    // `dx.op.fmin/fmax/imin/imax/umin/umax` are ordinary DXIL binary operations,
    // not wave intrinsics.
    auto minmax_op = [&](bool is_min, bool is_float, bool is_unsigned,
                         luisa::dxil::TypeId overload_type, luisa::dxil::ValueId a,
                         luisa::dxil::ValueId b) noexcept {
        auto code = is_float ? (is_min ? luisa::dxil::DxilOpCode::FMin :
                                        luisa::dxil::DxilOpCode::FMax) :
                     is_unsigned ? (is_min ? luisa::dxil::DxilOpCode::UMin :
                                            luisa::dxil::DxilOpCode::UMax) :
                                   (is_min ? luisa::dxil::DxilOpCode::IMin :
                                            luisa::dxil::DxilOpCode::IMax);
        return dx_op(code, overload_type, {a, b});
    };
    // Neutral working constant: kind 0 = zero, 1 = one, 2 = all ones.
    auto work_constant = [&](uint32_t kind, bool is_float,
                             uint32_t bits) noexcept -> luisa::dxil::ValueId {
        if (is_float) {
            if (bits == 16u) {
                return _builder.make_float16_bits_constant(kind == 0u ? 0u : 0x3c00u);
            }
            if (bits == 32u) {
                return _builder.make_float32_bits_constant(kind == 0u ? 0u : 0x3f800000u);
            }
            if (bits == 64u) {
                return _builder.make_float64_bits_constant(kind == 0u ? 0ull : 0x3ff0000000000000ull);
            }
            return {};
        }
        uint64_t value = 0ull;
        if (kind == 1u) {
            value = 1ull;
        } else if (kind == 2u) {
            value = bits >= 64u ? ~0ull : ((1ull << bits) - 1ull);
        }
        return _builder.make_int_constant(bits, value);
    };

    // Runs `scalar_op(working_value, overload_type, is_unsigned, is_float, bits)` on
    // one scalar lane after applying the extended-type policy:
    //  * `int8`/`uint8`: `sext`/`zext` to the 32-bit canonical working image, the
    //    operation on `i32`, then narrow back (`trunc`/canonical re-normalization);
    //  * `bfloat16` with `widen_bf16 == true`: widen the 16-bit payload to binary32,
    //    operate on `f32`, then round-to-nearest-even back to the payload;
    //  * everything else (including bit-preserving BF16 payload moves): operate on
    //    the register type directly.
    auto map_scalar_wave = [&](luisa::dxil::ValueId lane, const Type *lane_type,
                               bool widen_bf16, bool narrow_result,
                               auto &&scalar_op) noexcept -> luisa::dxil::ValueId {
        if (!lane || lane_type == nullptr) { return {}; }
        if (dxil_is_8bit_integer(lane_type)) {
            auto wide = widen_8bit_to_word(lane, lane_type);
            if (!wide) {
                add_error_at(instruction, "failed to widen an 8-bit wave operand");
                return {};
            }
            auto result = scalar_op(wide, i32, lane_type->is_uint(), false, 32u);
            if (!result) { return {}; }
            return narrow_result ? narrow_working_to_register(result, lane_type) : result;
        }
        if (widen_bf16 && lane_type->is_bfloat16()) {
            auto wide = emit_bf16_to_f32(lane, lane_type);
            if (!wide) {
                add_error_at(instruction, "failed to widen a bfloat16 wave operand");
                return {};
            }
            auto result = scalar_op(wide, f32, false, true, 32u);
            if (!result) { return {}; }
            return narrow_result ? emit_f32_to_bf16(result, lane_type) : result;
        }
        auto scalar_type = _types.register_type(lane_type);
        if (!scalar_type) {
            add_error_at(instruction,
                         luisa::format("the wave operand element '{}' has no DXIL register type",
                                       lane_type->description()));
            return {};
        }
        return scalar_op(lane, scalar_type, lane_type->is_uint(),
                         dxil_has_float_register(lane_type),
                         dxil_scalar_bit_width(lane_type));
    };

    // Extracts the four mask words of a `uint4` operand.
    auto mask_words_operand = [&](size_t index, std::array<luisa::dxil::ValueId, 4u> &words) noexcept {
        auto mask_value = operand(index);
        if (!mask_value) {
            add_error_at(instruction, "the 128-bit ballot/mask operand is not available");
            return false;
        }
        words = vector_words_from_value(_builder, mask_value);
        if (!words[0]) {
            add_error_at(instruction, "failed to read the 128-bit ballot/mask operand words");
            return false;
        }
        return true;
    };

    switch (op) {
        case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER:
            // `dx.op.maybeReorderThread` is only legal in library/ray-generation
            // stages, so the compute profile lowers the hint as a semantic no-op:
            // dropping it preserves every defined result (plan 04 §3.6).
            // `raster_stage.h` accepts the hint as a staging no-op in raster
            // stages as well, so it is dropped there too.
            return {};
        case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK: {
            if (_raster) {
                add_error_at(instruction,
                             "the thread-group barrier (`SYNCHRONIZE_BLOCK`) is not available in "
                             "a raster stage: a vertex/pixel shader has no thread group or TGSM");
                return {};
            }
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
        case xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP: {
            // -------------------------------------------------------------------
            // `sync_subgroup()` on DXIL: wave-reconvergence marker / no-op only
            // -------------------------------------------------------------------
            // This is the same documented no-op in compute and raster (VS/PS)
            // stages: the dialect validator and the raster emitter still require
            // `enable_wave_ops` for it (it is a wave-stage operation), but no
            // DXIL instruction is emitted.
            //
            // This is a deliberate, documented no-op and NOT a widened
            // `SyncThreadGroup`:
            //
            //  1. `luisa::dxil::BarrierMode` (`src/ext/dxil_builder/include/
            //     dxil_builder/dxil_types.h`) only defines `SyncThreadGroup`,
            //     `UAVFenceGlobal`, `UAVFenceThreadGroup` and `TGSMFence`. There
            //     is NO wave/subgroup-only execution or memory barrier opcode in
            //     DXIL at any shader model this backend targets, so `dx.op.barrier`
            //     cannot express a subgroup barrier without also synchronizing
            //     every other wave of the thread group.
            //  2. Emitting `SyncThreadGroup` (`GroupMemoryBarrierWithGroupSync`)
            //     here would deadlock whenever `sync_subgroup()` executes under
            //     divergent control flow (only one wave or a subset of the group
            //     reaches the call), which is exactly the legal usage of a wave
            //     barrier. A subgroup sync must never require the whole group.
            //  3. `DxilFinalizeModule` strips LLVM `Attribute::Convergent` from
            //     ordinary instructions/calls and the DXIL wave-operation
            //     metadata relies on `hlsl::OP::IsDxilOpWave` (the opcode range
            //     table in `DxilOperations.cpp`). A plain no-op marker therefore
            //     carries no automatic reconvergence guarantee beyond the language
            //     and validator rules already applied to wave intrinsics.
            //
            // Consequently `SYNCHRONIZE_SUBGROUP` emits no instruction here and
            // provides NO thread-group/global memory fence guarantee: it documents
            // and preserves the program's wave-level ordering intent only.
            //
            // Future upgrade checklist (when DXC/DXIL adds a native wave-only
            // barrier or memory-ordering flag):
            //   [ ] Add/extend the wave barrier mode in `dxil_types.h`
            //       `BarrierMode` (or a new `dx.op` opcode in `dxil_opcodes.h`).
            //   [ ] Confirm the opcode is listed by `hlsl::OP::IsDxilOpWave` (and
            //       remove any local `IsDxilOpWave` assumption if it is not).
            //   [ ] Gate the emission on the exact required validator version
            //       (`validator_minor` / `ShaderModel`) so the DXIL validator
            //       accepts `dx.op.barrier`/the new opcode only on supported
            //       shader models.
            //   [ ] Record a new `DxilTargetFeatureMask` capability bit (and
            //       reconcile it with `FeatureCheck` / `ShaderSerializer`).
            //   [ ] Update `select_required_shader_model` if the opcode needs a
            //       newer shader model, and update the `sync_subgroup` tests
            //       (dialect, codegen and GPU execution) to assert the new
            //       barrier/fence semantics under divergence.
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
            auto neighbour_kind = i8_constant(op == xir::ThreadGroupOp::RASTER_QUAD_DDX ?
                                                  kQuadOpAcrossX :
                                                  kQuadOpAcrossY);
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 auto scalar_type = _types.register_type(lane_type);
                                 if (!scalar_type) {
                                     add_error_at(instruction,
                                                  luisa::format("the quad derivative element '{}' has no DXIL "
                                                                "register type",
                                                                lane_type == nullptr ? "<null>" :
                                                                                       lane_type->description()));
                                     return luisa::dxil::ValueId{};
                                 }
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
        case xir::ThreadGroupOp::WARP_LAST_ACTIVE_LANE: {
            auto words = active_ballot_words();
            if (!words[0]) { return {}; }
            auto result = highest_bit_from_words(_builder, i32, words);
            if (!result) {
                add_error_at(instruction, "failed to locate the last active lane");
            }
            return result;
        }
        case xir::ThreadGroupOp::WARP_BALLOT_FIND_MSB: {
            auto words = std::array<luisa::dxil::ValueId, 4u>{};
            if (!mask_words_operand(0u, words)) { return {}; }
            auto result = highest_bit_from_words(_builder, i32, words);
            if (!result) {
                add_error_at(instruction, "failed to find the highest set bit of the ballot mask");
            }
            return result;
        }
        case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT: {
            auto words = std::array<luisa::dxil::ValueId, 4u>{};
            if (!mask_words_operand(0u, words)) { return {}; }
            auto lane = operand(1u);
            if (!lane) {
                add_error_at(instruction, "the ballot bit-extract lane index is not available");
                return {};
            }
            return ballot_bit_from_words(_builder, words, lane);
        }
        case xir::ThreadGroupOp::WARP_INVERSE_BALLOT: {
            auto words = std::array<luisa::dxil::ValueId, 4u>{};
            if (!mask_words_operand(0u, words)) { return {}; }
            auto lid = wave_lane_index();
            if (!lid) {
                add_error_at(instruction, "failed to read the wave lane index");
                return {};
            }
            return ballot_bit_from_words(_builder, words, lid);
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
        case xir::ThreadGroupOp::QUAD_ALL:
        case xir::ThreadGroupOp::QUAD_ANY: {
            auto predicate = operand(0u);
            if (!predicate) {
                add_error_at(instruction, "the quad vote predicate is not available");
                return {};
            }
            auto is_all = op == xir::ThreadGroupOp::QUAD_ALL;
            // Lower via two `WaveActiveBallot` calls (active mask + predicate mask)
            // instead of `dx.op.quadVote` / `dx.op.quadOp` chains so diagonal-only
            // sparse active quads (e.g. lanes {1, 2} active, {0, 3} inactive) match
            // Vulkan/CUDA active-lane semantics on SM 6.0+ and avoid divergent
            // compute `QuadVote` miscompilations.
            auto active_words = active_ballot_words();
            if (!active_words[0]) { return {}; }
            auto pred_ballot = wave(luisa::dxil::DxilOpCode::WaveActiveBallot, void_type,
                                    {predicate});
            if (!pred_ballot) {
                add_error_at(instruction, "failed to emit the quad vote ballot");
                return {};
            }
            auto pred_words = ballot_words_from_struct(_builder, pred_ballot);
            if (!pred_words[0]) {
                add_error_at(instruction, "failed to read the quad vote ballot words");
                return {};
            }
            auto lane = wave_lane_index();
            if (!lane) { return {}; }
            auto word_index = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, lane,
                                                     u32_constant(5u));
            auto bit_offset = _builder.create_bin_op(luisa::dxil::BinaryOp::And, lane,
                                                     u32_constant(0x1Cu));
            if (!word_index || !bit_offset) { return {}; }
            auto extract_nibble = [&](const std::array<luisa::dxil::ValueId, 4u> &words) noexcept {
                auto select_word = [&](uint32_t target, luisa::dxil::ValueId next) noexcept {
                    auto is_target = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, word_index,
                                                         u32_constant(target));
                    return _builder.create_select(is_target, words[target], next);
                };
                auto word = select_word(2u, words[3]);
                if (!word) { return luisa::dxil::ValueId{}; }
                word = select_word(1u, word);
                if (!word) { return luisa::dxil::ValueId{}; }
                word = select_word(0u, word);
                if (!word) { return luisa::dxil::ValueId{}; }
                auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr, word, bit_offset);
                if (!shifted) { return luisa::dxil::ValueId{}; }
                return _builder.create_bin_op(luisa::dxil::BinaryOp::And, shifted, u32_constant(0xFu));
            };
            auto active_nibble = extract_nibble(active_words);
            auto pred_nibble = extract_nibble(pred_words);
            if (!active_nibble || !pred_nibble) { return {}; }
            auto active_votes = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                       pred_nibble, active_nibble);
            if (!active_votes) { return {}; }
            if (is_all) {
                return _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, active_votes, active_nibble);
            }
            return _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE, active_votes, u32_constant(0u));
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            if (!value || type == nullptr) {
                add_error_at(instruction, "the wave all-equal operand is not available");
                return {};
            }
            return map_value(map_value, value, type, result_type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, true, false,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t) noexcept {
                                         return wave(luisa::dxil::DxilOpCode::WaveActiveAllEqual,
                                                     overload, {v});
                                     });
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
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE: {
            auto predicate = operand(0u);
            if (!predicate) {
                add_error_at(instruction, "the wave bit-count predicate is not "
                                          "available");
                return {};
            }
            auto exclusive = wave(luisa::dxil::DxilOpCode::WavePrefixBitCount,
                                  void_type, {predicate});
            if (!exclusive) { return {}; }
            auto self_bit = _builder.create_select(predicate, u32_constant(1u),
                                                   u32_constant(0u));
            if (!self_bit) { return {}; }
            return _builder.create_bin_op(luisa::dxil::BinaryOp::Add, exclusive, self_bit);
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
            auto kind = i8_constant(op == xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND ?
                                        kWaveBitAnd :
                                    op == xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR ?
                                        kWaveBitOr :
                                        kWaveBitXor);
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, false, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t) noexcept {
                                         return wave(luisa::dxil::DxilOpCode::WaveActiveBit,
                                                     overload, {v, kind});
                                     });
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
            auto is_prefix = op == xir::ThreadGroupOp::WARP_PREFIX_SUM ||
                             op == xir::ThreadGroupOp::WARP_PREFIX_PRODUCT;
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, true, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool is_unsigned,
                                         bool,
                                         uint32_t) noexcept {
                                         // Floating-point and signed integer operands use
                                         // `SignedOpKind::Signed`; an unsigned integer must use
                                         // `Unsigned`, otherwise a min/max would compare the
                                         // operands as signed values.
                                         auto signedness = i8_constant(
                                             is_unsigned ? kSignedOpUnsigned : kSignedOpSigned);
                                         return wave(is_prefix ?
                                                         luisa::dxil::DxilOpCode::WavePrefixOp :
                                                         luisa::dxil::DxilOpCode::WaveActiveOp,
                                                     overload, {v, kind, signedness});
                                     });
                             });
        }
        case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            auto *element = type == nullptr ? nullptr : dxil_scalar_element(type);
            if (!value || element == nullptr) {
                add_error_at(instruction, "the inclusive wave prefix operand is not available");
                return {};
            }
            auto is_product = op == xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE;
            auto kind = i8_constant(is_product ? kWaveOpProduct : kWaveOpSum);
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, true, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool is_unsigned,
                                         bool is_float,
                                         uint32_t) noexcept {
                                         auto signedness = i8_constant(
                                             is_unsigned ? kSignedOpUnsigned : kSignedOpSigned);
                                         auto prefix = wave(luisa::dxil::DxilOpCode::WavePrefixOp,
                                                            overload, {v, kind, signedness});
                                         if (!prefix) { return luisa::dxil::ValueId{}; }
                                         auto bin = is_product ?
                                                        (is_float ? luisa::dxil::BinaryOp::FMul :
                                                                    luisa::dxil::BinaryOp::Mul) :
                                                        (is_float ? luisa::dxil::BinaryOp::FAdd :
                                                                    luisa::dxil::BinaryOp::Add);
                                         return _builder.create_bin_op(bin, prefix, v);
                                     });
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
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, false, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t) noexcept {
                                         return wave(luisa::dxil::DxilOpCode::WaveReadLaneAt,
                                                     overload, {v, lane_index});
                                     });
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
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, false, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t) noexcept {
                                         return wave(luisa::dxil::DxilOpCode::WaveReadLaneFirst,
                                                     overload, {v});
                                     });
                             });
        }
        case xir::ThreadGroupOp::WARP_BROADCAST: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            auto lane_index = operand(1u);
            if (!value || type == nullptr || !lane_index) {
                add_error_at(instruction, "the wave broadcast operands are not available");
                return {};
            }
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, false, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t) noexcept {
                                         return wave(luisa::dxil::DxilOpCode::WaveReadLaneAt,
                                                     overload, {v, lane_index});
                                     });
                             });
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_XOR:
        case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
        case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            auto amount = operand(1u);
            if (!value || type == nullptr || !amount) {
                add_error_at(instruction, "the wave shuffle operands are not available");
                return {};
            }
            auto lid = wave_lane_index();
            if (!lid) {
                add_error_at(instruction, "failed to read the wave lane index");
                return {};
            }
            auto source_lane = luisa::dxil::ValueId{};
            if (op == xir::ThreadGroupOp::WARP_SHUFFLE_XOR) {
                source_lane = _builder.create_bin_op(luisa::dxil::BinaryOp::Xor, lid, amount);
            } else if (op == xir::ThreadGroupOp::WARP_SHUFFLE_UP) {
                auto in_range = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE, lid, amount);
                auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::Sub, lid, amount);
                if (!in_range || !shifted) { return {}; }
                source_lane = _builder.create_select(in_range, shifted, lid);
            } else {
                auto lane_count = wave_lane_count();
                if (!lane_count) {
                    add_error_at(instruction, "failed to read the wave lane count");
                    return {};
                }
                auto fits_delta = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT,
                                                      amount, lane_count);
                auto remaining = _builder.create_bin_op(luisa::dxil::BinaryOp::Sub,
                                                        lane_count, amount);
                if (!fits_delta || !remaining) { return {}; }
                auto fits_lane = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT,
                                                     lid, remaining);
                auto in_range = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                       fits_delta, fits_lane);
                auto shifted = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, lid, amount);
                if (!in_range || !shifted) { return {}; }
                source_lane = _builder.create_select(in_range, shifted, lid);
            }
            if (!source_lane) { return {}; }
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, false, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t) noexcept {
                                         return wave(luisa::dxil::DxilOpCode::WaveReadLaneAt,
                                                     overload, {v, source_lane});
                                     });
                             });
        }
        case xir::ThreadGroupOp::WARP_MATCH_ANY: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            if (!value || type == nullptr) {
                add_error_at(instruction, "the wave match operand is not available");
                return {};
            }
            if (!_shader_model.at_least(6u, 5u)) {
                add_error_at(instruction,
                             "WARP_MATCH_ANY requires `dx.op.waveMatch`, which is a "
                             "Shader Model 6.5+ operation");
                return {};
            }
            record_required_feature(DxilTargetFeatureMask::WaveMatch);
            std::array<luisa::dxil::ValueId, 4u> combined{};
            bool has_combined = false;
            auto process_leaf = [&](luisa::dxil::ValueId leaf,
                                    const Type *leaf_type) noexcept -> bool {
                luisa::dxil::ValueId argument{};
                luisa::dxil::TypeId overload{};
                if (leaf_type->is_bool()) {
                    argument = _builder.create_cast(luisa::dxil::CastOp::ZExt, leaf, i32);
                    overload = i32;
                } else if (dxil_is_8bit_integer(leaf_type)) {
                    argument = widen_8bit_to_word(leaf, leaf_type);
                    overload = i32;
                } else {
                    overload = _types.register_type(leaf_type);
                    argument = leaf;
                }
                if (!argument || !overload) {
                    add_error_at(instruction, "failed to prepare the wave match operand");
                    return false;
                }
                auto match = wave(luisa::dxil::DxilOpCode::WaveMatch, overload, {argument});
                if (!match) { return false; }
                auto words = ballot_words_from_struct(_builder, match);
                if (!words[0]) {
                    add_error_at(instruction, "failed to read the wave match mask words");
                    return false;
                }
                if (!has_combined) {
                    combined = words;
                    has_combined = true;
                } else {
                    for (auto i = 0u; i < 4u; ++i) {
                        combined[i] = _builder.create_bin_op(
                            luisa::dxil::BinaryOp::And, combined[i], words[i]);
                        if (!combined[i]) { return false; }
                    }
                }
                return true;
            };
            if (type->is_scalar()) {
                if (!process_leaf(value, type)) { return {}; }
            } else if (type->is_vector()) {
                auto *element = type->element();
                if (element == nullptr) {
                    add_error_at(instruction, "the wave match vector has no element type");
                    return {};
                }
                for (auto i = 0u; i < type->dimension(); ++i) {
                    auto leaf = _builder.create_extract_element(value,
                                                                _builder.make_int_constant(32u, i));
                    if (!leaf || !process_leaf(leaf, element)) { return {}; }
                }
            } else {
                add_error_at(instruction,
                             "WARP_MATCH_ANY operates on a scalar or vector value");
                return {};
            }
            auto vector_type = _types.register_type(result_type);
            if (!vector_type) {
                add_error_at(instruction, "the WARP_MATCH_ANY mask type has no DXIL representation");
                return {};
            }
            return assemble_lanes(vector_type,
                                  luisa::span<const luisa::dxil::ValueId>{combined.data(),
                                                                         combined.size()});
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            if (!value || type == nullptr) {
                add_error_at(instruction, "the multi-prefix value operand is not available");
                return {};
            }
            auto mask_words = std::array<luisa::dxil::ValueId, 4u>{};
            if (!mask_words_operand(1u, mask_words)) { return {}; }
            auto mpf_kind = op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM ?
                                kWaveMultiPrefixSum :
                            op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT ?
                                kWaveMultiPrefixProduct :
                            op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND ?
                                kWaveMultiPrefixAnd :
                            op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR ?
                                kWaveMultiPrefixOr :
                                kWaveMultiPrefixXor;
            auto is_bitwise = op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND ||
                              op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR ||
                              op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR;
            auto is_product = op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT;
            auto binary_for = [&](bool is_float, luisa::dxil::ValueId a,
                                  luisa::dxil::ValueId b) noexcept {
                auto bin = is_bitwise ?
                               (op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND ?
                                    luisa::dxil::BinaryOp::And :
                                op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR ?
                                    luisa::dxil::BinaryOp::Or :
                                    luisa::dxil::BinaryOp::Xor) :
                           is_product ?
                               (is_float ? luisa::dxil::BinaryOp::FMul :
                                           luisa::dxil::BinaryOp::Mul) :
                               (is_float ? luisa::dxil::BinaryOp::FAdd :
                                           luisa::dxil::BinaryOp::Add);
                return _builder.create_bin_op(bin, a, b);
            };
            auto lid = wave_lane_index();
            auto lane_count = wave_lane_count();
            if (!lid || !lane_count) {
                add_error_at(instruction, "failed to read the wave lane index/count");
                return {};
            }
            auto select_word_for = [&](luisa::dxil::ValueId lane_idx,
                                       const std::array<luisa::dxil::ValueId, 4u> &words) noexcept -> luisa::dxil::ValueId {
                auto word_idx = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                                       lane_idx, u32_constant(5u));
                if (!word_idx) { return {}; }
                auto is = [&](uint32_t k) noexcept {
                    return _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ,
                                               word_idx, u32_constant(k));
                };
                auto w = _builder.create_select(is(2u), words[2], words[3]);
                w = _builder.create_select(is(1u), words[1], w);
                return _builder.create_select(is(0u), words[0], w);
            };
            auto self_word_idx = _builder.create_bin_op(luisa::dxil::BinaryOp::LShr,
                                                        lid, u32_constant(5u));
            auto self_bit_idx = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                       lid, u32_constant(31u));
            auto self_bit_mask = self_bit_idx ? _builder.create_bin_op(luisa::dxil::BinaryOp::Shl,
                                                                       u32_constant(1u), self_bit_idx) :
                                                luisa::dxil::ValueId{};
            auto self_mask_word = select_word_for(lid, mask_words);
            auto self_in_mask = (self_bit_mask && self_mask_word) ?
                                    _builder.create_cmp(
                                        luisa::dxil::CmpPred::ICmpNE,
                                        _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                               self_mask_word, self_bit_mask),
                                        u32_constant(0u)) :
                                    luisa::dxil::ValueId{};
            if (!self_word_idx || !self_in_mask) { return {}; }
            uint32_t identity_kind = 0u;
            if (is_product) {
                identity_kind = 1u;
            } else if (op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND) {
                identity_kind = 2u;
            }
            if (_shader_model.at_least(6u, 5u)) {
                record_required_feature(DxilTargetFeatureMask::WaveMultiPrefix);
                std::array<luisa::dxil::ValueId, 4u> safe_mask{};
                for (auto i = 0u; i < 4u; ++i) {
                    auto is_w = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ,
                                                    self_word_idx, u32_constant(i));
                    auto eq_word = is_w ? _builder.create_select(is_w, self_bit_mask, u32_constant(0u)) :
                                          luisa::dxil::ValueId{};
                    safe_mask[i] = eq_word ? _builder.create_select(self_in_mask, mask_words[i], eq_word) :
                                             luisa::dxil::ValueId{};
                    if (!safe_mask[i]) { return {}; }
                }
                auto kind = i8_constant(mpf_kind);
                return map_value(map_value, value, type, type,
                                 [&](luisa::dxil::ValueId lane,
                                     const Type *lane_type) noexcept {
                                     return map_scalar_wave(
                                         lane, lane_type, !is_bitwise, true,
                                         [&](luisa::dxil::ValueId v,
                                             luisa::dxil::TypeId overload,
                                             bool is_unsigned,
                                             bool is_float,
                                             uint32_t bits) noexcept {
                                             auto signedness = i8_constant(
                                                 is_unsigned ? kSignedOpUnsigned : kSignedOpSigned);
                                             auto res = wave(luisa::dxil::DxilOpCode::WaveMultiPrefixOp,
                                                             overload,
                                                             {v, safe_mask[0], safe_mask[1],
                                                              safe_mask[2], safe_mask[3],
                                                              kind, signedness});
                                             auto identity = work_constant(identity_kind, is_float && !is_bitwise, bits);
                                             if (!res || !identity) { return luisa::dxil::ValueId{}; }
                                             return _builder.create_select(self_in_mask, res, identity);
                                         });
                                 });
            }
            // SM 6.0-6.4 software segmented exclusive prefix: every active lane
            // whose bit is set in `mask` and whose index precedes this lane
            // contributes through `WaveReadLaneAt`; inactive lanes are never read.
            auto active_words = active_ballot_words();
            if (!active_words[0]) { return {}; }
            auto software_multi_prefix = [&](luisa::dxil::ValueId v,
                                             luisa::dxil::TypeId overload,
                                             bool is_unsigned, bool is_float,
                                             uint32_t bits) noexcept -> luisa::dxil::ValueId {
                auto identity = work_constant(identity_kind, is_float && !is_bitwise, bits);
                if (!identity) { return {}; }
                (void)is_unsigned;
                auto pre_block = _builder.build_point();
                if (!pre_block) { return {}; }
                luisa::dxil::Builder::Loop loop{_builder, "warp_multi_prefix"};
                auto index_phi = _builder.create_phi(i32, 2u, "warp_mp_i");
                auto acc_phi = _builder.create_phi(overload, 2u, "warp_mp_acc");
                if (!index_phi || !acc_phi) { return {}; }
                auto cond = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT,
                                                index_phi, lane_count);
                if (!cond) { return {}; }
                loop.make_begin_body(cond);
                auto bit_index = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                        index_phi, u32_constant(31u));
                if (!bit_index) { return {}; }
                auto bit_mask = _builder.create_bin_op(luisa::dxil::BinaryOp::Shl,
                                                       u32_constant(1u), bit_index);
                if (!bit_mask) { return {}; }
                auto mask_word = select_word_for(index_phi, mask_words);
                auto active_word = select_word_for(index_phi, active_words);
                if (!mask_word || !active_word) { return {}; }
                auto has_mask_bit = _builder.create_cmp(
                    luisa::dxil::CmpPred::ICmpNE,
                    _builder.create_bin_op(luisa::dxil::BinaryOp::And, mask_word, bit_mask),
                    u32_constant(0u));
                auto has_active_bit = _builder.create_cmp(
                    luisa::dxil::CmpPred::ICmpNE,
                    _builder.create_bin_op(luisa::dxil::BinaryOp::And, active_word, bit_mask),
                    u32_constant(0u));
                auto precedes = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT,
                                                    index_phi, lid);
                auto selected = _builder.create_bin_op(
                    luisa::dxil::BinaryOp::And,
                    _builder.create_bin_op(
                        luisa::dxil::BinaryOp::And,
                        _builder.create_bin_op(luisa::dxil::BinaryOp::And, precedes, has_mask_bit),
                        has_active_bit),
                    self_in_mask);
                if (!has_mask_bit || !has_active_bit || !precedes || !selected) {
                    return {};
                }
                auto source_lane = _builder.create_select(selected, index_phi, lid);
                if (!source_lane) { return {}; }
                auto other = wave(luisa::dxil::DxilOpCode::WaveReadLaneAt, overload,
                                  {v, source_lane});
                if (!other) { return {}; }
                auto combined = binary_for(is_float && !is_bitwise, acc_phi, other);
                if (!combined) { return {}; }
                auto acc_next = _builder.create_select(selected, combined, acc_phi);
                auto index_next = _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                                         index_phi, u32_constant(1u));
                if (!acc_next || !index_next) { return {}; }
                loop.make_continue();
                auto latch = loop.latch_block();
                loop.make_back_edge();
                _builder.add_phi_incoming(index_phi, u32_constant(0u), pre_block);
                _builder.add_phi_incoming(index_phi, index_next, latch);
                _builder.add_phi_incoming(acc_phi, identity, pre_block);
                _builder.add_phi_incoming(acc_phi, acc_next, latch);
                if (_current_xir_block != nullptr) {
                    _block_exits.insert_or_assign(_current_xir_block, loop.merge_block());
                }
                return acc_phi;
            };
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, !is_bitwise, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool is_unsigned,
                                         bool is_float,
                                         uint32_t bits) noexcept {
                                         return software_multi_prefix(v, overload,
                                                                      is_unsigned, is_float,
                                                                      bits);
                                     });
                             });
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS: {
            auto predicate = operand(0u);
            if (!predicate) {
                add_error_at(instruction, "the multi-prefix bit-count predicate is not available");
                return {};
            }
            auto mask_words = std::array<luisa::dxil::ValueId, 4u>{};
            if (!mask_words_operand(1u, mask_words)) { return {}; }
            auto lid = wave_lane_index();
            auto lane_count = wave_lane_count();
            if (!lid || !lane_count) {
                add_error_at(instruction, "failed to read the wave lane index/count");
                return {};
            }
            // The exclusive prefix mask `lane < lid` is applied on both paths so
            // the result never counts the current lane or any lane after it.
            auto lane_mask_lt = emit_warp_lane_mask_lt(lid, lane_count);
            if (!lane_mask_lt) { return {}; }
            auto lt_words = vector_words_from_value(_builder, lane_mask_lt);
            if (!lt_words[0]) { return {}; }
            std::array<luisa::dxil::ValueId, 4u> normalized_mask{};
            for (auto i = 0u; i < 4u; ++i) {
                normalized_mask[i] = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                            mask_words[i], lt_words[i]);
                if (!normalized_mask[i]) { return {}; }
            }
            if (_shader_model.at_least(6u, 5u)) {
                record_required_feature(DxilTargetFeatureMask::WaveMultiPrefix);
                return wave(luisa::dxil::DxilOpCode::WaveMultiPrefixBitCount, void_type,
                            {predicate, normalized_mask[0], normalized_mask[1],
                             normalized_mask[2], normalized_mask[3]});
            }
            auto ballot = wave(luisa::dxil::DxilOpCode::WaveActiveBallot, void_type,
                               {predicate});
            if (!ballot) { return {}; }
            auto ballot_words = ballot_words_from_struct(_builder, ballot);
            if (!ballot_words[0]) { return {}; }
            auto total = u32_constant(0u);
            for (auto i = 0u; i < 4u; ++i) {
                auto bits = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                   ballot_words[i], normalized_mask[i]);
                if (!bits) { return {}; }
                auto count = _builder.create_dxil_op(luisa::dxil::DxilOpCode::Countbits,
                                                     i32, luisa::span<const luisa::dxil::ValueId>{&bits, 1u});
                if (!count) { return {}; }
                total = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, total, count);
                if (!total) { return {}; }
            }
            return total;
        }
        case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
        case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            if (!value || type == nullptr) {
                add_error_at(instruction, "the clustered reduction operand is not available");
                return {};
            }
            uint64_t raw_cluster_size = 0u;
            if (group->operand_count() < 2u ||
                !xir::try_decode_constant_nonnegative_integer(group->operand(1u),
                                                              raw_cluster_size) ||
                raw_cluster_size == 0u || raw_cluster_size > 128u ||
                (raw_cluster_size & (raw_cluster_size - 1u)) != 0u) {
                add_error_at(instruction,
                             "WARP_CLUSTERED reduction requires a constant power-of-two "
                             "cluster size in [1, 128]");
                return {};
            }
            // Even the identity case (`cluster_size == 1`) is a wave operation
            // semantically, so the artifact still advertises the capability.
            record_required_feature(DxilTargetFeatureMask::WaveOps);
            auto cluster_size = static_cast<uint32_t>(raw_cluster_size);
            if (cluster_size == 1u) { return value; }
            auto lid = wave_lane_index();
            if (!lid) {
                add_error_at(instruction, "failed to read the wave lane index");
                return {};
            }
            auto active_words = active_ballot_words();
            if (!active_words[0]) { return {}; }
            auto is_product = op == xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT;
            auto is_min = op == xir::ThreadGroupOp::WARP_CLUSTERED_MIN;
            auto is_max = op == xir::ThreadGroupOp::WARP_CLUSTERED_MAX;
            auto is_bitwise = op == xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND ||
                              op == xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR ||
                              op == xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR;
            auto combine = [&](bool is_float, bool is_unsigned,
                               luisa::dxil::TypeId overload, luisa::dxil::ValueId a,
                               luisa::dxil::ValueId b) noexcept -> luisa::dxil::ValueId {
                if (is_min || is_max) {
                    return minmax_op(is_min, is_float, is_unsigned, overload, a, b);
                }
                auto bin = is_bitwise ?
                               (op == xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND ?
                                    luisa::dxil::BinaryOp::And :
                                op == xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR ?
                                    luisa::dxil::BinaryOp::Or :
                                    luisa::dxil::BinaryOp::Xor) :
                           is_product ?
                               (is_float ? luisa::dxil::BinaryOp::FMul :
                                           luisa::dxil::BinaryOp::Mul) :
                               (is_float ? luisa::dxil::BinaryOp::FAdd :
                                           luisa::dxil::BinaryOp::Add);
                return _builder.create_bin_op(bin, a, b);
            };
            auto cluster_base = _builder.create_bin_op(
                  luisa::dxil::BinaryOp::And, lid, u32_constant(~(cluster_size - 1u)));
              if (!cluster_base) { return {}; }
              return map_value(map_value, value, type, type,
                               [&](luisa::dxil::ValueId lane,
                                   const Type *lane_type) noexcept {
                                   return map_scalar_wave(
                                       lane, lane_type, !is_bitwise, true,
                                       [&](luisa::dxil::ValueId v,
                                           luisa::dxil::TypeId overload,
                                           bool is_unsigned,
                                           bool is_float,
                                           uint32_t) noexcept -> luisa::dxil::ValueId {
                                           // Every active lane belongs to the aligned cluster
                                           // `[base, base + cluster_size)`. Fold every *other*
                                           // active lane of that cluster from the original
                                           // operand with `WaveReadLaneAt` (never from a partially
                                           // reduced accumulator), guarding each read with the
                                           // active ballot, so arbitrary sparse active subsets
                                           // reduce accurately (a naive XOR butterfly misses
                                           // disconnected subsets such as {0, 7} in a size-8
                                           // cluster).
                                           auto pre_block = _builder.build_point();
                                           if (!pre_block) { return {}; }
                                           luisa::dxil::Builder::Loop loop{
                                               _builder, "warp_clustered"};
                                           auto index_phi = _builder.create_phi(
                                               i32, 2u, "warp_cl_u");
                                           auto acc_phi = _builder.create_phi(
                                               overload, 2u, "warp_cl_acc");
                                           if (!index_phi || !acc_phi) { return {}; }
                                           auto cond = _builder.create_cmp(
                                               luisa::dxil::CmpPred::ICmpULT,
                                               index_phi, u32_constant(cluster_size));
                                           if (!cond) { return {}; }
                                           loop.make_begin_body(cond);
                                           auto source_lane = _builder.create_bin_op(
                                               luisa::dxil::BinaryOp::Add,
                                               cluster_base, index_phi);
                                           if (!source_lane) { return {}; }
                                           auto is_self = _builder.create_cmp(
                                               luisa::dxil::CmpPred::ICmpEQ,
                                               source_lane, lid);
                                           if (!is_self) { return {}; }
                                           auto is_active = ballot_bit_from_words(
                                               _builder, active_words, source_lane);
                                           if (!is_active) { return {}; }
                                           auto not_self = _builder.create_unary_op(
                                               luisa::dxil::UnaryOp::Not, is_self);
                                           if (!not_self) { return {}; }
                                           auto use = _builder.create_bin_op(
                                               luisa::dxil::BinaryOp::And,
                                               is_active, not_self);
                                           if (!use) { return {}; }
                                           auto read_lane = _builder.create_select(
                                               use, source_lane, lid);
                                           if (!read_lane) { return {}; }
                                           auto other = wave(
                                               luisa::dxil::DxilOpCode::WaveReadLaneAt,
                                               overload, {v, read_lane});
                                           if (!other) { return {}; }
                                           auto merged = combine(is_float, is_unsigned,
                                                                 overload, acc_phi, other);
                                           if (!merged) { return {}; }
                                           auto acc_next = _builder.create_select(
                                               use, merged, acc_phi);
                                           auto index_next = _builder.create_bin_op(
                                               luisa::dxil::BinaryOp::Add,
                                               index_phi, u32_constant(1u));
                                           if (!acc_next || !index_next) { return {}; }
                                           loop.make_continue();
                                           auto latch = loop.latch_block();
                                           loop.make_back_edge();
                                           _builder.add_phi_incoming(index_phi, u32_constant(0u),
                                                                     pre_block);
                                           _builder.add_phi_incoming(index_phi, index_next,
                                                                     latch);
                                           _builder.add_phi_incoming(acc_phi, v, pre_block);
                                           _builder.add_phi_incoming(acc_phi, acc_next,
                                                                     latch);
                                           if (_current_xir_block != nullptr) {
                                               _block_exits.insert_or_assign(
                                                   _current_xir_block,
                                                   loop.merge_block());
                                           }
                                           return acc_phi;
                                       });
                               });
          }
          case xir::ThreadGroupOp::QUAD_READ_LANE_AT: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            auto lane_in_quad = operand(1u);
            if (!value || type == nullptr || !lane_in_quad) {
                add_error_at(instruction, "the quad lane-read operands are not available");
                return {};
            }
            auto quad_lane = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                    lane_in_quad, u32_constant(3u));
            if (!quad_lane) { return {}; }
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, false, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t) noexcept {
                                         return wave(luisa::dxil::DxilOpCode::QuadReadLaneAt,
                                                     overload, {v, quad_lane});
                                     });
                             });
        }
        case xir::ThreadGroupOp::QUAD_SWAP_X:
        case xir::ThreadGroupOp::QUAD_SWAP_Y:
        case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            if (!value || type == nullptr) {
                add_error_at(instruction, "the quad swap operand is not available");
                return {};
            }
            auto kind = i8_constant(op == xir::ThreadGroupOp::QUAD_SWAP_X ?
                                        kQuadOpAcrossX :
                                    op == xir::ThreadGroupOp::QUAD_SWAP_Y ?
                                        kQuadOpAcrossY :
                                        kQuadOpDiagonal);
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, false, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t bits) noexcept -> luisa::dxil::ValueId {
                                         if (bits == 1u) {
                                             // `dx.op.quadOp` has no i1 overload: widen the
                                             // boolean to i32, swap, and compare back.
                                             auto wide = _builder.create_cast(
                                                 luisa::dxil::CastOp::ZExt, v, i32);
                                             if (!wide) { return {}; }
                                             auto swapped = wave(luisa::dxil::DxilOpCode::QuadOp,
                                                                 i32, {wide, kind});
                                             if (!swapped) { return {}; }
                                             return _builder.create_cmp(
                                                 luisa::dxil::CmpPred::ICmpNE, swapped,
                                                 u32_constant(0u));
                                         }
                                         return wave(luisa::dxil::DxilOpCode::QuadOp,
                                                     overload, {v, kind});
                                     });
                             });
        }
        case xir::ThreadGroupOp::WARP_ROTATE: {
            auto value = operand(0u);
            auto *type = operand_type(0u);
            auto delta = operand(1u);
            if (!value || type == nullptr || !delta) {
                add_error_at(instruction, "the wave rotate operands are not available");
                return {};
            }
            uint64_t raw_cluster_size = 0u;
            if (group->operand_count() >= 3u) {
                if (!xir::try_decode_constant_nonnegative_integer(group->operand(2u),
                                                                  raw_cluster_size) ||
                    raw_cluster_size > 128u ||
                    (raw_cluster_size != 0u &&
                     (raw_cluster_size & (raw_cluster_size - 1u)) != 0u)) {
                    add_error_at(instruction,
                                 "WARP_ROTATE cluster size must be a constant power of "
                                 "two in [1, 128] (or 0 for the full wave)");
                    return {};
                }
            }
            auto lid = wave_lane_index();
            if (!lid) {
                add_error_at(instruction, "failed to read the wave lane index");
                return {};
            }
            auto lane_count = wave_lane_count();
            if (!lane_count) {
                add_error_at(instruction, "failed to read the wave lane count");
                return {};
            }
            auto source_lane = luisa::dxil::ValueId{};
            if (raw_cluster_size == 0u) {
                auto sum = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, lid, delta);
                if (!sum) { return {}; }
                source_lane = _builder.create_bin_op(luisa::dxil::BinaryOp::URem, sum, lane_count);
            } else {
                auto cluster_val = u32_constant(static_cast<uint32_t>(raw_cluster_size));
                auto fits = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, cluster_val, lane_count);
                auto effective_cluster = fits ? _builder.create_select(fits, cluster_val, lane_count) :
                                                luisa::dxil::ValueId{};
                auto low_mask = effective_cluster ? _builder.create_bin_op(luisa::dxil::BinaryOp::Sub,
                                                                           effective_cluster, u32_constant(1u)) :
                                                    luisa::dxil::ValueId{};
                auto base_mask = low_mask ? _builder.create_bin_op(luisa::dxil::BinaryOp::Xor,
                                                                   low_mask, u32_constant(0xffffffffu)) :
                                            luisa::dxil::ValueId{};
                auto base = base_mask ? _builder.create_bin_op(luisa::dxil::BinaryOp::And, lid, base_mask) :
                                        luisa::dxil::ValueId{};
                auto sum = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, lid, delta);
                if (!base || !sum || !low_mask) { return {}; }
                auto low = _builder.create_bin_op(luisa::dxil::BinaryOp::And, sum, low_mask);
                if (!low) { return {}; }
                source_lane = _builder.create_bin_op(luisa::dxil::BinaryOp::Or, base, low);
            }
            if (!source_lane) { return {}; }
            return map_value(map_value, value, type, type,
                             [&](luisa::dxil::ValueId lane,
                                 const Type *lane_type) noexcept {
                                 return map_scalar_wave(
                                     lane, lane_type, false, true,
                                     [&](luisa::dxil::ValueId v,
                                         luisa::dxil::TypeId overload,
                                         bool,
                                         bool,
                                         uint32_t) noexcept {
                                         return wave(luisa::dxil::DxilOpCode::WaveReadLaneAt,
                                                     overload, {v, source_lane});
                                     });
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
