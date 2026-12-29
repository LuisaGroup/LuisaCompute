#include "llvm_warp_collectives.h"

#include <bit>
#include <vector>

#include <llvm/ADT/APInt.h>
#include <llvm/Analysis/VectorUtils.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>

#include <luisa/ast/type.h>

#include "../../common/env_flag.h"

namespace luisa::compute::simd {

LLVMWarpCollectives::LLVMWarpCollectives(uint32_t width) noexcept
    : _width{width} {
    if (width == 0u || width > 128u) {
        _error = "LLVM warp collective width must be in [1, 128]";
    }
}

void LLVMWarpCollectives::_fail(const char *message) noexcept {
    if (_error.empty()) { _error = message; }
}

[[nodiscard]] ::llvm::Value *LLVMWarpCollectives::_lane_ids(
    ::llvm::IRBuilder<> &builder) noexcept {
    std::vector<::llvm::Constant *> lanes;
    lanes.reserve(_width);
    for (auto lane = uint32_t{0u}; lane < _width; lane++) {
        lanes.emplace_back(builder.getInt32(lane));
    }
    return ::llvm::ConstantVector::get(lanes);
}

[[nodiscard]] ::llvm::Value *LLVMWarpCollectives::_splat_i32(
    ::llvm::IRBuilder<> &builder, uint32_t value) noexcept {
    return builder.CreateVectorSplat(_width, builder.getInt32(value));
}

[[nodiscard]] ::llvm::Value *LLVMWarpCollectives::_broadcast_lane(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    uint32_t lane) noexcept {
    if (_width == 1u) { return values; }
    std::vector<int> shuffle(_width, static_cast<int>(lane));
    return builder.CreateShuffleVector(values, shuffle);
}

[[nodiscard]] ::llvm::Value *LLVMWarpCollectives::_count_leading_zeros(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *value) noexcept {
    auto *declaration =
#if LLVM_VERSION_MAJOR >= 22
        ::llvm::Intrinsic::getOrInsertDeclaration(
#else
        ::llvm::Intrinsic::getDeclaration(
#endif
            builder.GetInsertBlock()->getModule(), ::llvm::Intrinsic::ctlz,
            {value->getType()});
    return builder.CreateCall(declaration, {value, builder.getFalse()});
}

bool LLVMWarpCollectives::_is_bfloat16(const Type *leaf_type) noexcept {
    return leaf_type != nullptr && leaf_type->is_bfloat16();
}

bool LLVMWarpCollectives::_is_float_leaf(
    const Type *leaf_type, ::llvm::Value *values) noexcept {
    if (leaf_type != nullptr) {
        return leaf_type->is_float16() || leaf_type->is_float32() ||
               leaf_type->is_float64() || leaf_type->is_bfloat16();
    }
    if (auto *vector =
            ::llvm::dyn_cast<::llvm::FixedVectorType>(values->getType())) {
        return vector->getElementType()->isFloatingPointTy();
    }
    return values->getType()->isFloatingPointTy();
}

bool LLVMWarpCollectives::_is_signed_leaf(
    const Type *leaf_type, ::llvm::Value *values) noexcept {
    if (leaf_type != nullptr) { return leaf_type->is_int(); }
    if (auto *vector =
            ::llvm::dyn_cast<::llvm::FixedVectorType>(values->getType())) {
        return vector->getElementType()->isIntegerTy(1u);
    }
    return values->getType()->isIntegerTy(1u);
}

::llvm::Value *LLVMWarpCollectives::bf16_to_f32(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *i16_lanes,
    uint32_t width) noexcept {
    auto *i32_lanes = ::llvm::FixedVectorType::get(
        builder.getInt32Ty(), width);
    auto *f32_lanes = ::llvm::FixedVectorType::get(
        builder.getFloatTy(), width);
    auto *widened = builder.CreateZExt(i16_lanes, i32_lanes);
    widened = builder.CreateShl(
        widened, builder.CreateVectorSplat(width, builder.getInt32(16u)));
    return builder.CreateBitCast(widened, f32_lanes);
}

::llvm::Value *LLVMWarpCollectives::f32_to_bf16(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *f32_lanes,
    uint32_t width) noexcept {
    auto *i32_lanes = ::llvm::FixedVectorType::get(
        builder.getInt32Ty(), width);
    auto *i16_lanes = ::llvm::FixedVectorType::get(
        builder.getInt16Ty(), width);
    auto *bits = builder.CreateBitCast(f32_lanes, i32_lanes);
    auto splat = [&](uint32_t value) noexcept {
        return builder.CreateVectorSplat(width, builder.getInt32(value));
    };
    auto *abs_bits = builder.CreateAnd(bits, splat(0x7fffffffu));
    auto *is_nan = builder.CreateICmpUGT(abs_bits, splat(0x7f800000u));
    auto *hi = builder.CreateLShr(bits, splat(16u));
    auto *nan_bits = builder.CreateOr(hi, splat(0x0040u));
    auto *lsb = builder.CreateAnd(hi, splat(1u));
    auto *biased = builder.CreateAdd(bits, splat(0x7fffu));
    auto *with_tie = builder.CreateAdd(biased, lsb);
    auto *rounded = builder.CreateLShr(with_tie, splat(16u));
    auto *selected = builder.CreateSelect(is_nan, nan_bits, rounded);
    return builder.CreateTrunc(selected, i16_lanes);
}

::llvm::Value *LLVMWarpCollectives::bf16_to_f32(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *i16_lanes) noexcept {
    if (i16_lanes == nullptr) {
        _fail("missing bfloat16 warp value");
        return nullptr;
    }
    if (i16_lanes->getType()->isVectorTy()) {
        if (!_validate_vector(i16_lanes, "bfloat16 warp value must be a fixed-width vector") ||
            !::llvm::cast<::llvm::FixedVectorType>(i16_lanes->getType())
                 ->getElementType()
                 ->isIntegerTy(16u)) {
            _fail("bfloat16 warp value must be a fixed-width i16 vector");
            return nullptr;
        }
        return bf16_to_f32(builder, i16_lanes, _width);
    }
    if (!i16_lanes->getType()->isIntegerTy(16u)) {
        _fail("bfloat16 warp value must be an i16 payload");
        return nullptr;
    }
    auto *wide = builder.CreateZExt(i16_lanes, builder.getInt32Ty());
    wide = builder.CreateShl(wide, builder.getInt32(16u));
    return builder.CreateBitCast(wide, builder.getFloatTy());
}

::llvm::Value *LLVMWarpCollectives::f32_to_bf16(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *f32_lanes) noexcept {
    if (f32_lanes == nullptr) {
        _fail("missing f32 warp value");
        return nullptr;
    }
    if (f32_lanes->getType()->isVectorTy()) {
        if (!_validate_vector(f32_lanes, "f32 warp value must be a fixed-width vector") ||
            !::llvm::cast<::llvm::FixedVectorType>(f32_lanes->getType())
                 ->getElementType()
                 ->isFloatTy()) {
            _fail("f32 warp value must be a fixed-width f32 vector");
            return nullptr;
        }
        return f32_to_bf16(builder, f32_lanes, _width);
    }
    if (!f32_lanes->getType()->isFloatTy()) {
        _fail("f32 warp value must be a binary32 value");
        return nullptr;
    }
    auto *bits = builder.CreateBitCast(f32_lanes, builder.getInt32Ty());
    auto c = [&](uint32_t value) noexcept { return builder.getInt32(value); };
    auto *abs_bits = builder.CreateAnd(bits, c(0x7fffffffu));
    auto *is_nan = builder.CreateICmpUGT(abs_bits, c(0x7f800000u));
    auto *hi = builder.CreateLShr(bits, c(16u));
    auto *nan_bits = builder.CreateOr(hi, c(0x0040u));
    auto *lsb = builder.CreateAnd(hi, c(1u));
    auto *biased = builder.CreateAdd(bits, c(0x7fffu));
    auto *with_tie = builder.CreateAdd(biased, lsb);
    auto *rounded = builder.CreateLShr(with_tie, c(16u));
    auto *selected = builder.CreateSelect(is_nan, nan_bits, rounded);
    return builder.CreateTrunc(selected, builder.getInt16Ty());
}

::llvm::Value *LLVMWarpCollectives::_widen_bf16_if_needed(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    const Type *leaf_type) noexcept {
    if (!_is_bfloat16(leaf_type)) { return values; }
    return bf16_to_f32(builder, values);
}

::llvm::Value *LLVMWarpCollectives::_narrow_bf16_if_needed(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    const Type *leaf_type) noexcept {
    if (!_is_bfloat16(leaf_type)) { return values; }
    return f32_to_bf16(builder, values);
}

[[nodiscard]] ::llvm::Value *LLVMWarpCollectives::_identity(
    ::llvm::IRBuilder<> &builder, ::llvm::Type *vector_type,
    WarpReductionKind kind, bool signed_integer) noexcept {
    auto *element = ::llvm::cast<::llvm::FixedVectorType>(vector_type)
                        ->getElementType();
    ::llvm::Constant *scalar = nullptr;
    if (element->isFloatingPointTy()) {
        switch (kind) {
            case WarpReductionKind::sum:
            case WarpReductionKind::bit_and:
            case WarpReductionKind::bit_or:
            case WarpReductionKind::bit_xor:
                scalar = ::llvm::ConstantFP::get(element, 0.0);
                break;
            case WarpReductionKind::product:
                scalar = ::llvm::ConstantFP::get(element, 1.0);
                break;
            case WarpReductionKind::min:
                scalar = ::llvm::ConstantFP::getInfinity(element, false);
                break;
            case WarpReductionKind::max:
                scalar = ::llvm::ConstantFP::getInfinity(element, true);
                break;
        }
    } else if (auto *integer =
                   ::llvm::dyn_cast<::llvm::IntegerType>(element)) {
        auto bits = integer->getBitWidth();
        switch (kind) {
            case WarpReductionKind::sum:
            case WarpReductionKind::bit_or:
            case WarpReductionKind::bit_xor:
                scalar = ::llvm::ConstantInt::get(integer, 0u);
                break;
            case WarpReductionKind::product:
                scalar = ::llvm::ConstantInt::get(integer, 1u);
                break;
            case WarpReductionKind::min:
                scalar = ::llvm::ConstantInt::get(
                    integer,
                    signed_integer ? ::llvm::APInt::getSignedMaxValue(bits) :
                                     ::llvm::APInt::getMaxValue(bits));
                break;
            case WarpReductionKind::max:
                scalar = ::llvm::ConstantInt::get(
                    integer,
                    signed_integer ? ::llvm::APInt::getSignedMinValue(bits) :
                                     ::llvm::APInt::getMinValue(bits));
                break;
            case WarpReductionKind::bit_and:
                scalar = ::llvm::ConstantInt::get(
                    integer, ::llvm::APInt::getAllOnes(bits));
                break;
        }
    } else {
        _fail("warp reduction requires scalar integer or float lanes");
        return nullptr;
    }
    return builder.CreateVectorSplat(_width, scalar);
}

[[nodiscard]] ::llvm::Value *LLVMWarpCollectives::_combine(
    ::llvm::IRBuilder<> &builder, WarpReductionKind kind,
    bool signed_integer, ::llvm::Value *lhs,
    ::llvm::Value *rhs) noexcept {
    auto *element = ::llvm::cast<::llvm::FixedVectorType>(lhs->getType())
                        ->getElementType();
    if (element->isFloatingPointTy()) {
        switch (kind) {
            case WarpReductionKind::sum: return builder.CreateFAdd(lhs, rhs);
            case WarpReductionKind::product: return builder.CreateFMul(lhs, rhs);
            case WarpReductionKind::min: return builder.CreateMinNum(lhs, rhs);
            case WarpReductionKind::max: return builder.CreateMaxNum(lhs, rhs);
            case WarpReductionKind::bit_and:
            case WarpReductionKind::bit_or:
            case WarpReductionKind::bit_xor: break;
        }
        _fail("warp bitwise reduction requires integer lanes");
        return nullptr;
    }
    switch (kind) {
        case WarpReductionKind::sum: return builder.CreateAdd(lhs, rhs);
        case WarpReductionKind::product: return builder.CreateMul(lhs, rhs);
        case WarpReductionKind::min: {
            auto *condition = signed_integer ?
                                  builder.CreateICmpSLT(lhs, rhs) :
                                  builder.CreateICmpULT(lhs, rhs);
            return builder.CreateSelect(condition, lhs, rhs);
        }
        case WarpReductionKind::max: {
            auto *condition = signed_integer ?
                                  builder.CreateICmpSGT(lhs, rhs) :
                                  builder.CreateICmpUGT(lhs, rhs);
            return builder.CreateSelect(condition, lhs, rhs);
        }
        case WarpReductionKind::bit_and: return builder.CreateAnd(lhs, rhs);
        case WarpReductionKind::bit_or: return builder.CreateOr(lhs, rhs);
        case WarpReductionKind::bit_xor: return builder.CreateXor(lhs, rhs);
    }
    return nullptr;
}

bool LLVMWarpCollectives::_validate_vector(::llvm::Value *value,
                                          const char *role) noexcept {
    if (!_error.empty()) { return false; }
    auto *type = value == nullptr ?
                     nullptr :
                     ::llvm::dyn_cast<::llvm::FixedVectorType>(
                         value->getType());
    if (type == nullptr || type->getNumElements() != _width) {
        _fail(role);
        return false;
    }
    return true;
}

bool LLVMWarpCollectives::_validate_mask(::llvm::Value *value,
                                        const char *role) noexcept {
    if (!_validate_vector(value, role)) { return false; }
    auto *type = ::llvm::cast<::llvm::FixedVectorType>(value->getType());
    if (!type->getElementType()->isIntegerTy(1u)) {
        _fail(role);
        return false;
    }
    return true;
}

::llvm::Value *LLVMWarpCollectives::_active_values(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants, bool product) noexcept {
    if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto *element = ::llvm::cast<::llvm::VectorType>(values->getType())
                        ->getElementType();
    ::llvm::Constant *identity = nullptr;
    if (element->isFloatingPointTy()) {
        identity = ::llvm::ConstantFP::get(element, product ? 1.0 : 0.0);
    } else if (element->isIntegerTy()) {
        identity = ::llvm::ConstantInt::get(element, product ? 1u : 0u);
    } else {
        _fail("warp arithmetic only supports scalar integer and float lanes");
        return nullptr;
    }
    auto *identities = builder.CreateVectorSplat(_width, identity);
    return builder.CreateSelect(participants, values, identities);
}

::llvm::Value *LLVMWarpCollectives::_mask_bits(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *mask) noexcept {
    if (!_validate_mask(mask, "mask bit packing requires an i1 lane vector")) {
        return nullptr;
    }
    auto *integer = ::llvm::IntegerType::get(builder.getContext(), _width);
    // This backend JITs for the process host. LLVM's little-endian
    // vector-to-integer bitcast is the cheapest mask pack and maps Luisa lane
    // 0 to bit 0. Keep the explicit lane-wise spelling on any other host so
    // physical lane order never depends on a target data layout convention.
    if constexpr (std::endian::native == std::endian::little) {
        return builder.CreateBitCast(mask, integer);
    }
    auto *wide_vector = ::llvm::FixedVectorType::get(integer, _width);
    auto *extended = builder.CreateZExt(mask, wide_vector);
    std::vector<::llvm::Constant *> shifts;
    shifts.reserve(_width);
    for (auto lane = uint32_t{0u}; lane < _width; lane++) {
        shifts.emplace_back(::llvm::ConstantInt::get(integer, lane));
    }
    return builder.CreateOrReduce(
        builder.CreateShl(extended, ::llvm::ConstantVector::get(shifts)));
}

::llvm::Value *LLVMWarpCollectives::first_active_lane(
    ::llvm::IRBuilder<> &builder,
    ::llvm::Value *participants) noexcept {
    auto *bits = _mask_bits(builder, participants);
    if (bits == nullptr) { return nullptr; }
    auto *declaration =
#if LLVM_VERSION_MAJOR >= 22
        ::llvm::Intrinsic::getOrInsertDeclaration(
#else
        ::llvm::Intrinsic::getDeclaration(
#endif
        builder.GetInsertBlock()->getModule(), ::llvm::Intrinsic::cttz,
        {bits->getType()});
    auto *first = builder.CreateCall(
        declaration, {bits, builder.getFalse()});
    return builder.CreateZExtOrTrunc(first, builder.getInt32Ty());
}

  ::llvm::Value *LLVMWarpCollectives::is_first_active_lane(
      ::llvm::IRBuilder<> &builder,
      ::llvm::Value *participants) noexcept {
      auto *first = first_active_lane(builder, participants);
      if (first == nullptr) { return nullptr; }
      std::vector<::llvm::Constant *> lane_constants;
      lane_constants.reserve(_width);
      for (auto lane = uint32_t{0u}; lane < _width; lane++) {
          lane_constants.emplace_back(builder.getInt32(lane));
      }
      auto *lanes = ::llvm::ConstantVector::get(lane_constants);
      auto *is_first = builder.CreateICmpEQ(lanes, builder.CreateVectorSplat(
                                                       _width, first));
      return builder.CreateAnd(participants, is_first);
  }

  ::llvm::Value *LLVMWarpCollectives::last_active_lane(
      ::llvm::IRBuilder<> &builder,
      ::llvm::Value *participants) noexcept {
      auto *bits = _mask_bits(builder, participants);
      if (bits == nullptr) { return nullptr; }
      auto *leading_zeros = _count_leading_zeros(builder, bits);
      auto *leading_zeros_i32 = builder.CreateZExtOrTrunc(
          leading_zeros, builder.getInt32Ty());
      auto *candidate = builder.CreateSub(
          builder.getInt32(_width - 1u), leading_zeros_i32);
      auto *any = builder.CreateICmpNE(
          bits, ::llvm::ConstantInt::get(bits->getType(), 0u));
      return builder.CreateSelect(any, candidate, builder.getInt32(0u));
  }

::llvm::Value *LLVMWarpCollectives::active_count_bits(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
    ::llvm::Value *participants) noexcept {
    if (!_validate_mask(predicate, "warp predicate must be an i1 lane vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto *active = builder.CreateAnd(predicate, participants);
    auto *counts = builder.CreateZExt(
        active, ::llvm::FixedVectorType::get(builder.getInt32Ty(), _width));
    return builder.CreateAddReduce(counts);
}

::llvm::Value *LLVMWarpCollectives::active_all(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
    ::llvm::Value *participants) noexcept {
    if (!_validate_mask(predicate, "warp predicate must be an i1 lane vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto *ones = ::llvm::Constant::getAllOnesValue(predicate->getType());
    return builder.CreateAndReduce(
        builder.CreateSelect(participants, predicate, ones));
}

::llvm::Value *LLVMWarpCollectives::active_any(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
    ::llvm::Value *participants) noexcept {
    if (!_validate_mask(predicate, "warp predicate must be an i1 lane vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    return builder.CreateOrReduce(
        builder.CreateAnd(predicate, participants));
}

::llvm::Value *LLVMWarpCollectives::active_all_equal(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto first = read_first_active_lane(builder, values, participants);
    if (first.values == nullptr) { return nullptr; }
    auto *element = ::llvm::cast<::llvm::VectorType>(values->getType())
                        ->getElementType();
    ::llvm::Value *equal = nullptr;
    if (element->isFloatingPointTy()) {
        equal = builder.CreateFCmpOEQ(values, first.values);
    } else if (element->isIntegerTy()) {
        equal = builder.CreateICmpEQ(values, first.values);
    } else {
        _fail("warp equality only supports scalar integer and float lanes");
        return nullptr;
    }
    auto *ones = ::llvm::Constant::getAllOnesValue(participants->getType());
    return builder.CreateAndReduce(
        builder.CreateSelect(participants, equal, ones));
}

::llvm::Value *LLVMWarpCollectives::active_bit_mask(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
    ::llvm::Value *participants) noexcept {
    if (!_validate_mask(predicate, "warp predicate must be an i1 lane vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto *bits = _mask_bits(
        builder, builder.CreateAnd(predicate, participants));
    if (bits == nullptr) { return nullptr; }
    auto *result_type = ::llvm::FixedVectorType::get(
        builder.getInt32Ty(), 4u);
    ::llvm::Value *result = ::llvm::PoisonValue::get(result_type);
    for (auto word = uint32_t{0u}; word < 4u; word++) {
        auto offset = word * 32u;
        ::llvm::Value *value = nullptr;
        if (offset >= _width) {
            value = builder.getInt32(0u);
        } else {
            value = bits;
            if (offset != 0u) {
                value = builder.CreateLShr(value, offset);
            }
            value = builder.CreateZExtOrTrunc(value, builder.getInt32Ty());
        }
        result = builder.CreateInsertElement(result, value, word);
    }
    return result;
}

::llvm::Value *LLVMWarpCollectives::active_sum(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    auto *active = _active_values(builder, values, participants, false);
    if (active == nullptr) { return nullptr; }
    auto *element = ::llvm::cast<::llvm::VectorType>(active->getType())
                        ->getElementType();
    if (element->isFloatingPointTy()) {
        return builder.CreateFAddReduce(
            ::llvm::ConstantFP::get(element, 0.0), active);
    }
    return builder.CreateAddReduce(active);
}

::llvm::Value *LLVMWarpCollectives::active_product(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    auto *active = _active_values(builder, values, participants, true);
    if (active == nullptr) { return nullptr; }
    auto *element = ::llvm::cast<::llvm::VectorType>(active->getType())
                        ->getElementType();
    if (element->isFloatingPointTy()) {
        return builder.CreateFMulReduce(
            ::llvm::ConstantFP::get(element, 1.0), active);
    }
    return builder.CreateMulReduce(active);
}

::llvm::Value *LLVMWarpCollectives::_active_extreme(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants, bool maximum,
    bool signed_integer) noexcept {
    if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto *element = ::llvm::cast<::llvm::VectorType>(values->getType())
                        ->getElementType();
    ::llvm::Constant *identity = nullptr;
    if (element->isFloatingPointTy()) {
        // max uses -infinity; min uses +infinity.
        identity = ::llvm::ConstantFP::getInfinity(element, maximum);
    } else if (auto *integer =
                   ::llvm::dyn_cast<::llvm::IntegerType>(element)) {
        auto bits = integer->getBitWidth();
        auto value = maximum ?
                         (signed_integer ?
                              ::llvm::APInt::getSignedMinValue(bits) :
                              ::llvm::APInt::getMinValue(bits)) :
                         (signed_integer ?
                              ::llvm::APInt::getSignedMaxValue(bits) :
                              ::llvm::APInt::getMaxValue(bits));
        identity = ::llvm::ConstantInt::get(integer, value);
    } else {
        _fail("warp min/max only supports scalar integer and float lanes");
        return nullptr;
    }
    auto *active = builder.CreateSelect(
        participants, values, builder.CreateVectorSplat(_width, identity));
    if (element->isFloatingPointTy()) {
        return maximum ? builder.CreateFPMaxReduce(active) :
                         builder.CreateFPMinReduce(active);
    }
    return maximum ? builder.CreateIntMaxReduce(active, signed_integer) :
                     builder.CreateIntMinReduce(active, signed_integer);
}

::llvm::Value *LLVMWarpCollectives::active_min(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants, bool signed_integer) noexcept {
    return _active_extreme(
        builder, values, participants, false, signed_integer);
}

::llvm::Value *LLVMWarpCollectives::active_max(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants, bool signed_integer) noexcept {
    return _active_extreme(
        builder, values, participants, true, signed_integer);
}

::llvm::Value *LLVMWarpCollectives::active_bit_and(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto *element = ::llvm::cast<::llvm::VectorType>(values->getType())
                        ->getElementType();
    if (!element->isIntegerTy()) {
        _fail("warp bit reductions require integer lanes");
        return nullptr;
    }
    auto *ones = ::llvm::Constant::getAllOnesValue(values->getType());
    return builder.CreateAndReduce(
        builder.CreateSelect(participants, values, ones));
}

::llvm::Value *LLVMWarpCollectives::active_bit_or(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto *element = ::llvm::cast<::llvm::VectorType>(values->getType())
                        ->getElementType();
    if (!element->isIntegerTy()) {
        _fail("warp bit reductions require integer lanes");
        return nullptr;
    }
    auto *zeros = ::llvm::Constant::getNullValue(values->getType());
    return builder.CreateOrReduce(
        builder.CreateSelect(participants, values, zeros));
}

::llvm::Value *LLVMWarpCollectives::active_bit_xor(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return nullptr;
    }
    auto *element = ::llvm::cast<::llvm::VectorType>(values->getType())
                        ->getElementType();
    if (!element->isIntegerTy()) {
        _fail("warp bit reductions require integer lanes");
        return nullptr;
    }
    auto *zeros = ::llvm::Constant::getNullValue(values->getType());
    return builder.CreateXorReduce(
        builder.CreateSelect(participants, values, zeros));
}

::llvm::Value *LLVMWarpCollectives::_prefix(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants, bool product) noexcept {
    auto *scan = _active_values(builder, values, participants, product);
    if (scan == nullptr) { return nullptr; }
    auto *element = ::llvm::cast<::llvm::VectorType>(scan->getType())
                        ->getElementType();
    auto binary = [&](::llvm::Value *lhs,
                      ::llvm::Value *rhs) noexcept -> ::llvm::Value * {
        if (element->isFloatingPointTy()) {
            return product ? builder.CreateFMul(lhs, rhs) :
                             builder.CreateFAdd(lhs, rhs);
        }
        return product ? builder.CreateMul(lhs, rhs) :
                         builder.CreateAdd(lhs, rhs);
    };
    for (auto offset = uint32_t{1u}; offset < _width; offset <<= 1u) {
        std::vector<int> shuffle;
        std::vector<::llvm::Constant *> enabled;
        shuffle.reserve(_width);
        enabled.reserve(_width);
        for (auto lane = uint32_t{0u}; lane < _width; lane++) {
            shuffle.emplace_back(lane >= offset ?
                                     static_cast<int>(lane - offset) :
                                     -1);
            enabled.emplace_back(builder.getInt1(lane >= offset));
        }
        auto *shifted = builder.CreateShuffleVector(scan, shuffle);
        auto *combined = binary(scan, shifted);
        scan = builder.CreateSelect(
            ::llvm::ConstantVector::get(enabled), combined, scan);
    }

    ::llvm::Constant *identity = element->isFloatingPointTy() ?
                                    static_cast<::llvm::Constant *>(
                                        ::llvm::ConstantFP::get(
                                            element, product ? 1.0 : 0.0)) :
                                    static_cast<::llvm::Constant *>(
                                        ::llvm::ConstantInt::get(
                                            element, product ? 1u : 0u));
    std::vector<int> exclusive_shuffle;
    exclusive_shuffle.reserve(_width);
    for (auto lane = uint32_t{0u}; lane < _width; lane++) {
        exclusive_shuffle.emplace_back(
            lane == 0u ? -1 : static_cast<int>(lane - 1u));
    }
    auto *exclusive = builder.CreateShuffleVector(scan, exclusive_shuffle);
    exclusive = builder.CreateInsertElement(
        exclusive, identity, uint64_t{0u});
    auto *inactive = ::llvm::Constant::getNullValue(values->getType());
    return builder.CreateSelect(participants, exclusive, inactive);
}

  ::llvm::Value *LLVMWarpCollectives::prefix_count_bits(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
      ::llvm::Value *participants) noexcept {
      if (!_validate_mask(predicate, "warp predicate must be an i1 lane vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *active = builder.CreateAnd(predicate, participants);
      auto *values = builder.CreateZExt(
          active, ::llvm::FixedVectorType::get(builder.getInt32Ty(), _width));
      return _prefix(builder, values, participants, false);
  }

  ::llvm::Value *LLVMWarpCollectives::_prefix_inclusive(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
      ::llvm::Value *participants, bool product) noexcept {
      auto *scan = _active_values(builder, values, participants, product);
      if (scan == nullptr) { return nullptr; }
      auto *element = ::llvm::cast<::llvm::VectorType>(scan->getType())
                          ->getElementType();
      auto binary = [&](::llvm::Value *lhs,
                        ::llvm::Value *rhs) noexcept -> ::llvm::Value * {
          if (element->isFloatingPointTy()) {
              return product ? builder.CreateFMul(lhs, rhs) :
                               builder.CreateFAdd(lhs, rhs);
          }
          return product ? builder.CreateMul(lhs, rhs) :
                           builder.CreateAdd(lhs, rhs);
      };
      for (auto offset = uint32_t{1u}; offset < _width; offset <<= 1u) {
          std::vector<int> shuffle;
          std::vector<::llvm::Constant *> enabled;
          shuffle.reserve(_width);
          enabled.reserve(_width);
          for (auto lane = uint32_t{0u}; lane < _width; lane++) {
              shuffle.emplace_back(lane >= offset ?
                                       static_cast<int>(lane - offset) :
                                       -1);
              enabled.emplace_back(builder.getInt1(lane >= offset));
          }
          auto *shifted = builder.CreateShuffleVector(scan, shuffle);
          auto *combined = binary(scan, shifted);
          scan = builder.CreateSelect(
              ::llvm::ConstantVector::get(enabled), combined, scan);
      }
      auto *inactive = ::llvm::Constant::getNullValue(values->getType());
      return builder.CreateSelect(participants, scan, inactive);
  }

  ::llvm::Value *LLVMWarpCollectives::prefix_count_bits_inclusive(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
      ::llvm::Value *participants) noexcept {
      if (!_validate_mask(predicate, "warp predicate must be an i1 lane vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *active = builder.CreateAnd(predicate, participants);
      auto *values = builder.CreateZExt(
          active, ::llvm::FixedVectorType::get(builder.getInt32Ty(), _width));
      return _prefix_inclusive(builder, values, participants, false);
  }

  ::llvm::Value *LLVMWarpCollectives::prefix_sum_inclusive(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
      const Type *leaf_type, ::llvm::Value *participants) noexcept {
      if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *wide = _widen_bf16_if_needed(builder, values, leaf_type);
      if (wide == nullptr) { return nullptr; }
      auto *result = _prefix_inclusive(builder, wide, participants, false);
      if (result == nullptr) { return nullptr; }
      return _narrow_bf16_if_needed(builder, result, leaf_type);
  }

  ::llvm::Value *LLVMWarpCollectives::prefix_product_inclusive(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
      const Type *leaf_type, ::llvm::Value *participants) noexcept {
      if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *wide = _widen_bf16_if_needed(builder, values, leaf_type);
      if (wide == nullptr) { return nullptr; }
      auto *result = _prefix_inclusive(builder, wide, participants, true);
      if (result == nullptr) { return nullptr; }
      return _narrow_bf16_if_needed(builder, result, leaf_type);
  }

  ::llvm::Value *LLVMWarpCollectives::ballot_find_msb(
      ::llvm::IRBuilder<> &builder,
      const std::array<::llvm::Value *, 4u> &words,
      ::llvm::Value *participants) noexcept {
      if (!_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *i32_lanes = ::llvm::FixedVectorType::get(
          builder.getInt32Ty(), _width);
      ::llvm::Value *zero = ::llvm::Constant::getNullValue(i32_lanes);
      ::llvm::Value *result = zero;
      for (auto word_index = uint32_t{0u}; word_index < 4u; word_index++) {
          auto *word = words[word_index];
          if (!_validate_vector(word, "ballot word must be a fixed-width vector")) {
              return nullptr;
          }
          if (word->getType() != i32_lanes) {
              _fail("ballot words must be i32 lane vectors");
              return nullptr;
          }
          auto *non_zero = builder.CreateICmpNE(word, zero);
          auto *leading_zeros = _count_leading_zeros(builder, word);
          auto *bit = builder.CreateSub(
              _splat_i32(builder, 31u), leading_zeros);
          auto *candidate = builder.CreateAdd(
              _splat_i32(builder, word_index * 32u), bit);
          result = builder.CreateSelect(non_zero, candidate, result);
      }
      return builder.CreateSelect(participants, result, zero);
  }

  ::llvm::Value *LLVMWarpCollectives::ballot_bit_extract(
      ::llvm::IRBuilder<> &builder,
      const std::array<::llvm::Value *, 4u> &words,
      ::llvm::Value *lanes, ::llvm::Value *participants) noexcept {
      auto *i32_lanes = ::llvm::FixedVectorType::get(
          builder.getInt32Ty(), _width);
      if (!_validate_vector(lanes, "ballot lane index must be a fixed-width vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      if (lanes->getType() != i32_lanes) {
          _fail("ballot lane index must be an i32 lane vector");
          return nullptr;
      }
      for (auto word_index = uint32_t{0u}; word_index < 4u; word_index++) {
          auto *word = words[word_index];
          if (!_validate_vector(word, "ballot word must be a fixed-width vector")) {
              return nullptr;
          }
          if (word->getType() != i32_lanes) {
              _fail("ballot words must be i32 lane vectors");
              return nullptr;
          }
      }
      auto *zero = ::llvm::Constant::getNullValue(i32_lanes);
      auto *word_index = builder.CreateLShr(lanes, _splat_i32(builder, 5u));
      auto *bit_index = builder.CreateAnd(lanes, _splat_i32(builder, 31u));
      auto *word = words[3u];
      for (auto candidate = uint32_t{2u};; candidate--) {
          auto *is_candidate = builder.CreateICmpEQ(
              word_index, _splat_i32(builder, candidate));
          word = builder.CreateSelect(is_candidate, words[candidate], word);
          if (candidate == 0u) { break; }
      }
      auto *shifted = builder.CreateLShr(word, bit_index);
      auto *bit = builder.CreateICmpNE(
          builder.CreateAnd(shifted, _splat_i32(builder, 1u)), zero);
      auto *in_bounds = builder.CreateICmpULT(lanes, _splat_i32(builder, 128u));
      auto *result = builder.CreateAnd(bit, in_bounds);
      return builder.CreateAnd(result, participants);
  }

  ::llvm::Value *LLVMWarpCollectives::inverse_ballot(
      ::llvm::IRBuilder<> &builder,
      const std::array<::llvm::Value *, 4u> &words,
      ::llvm::Value *participants) noexcept {
      return ballot_bit_extract(builder, words, _lane_ids(builder),
                                participants);
  }

  ::llvm::Value *LLVMWarpCollectives::match_any_word(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
      const Type *leaf_type, ::llvm::Value *participants) noexcept {
      if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *wide = _widen_bf16_if_needed(builder, values, leaf_type);
      if (wide == nullptr) { return nullptr; }
      auto is_float = _is_float_leaf(leaf_type, wide);
      auto *i32_lanes = ::llvm::FixedVectorType::get(
          builder.getInt32Ty(), _width);
      ::llvm::Value *zero = ::llvm::Constant::getNullValue(i32_lanes);
      ::llvm::Value *result = zero;
      auto max_lane = std::min<uint32_t>(_width, 32u);
      for (auto lane = uint32_t{0u}; lane < max_lane; lane++) {
          auto *broadcast = _broadcast_lane(builder, wide, lane);
          auto *equal = is_float ?
                            builder.CreateFCmpOEQ(wide, broadcast) :
                            builder.CreateICmpEQ(wide, broadcast);
          auto *active_lane = builder.CreateExtractElement(
              participants, static_cast<uint64_t>(lane));
          auto *take = builder.CreateAnd(
              equal, builder.CreateVectorSplat(_width, active_lane));
          auto *bit = builder.CreateSelect(
              take, _splat_i32(builder, 1u << lane), zero);
          result = builder.CreateOr(result, bit);
      }
      return builder.CreateSelect(participants, result, zero);
  }

  ::llvm::Value *LLVMWarpCollectives::multi_prefix(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
      ::llvm::Value *mask_word0, const Type *leaf_type,
      WarpReductionKind kind, ::llvm::Value *participants) noexcept {
      if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *i32_lanes = ::llvm::FixedVectorType::get(
          builder.getInt32Ty(), _width);
      if (!_validate_vector(mask_word0, "partition mask word must be a fixed-width vector") ||
          mask_word0->getType() != i32_lanes) {
          _fail("partition mask word must be an i32 lane vector");
          return nullptr;
      }
      auto *wide = _widen_bf16_if_needed(builder, values, leaf_type);
      if (wide == nullptr) { return nullptr; }
      auto is_float = _is_float_leaf(leaf_type, wide);
      auto signed_integer = _is_signed_leaf(leaf_type, wide);
      if (is_float && (kind == WarpReductionKind::bit_and ||
                       kind == WarpReductionKind::bit_or ||
                       kind == WarpReductionKind::bit_xor)) {
          _fail("warp bitwise multi-prefix requires integer lanes");
          return nullptr;
      }
      auto *identity = _identity(builder, wide->getType(), kind, signed_integer);
      if (identity == nullptr) { return nullptr; }
      auto *accumulator = identity;
      auto *lane_ids = _lane_ids(builder);
      auto *zero_i32 = _splat_i32(builder, 0u);
      auto *one_i32 = _splat_i32(builder, 1u);
      auto max_lane = std::min<uint32_t>(_width, 32u);
      for (auto lane = uint32_t{0u}; lane < max_lane; lane++) {
          auto *mask_bit = builder.CreateAnd(
              builder.CreateLShr(mask_word0, _splat_i32(builder, lane)),
              one_i32);
          auto *in_mask = builder.CreateICmpNE(mask_bit, zero_i32);
          auto *active_lane = builder.CreateExtractElement(
              participants, static_cast<uint64_t>(lane));
          auto *active_vec = builder.CreateVectorSplat(_width, active_lane);
          auto *before = builder.CreateICmpUGT(
              lane_ids, _splat_i32(builder, lane));
          auto *take = builder.CreateAnd(
              builder.CreateAnd(in_mask, active_vec), before);
          auto *source = _broadcast_lane(builder, wide, lane);
          auto *combined = _combine(builder, kind, signed_integer,
                                    accumulator, source);
          if (combined == nullptr) { return nullptr; }
          accumulator = builder.CreateSelect(take, combined, accumulator);
      }
      auto *result = _narrow_bf16_if_needed(builder, accumulator, leaf_type);
      if (result == nullptr) { return nullptr; }
      auto *inactive = ::llvm::Constant::getNullValue(result->getType());
      return builder.CreateSelect(participants, result, inactive);
  }

  ::llvm::Value *LLVMWarpCollectives::multi_prefix_count_bits(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
      ::llvm::Value *mask_word0,
      ::llvm::Value *participants) noexcept {
      if (!_validate_mask(predicate, "warp predicate must be an i1 lane vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *i32_lanes = ::llvm::FixedVectorType::get(
          builder.getInt32Ty(), _width);
      if (!_validate_vector(mask_word0, "partition mask word must be a fixed-width vector") ||
          mask_word0->getType() != i32_lanes) {
          _fail("partition mask word must be an i32 lane vector");
          return nullptr;
      }
      auto *zero = ::llvm::Constant::getNullValue(i32_lanes);
      auto *one = _splat_i32(builder, 1u);
      ::llvm::Value *count = zero;
      auto *lane_ids = _lane_ids(builder);
      auto max_lane = std::min<uint32_t>(_width, 32u);
      for (auto lane = uint32_t{0u}; lane < max_lane; lane++) {
          auto *mask_bit = builder.CreateAnd(
              builder.CreateLShr(mask_word0, _splat_i32(builder, lane)),
              one);
          auto *in_mask = builder.CreateICmpNE(mask_bit, zero);
          auto *active_lane = builder.CreateExtractElement(
              participants, static_cast<uint64_t>(lane));
          auto *predicate_lane = builder.CreateExtractElement(
              predicate, static_cast<uint64_t>(lane));
          auto *take_lane = builder.CreateAnd(active_lane, predicate_lane);
          auto *before = builder.CreateICmpUGT(
              lane_ids, _splat_i32(builder, lane));
          auto *take = builder.CreateAnd(
              builder.CreateAnd(in_mask,
                                builder.CreateVectorSplat(_width, take_lane)),
              before);
          count = builder.CreateAdd(
              count, builder.CreateSelect(take, one, zero));
      }
      return builder.CreateSelect(participants, count, zero);
  }

  ::llvm::Value *LLVMWarpCollectives::clustered_reduce(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
      const Type *leaf_type, WarpReductionKind kind,
      uint32_t cluster_size, ::llvm::Value *participants) noexcept {
      if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      if (cluster_size == 0u || (cluster_size & (cluster_size - 1u)) != 0u) {
          _fail("clustered warp reduction requires a power-of-two cluster size");
          return nullptr;
      }
      auto *wide = _widen_bf16_if_needed(builder, values, leaf_type);
      if (wide == nullptr) { return nullptr; }
      auto is_float = _is_float_leaf(leaf_type, wide);
      auto signed_integer = _is_signed_leaf(leaf_type, wide);
      if (is_float && (kind == WarpReductionKind::bit_and ||
                       kind == WarpReductionKind::bit_or ||
                       kind == WarpReductionKind::bit_xor)) {
          _fail("clustered warp bitwise reduction requires integer lanes");
          return nullptr;
      }
      auto *identity = _identity(builder, wide->getType(), kind, signed_integer);
      if (identity == nullptr) { return nullptr; }
      auto *accumulator = identity;
      auto *lane_ids = _lane_ids(builder);
      auto *cluster_of_lane = builder.CreateUDiv(
          lane_ids, _splat_i32(builder, cluster_size));
      for (auto lane = uint32_t{0u}; lane < _width; lane++) {
          auto *same_cluster = builder.CreateICmpEQ(
              cluster_of_lane, _splat_i32(builder, lane / cluster_size));
          auto *active_lane = builder.CreateExtractElement(
              participants, static_cast<uint64_t>(lane));
          auto *take = builder.CreateAnd(
              same_cluster, builder.CreateVectorSplat(_width, active_lane));
          auto *source = _broadcast_lane(builder, wide, lane);
          auto *combined = _combine(builder, kind, signed_integer,
                                    accumulator, source);
          if (combined == nullptr) { return nullptr; }
          accumulator = builder.CreateSelect(take, combined, accumulator);
      }
      auto *result = _narrow_bf16_if_needed(builder, accumulator, leaf_type);
      if (result == nullptr) { return nullptr; }
      auto *inactive = ::llvm::Constant::getNullValue(result->getType());
      return builder.CreateSelect(participants, result, inactive);
  }

  ::llvm::Value *LLVMWarpCollectives::quad_vote(
      ::llvm::IRBuilder<> &builder, ::llvm::Value *predicate,
      bool all, ::llvm::Value *participants) noexcept {
      if (!_validate_mask(predicate, "warp predicate must be an i1 lane vector") ||
          !_validate_mask(participants,
                          "participant mask must be an i1 lane vector")) {
          return nullptr;
      }
      auto *i1_lanes = ::llvm::FixedVectorType::get(
          builder.getInt1Ty(), _width);
      auto *zero = ::llvm::Constant::getNullValue(i1_lanes);
      auto *one = ::llvm::Constant::getAllOnesValue(i1_lanes);
      ::llvm::Value *accumulator = all ?
                                       static_cast<::llvm::Value *>(one) :
                                       static_cast<::llvm::Value *>(zero);
      auto *lane_ids = _lane_ids(builder);
      auto *quad_base = builder.CreateAnd(lane_ids, _splat_i32(builder, ~3u));
      for (auto lane = uint32_t{0u}; lane < _width; lane++) {
          auto *same_quad = builder.CreateICmpEQ(
              quad_base, _splat_i32(builder, lane & ~3u));
          auto *active_lane = builder.CreateExtractElement(
              participants, static_cast<uint64_t>(lane));
          auto *predicate_lane = builder.CreateExtractElement(
              predicate, static_cast<uint64_t>(lane));
          auto *relevant = builder.CreateAnd(
              same_quad, builder.CreateVectorSplat(_width, active_lane));
          auto *predicate_vec = builder.CreateVectorSplat(
              _width, predicate_lane);
          if (all) {
              auto *ok = builder.CreateOr(
                  builder.CreateNot(relevant), predicate_vec);
              accumulator = builder.CreateAnd(accumulator, ok);
          } else {
              auto *any = builder.CreateAnd(relevant, predicate_vec);
              accumulator = builder.CreateOr(accumulator, any);
          }
      }
      return builder.CreateSelect(participants, accumulator, zero);
  }

::llvm::Value *LLVMWarpCollectives::prefix_sum(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    return _prefix(builder, values, participants, false);
}

::llvm::Value *LLVMWarpCollectives::prefix_product(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    return _prefix(builder, values, participants, true);
}

LLVMReadLaneResult LLVMWarpCollectives::read_lane(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *source_lanes,
    ::llvm::Value *participants) noexcept {
    if (!_validate_vector(values, "warp value must be a fixed-width vector") ||
        !_validate_vector(source_lanes,
                          "source lanes must be a fixed-width vector") ||
        !_validate_mask(participants,
                        "participant mask must be an i1 lane vector")) {
        return {};
    }
    auto *source_type = ::llvm::cast<::llvm::VectorType>(
                            source_lanes->getType())
                            ->getElementType();
    if (!source_type->isIntegerTy()) {
        _fail("source lanes must contain integers");
        return {};
    }
    auto *result_type = values->getType();
    auto *invalid_type = participants->getType();
    if (auto *source = ::llvm::getSplatValue(source_lanes);
        source != nullptr && !luisa::compute::detail::env_flag("LUISA_SIMD_DISABLE_UNIFORM_READ_LANE")) {
        // An explicit LLVM splat is a broadcast, not an arbitrary shuffle.
        // Source-index equality in only the active cohort is normalized to
        // this form by the emitter using the current participant mask.
        auto *zero_source = ::llvm::ConstantInt::get(source_type, 0u);
        source = builder.CreateSelect(builder.CreateOrReduce(participants), source, zero_source);
        auto *in_range = builder.CreateICmpULT(source, ::llvm::ConstantInt::get(source_type, _width));
        auto *safe_source = builder.CreateSelect(in_range, source, zero_source);
        auto *source_active = builder.CreateExtractElement(participants, safe_source);
        auto *valid_source = builder.CreateAnd(in_range, source_active);
        auto *read = builder.CreateExtractElement(values, safe_source, "warp.broadcast.read");
        auto *zero = ::llvm::Constant::getNullValue(::llvm::cast<::llvm::VectorType>(result_type)->getElementType());
        auto *broadcast = builder.CreateVectorSplat(_width, builder.CreateSelect(valid_source, read, zero));
        return {.values = builder.CreateSelect(participants, broadcast, ::llvm::Constant::getNullValue(result_type)),
                .invalid_lanes = builder.CreateAnd(participants, builder.CreateVectorSplat(_width, builder.CreateNot(valid_source)))};
    }
    ::llvm::Value *result = ::llvm::PoisonValue::get(result_type);
    ::llvm::Value *invalid = ::llvm::PoisonValue::get(invalid_type);
    for (auto lane = uint32_t{0u}; lane < _width; lane++) {
        auto *source = builder.CreateExtractElement(source_lanes, lane);
        auto *in_range = builder.CreateICmpULT(
            source, ::llvm::ConstantInt::get(source_type, _width));
        auto *safe_source = builder.CreateSelect(
            in_range, source, ::llvm::ConstantInt::get(source_type, 0u));
        auto *source_active = builder.CreateExtractElement(
            participants, safe_source);
        auto *destination_active = builder.CreateExtractElement(
            participants, lane);
        auto *valid = builder.CreateAnd(
            destination_active,
            builder.CreateAnd(in_range, source_active));
        auto *read = builder.CreateExtractElement(values, safe_source);
        auto *zero = ::llvm::Constant::getNullValue(
            ::llvm::cast<::llvm::VectorType>(result_type)->getElementType());
        result = builder.CreateInsertElement(
            result, builder.CreateSelect(valid, read, zero), lane);
        invalid = builder.CreateInsertElement(
            invalid, builder.CreateAnd(destination_active,
                                       builder.CreateNot(valid)), lane);
    }
    return {.values = result, .invalid_lanes = invalid};
}

LLVMReadLaneResult LLVMWarpCollectives::read_first_active_lane(
    ::llvm::IRBuilder<> &builder, ::llvm::Value *values,
    ::llvm::Value *participants) noexcept {
    auto *first = first_active_lane(builder, participants);
    if (first == nullptr) { return {}; }
    auto *source_type = ::llvm::FixedVectorType::get(
        builder.getInt32Ty(), _width);
    return read_lane(builder, values,
                     builder.CreateVectorSplat(
                         source_type->getElementCount(), first),
                     participants);
}

}// namespace luisa::compute::simd
