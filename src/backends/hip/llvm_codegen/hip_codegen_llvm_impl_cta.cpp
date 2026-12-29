//
// Created by mike on 3/19/26.
//

#include "hip_codegen_llvm_impl.h"
#include <luisa/core/stl/memory.h>
#include <algorithm>

namespace luisa::compute::hip {

namespace {

using IB = HIPCodegenLLVMImpl::IB;

[[nodiscard]] bool is_bfloat16_scalar_or_vector(const Type *type) noexcept {
    if (type == nullptr) { return false; }
    if (type->is_bfloat16()) { return true; }
    return type->is_vector() && type->element()->is_bfloat16();
}

[[nodiscard]] llvm::Value *widen_bfloat16_scalar(IB &b, llvm::Value *value) noexcept {
    if (value->getType()->isBFloatTy()) {
        value = b.CreateBitCast(value, b.getInt16Ty());
    } else {
        LUISA_DEBUG_ASSERT(value->getType()->isIntegerTy(16));
    }
    auto bits = b.CreateShl(b.CreateZExt(value, b.getInt32Ty()), b.getInt32(16u));
    return b.CreateBitCast(bits, b.getFloatTy());
}

[[nodiscard]] llvm::Value *narrow_float_to_bfloat16_scalar(
    IB &b, llvm::Value *value, llvm::Type *dst_type) noexcept {
    LUISA_DEBUG_ASSERT(value->getType()->isFloatTy());
    auto bits = b.CreateBitCast(value, b.getInt32Ty());
    auto lsb = b.CreateAnd(b.CreateLShr(bits, b.getInt32(16u)), b.getInt32(1u));
    auto rounded = b.CreateAdd(bits, b.CreateAdd(b.getInt32(0x7fffu), lsb));
    auto narrowed = b.CreateTrunc(b.CreateLShr(rounded, b.getInt32(16u)), b.getInt16Ty());
    auto is_nan = b.CreateICmpUGT(
        b.CreateAnd(bits, b.getInt32(0x7fffffffu)), b.getInt32(0x7f800000u));
    auto nan_bits = b.CreateOr(
        b.CreateTrunc(b.CreateLShr(bits, b.getInt32(16u)), b.getInt16Ty()),
        b.getInt16(0x0040u));
    auto raw = b.CreateSelect(is_nan, nan_bits, narrowed);
    if (dst_type->isBFloatTy()) {
        return b.CreateBitCast(raw, dst_type);
    }
    LUISA_DEBUG_ASSERT(dst_type->isIntegerTy(16));
    return raw;
}

[[nodiscard]] llvm::Value *widen_bfloat16_value(
    IB &b, llvm::Value *value, const Type *type) noexcept {
    if (type->is_bfloat16()) {
        return widen_bfloat16_scalar(b, value);
    }
    LUISA_DEBUG_ASSERT(type->is_vector() && type->element()->is_bfloat16());
    auto dim = type->dimension();
    auto *f32_type = llvm::FixedVectorType::get(b.getFloatTy(), dim);
    auto result = static_cast<llvm::Value *>(llvm::PoisonValue::get(f32_type));
    for (auto i = 0u; i < dim; i++) {
        auto element = b.CreateExtractElement(value, i);
        result = b.CreateInsertElement(result, widen_bfloat16_scalar(b, element), i);
    }
    return result;
}

[[nodiscard]] llvm::Value *narrow_to_bfloat16_value(
    IB &b, llvm::Value *value, const Type *type, llvm::Type *dst_type) noexcept {
    if (type->is_bfloat16()) {
        return narrow_float_to_bfloat16_scalar(b, value, dst_type);
    }
    LUISA_DEBUG_ASSERT(type->is_vector() && type->element()->is_bfloat16());
    LUISA_DEBUG_ASSERT(dst_type->isVectorTy());
    auto dim = type->dimension();
    auto element_type = llvm::cast<llvm::FixedVectorType>(dst_type)->getElementType();
    auto result = static_cast<llvm::Value *>(llvm::PoisonValue::get(dst_type));
    for (auto i = 0u; i < dim; i++) {
        auto element = b.CreateExtractElement(value, i);
        auto narrowed = narrow_float_to_bfloat16_scalar(b, element, element_type);
        result = b.CreateInsertElement(result, narrowed, i);
    }
    return result;
}

}// namespace

llvm::Value *HIPCodegenLLVMImpl::_translate_thread_group_inst(IB &b, FunctionContext &func_ctx, const xir::ThreadGroupInst *inst) noexcept {

    auto wave_size = _config.wave_size;
    LUISA_DEBUG_ASSERT(wave_size == 32u || wave_size == 64u);
    auto mask_type = wave_size == 64 ? static_cast<llvm::Type *>(b.getInt64Ty()) : static_cast<llvm::Type *>(b.getInt32Ty());
    auto mask_zero = llvm::Constant::getNullValue(mask_type);
    auto mask_constant = [&](uint64_t value) noexcept -> llvm::Constant * {
        return wave_size == 64 ? static_cast<llvm::Constant *>(b.getInt64(value)) :
                                 static_cast<llvm::Constant *>(b.getInt32(static_cast<uint32_t>(value)));
    };
    auto mask_all_ones = [&]() noexcept -> llvm::Constant * {
        return wave_size == 64 ? static_cast<llvm::Constant *>(b.getInt64(~0ull)) :
                                 static_cast<llvm::Constant *>(b.getInt32(~0u));
    };
    auto low_bits_mask = [&](uint32_t bits) noexcept -> llvm::Constant * {
        if (bits >= wave_size) { return mask_all_ones(); }
        return mask_constant((uint64_t{1u} << bits) - 1u);
    };
    auto to_mask_type = [&](llvm::Value *value) noexcept -> llvm::Value * {
        return wave_size == 64 ? b.CreateZExt(value, b.getInt64Ty()) : value;
    };
    auto normalize_u32 = [&](llvm::Value *value) noexcept -> llvm::Value * {
        auto type = value->getType();
        if (type->isIntegerTy(32)) { return value; }
        LUISA_DEBUG_ASSERT(type->isIntegerTy());
        if (type->getIntegerBitWidth() < 32u) {
            return b.CreateZExt(value, b.getInt32Ty());
        }
        return b.CreateTrunc(value, b.getInt32Ty());
    };

    auto shuffle_idx = [&](llvm::Value *value, llvm::Value *src_lane) noexcept -> llvm::Value * {
        // readlane broadcasts one lane selected by a scalar index. Warp
        // shuffles have a different source lane in every thread, so using it
        // here lets the backend scalarize a divergent index and produces
        // incorrect reductions. ds_bpermute is AMDGPU's divergent gather;
        // its index is a byte address within the wave.
        auto byte_index = b.CreateShl(src_lane, b.getInt32(2u));
        return b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::amdgcn_ds_bpermute,
                                 {byte_index, value});
    };

    auto safe_shuffle_lane = [&](llvm::Value *src_lane) noexcept -> llvm::Value * {
        auto lane_id = _read_warp_lane_id(b, func_ctx);
        auto in_range = b.CreateICmpULT(src_lane, b.getInt32(wave_size));
        return b.CreateSelect(in_range, src_lane, lane_id);
    };

    auto pack_into_i32_vector = [&](llvm::Value *v) noexcept {
        LUISA_DEBUG_ASSERT(v->getType()->isIntOrIntVectorTy() || v->getType()->isFPOrFPVectorTy());
        auto bitwidth = _data_layout->getTypeSizeInBits(v->getType()).getFixedValue();
        auto n = static_cast<unsigned>((bitwidth + 31u) / 32u);
        auto packed_bitwidth = n * 32u;
        v = b.CreateBitCast(v, b.getIntNTy(static_cast<unsigned>(bitwidth)));
        if (bitwidth < packed_bitwidth) {
            v = b.CreateZExt(v, b.getIntNTy(packed_bitwidth));
        }
        return std::make_pair(b.CreateBitCast(v, llvm::VectorType::get(b.getInt32Ty(), n, false)), n);
    };

    auto unpack_from_i32_vector = [&](llvm::Value *v, llvm::Type *target_type) noexcept {
        LUISA_DEBUG_ASSERT(v->getType()->isIntOrIntVectorTy(32));
        LUISA_DEBUG_ASSERT(target_type->isIntOrIntVectorTy() || target_type->isFPOrFPVectorTy());
        auto bitwidth = _data_layout->getTypeSizeInBits(target_type).getFixedValue();
        auto packed_bitwidth = _data_layout->getTypeSizeInBits(v->getType()).getFixedValue();
        v = b.CreateBitCast(v, b.getIntNTy(static_cast<unsigned>(packed_bitwidth)));
        if (bitwidth < packed_bitwidth) {
            v = b.CreateTrunc(v, b.getIntNTy(static_cast<unsigned>(bitwidth)));
        }
        return b.CreateBitCast(v, target_type);
    };

    auto shuffle_arbitrary_value = [&](auto &&self, llvm::Value *value, llvm::Value *src_lane) noexcept -> llvm::Value * {
        if (auto array_type = llvm::dyn_cast<llvm::ArrayType>(value->getType())) {
            auto result = static_cast<llvm::Value *>(llvm::PoisonValue::get(array_type));
            for (auto i = 0u; i < array_type->getNumElements(); i++) {
                auto elem = b.CreateExtractValue(value, {i});
                auto shuffled_elem = self(self, elem, src_lane);
                result = b.CreateInsertValue(result, shuffled_elem, {i});
            }
            return result;
        }
        auto [packed_value, packed_i32_count] = pack_into_i32_vector(value);
        auto shuffled_packed = static_cast<llvm::Value *>(llvm::PoisonValue::get(packed_value->getType()));
        for (auto i = 0u; i < packed_i32_count; i++) {
            auto elem = b.CreateExtractElement(packed_value, i);
            auto shuffled_elem = shuffle_idx(elem, src_lane);
            shuffled_packed = b.CreateInsertElement(shuffled_packed, shuffled_elem, i);
        }
        return unpack_from_i32_vector(shuffled_packed, value->getType());
    };

    auto popcount_mask = [&](llvm::Value *mask) noexcept -> llvm::Value * {
        auto count = b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, mask);
        return wave_size == 64 ? b.CreateTrunc(count, b.getInt32Ty()) : count;
    };

    // Returns the physical lane containing the zero-based active-lane rank.
    // This is a broadword select: each step chooses the lower or upper half of
    // the remaining mask. Callers mask off out-of-range ranks before consuming
    // the shuffled value, so this helper never needs an undefined shift/index.
    auto select_active_lane = [&](llvm::Value *mask, llvm::Value *rank) noexcept -> llvm::Value * {
        auto selected_lane = static_cast<llvm::Value *>(b.getInt32(0));
        auto relative_rank = rank;
        auto remaining_mask = mask;
        for (auto half_width = wave_size / 2u; half_width >= 1u; half_width /= 2u) {
            auto lower_bits = (uint64_t{1} << half_width) - 1u;
            auto lower_mask = b.CreateAnd(remaining_mask, mask_constant(lower_bits));
            auto lower_count = popcount_mask(lower_mask);
            auto select_upper = b.CreateICmpUGE(relative_rank, lower_count);
            relative_rank = b.CreateSelect(select_upper, b.CreateSub(relative_rank, lower_count), relative_rank);
            selected_lane = b.CreateSelect(select_upper,
                                           b.CreateAdd(selected_lane, b.getInt32(half_width)),
                                           selected_lane);
            remaining_mask = b.CreateSelect(select_upper,
                                            b.CreateLShr(remaining_mask, mask_constant(half_width)),
                                            lower_mask);
        }
        return selected_lane;
    };

    auto shuffle_value = [&](llvm::Value *value, llvm::Value *src_lane) noexcept -> llvm::Value * {
        auto shuffled_value = static_cast<llvm::Value *>(nullptr);
        if (auto vt = llvm::dyn_cast<llvm::VectorType>(value->getType())) {
            llvm::SmallVector<llvm::Value *, 8> shuffled_values;
            auto dim = vt->getElementCount().getFixedValue();
            for (auto i = 0u; i < dim; i++) {
                auto elem = b.CreateExtractElement(value, i);
                shuffled_values.emplace_back(shuffle_idx(elem, src_lane));
            }
            shuffled_value = _create_llvm_vector(b, shuffled_values);
        } else {
            shuffled_value = shuffle_idx(value, src_lane);
        }
        return shuffled_value;
    };

    auto compute_type_for = [&](const Type *value_type) noexcept -> llvm::Type * {
        if (is_bfloat16_scalar_or_vector(value_type)) {
            return value_type->is_bfloat16() ?
                       static_cast<llvm::Type *>(b.getFloatTy()) :
                       static_cast<llvm::Type *>(llvm::FixedVectorType::get(b.getFloatTy(), value_type->dimension()));
        }
        return _get_llvm_type(value_type)->reg_type;
    };
    auto prepare_value_for_arith = [&](llvm::Value *value, const Type *value_type) noexcept -> llvm::Value * {
        return is_bfloat16_scalar_or_vector(value_type) ?
                   widen_bfloat16_value(b, value, value_type) :
                   value;
    };
    auto finish_arith_value = [&](llvm::Value *value, const Type *value_type, llvm::Type *raw_type) noexcept -> llvm::Value * {
        return is_bfloat16_scalar_or_vector(value_type) ?
                   narrow_to_bfloat16_value(b, value, value_type, raw_type) :
                   value;
    };

    auto combine_binary = [&](xir::ThreadGroupOp op, const Type *value_type, llvm::Value *x, llvm::Value *y) noexcept -> llvm::Value * {
        switch (op) {
            case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND:
            case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
            case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
                return b.CreateAnd(x, y);
            case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR:
            case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
            case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
                return b.CreateOr(x, y);
            case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
            case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
            case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR:
                return b.CreateXor(x, y);
            case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
            case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
                if (value_type->is_float_or_float_vector()) {
                    return b.CreateBinaryIntrinsic(llvm::Intrinsic::maxnum, x, y);
                }
                if (value_type->is_int_or_int_vector()) {
                    return b.CreateBinaryIntrinsic(llvm::Intrinsic::smax, x, y);
                }
                return b.CreateBinaryIntrinsic(llvm::Intrinsic::umax, x, y);
            case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
            case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
                if (value_type->is_float_or_float_vector()) {
                    return b.CreateBinaryIntrinsic(llvm::Intrinsic::minnum, x, y);
                }
                if (value_type->is_int_or_int_vector()) {
                    return b.CreateBinaryIntrinsic(llvm::Intrinsic::smin, x, y);
                }
                return b.CreateBinaryIntrinsic(llvm::Intrinsic::umin, x, y);
            case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
            case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT:
            case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
            case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
            case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
                return x->getType()->isFPOrFPVectorTy() ? b.CreateFMul(x, y) : b.CreateMul(x, y);
            case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
            case xir::ThreadGroupOp::WARP_PREFIX_SUM:
            case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
            case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
            case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
                return x->getType()->isFPOrFPVectorTy() ? b.CreateFAdd(x, y) : b.CreateAdd(x, y);
            default: break;
        }
        LUISA_ERROR_WITH_LOCATION("Invalid warp reduction operation.");
    };

    auto reduce_active = [&](llvm::Value *mask, llvm::Value *value, auto binary_op) noexcept -> llvm::Value * {
        LUISA_DEBUG_ASSERT(value->getType()->isIntOrIntVectorTy(32));
        auto prefix_mask = _read_warp_prefix_lane_mask(b, func_ctx);
        auto rank = popcount_mask(b.CreateAnd(mask, prefix_mask));
        auto active_count = popcount_mask(mask);
        for (auto offset = 1u; offset < wave_size; offset *= 2u) {
            auto partner_rank = b.CreateAdd(rank, b.getInt32(offset));
            auto is_group_root = b.CreateICmpEQ(
                b.CreateAnd(rank, b.getInt32(2u * offset - 1u)), b.getInt32(0));
            auto partner_exists = b.CreateICmpULT(partner_rank, active_count);
            auto partner_lane = select_active_lane(mask, partner_rank);
            auto shuffled_value = shuffle_value(value, partner_lane);
            auto combine = b.CreateAnd(is_group_root, partner_exists);
            value = b.CreateSelect(combine, binary_op(value, shuffled_value), value);
        }
        auto first_active_lane = select_active_lane(mask, b.getInt32(0));
        return shuffle_value(value, first_active_lane);
    };

    auto reduce_prefix = [&](llvm::Value *mask, llvm::Value *unit, llvm::Value *value, auto binary_op) noexcept {
        LUISA_DEBUG_ASSERT(value->getType()->isIntOrIntVectorTy(32));
        auto prefix_mask = _read_warp_prefix_lane_mask(b, func_ctx);
        auto rank = popcount_mask(b.CreateAnd(mask, prefix_mask));
        for (auto offset = 1u; offset < wave_size; offset *= 2u) {
            auto has_predecessor = b.CreateICmpUGE(rank, b.getInt32(offset));
            auto predecessor_rank = b.CreateSub(rank, b.getInt32(offset));
            auto predecessor_lane = select_active_lane(mask, predecessor_rank);
            auto shuffled_value = shuffle_value(value, predecessor_lane);
            value = b.CreateSelect(has_predecessor, binary_op(value, shuffled_value), value);
        }
        auto is_first_active = b.CreateICmpEQ(rank, b.getInt32(0));
        auto previous_rank = b.CreateSub(rank, b.getInt32(1));
        auto previous_lane = select_active_lane(mask, previous_rank);
        auto exclusive_value = shuffle_value(value, previous_lane);
        return b.CreateSelect(is_first_active, unit, exclusive_value);
    };

    auto extract_mask_bits = [&](llvm::Value *mask_vec) noexcept -> llvm::Value * {
        auto lo = b.CreateExtractElement(mask_vec, b.getInt32(0u));
        if (wave_size == 32) { return lo; }
        auto hi = b.CreateExtractElement(mask_vec, b.getInt32(1u));
        return b.CreateOr(b.CreateZExt(lo, b.getInt64Ty()),
                          b.CreateShl(b.CreateZExt(hi, b.getInt64Ty()), b.getInt64(32u)));
    };

    auto ballot_type = mask_type;
    auto ballot = [&](llvm::Value *pred) noexcept {
        return b.CreateIntrinsic(ballot_type, llvm::Intrinsic::amdgcn_ballot, {pred});
    };

    switch (auto op = inst->op()) {
        case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER: {
            return nullptr;
        }
        case xir::ThreadGroupOp::RASTER_QUAD_DDX: LUISA_ERROR_WITH_LOCATION("RASTER_QUAD_DDX is not supported in HIP backend.");
        case xir::ThreadGroupOp::RASTER_QUAD_DDY: LUISA_ERROR_WITH_LOCATION("RASTER_QUAD_DDY is not supported in HIP backend.");
        case xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool());
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_first_wide = b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true));
            auto llvm_first = wave_size == 64 ? b.CreateTrunc(llvm_first_wide, b.getInt32Ty()) : llvm_first_wide;
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            return b.CreateICmpEQ(llvm_lane_id, llvm_first);
        }
        case xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE: {
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto result_wide = b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true));
            return wave_size == 64 ? b.CreateTrunc(result_wide, b.getInt32Ty()) : result_wide;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool_or_bool_vector());
            LUISA_DEBUG_ASSERT(inst->operand_count() == 1 && inst->operand(0)->type()->is_scalar_or_vector());
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto value_type = inst->operand(0)->type();
            auto compute_llvm_type = compute_type_for(value_type);
            auto llvm_compare_value = prepare_value_for_arith(llvm_value, value_type);
            auto llvm_first_wide = b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true));
            auto llvm_first_active_lane_id = wave_size == 64 ? b.CreateTrunc(llvm_first_wide, b.getInt32Ty()) : llvm_first_wide;
            auto [llvm_packed_value, packed_i32_count] = pack_into_i32_vector(llvm_compare_value);
            auto llvm_packed_value_from_first = static_cast<llvm::Value *>(llvm::PoisonValue::get(llvm_packed_value->getType()));
            for (auto i = 0u; i < packed_i32_count; i++) {
                auto llvm_local_elem = b.CreateExtractElement(llvm_packed_value, i);
                auto llvm_elem_from_first = shuffle_idx(llvm_local_elem, llvm_first_active_lane_id);
                llvm_packed_value_from_first = b.CreateInsertElement(llvm_packed_value_from_first, llvm_elem_from_first, i);
            }
            auto llvm_value_from_first = unpack_from_i32_vector(llvm_packed_value_from_first, compute_llvm_type);
            auto llvm_cmp = compute_llvm_type->isFPOrFPVectorTy() ?
                                b.CreateFCmpOEQ(llvm_compare_value, llvm_value_from_first) :
                                b.CreateICmpEQ(llvm_compare_value, llvm_value_from_first);
            if (inst->type()->is_bool()) {
                auto llvm_ballot = ballot(llvm_cmp);
                return b.CreateICmpEQ(llvm_ballot, llvm_active_mask);
            }
            auto llvm_result = static_cast<llvm::Value *>(llvm::PoisonValue::get(llvm_cmp->getType()));
            for (auto i = 0u; i < inst->type()->dimension(); i++) {
                auto llvm_elem = b.CreateExtractElement(llvm_cmp, i);
                auto llvm_ballot_elem = ballot(llvm_elem);
                auto llvm_elem_voted = b.CreateICmpEQ(llvm_ballot_elem, llvm_active_mask);
                llvm_result = b.CreateInsertElement(llvm_result, llvm_elem_voted, i);
            }
            return llvm_result;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR: {
            LUISA_DEBUG_ASSERT(inst->operand_count() == 1 && inst->type() == inst->operand(0)->type());
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_value->getType()->isIntOrIntVectorTy());
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto [llvm_packed_value, packed_i32_count] = pack_into_i32_vector(llvm_value);
            auto llvm_result_packed = static_cast<llvm::Value *>(llvm::PoisonValue::get(llvm_packed_value->getType()));
            auto handle_one_i32 = [&](llvm::Value *llvm_local_i32) noexcept -> llvm::Value * {
                return reduce_active(llvm_active_mask, llvm_local_i32, [&](auto x, auto y) noexcept {
                    switch (op) {
                        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND: return b.CreateAnd(x, y);
                        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR: return b.CreateOr(x, y);
                        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR: return b.CreateXor(x, y);
                        default: break;
                    }
                    LUISA_ERROR_WITH_LOCATION("Invalid bitwise warp reduction op.");
                });
            };
            for (auto i = 0u; i < packed_i32_count; i++) {
                auto llvm_local_elem = b.CreateExtractElement(llvm_packed_value, i);
                auto llvm_reduced_elem = handle_one_i32(llvm_local_elem);
                llvm_result_packed = b.CreateInsertElement(llvm_result_packed, llvm_reduced_elem, i);
            }
            return unpack_from_i32_vector(llvm_result_packed, llvm_value->getType());
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS: {
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_ballot_val = ballot(llvm_pred);
            auto pop = b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, llvm_ballot_val);
            return wave_size == 64 ? b.CreateTrunc(pop, b.getInt32Ty()) : pop;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_MAX: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_ACTIVE_MIN: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_ACTIVE_SUM: {
            LUISA_DEBUG_ASSERT(inst->operand_count() == 1 && inst->type() == inst->operand(0)->type());
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto value_type = inst->type();
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto compute_llvm_type = compute_type_for(value_type);
            auto compute_value = prepare_value_for_arith(llvm_value, value_type);
            auto llvm_packed_value = pack_into_i32_vector(compute_value).first;
            auto llvm_result_packed = reduce_active(llvm_active_mask, llvm_packed_value, [&](auto x, auto y) noexcept {
                x = unpack_from_i32_vector(x, compute_llvm_type);
                y = unpack_from_i32_vector(y, compute_llvm_type);
                auto reduced = combine_binary(op, value_type, x, y);
                return pack_into_i32_vector(reduced).first;
            });
            auto llvm_result = unpack_from_i32_vector(llvm_result_packed, compute_llvm_type);
            return finish_arith_value(llvm_result, value_type, llvm_value->getType());
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_ballot_val = ballot(llvm_pred);
            return b.CreateICmpEQ(llvm_ballot_val, llvm_active_mask);
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ANY: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_ballot_val = ballot(llvm_pred);
            return b.CreateICmpNE(llvm_ballot_val, mask_zero);
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<int4>() || inst->type() == Type::of<uint4>());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_ballot_val = ballot(llvm_pred);
            auto llvm_zero = llvm::Constant::getNullValue(llvm::VectorType::get(b.getInt32Ty(), 4, false));
            if (wave_size == 64) {
                auto lo = b.CreateTrunc(llvm_ballot_val, b.getInt32Ty());
                auto hi = b.CreateTrunc(b.CreateLShr(llvm_ballot_val, b.getInt64(32)), b.getInt32Ty());
                auto result = b.CreateInsertElement(llvm_zero, lo, b.getInt64(0));
                return b.CreateInsertElement(result, hi, b.getInt64(1));
            }
            return b.CreateInsertElement(llvm_zero, llvm_ballot_val, b.getInt64(0));
        }
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS: {
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_ballot_val = ballot(llvm_pred);
            auto llvm_prefix_mask = _read_warp_prefix_lane_mask(b, func_ctx);
            auto llvm_ballot_and_prefix = b.CreateAnd(llvm_ballot_val, llvm_prefix_mask);
            auto pop = b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, llvm_ballot_and_prefix);
            return wave_size == 64 ? b.CreateTrunc(pop, b.getInt32Ty()) : pop;
        }
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE: {
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_ballot_val = ballot(llvm_pred);
            auto llvm_prefix_mask = _read_warp_prefix_lane_mask(b, func_ctx);
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_lane_bit = b.CreateShl(mask_constant(1u), to_mask_type(llvm_lane_id));
            auto llvm_inclusive_mask = b.CreateOr(llvm_prefix_mask, llvm_lane_bit);
            auto pop = b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, b.CreateAnd(llvm_ballot_val, llvm_inclusive_mask));
            return wave_size == 64 ? b.CreateTrunc(pop, b.getInt32Ty()) : pop;
        }
        case xir::ThreadGroupOp::WARP_PREFIX_SUM: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT: {
            LUISA_DEBUG_ASSERT(inst->operand_count() == 1 && inst->type() == inst->operand(0)->type());
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto value_type = inst->type();
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto compute_llvm_type = compute_type_for(value_type);
            auto compute_value = prepare_value_for_arith(llvm_value, value_type);
            auto llvm_packed_value = pack_into_i32_vector(compute_value).first;
            auto llvm_unit = op == xir::ThreadGroupOp::WARP_PREFIX_SUM ?
                                 llvm::Constant::getNullValue(compute_llvm_type) :
                                 (compute_llvm_type->isIntOrIntVectorTy() ?
                                      static_cast<llvm::Constant *>(llvm::ConstantInt::get(compute_llvm_type, 1)) :
                                      static_cast<llvm::Constant *>(llvm::ConstantFP::get(compute_llvm_type, 1.)));
            auto llvm_unit_packed = pack_into_i32_vector(llvm_unit).first;
            auto llvm_result_packed = reduce_prefix(llvm_active_mask, llvm_unit_packed, llvm_packed_value, [&](auto x, auto y) noexcept {
                x = unpack_from_i32_vector(x, compute_llvm_type);
                y = unpack_from_i32_vector(y, compute_llvm_type);
                return pack_into_i32_vector(combine_binary(op, value_type, x, y)).first;
            });
            auto llvm_result = unpack_from_i32_vector(llvm_result_packed, compute_llvm_type);
            return finish_arith_value(llvm_result, value_type, llvm_value->getType());
        }
        case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE: {
            LUISA_DEBUG_ASSERT(inst->operand_count() == 1 && inst->type() == inst->operand(0)->type());
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto value_type = inst->type();
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto compute_llvm_type = compute_type_for(value_type);
            auto compute_value = prepare_value_for_arith(llvm_value, value_type);
            auto llvm_packed_value = pack_into_i32_vector(compute_value).first;
            auto llvm_unit = op == xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE ?
                                 llvm::Constant::getNullValue(compute_llvm_type) :
                                 (compute_llvm_type->isIntOrIntVectorTy() ?
                                      static_cast<llvm::Constant *>(llvm::ConstantInt::get(compute_llvm_type, 1)) :
                                      static_cast<llvm::Constant *>(llvm::ConstantFP::get(compute_llvm_type, 1.)));
            auto llvm_unit_packed = pack_into_i32_vector(llvm_unit).first;
            auto llvm_exclusive_packed = reduce_prefix(llvm_active_mask, llvm_unit_packed, llvm_packed_value, [&](auto x, auto y) noexcept {
                x = unpack_from_i32_vector(x, compute_llvm_type);
                y = unpack_from_i32_vector(y, compute_llvm_type);
                return pack_into_i32_vector(combine_binary(op, value_type, x, y)).first;
            });
            auto llvm_exclusive = unpack_from_i32_vector(llvm_exclusive_packed, compute_llvm_type);
            auto llvm_inclusive = combine_binary(op, value_type, llvm_exclusive, compute_value);
            return finish_arith_value(llvm_inclusive, value_type, llvm_value->getType());
        }
        case xir::ThreadGroupOp::WARP_READ_LANE: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE: {
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            llvm::Value *llvm_lane_id;
            if (op == xir::ThreadGroupOp::WARP_READ_LANE) {
                llvm_lane_id = _get_llvm_value(b, func_ctx, inst->operand(1));
                llvm_lane_id = normalize_u32(llvm_lane_id);
                llvm_lane_id = safe_shuffle_lane(llvm_lane_id);
            } else {
                auto first_wide = b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true));
                llvm_lane_id = wave_size == 64 ? b.CreateTrunc(first_wide, b.getInt32Ty()) : first_wide;
            }
            return shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, llvm_lane_id);
        }
        case xir::ThreadGroupOp::WARP_BROADCAST: {
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_lane = normalize_u32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            llvm_lane = safe_shuffle_lane(llvm_lane);
            return shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, llvm_lane);
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_XOR: {
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_mask = normalize_u32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_src = b.CreateXor(llvm_lane_id, llvm_mask);
            llvm_src = safe_shuffle_lane(llvm_src);
            return shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, llvm_src);
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_UP: {
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_delta = normalize_u32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_has_source = b.CreateICmpUGE(llvm_lane_id, llvm_delta);
            auto llvm_src = b.CreateSelect(llvm_has_source, b.CreateSub(llvm_lane_id, llvm_delta), llvm_lane_id);
            return shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, llvm_src);
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN: {
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_delta = normalize_u32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_available = b.CreateSub(b.getInt32(wave_size), llvm_lane_id);
            auto llvm_has_source = b.CreateICmpULT(llvm_delta, llvm_available);
            auto llvm_src = b.CreateSelect(llvm_has_source, b.CreateAdd(llvm_lane_id, llvm_delta), llvm_lane_id);
            return shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, llvm_src);
        }
        case xir::ThreadGroupOp::WARP_LAST_ACTIVE_LANE: {
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_clz = b.CreateBinaryIntrinsic(llvm::Intrinsic::ctlz, llvm_active_mask, b.getInt1(false));
            auto llvm_raw = b.CreateSub(mask_constant(wave_size - 1u), llvm_clz);
            auto llvm_result = wave_size == 64 ? b.CreateTrunc(llvm_raw, b.getInt32Ty()) : llvm_raw;
            auto llvm_empty = b.CreateICmpEQ(llvm_active_mask, mask_zero);
            return b.CreateSelect(llvm_empty, b.getInt32(0u), llvm_result);
        }
        case xir::ThreadGroupOp::WARP_BALLOT_FIND_MSB: {
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_mask = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_mask->getType()->isVectorTy() &&
                               llvm::cast<llvm::FixedVectorType>(llvm_mask->getType())->getNumElements() == 4u);
            auto llvm_result = static_cast<llvm::Value *>(b.getInt32(0u));
            for (auto i = 0u; i < 4u; i++) {
                auto llvm_word = b.CreateExtractElement(llvm_mask, i);
                auto llvm_clz = b.CreateBinaryIntrinsic(llvm::Intrinsic::ctlz, llvm_word, b.getInt1(false));
                auto llvm_bit = b.CreateSub(b.getInt32(31u), llvm_clz);
                auto llvm_nonzero = b.CreateICmpNE(llvm_word, b.getInt32(0u));
                auto llvm_candidate = b.CreateAdd(llvm_bit, b.getInt32(i * 32u));
                llvm_result = b.CreateSelect(llvm_nonzero, llvm_candidate, llvm_result);
            }
            return llvm_result;
        }
        case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_INVERSE_BALLOT: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool());
            auto llvm_mask = _get_llvm_value(b, func_ctx, inst->operand(0));
            llvm::Value *llvm_lane;
            if (op == xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT) {
                llvm_lane = normalize_u32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            } else {
                llvm_lane = _read_warp_lane_id(b, func_ctx);
            }
            auto llvm_word_index = b.CreateAnd(b.CreateLShr(llvm_lane, b.getInt32(5u)), b.getInt32(3u));
            auto llvm_bit_index = b.CreateAnd(llvm_lane, b.getInt32(31u));
            auto llvm_w0 = b.CreateExtractElement(llvm_mask, b.getInt32(0u));
            auto llvm_w1 = b.CreateExtractElement(llvm_mask, b.getInt32(1u));
            auto llvm_w2 = b.CreateExtractElement(llvm_mask, b.getInt32(2u));
            auto llvm_w3 = b.CreateExtractElement(llvm_mask, b.getInt32(3u));
            auto llvm_word = b.CreateSelect(
                b.CreateICmpEQ(llvm_word_index, b.getInt32(0u)), llvm_w0,
                b.CreateSelect(b.CreateICmpEQ(llvm_word_index, b.getInt32(1u)), llvm_w1,
                               b.CreateSelect(b.CreateICmpEQ(llvm_word_index, b.getInt32(2u)), llvm_w2, llvm_w3)));
            auto llvm_shifted = b.CreateLShr(llvm_word, llvm_bit_index);
            auto llvm_bit = b.CreateTrunc(b.CreateAnd(llvm_shifted, b.getInt32(1u)), b.getInt1Ty());
            auto llvm_in_range = b.CreateICmpULT(llvm_lane, b.getInt32(128u));
            return b.CreateAnd(llvm_in_range, llvm_bit);
        }
        case xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP: {
            // AMDGCN executes one wave in lockstep; the wave barrier intrinsic
            // is the native convergent wave reconvergence/memory ordering point.
            return b.CreateIntrinsic(b.getVoidTy(), llvm::Intrinsic::amdgcn_wave_barrier, {});
        }
        case xir::ThreadGroupOp::WARP_MATCH_ANY: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<uint4>() || inst->type() == Type::of<int4>());
            LUISA_DEBUG_ASSERT(inst->operand_count() == 1 && inst->operand(0)->type()->is_scalar_or_vector());
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto value_type = inst->operand(0)->type();
            auto llvm_compare_self = prepare_value_for_arith(llvm_value, value_type);
            auto llvm_compare_type = llvm_compare_self->getType();
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_lo = static_cast<llvm::Value *>(b.getInt32(0u));
            auto llvm_hi = static_cast<llvm::Value *>(b.getInt32(0u));
            for (auto s = 0u; s < wave_size; s++) {
                auto llvm_other_raw = shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, b.getInt32(s));
                auto llvm_other = prepare_value_for_arith(llvm_other_raw, value_type);
                llvm::Value *llvm_equal = nullptr;
                if (llvm_compare_type->isVectorTy()) {
                    auto llvm_vec_cmp = llvm_compare_type->isFPOrFPVectorTy() ?
                                            b.CreateFCmpOEQ(llvm_compare_self, llvm_other) :
                                            b.CreateICmpEQ(llvm_compare_self, llvm_other);
                    auto dim = static_cast<unsigned>(llvm::cast<llvm::FixedVectorType>(llvm_compare_type)->getNumElements());
                    llvm_equal = b.getInt1(true);
                    for (auto i = 0u; i < dim; i++) {
                        llvm_equal = b.CreateAnd(llvm_equal, b.CreateExtractElement(llvm_vec_cmp, i));
                    }
                } else {
                    llvm_equal = llvm_compare_type->isFPOrFPVectorTy() ?
                                     b.CreateFCmpOEQ(llvm_compare_self, llvm_other) :
                                     b.CreateICmpEQ(llvm_compare_self, llvm_other);
                }
                auto llvm_active_bit = b.CreateAnd(
                    b.CreateLShr(llvm_active_mask, mask_constant(s)), mask_constant(1u));
                auto llvm_source_active = b.CreateICmpNE(llvm_active_bit, mask_zero);
                auto llvm_include = b.CreateAnd(llvm_equal, llvm_source_active);
                if (s < 32u) {
                    auto llvm_bit = static_cast<llvm::Constant *>(b.getInt32(uint32_t{1u} << s));
                    llvm_lo = b.CreateOr(llvm_lo, b.CreateSelect(llvm_include, llvm_bit, b.getInt32(0u)));
                } else {
                    auto llvm_bit = static_cast<llvm::Constant *>(b.getInt32(uint32_t{1u} << (s - 32u)));
                    llvm_hi = b.CreateOr(llvm_hi, b.CreateSelect(llvm_include, llvm_bit, b.getInt32(0u)));
                }
            }
            llvm::SmallVector<llvm::Value *, 4> elems;
            elems.push_back(llvm_lo);
            elems.push_back(llvm_hi);
            elems.push_back(b.getInt32(0u));
            elems.push_back(b.getInt32(0u));
            return _create_llvm_vector(b, elems);
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR: {
            LUISA_DEBUG_ASSERT(inst->operand_count() == 2u && inst->type() == inst->operand(0)->type());
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto value_type = inst->type();
            auto llvm_mask_vec = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_mask_bits = extract_mask_bits(llvm_mask_vec);
            auto llvm_included_mask = b.CreateAnd(llvm_active_mask, llvm_mask_bits);
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_self_bit = b.CreateShl(mask_constant(1u), to_mask_type(llvm_lane_id));
            auto llvm_self_in_mask = b.CreateICmpNE(
                b.CreateAnd(llvm_included_mask, llvm_self_bit), mask_zero);
            auto compute_llvm_type = compute_type_for(value_type);
            auto compute_value = prepare_value_for_arith(llvm_value, value_type);
            auto llvm_packed_value = pack_into_i32_vector(compute_value).first;
            auto llvm_unit = [&]() noexcept -> llvm::Value * {
                switch (op) {
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
                        return llvm::Constant::getNullValue(compute_llvm_type);
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
                        return compute_llvm_type->isIntOrIntVectorTy() ?
                                   static_cast<llvm::Constant *>(llvm::ConstantInt::get(compute_llvm_type, 1)) :
                                   static_cast<llvm::Constant *>(llvm::ConstantFP::get(compute_llvm_type, 1.));
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
                        return llvm::Constant::getAllOnesValue(compute_llvm_type);
                    default: break;
                }
                LUISA_ERROR_WITH_LOCATION("Invalid multi-prefix operation.");
            }();
            auto llvm_unit_packed = pack_into_i32_vector(llvm_unit).first;
            auto llvm_result_packed = reduce_prefix(llvm_included_mask, llvm_unit_packed, llvm_packed_value, [&](auto x, auto y) noexcept {
                x = unpack_from_i32_vector(x, compute_llvm_type);
                y = unpack_from_i32_vector(y, compute_llvm_type);
                return pack_into_i32_vector(combine_binary(op, value_type, x, y)).first;
            });
            // Match the CUDA/cluster contract: a lane outside its own partition
            // mask observes the identity value for this partition.
            llvm_result_packed = b.CreateSelect(llvm_self_in_mask, llvm_result_packed, llvm_unit_packed);
            auto llvm_result = unpack_from_i32_vector(llvm_result_packed, compute_llvm_type);
            return finish_arith_value(llvm_result, value_type, llvm_value->getType());
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS: {
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_mask_vec = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_mask_bits = extract_mask_bits(llvm_mask_vec);
            auto llvm_included_mask = b.CreateAnd(llvm_active_mask, llvm_mask_bits);
            auto llvm_prefix_mask = _read_warp_prefix_lane_mask(b, func_ctx);
            auto llvm_count_mask = b.CreateAnd(ballot(llvm_pred), b.CreateAnd(llvm_included_mask, llvm_prefix_mask));
            auto pop = b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, llvm_count_mask);
            return wave_size == 64 ? b.CreateTrunc(pop, b.getInt32Ty()) : pop;
        }
        case xir::ThreadGroupOp::WARP_CLUSTERED_SUM: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_CLUSTERED_MIN: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_CLUSTERED_MAX: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR: {
            LUISA_DEBUG_ASSERT(inst->operand_count() == 2u && inst->type() == inst->operand(0)->type());
            LUISA_DEBUG_ASSERT(inst->operand(1)->isa<xir::Constant>());
            auto cluster_size = static_cast<const xir::Constant *>(inst->operand(1))->as<uint32_t>();
            LUISA_DEBUG_ASSERT(cluster_size >= 1u && cluster_size <= 128u &&
                               (cluster_size & (cluster_size - 1u)) == 0u);
            auto effective_cluster = std::min<uint32_t>(cluster_size, wave_size);
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto value_type = inst->type();
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_cluster_base = b.CreateAnd(llvm_lane_id, b.getInt32(~(effective_cluster - 1u)));
            auto llvm_cluster_mask = b.CreateShl(
                low_bits_mask(effective_cluster), to_mask_type(llvm_cluster_base));
            auto llvm_included_mask = b.CreateAnd(llvm_active_mask, llvm_cluster_mask);
            auto compute_llvm_type = compute_type_for(value_type);
            auto compute_value = prepare_value_for_arith(llvm_value, value_type);
            auto llvm_packed_value = pack_into_i32_vector(compute_value).first;
            auto llvm_result_packed = reduce_active(llvm_included_mask, llvm_packed_value, [&](auto x, auto y) noexcept {
                x = unpack_from_i32_vector(x, compute_llvm_type);
                y = unpack_from_i32_vector(y, compute_llvm_type);
                return pack_into_i32_vector(combine_binary(op, value_type, x, y)).first;
            });
            auto llvm_result = unpack_from_i32_vector(llvm_result_packed, compute_llvm_type);
            return finish_arith_value(llvm_result, value_type, llvm_value->getType());
        }
        case xir::ThreadGroupOp::QUAD_READ_LANE_AT: {
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_lane_in_quad = normalize_u32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_quad_base = b.CreateAnd(llvm_lane_id, b.getInt32(~3u));
            auto llvm_src = b.CreateOr(llvm_quad_base, b.CreateAnd(llvm_lane_in_quad, b.getInt32(3u)));
            return shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, llvm_src);
        }
        case xir::ThreadGroupOp::QUAD_SWAP_X: [[fallthrough]];
        case xir::ThreadGroupOp::QUAD_SWAP_Y: [[fallthrough]];
        case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL: {
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto flip = op == xir::ThreadGroupOp::QUAD_SWAP_X ? 1u :
                        op == xir::ThreadGroupOp::QUAD_SWAP_Y ? 2u : 3u;
            auto llvm_src = b.CreateXor(llvm_lane_id, b.getInt32(flip));
            return shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, llvm_src);
        }
        case xir::ThreadGroupOp::QUAD_ALL: [[fallthrough]];
        case xir::ThreadGroupOp::QUAD_ANY: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_shift = to_mask_type(b.CreateAnd(llvm_lane_id, b.getInt32(~3u)));
            auto llvm_ballot = ballot(llvm_pred);
            auto llvm_active_mask = _read_warp_active_lane_mask(b);
            auto llvm_nibble_mask = mask_constant(0xfu);
            auto llvm_pred_nibble = b.CreateAnd(b.CreateLShr(llvm_ballot, llvm_shift), llvm_nibble_mask);
            auto llvm_active_nibble = b.CreateAnd(b.CreateLShr(llvm_active_mask, llvm_shift), llvm_nibble_mask);
            auto llvm_active_pred_nibble = b.CreateAnd(llvm_pred_nibble, llvm_active_nibble);
            if (op == xir::ThreadGroupOp::QUAD_ALL) {
                return b.CreateICmpEQ(llvm_active_pred_nibble, llvm_active_nibble);
            }
            return b.CreateICmpNE(llvm_active_pred_nibble, mask_zero);
        }
        case xir::ThreadGroupOp::WARP_ROTATE: {
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto cluster_size = 0u;
            if (inst->operand_count() == 3u) {
                LUISA_DEBUG_ASSERT(inst->operand(2)->isa<xir::Constant>());
                cluster_size = static_cast<const xir::Constant *>(inst->operand(2))->as<uint32_t>();
                LUISA_DEBUG_ASSERT(cluster_size == 0u ||
                                   (cluster_size >= 1u && cluster_size <= 128u &&
                                    (cluster_size & (cluster_size - 1u)) == 0u));
            }
            auto effective_size = (cluster_size == 0u || cluster_size >= wave_size) ?
                                      wave_size : cluster_size;
            auto llvm_mask = b.getInt32(effective_size - 1u);
            auto llvm_lane_in_cluster = b.CreateAnd(llvm_lane_id, llvm_mask);
            auto llvm_delta = normalize_u32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            auto llvm_rotated = b.CreateAnd(b.CreateAdd(llvm_lane_in_cluster, llvm_delta), llvm_mask);
            auto llvm_base = b.CreateAnd(llvm_lane_id, b.getInt32(~(effective_size - 1u)));
            auto llvm_src = b.CreateOr(llvm_base, llvm_rotated);
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            return shuffle_arbitrary_value(shuffle_arbitrary_value, llvm_value, llvm_src);
        }
        case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK: {
            // `s_barrier` is only an execution barrier. Non-returning LDS
            // operations (for example an atomic whose old value is unused)
            // may still be in flight unless the IR also carries workgroup
            // release/acquire semantics. Match the AMDGPU memory model used by
            // Clang's __syncthreads(): release all prior workgroup memory
            // operations, rendezvous, then acquire their effects.
            auto workgroup_scope =
                _llvm_context.getOrInsertSyncScopeID("workgroup");
            b.CreateFence(llvm::AtomicOrdering::Release, workgroup_scope);
            auto barrier = b.CreateIntrinsic(
                b.getVoidTy(), llvm::Intrinsic::amdgcn_s_barrier, {});
            b.CreateFence(llvm::AtomicOrdering::Acquire, workgroup_scope);
            return barrier;
        }
        // CUDA-only thread-group hardware hints: fail closed.
        case xir::ThreadGroupOp::PREFETCH_L2:
        case xir::ThreadGroupOp::SET_MAX_NREG:
            LUISA_ERROR_WITH_LOCATION(
                "Thread-group operation '{}' is CUDA-only and is not supported by "
                "the HIP XIR-to-LLVM backend.",
                xir::to_string(inst->op()));
        case xir::ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
        case xir::ThreadGroupOp::SPLIT_BARRIER_WAIT:
            // Split workgroup barriers are a Vulkan-only shader feature
            // (SPV_EXT_split_barrier); no HIP emulation is provided.
            LUISA_ERROR_WITH_LOCATION(
                "Split workgroup barriers (SPLIT_BARRIER_ARRIVE/WAIT) are not "
                "supported by the HIP XIR-to-LLVM backend.");
    }
    LUISA_NOT_IMPLEMENTED();
}

}// namespace luisa::compute::hip
