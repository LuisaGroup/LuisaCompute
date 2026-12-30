//
// Created by mike on 11/1/25.
//

#include "cuda_codegen_llvm_impl.h"
#include <luisa/core/stl/memory.h>
#include <luisa/xir/constant.h>

namespace luisa::compute::cuda {

llvm::Value *CUDACodegenLLVMImpl::_translate_thread_group_inst(IB &b, FunctionContext &func_ctx, const xir::ThreadGroupInst *inst) noexcept {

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

    auto as_i32 = [&](llvm::Value *v) noexcept -> llvm::Value * {
        auto *t = v->getType();
        if (t->isIntegerTy(32)) { return v; }
        LUISA_DEBUG_ASSERT(t->isIntegerTy());
        if (t->getIntegerBitWidth() < 32u) {
            return b.CreateZExt(v, b.getInt32Ty());
        }
        return b.CreateTrunc(v, b.getInt32Ty());
    };

    enum class ShuffleMode { Index, Bfly, Up, Down };
    auto shuffle_intrinsic = [](ShuffleMode mode) noexcept -> llvm::Intrinsic::ID {
        switch (mode) {
            case ShuffleMode::Index: return llvm::Intrinsic::nvvm_shfl_sync_idx_i32;
            case ShuffleMode::Bfly: return llvm::Intrinsic::nvvm_shfl_sync_bfly_i32;
            case ShuffleMode::Up: return llvm::Intrinsic::nvvm_shfl_sync_up_i32;
            case ShuffleMode::Down: return llvm::Intrinsic::nvvm_shfl_sync_down_i32;
        }
        return llvm::Intrinsic::nvvm_shfl_sync_idx_i32;
    };
    auto shuffle_clamp = [](ShuffleMode mode) noexcept -> uint32_t {
        return mode == ShuffleMode::Up ? 0u : 31u;
    };
    auto shuffle_arbitrary_value = [&](auto &&self, llvm::Value *value, llvm::Value *mask,
                                       llvm::Value *shuffle_arg, ShuffleMode mode) noexcept -> llvm::Value * {
        auto type = value->getType();
        if (auto array_type = llvm::dyn_cast<llvm::ArrayType>(type)) {
            auto result = static_cast<llvm::Value *>(llvm::PoisonValue::get(array_type));
            for (auto i = 0u; i < array_type->getNumElements(); i++) {
                auto elem = b.CreateExtractValue(value, {i});
                auto shuffled_elem = self(self, elem, mask, shuffle_arg, mode);
                result = b.CreateInsertValue(result, shuffled_elem, {i});
            }
            return result;
        }
        if (auto struct_type = llvm::dyn_cast<llvm::StructType>(type)) {
            auto result = static_cast<llvm::Value *>(llvm::PoisonValue::get(struct_type));
            for (auto i = 0u; i < struct_type->getNumElements(); i++) {
                auto elem = b.CreateExtractValue(value, {i});
                auto shuffled_elem = self(self, elem, mask, shuffle_arg, mode);
                result = b.CreateInsertValue(result, shuffled_elem, {i});
            }
            return result;
        }
        auto [packed_value, packed_i32_count] = pack_into_i32_vector(value);
        auto shuffled_packed = static_cast<llvm::Value *>(llvm::PoisonValue::get(packed_value->getType()));
        for (auto i = 0u; i < packed_i32_count; i++) {
            auto elem = b.CreateExtractElement(packed_value, i);
            auto *shuffled_elem = b.CreateIntrinsic(
                shuffle_intrinsic(mode),
                {mask, elem, shuffle_arg, b.getInt32(shuffle_clamp(mode))});
            shuffled_elem->setConvergent();
            shuffled_packed = b.CreateInsertElement(shuffled_packed, shuffled_elem, i);
        }
        return unpack_from_i32_vector(shuffled_packed, type);
    };

    auto is_bfloat16_type = [](const Type *type) noexcept {
        return type != nullptr && (type->is_bfloat16() || type->is_bfloat16_vector());
    };
    auto bf16_to_fp32 = [&](llvm::Value *v) noexcept -> llvm::Value * {
        auto *t = v->getType();
        auto *i32_ty = b.getInt32Ty();
        auto *f32_ty = b.getFloatTy();
        if (auto *vt = llvm::dyn_cast<llvm::VectorType>(t)) {
            auto dim = vt->getElementCount();
            auto *i32_vec_ty = llvm::VectorType::get(i32_ty, dim);
            auto *f32_vec_ty = llvm::VectorType::get(f32_ty, dim);
            auto *elem_ty = vt->getElementType();
            if (elem_ty->isIntegerTy(16)) {
                auto *wide = b.CreateZExt(v, i32_vec_ty);
                auto *shift = llvm::ConstantInt::get(i32_vec_ty, 16u);
                return b.CreateBitCast(b.CreateShl(wide, shift), f32_vec_ty);
            }
            if (elem_ty->isHalfTy()) { return b.CreateFPExt(v, f32_vec_ty); }
            if (elem_ty->isFloatTy()) { return v; }
            if (elem_ty->isIntegerTy(32)) { return b.CreateBitCast(v, f32_vec_ty); }
            LUISA_ERROR_WITH_LOCATION("Unsupported bfloat16 vector LLVM type.");
            return nullptr;
        }
        if (t->isIntegerTy(16)) {
            auto *wide = b.CreateZExt(v, i32_ty);
            return b.CreateBitCast(b.CreateShl(wide, b.getInt32(16u)), f32_ty);
        }
        if (t->isHalfTy()) { return b.CreateFPExt(v, f32_ty); }
        if (t->isFloatTy()) { return v; }
        if (t->isIntegerTy(32)) { return b.CreateBitCast(v, f32_ty); }
        LUISA_ERROR_WITH_LOCATION("Unsupported bfloat16 LLVM type.");
        return nullptr;
    };
    auto fp32_to_bf16 = [&](llvm::Value *v) noexcept -> llvm::Value * {
        auto *t = v->getType();
        auto *i32_ty = b.getInt32Ty();
        auto *i16_ty = b.getInt16Ty();
        auto *f32_ty = b.getFloatTy();
        auto *vt = llvm::dyn_cast<llvm::VectorType>(t);
        auto dim = vt != nullptr ? vt->getElementCount() : llvm::ElementCount::getFixed(0);
        auto *i32_ty_for = vt != nullptr ? static_cast<llvm::Type *>(llvm::VectorType::get(i32_ty, dim)) : static_cast<llvm::Type *>(i32_ty);
        auto *i16_ty_for = vt != nullptr ? static_cast<llvm::Type *>(llvm::VectorType::get(i16_ty, dim)) : static_cast<llvm::Type *>(i16_ty);
        auto *f32_ty_for = vt != nullptr ? static_cast<llvm::Type *>(llvm::VectorType::get(f32_ty, dim)) : static_cast<llvm::Type *>(f32_ty);
        if (t->getScalarType()->isHalfTy()) {
            v = b.CreateFPExt(v, f32_ty_for);
        } else if (t->getScalarType()->isIntegerTy(32)) {
            v = b.CreateBitCast(v, f32_ty_for);
        } else if (!t->getScalarType()->isFloatTy()) {
            LUISA_ERROR_WITH_LOCATION("Unsupported bfloat16 source LLVM type.");
            return nullptr;
        }
        auto splat_i32 = [&](uint32_t value) noexcept -> llvm::Constant * {
            return llvm::ConstantInt::get(i32_ty_for, value);
        };
        // Round-to-nearest-even conversion matching lc_bfloat16(lc_float).
        auto *u = b.CreateBitCast(v, i32_ty_for);
        auto *lsb = b.CreateAnd(b.CreateLShr(u, splat_i32(16u)), splat_i32(1u));
        auto *rounded = b.CreateLShr(
            b.CreateAdd(u, b.CreateAdd(splat_i32(0x7fffu), lsb)), splat_i32(16u));
        auto *is_nan = b.CreateICmpUGT(
            b.CreateAnd(u, splat_i32(0x7fffffffu)), splat_i32(0x7f800000u));
        auto *nan_bits = b.CreateOr(b.CreateLShr(u, splat_i32(16u)), splat_i32(0x40u));
        auto *bits = b.CreateSelect(is_nan, nan_bits, rounded);
        return b.CreateTrunc(bits, i16_ty_for);
    };
    auto to_compute_value = [&](llvm::Value *v, const Type *type) noexcept -> llvm::Value * {
        return is_bfloat16_type(type) ? bf16_to_fp32(v) : v;
    };
    auto from_compute_value = [&](llvm::Value *v, const Type *type) noexcept -> llvm::Value * {
        return is_bfloat16_type(type) ? fp32_to_bf16(v) : v;
    };

    auto bitwise_equal = [&](auto &&self, llvm::Value *a, llvm::Value *c) noexcept -> llvm::Value * {
        auto *type = a->getType();
        if (auto *array_type = llvm::dyn_cast<llvm::ArrayType>(type)) {
            auto *result = static_cast<llvm::Value *>(b.getInt1(true));
            for (auto i = 0u; i < array_type->getNumElements(); i++) {
                auto *ea = b.CreateExtractValue(a, {i});
                auto *ec = b.CreateExtractValue(c, {i});
                result = b.CreateAnd(result, self(self, ea, ec));
            }
            return result;
        }
        if (auto *struct_type = llvm::dyn_cast<llvm::StructType>(type)) {
            auto *result = static_cast<llvm::Value *>(b.getInt1(true));
            for (auto i = 0u; i < struct_type->getNumElements(); i++) {
                auto *ea = b.CreateExtractValue(a, {i});
                auto *ec = b.CreateExtractValue(c, {i});
                result = b.CreateAnd(result, self(self, ea, ec));
            }
            return result;
        }
        auto pa = pack_into_i32_vector(a).first;
        auto pc = pack_into_i32_vector(c).first;
        auto *vt = llvm::cast<llvm::VectorType>(pa->getType());
        auto dim = vt->getElementCount().getFixedValue();
        auto *result = static_cast<llvm::Value *>(b.getInt1(true));
        for (auto i = 0u; i < dim; i++) {
            auto *ea = b.CreateExtractElement(pa, i);
            auto *ec = b.CreateExtractElement(pc, i);
            result = b.CreateAnd(result, b.CreateICmpEQ(ea, ec));
        }
        return result;
    };

    auto match_any_software = [&](llvm::Value *value, llvm::Value *active_mask) noexcept -> llvm::Value * {
        llvm::Value *result = b.getInt32(0);
        for (auto source = 0u; source < 32u; source++) {
            auto *source_lane = b.getInt32(source);
            auto *other = shuffle_arbitrary_value(
                shuffle_arbitrary_value, value, active_mask, source_lane, ShuffleMode::Index);
            auto *equal = bitwise_equal(bitwise_equal, value, other);
            auto *source_active = b.CreateICmpNE(
                b.CreateAnd(active_mask, b.getInt32(1u << source)), b.getInt32(0));
            auto *match = b.CreateAnd(equal, source_active);
            result = b.CreateSelect(
                match, b.CreateOr(result, b.getInt32(1u << source)), result);
        }
        return result;
    };

    auto reduce_active = [&](llvm::Value *convergence_mask, llvm::Value *member_mask,
                             llvm::Value *lane, llvm::Value *value, auto binary_op) noexcept -> llvm::Value * {
        LUISA_DEBUG_ASSERT(value->getType()->isIntOrIntVectorTy(32));
        auto shuffle_idx = [&b, convergence_mask](llvm::Value *x, llvm::Value *src_lane) noexcept {
            auto *shfl = b.CreateIntrinsic(llvm::Intrinsic::nvvm_shfl_sync_idx_i32,
                                           {convergence_mask, x, src_lane, b.getInt32(31)});
            shfl->setConvergent();
            return shfl;
        };
        auto shuffle_value = [&](llvm::Value *x, llvm::Value *src_lane) noexcept -> llvm::Value * {
            if (auto vt = llvm::dyn_cast<llvm::VectorType>(x->getType())) {
                llvm::SmallVector<llvm::Value *, 8> shuffled_values;
                auto dim = vt->getElementCount().getFixedValue();
                for (auto i = 0; i < dim; i++) {
                    auto elem = b.CreateExtractElement(x, i);
                    shuffled_values.emplace_back(shuffle_idx(elem, src_lane));
                }
                return _create_llvm_vector(b, shuffled_values);
            }
            return shuffle_idx(x, src_lane);
        };
        // PTX `fns.b32 d, mask, base, offset`: the offset-th set bit at or above
        // base (0xffffffff when fewer bits remain). With `lane` itself active,
        // offset d+1 selects the active lane of dense rank `rank(lane) + d`.
        auto fns = [this, &b](llvm::Value *m, llvm::Value *base, llvm::Value *offset) noexcept {
            auto llvm_asm = _get_inline_asm("fns.b32 $0, $1, $2, $3;", "=r,r,r,r", false);
            return b.CreateCall(llvm_asm, {m, base, offset});
        };
        auto const_32 = b.getInt32(32);
        // Compressed up-sweep over the member lanes. The previous butterfly
        // `lane ^ offset` / active-check sequence did not connect sparse masks
        // (e.g. {0, 2, 5}); every active lane executes these shuffles with the
        // full convergence mask, so the tree is both connected and deadlock-free.
        for (auto d = 1u; d < 32u; d <<= 1u) {
            auto peer = fns(member_mask, lane, b.getInt32(static_cast<int32_t>(d + 1u)));
            auto has_peer = b.CreateICmpULT(peer, const_32);
            auto src_lane = b.CreateSelect(has_peer, peer, lane);
            auto shuffled_value = shuffle_value(value, src_lane);
            auto combined = binary_op(value, shuffled_value);
            if (auto vt = llvm::dyn_cast<llvm::VectorType>(value->getType())) {
                auto cond = b.CreateVectorSplat(vt->getElementCount().getFixedValue(), has_peer);
                value = b.CreateSelect(cond, combined, value);
            } else {
                value = b.CreateSelect(has_peer, combined, value);
            }
        }
        auto first_lane = b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, member_mask, b.getInt1(true));
        return shuffle_value(value, first_lane);
    };

    auto reduce_prefix = [&](llvm::Value *convergence_mask, llvm::Value *member_mask,
                             llvm::Value *lane, llvm::Value *unit, llvm::Value *value, auto binary_op) noexcept {
        LUISA_DEBUG_ASSERT(value->getType()->isIntOrIntVectorTy(32));
        auto shuffle_idx = [&b, convergence_mask](llvm::Value *x, llvm::Value *src_lane) noexcept {
            auto *shfl = b.CreateIntrinsic(llvm::Intrinsic::nvvm_shfl_sync_idx_i32,
                                           {convergence_mask, x, src_lane, b.getInt32(31)});
            shfl->setConvergent();
            return shfl;
        };
        auto shuffle_value = [&](llvm::Value *x, llvm::Value *src_lane) noexcept -> llvm::Value * {
            if (auto vt = llvm::dyn_cast<llvm::VectorType>(x->getType())) {
                llvm::SmallVector<llvm::Value *, 8> shuffled_values;
                auto dim = vt->getElementCount().getFixedValue();
                for (auto i = 0; i < dim; i++) {
                    auto elem = b.CreateExtractElement(x, i);
                    shuffled_values.emplace_back(shuffle_idx(elem, src_lane));
                }
                return _create_llvm_vector(b, shuffled_values);
            }
            return shuffle_idx(x, src_lane);
        };
        auto select_value = [&](llvm::Value *cond, llvm::Value *t_val, llvm::Value *f_val) noexcept {
            if (auto vt = llvm::dyn_cast<llvm::VectorType>(t_val->getType())) {
                auto vcond = b.CreateVectorSplat(vt->getElementCount().getFixedValue(), cond);
                return b.CreateSelect(vcond, t_val, f_val);
            }
            return b.CreateSelect(cond, t_val, f_val);
        };
        // PTX `fns.b32 d, mask, lane, -(d + 1)`: with `lane` active, finds the
        // active lane of dense rank `rank(lane) - d`, or 0xffffffff if none.
        // This connects arbitrary sparse active masks (e.g. `tid % 3 != 0`)
        // where power-of-two `shfl.sync.up` deltas skip over inactive gaps.
        auto fns = [this, &b](llvm::Value *m, llvm::Value *base, llvm::Value *offset) noexcept {
            auto llvm_asm = _get_inline_asm("fns.b32 $0, $1, $2, $3;", "=r,r,r,r", false);
            return b.CreateCall(llvm_asm, {m, base, offset});
        };
        auto const_32 = b.getInt32(32);
        auto const_zero = b.getInt32(0);
        // Partition masks may omit the calling lane. When that happens, the
        // lane still participates in every shuffle with the full convergence
        // mask but keeps the identity value for this partition.
        auto lane_bit = b.CreateShl(b.getInt32(1u), lane);
        auto self_in_member = b.CreateICmpNE(b.CreateAnd(member_mask, lane_bit), const_zero);
        auto base = b.CreateSelect(self_in_member, lane, const_zero);
        // Exclusive shift: each member lane receives its immediate member predecessor's
        // value (or unit).
        auto prev_peer = fns(member_mask, base, b.getInt32(-2));
        auto has_prev = b.CreateAnd(self_in_member, b.CreateICmpULT(prev_peer, const_32));
        auto prev_src = b.CreateSelect(has_prev, prev_peer, lane);
        value = select_value(has_prev, shuffle_value(value, prev_src), unit);
        // Compressed Hillis-Steele doubling over member lane ranks.
        for (auto d = 1u; d < 32u; d <<= 1u) {
            auto peer = fns(member_mask, base, b.getInt32(-static_cast<int32_t>(d + 1u)));
            auto has_peer = b.CreateAnd(self_in_member, b.CreateICmpULT(peer, const_32));
            auto src_lane = b.CreateSelect(has_peer, peer, lane);
            auto shuffled_value = shuffle_value(value, src_lane);
            auto combined = binary_op(shuffled_value, value);
            value = select_value(has_peer, combined, value);
        }
        return value;
    };

    auto decode_cluster_size = [](const xir::Value *v, bool allow_zero) noexcept -> uint32_t {
        uint64_t value = 0u;
        LUISA_ASSERT(xir::try_decode_constant_nonnegative_integer(v, value) && value <= 128u,
                     "Cluster size must be a non-negative integer constant.");
        auto size = static_cast<uint32_t>(value);
        LUISA_ASSERT(size == 0u ? allow_zero : (size >= 1u && (size & (size - 1u)) == 0u),
                     "Cluster size must be 0 or a power of two.");
        return size;
    };

    auto match_any_hardware = [&](auto &&self, llvm::Value *value, llvm::Value *active_mask) noexcept -> llvm::Value * {
        auto *type = value->getType();
        if (auto *array_type = llvm::dyn_cast<llvm::ArrayType>(type)) {
            llvm::Value *result = b.getInt32(0xffffffffu);
            for (auto i = 0u; i < array_type->getNumElements(); i++) {
                auto *elem = b.CreateExtractValue(value, {i});
                result = b.CreateAnd(result, self(self, elem, active_mask));
            }
            return result;
        }
        if (auto *struct_type = llvm::dyn_cast<llvm::StructType>(type)) {
            llvm::Value *result = b.getInt32(0xffffffffu);
            for (auto i = 0u; i < struct_type->getNumElements(); i++) {
                auto *elem = b.CreateExtractValue(value, {i});
                result = b.CreateAnd(result, self(self, elem, active_mask));
            }
            return result;
        }
        if (auto *vt = llvm::dyn_cast<llvm::VectorType>(type)) {
            llvm::Value *result = b.getInt32(0xffffffffu);
            auto dim = vt->getElementCount().getFixedValue();
            for (auto i = 0u; i < dim; i++) {
                auto *elem = b.CreateExtractElement(value, i);
                result = b.CreateAnd(result, self(self, elem, active_mask));
            }
            return result;
        }
        llvm::Value *bits = nullptr;
        auto is64 = false;
        if (type->isIntegerTy(1) || type->isIntegerTy(8) || type->isIntegerTy(16)) {
            bits = b.CreateZExt(value, b.getInt32Ty());
        } else if (type->isIntegerTy(32)) {
            bits = value;
        } else if (type->isIntegerTy(64)) {
            bits = value;
            is64 = true;
        } else if (type->isHalfTy()) {
            bits = b.CreateZExt(b.CreateBitCast(value, b.getInt16Ty()), b.getInt32Ty());
        } else if (type->isFloatTy()) {
            bits = b.CreateBitCast(value, b.getInt32Ty());
        } else if (type->isDoubleTy()) {
            bits = b.CreateBitCast(value, b.getInt64Ty());
            is64 = true;
        } else {
            LUISA_ERROR_WITH_LOCATION("Unsupported scalar type for WARP_MATCH_ANY.");
            return nullptr;
        }
        llvm::Intrinsic::ID intrinsic = is64 ? llvm::Intrinsic::nvvm_match_any_sync_i64 : llvm::Intrinsic::nvvm_match_any_sync_i32;
        auto *call = b.CreateIntrinsic(b.getInt32Ty(), intrinsic, {active_mask, bits});
        call->setConvergent();
        return call;
    };

    auto match_any_value = [&](llvm::Value *value, llvm::Value *active_mask) noexcept -> llvm::Value * {
        if (_config.cuda_arch >= nvvm_required_arch_match_any) {
            return match_any_hardware(match_any_hardware, value, active_mask);
        }
        return match_any_software(value, active_mask);
    };

    auto read_ptx_lane_mask = [&](llvm::Intrinsic::ID id) noexcept -> llvm::Value * {
        return b.CreateIntrinsic(b.getInt32Ty(), id, {}, {}, "sreg.warp.lanemask");
    };
    auto extract_mask_word0 = [&](llvm::Value *mask_vector) noexcept -> llvm::Value * {
        auto *type = mask_vector->getType();
        LUISA_DEBUG_ASSERT(type->isVectorTy() &&
                           llvm::cast<llvm::VectorType>(type)->getElementCount().getFixedValue() == 4u);
        return b.CreateExtractElement(mask_vector, static_cast<uint64_t>(0u));
    };
    auto make_binary_op = [&](const Type *type, xir::ThreadGroupOp op) noexcept {
        return [&b, type, op](llvm::Value *x, llvm::Value *y) noexcept -> llvm::Value * {
            switch (op) {
                case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
                case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
                    if (type->is_int_or_int_vector()) {
                        return b.CreateBinaryIntrinsic(llvm::Intrinsic::smax, x, y);
                    }
                    if (type->is_uint_or_uint_vector()) {
                        return b.CreateBinaryIntrinsic(llvm::Intrinsic::umax, x, y);
                    }
                    return b.CreateBinaryIntrinsic(llvm::Intrinsic::maxnum, x, y);
                case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
                case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
                    if (type->is_int_or_int_vector()) {
                        return b.CreateBinaryIntrinsic(llvm::Intrinsic::smin, x, y);
                    }
                    if (type->is_uint_or_uint_vector()) {
                        return b.CreateBinaryIntrinsic(llvm::Intrinsic::umin, x, y);
                    }
                    return b.CreateBinaryIntrinsic(llvm::Intrinsic::minnum, x, y);
                case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
                case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT:
                case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
                case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
                case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
                    return type->is_int_or_int_vector() || type->is_uint_or_uint_vector() ?
                               b.CreateMul(x, y) :
                               b.CreateFMul(x, y);
                case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
                case xir::ThreadGroupOp::WARP_PREFIX_SUM:
                case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
                case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
                case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
                    return type->is_int_or_int_vector() || type->is_uint_or_uint_vector() ?
                               b.CreateAdd(x, y) :
                               b.CreateFAdd(x, y);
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
                default:
                    LUISA_ERROR_WITH_LOCATION("Invalid binary warp operation.");
                    return nullptr;
            }
        };
    };

    switch (auto op = inst->op()) {
        case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER: {
            func_ctx.invalidate_warp_active_mask();
            // no-op in CUDA, while asm sideeffect "call (), _optix_hitobject_reorder, ($0,$1);", "r,r"(i32 %3, i32 %4) in ray tracing shaders
            if (_rt_analysis.uses_ray_tracing) {
                // we observe almost constant slowdown with SER, so warn our users...
                LUISA_WARNING_WITH_LOCATION("Shader execution reordering (SER) is on. This might actually slow down your rendering...");
                auto llvm_asm = _get_inline_asm("call (), _optix_hitobject_reorder, ($0,$1);", "r,r", true);
                auto arg_count = inst->operand_count();
                auto llvm_hint = arg_count >= 1 ? _get_llvm_value(b, func_ctx, inst->operand(0)) : b.getInt32(0);
                auto llvm_hint_bits = arg_count >= 2 ? _get_llvm_value(b, func_ctx, inst->operand(1)) : b.getInt32(0);
                LUISA_DEBUG_ASSERT(llvm_hint->getType()->isIntegerTy(32) && llvm_hint_bits->getType()->isIntegerTy(32));
                return b.CreateCall(llvm_asm, {llvm_hint, llvm_hint_bits});
            }
            return nullptr;
        }
        case xir::ThreadGroupOp::RASTER_QUAD_DDX: LUISA_ERROR_WITH_LOCATION("RASTER_QUAD_DDX is not supported in CUDA backend.");
        case xir::ThreadGroupOp::RASTER_QUAD_DDY: LUISA_ERROR_WITH_LOCATION("RASTER_QUAD_DDY is not supported in CUDA backend.");
        case xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE: {// lane_id == ctz(activemask)
            LUISA_DEBUG_ASSERT(inst->type()->is_bool());
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            func_ctx.warp_inst_masks[inst] = llvm_active_mask;
            auto llvm_first_active_lane_id = b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true));
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            return b.CreateICmpEQ(llvm_lane_id, llvm_first_active_lane_id);
        }
        case xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE: {// ctz(activemask)
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            func_ctx.warp_inst_masks[inst] = llvm_active_mask;
            return b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true));
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool_or_bool_vector());
            LUISA_DEBUG_ASSERT(inst->operand_count() == 1 && inst->operand(0)->type()->is_scalar_or_vector());
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            llvm_value = to_compute_value(llvm_value, inst->operand(0)->type());
            auto llvm_value_type = llvm_value->getType();
            auto llvm_scalar_bitwidth = llvm_value_type->getScalarType()->getPrimitiveSizeInBits();
            // we may use nvvm_match_all_sync_i32p/i64p for scalars or 32b/64b vectors on supported archs
            if (_config.cuda_arch >= nvvm_required_arch_match_all) {
                auto handle_scalar = [&](llvm::Value *s) noexcept {
                    // bitcast to integer if not integer
                    if (!s->getType()->isIntegerTy()) { s = b.CreateBitCast(s, b.getIntNTy(llvm_scalar_bitwidth)); }
                    auto llvm_op = llvm_scalar_bitwidth <= 32 ?
                                       llvm::Intrinsic::nvvm_match_all_sync_i32p :
                                       llvm::Intrinsic::nvvm_match_all_sync_i64p;
                    auto x = b.CreateZExt(s, llvm_scalar_bitwidth <= 32 ? b.getInt32Ty() : b.getInt64Ty());
                    auto llvm_result = b.CreateIntrinsic(llvm_op, {llvm_active_mask, x});
                    llvm_result->setConvergent();
                    return b.CreateExtractValue(llvm_result, 1);
                };
                if (inst->type()->is_scalar()) { return handle_scalar(llvm_value); }
                // for vectors, we iteratively call match_all_sync on each element
                llvm::SmallVector<llvm::Value *, 4> llvm_preds;
                for (auto i = 0u; i < inst->type()->dimension(); i++) {
                    auto llvm_elem = b.CreateExtractElement(llvm_value, b.getInt32(i));
                    llvm_preds.emplace_back(handle_scalar(llvm_elem));
                }
                return _create_llvm_vector(b, llvm_preds);
            }
            // otherwise, we fall back to shuffle, compare, and vote
            auto llvm_first_active_lane_id = b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true));
            auto [llvm_packed_value, packed_i32_count] = pack_into_i32_vector(llvm_value);
            auto llvm_packed_value_from_first = static_cast<llvm::Value *>(llvm::PoisonValue::get(llvm_packed_value->getType()));
            for (auto i = 0; i < packed_i32_count; i++) {
                auto llvm_local_elem = b.CreateExtractElement(llvm_packed_value, i);
                auto llvm_elem_from_first = b.CreateIntrinsic(
                    llvm::Intrinsic::nvvm_shfl_sync_idx_i32,
                    {llvm_active_mask, llvm_local_elem, llvm_first_active_lane_id, b.getInt32(31)});
                llvm_elem_from_first->setConvergent();
                llvm_packed_value_from_first = b.CreateInsertElement(llvm_packed_value_from_first, llvm_elem_from_first, i);
            }
            // decode the value from packed i32 vector
            auto llvm_value_from_first = unpack_from_i32_vector(llvm_packed_value_from_first, llvm_value_type);
            auto llvm_cmp = llvm_value_type->isFPOrFPVectorTy() ?
                                b.CreateFCmpOEQ(llvm_value, llvm_value_from_first) :
                                b.CreateICmpEQ(llvm_value, llvm_value_from_first);
            // vote the comparison result
            if (inst->type()->is_bool()) {// scalar
                auto *vote = b.CreateIntrinsic(b.getInt1Ty(), llvm::Intrinsic::nvvm_vote_all_sync, {llvm_active_mask, llvm_cmp});
                vote->setConvergent();
                return vote;
            }
            // vector
            auto llvm_result = static_cast<llvm::Value *>(llvm::PoisonValue::get(llvm_cmp->getType()));
            for (auto i = 0u; i < inst->type()->dimension(); i++) {
                auto llvm_elem = b.CreateExtractElement(llvm_cmp, i);
                auto llvm_elem_voted = b.CreateIntrinsic(b.getInt1Ty(), llvm::Intrinsic::nvvm_vote_all_sync, {llvm_active_mask, llvm_elem});
                llvm_elem_voted->setConvergent();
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
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto [llvm_packed_value, packed_i32_count] = pack_into_i32_vector(llvm_value);
            auto llvm_result_packed = static_cast<llvm::Value *>(llvm::PoisonValue::get(llvm_packed_value->getType()));
            auto handle_one_i32 = [&](llvm::Value *llvm_local_i32) noexcept -> llvm::Value * {
                // we can use nvvm.redux.sync.and/or/xor on supported archs
                if (_config.cuda_arch >= nvvm_required_arch_redux_i32) {
                    auto llvm_op = op == xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND ? llvm::Intrinsic::nvvm_redux_sync_and :
                                   op == xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR  ? llvm::Intrinsic::nvvm_redux_sync_or :
                                                                                   llvm::Intrinsic::nvvm_redux_sync_xor;
                    auto *redux = b.CreateIntrinsic(b.getInt32Ty(), llvm_op, {llvm_local_i32, llvm_active_mask});
                    redux->setConvergent();
                    return redux;
                }
                // otherwise, we fall back to shuffle and manual reduction
                return reduce_active(llvm_active_mask, llvm_active_mask, llvm_lane_id, llvm_local_i32, [&](auto x, auto y) noexcept {
                    switch (op) {
                        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND: return b.CreateAnd(x, y);
                        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR: return b.CreateOr(x, y);
                        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR: return b.CreateXor(x, y);
                        default: break;
                    }
                    LUISA_ERROR_WITH_LOCATION("Invalid bitwise warp reduction op.");
                });
            };
            for (auto i = 0; i < packed_i32_count; i++) {
                auto llvm_local_elem = b.CreateExtractElement(llvm_packed_value, i);
                auto llvm_reduced_elem = handle_one_i32(llvm_local_elem);
                llvm_result_packed = b.CreateInsertElement(llvm_result_packed, llvm_reduced_elem, i);
            }
            return unpack_from_i32_vector(llvm_result_packed, llvm_value->getType());
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS: {// popc(ballot(activemask, pred))
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            llvm::Value *llvm_ballot = nullptr;
            if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(llvm_pred)) {
                if (c->isZero()) { return b.getInt32(0); }
                llvm_ballot = llvm_active_mask;
            } else {
                auto *ballot = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::nvvm_vote_ballot_sync, {llvm_active_mask, llvm_pred});
                ballot->setConvergent();
                llvm_ballot = ballot;
            }
            return b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, llvm_ballot);
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_MAX: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_ACTIVE_MIN: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_ACTIVE_SUM: {
            auto *value_type = inst->operand(0)->type();
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            llvm_value = to_compute_value(llvm_value, value_type);
            auto llvm_value_type = llvm_value->getType();
            LUISA_DEBUG_ASSERT(llvm_value_type->isIntOrIntVectorTy() || llvm_value_type->isFPOrFPVectorTy());
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            // we might use nvvm.redux.sync.i32/fp32 on supported archs
            if (op != xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT &&
                _config.cuda_arch >= nvvm_required_arch_redux_i32 &&
                llvm_value_type->isIntOrIntVectorTy() &&
                llvm_value_type->getScalarType()->getPrimitiveSizeInBits() <= 32) {
                auto reduce_scalar = [&](llvm::Value *v) noexcept -> llvm::Value * {
                    auto scalar_t = v->getType();
                    if (scalar_t->getIntegerBitWidth() < 32u) {
                        v = inst->type()->is_int_or_int_vector() ?
                                b.CreateSExt(v, b.getInt32Ty()) :
                                b.CreateZExt(v, b.getInt32Ty());
                    }
                    if (op == xir::ThreadGroupOp::WARP_ACTIVE_MAX) {
                        auto llvm_op = inst->type()->is_int_or_int_vector() ? llvm::Intrinsic::nvvm_redux_sync_max :
                                                                              llvm::Intrinsic::nvvm_redux_sync_umax;
                        auto *redux = b.CreateIntrinsic(b.getInt32Ty(), llvm_op, {v, llvm_active_mask});
                        redux->setConvergent();
                        v = redux;
                    } else if (op == xir::ThreadGroupOp::WARP_ACTIVE_MIN) {
                        auto llvm_op = inst->type()->is_int_or_int_vector() ? llvm::Intrinsic::nvvm_redux_sync_min :
                                                                              llvm::Intrinsic::nvvm_redux_sync_umin;
                        auto *redux = b.CreateIntrinsic(b.getInt32Ty(), llvm_op, {v, llvm_active_mask});
                        redux->setConvergent();
                        v = redux;
                    } else if (op == xir::ThreadGroupOp::WARP_ACTIVE_SUM) {
                        auto *redux = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::nvvm_redux_sync_add, {v, llvm_active_mask});
                        redux->setConvergent();
                        v = redux;
                    } else {
                        LUISA_ERROR_WITH_LOCATION("Invalid integer warp reduction op.");
                    }
                    return b.CreateTrunc(v, scalar_t);
                };
                if (auto vt = llvm::dyn_cast<llvm::VectorType>(llvm_value_type)) {
                    llvm::SmallVector<llvm::Value *, 4> llvm_reduced_elems;
                    auto dim = vt->getElementCount().getFixedValue();
                    for (auto i = 0; i < dim; i++) {
                        auto llvm_elem = b.CreateExtractElement(llvm_value, i);
                        llvm_reduced_elems.emplace_back(reduce_scalar(llvm_elem));
                    }
                    return from_compute_value(_create_llvm_vector(b, llvm_reduced_elems), value_type);
                }
                return from_compute_value(reduce_scalar(llvm_value), value_type);
            }
            if (op != xir::ThreadGroupOp::WARP_ACTIVE_SUM &&
                op != xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT &&
                _target_supports_fp32_redux() &&
                llvm_value_type->isFPOrFPVectorTy() &&
                llvm_value_type->getScalarType()->getPrimitiveSizeInBits() <= 32) {
                auto reduce_scalar = [&](llvm::Value *v) noexcept -> llvm::Value * {
                    auto scalar_t = v->getType();
                    v = _safe_fp_cast(b, v, b.getFloatTy());
                    if (op == xir::ThreadGroupOp::WARP_ACTIVE_MAX) {
                        auto *redux = b.CreateIntrinsic(b.getFloatTy(), llvm::Intrinsic::nvvm_redux_sync_fmax, {v, llvm_active_mask});
                        redux->setConvergent();
                        v = redux;
                    } else if (op == xir::ThreadGroupOp::WARP_ACTIVE_MIN) {
                        auto *redux = b.CreateIntrinsic(b.getFloatTy(), llvm::Intrinsic::nvvm_redux_sync_fmin, {v, llvm_active_mask});
                        redux->setConvergent();
                        v = redux;
                    } else {
                        LUISA_ERROR_WITH_LOCATION("Invalid floating-point warp reduction op.");
                    }
                    return _safe_fp_cast(b, v, scalar_t);
                };
                if (auto vt = llvm::dyn_cast<llvm::VectorType>(llvm_value_type)) {
                    llvm::SmallVector<llvm::Value *, 4> llvm_reduced_elems;
                    auto dim = vt->getElementCount().getFixedValue();
                    for (auto i = 0; i < dim; i++) {
                        auto llvm_elem = b.CreateExtractElement(llvm_value, i);
                        llvm_reduced_elems.emplace_back(reduce_scalar(llvm_elem));
                    }
                    return from_compute_value(_create_llvm_vector(b, llvm_reduced_elems), value_type);
                }
                return from_compute_value(reduce_scalar(llvm_value), value_type);
            }
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_packed_value = pack_into_i32_vector(llvm_value).first;
            auto llvm_result_packed = reduce_active(llvm_active_mask, llvm_active_mask, llvm_lane_id, llvm_packed_value, [&](auto x, auto y) noexcept {
                x = unpack_from_i32_vector(x, llvm_value_type);
                y = unpack_from_i32_vector(y, llvm_value_type);
                auto reduced = [&] {
                    switch (op) {
                        case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
                            return inst->type()->is_int_or_int_vector()   ? b.CreateBinaryIntrinsic(llvm::Intrinsic::smax, x, y) :
                                   inst->type()->is_uint_or_uint_vector() ? b.CreateBinaryIntrinsic(llvm::Intrinsic::umax, x, y) :
                                                                            b.CreateBinaryIntrinsic(llvm::Intrinsic::maxnum, x, y);
                        case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
                            return inst->type()->is_int_or_int_vector()   ? b.CreateBinaryIntrinsic(llvm::Intrinsic::smin, x, y) :
                                   inst->type()->is_uint_or_uint_vector() ? b.CreateBinaryIntrinsic(llvm::Intrinsic::umin, x, y) :
                                                                            b.CreateBinaryIntrinsic(llvm::Intrinsic::minnum, x, y);
                        case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
                            return inst->type()->is_int_or_int_vector()   ? b.CreateMul(x, y) :
                                   inst->type()->is_uint_or_uint_vector() ? b.CreateMul(x, y) :
                                                                            b.CreateFMul(x, y);
                        case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
                            return inst->type()->is_int_or_int_vector()   ? b.CreateAdd(x, y) :
                                   inst->type()->is_uint_or_uint_vector() ? b.CreateAdd(x, y) :
                                                                            b.CreateFAdd(x, y);
                        default: break;
                    }
                    LUISA_ERROR_WITH_LOCATION("Invalid warp reduction op.");
                }();
                return pack_into_i32_vector(reduced).first;
            });
            return from_compute_value(
                unpack_from_i32_vector(llvm_result_packed, llvm_value_type), value_type);
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *vote = b.CreateIntrinsic(b.getInt1Ty(), llvm::Intrinsic::nvvm_vote_all_sync, {llvm_active_mask, llvm_pred});
            vote->setConvergent();
            return vote;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ANY: {
            LUISA_DEBUG_ASSERT(inst->type()->is_bool());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *vote = b.CreateIntrinsic(b.getInt1Ty(), llvm::Intrinsic::nvvm_vote_any_sync, {llvm_active_mask, llvm_pred});
            vote->setConvergent();
            return vote;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK: {// uint4(ballot(activemask, pred), 0, 0, 0)
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<int4>() || inst->type() == Type::of<uint4>());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            llvm::Value *llvm_ballot = nullptr;
            if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(llvm_pred)) {
                llvm_ballot = c->isZero() ? static_cast<llvm::Value *>(b.getInt32(0)) : llvm_active_mask;
            } else {
                auto *ballot = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::nvvm_vote_ballot_sync, {llvm_active_mask, llvm_pred});
                ballot->setConvergent();
                llvm_ballot = ballot;
            }
            auto llvm_zero = llvm::Constant::getNullValue(llvm::VectorType::get(b.getInt32Ty(), 4, false));
            return b.CreateInsertElement(llvm_zero, llvm_ballot, b.getInt64(0));
        }
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS: {// popc(ballot(activemask, pred) & lane_mask)
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto llvm_pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(llvm_pred->getType()->isIntegerTy(1));
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto llvm_prefix_mask = _read_warp_prefix_lane_mask(b);
            llvm::Value *llvm_ballot = nullptr;
            if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(llvm_pred)) {
                if (c->isZero()) { return b.getInt32(0); }
                llvm_ballot = llvm_active_mask;
            } else {
                auto *ballot = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::nvvm_vote_ballot_sync, {llvm_active_mask, llvm_pred});
                ballot->setConvergent();
                llvm_ballot = ballot;
            }
            auto llvm_ballot_and_prefix = b.CreateAnd(llvm_ballot, llvm_prefix_mask);
            return b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, llvm_ballot_and_prefix);
        }
        case xir::ThreadGroupOp::WARP_PREFIX_SUM: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT: {
            auto *value_type = inst->operand(0)->type();
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            llvm_value = to_compute_value(llvm_value, value_type);
            auto llvm_value_type = llvm_value->getType();
            LUISA_DEBUG_ASSERT(llvm_value_type->isIntOrIntVectorTy() || llvm_value_type->isFPOrFPVectorTy());
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_packed_value = pack_into_i32_vector(llvm_value).first;
            auto llvm_result_packed = static_cast<llvm::Value *>(nullptr);
            if (op == xir::ThreadGroupOp::WARP_PREFIX_SUM) {
                auto llvm_unit = pack_into_i32_vector(llvm::Constant::getNullValue(llvm_value_type)).first;
                llvm_result_packed = reduce_prefix(llvm_active_mask, llvm_active_mask, llvm_lane_id, llvm_unit, llvm_packed_value, [&](auto x, auto y) noexcept {
                    x = unpack_from_i32_vector(x, llvm_value_type);
                    y = unpack_from_i32_vector(y, llvm_value_type);
                    auto result = inst->type()->is_int_or_int_vector()   ? b.CreateAdd(x, y) :
                                  inst->type()->is_uint_or_uint_vector() ? b.CreateAdd(x, y) :
                                                                           b.CreateFAdd(x, y);
                    return pack_into_i32_vector(result).first;
                });
            } else if (op == xir::ThreadGroupOp::WARP_PREFIX_PRODUCT) {
                auto llvm_unit = pack_into_i32_vector(
                                     llvm_value_type->isIntOrIntVectorTy() ?
                                         llvm::ConstantInt::get(llvm_value_type, 1) :
                                         llvm::ConstantFP::get(llvm_value_type, 1.))
                                     .first;
                llvm_result_packed = reduce_prefix(llvm_active_mask, llvm_active_mask, llvm_lane_id, llvm_unit, llvm_packed_value, [&](auto x, auto y) noexcept {
                    x = unpack_from_i32_vector(x, llvm_value_type);
                    y = unpack_from_i32_vector(y, llvm_value_type);
                    auto result = inst->type()->is_int_or_int_vector()   ? b.CreateMul(x, y) :
                                  inst->type()->is_uint_or_uint_vector() ? b.CreateMul(x, y) :
                                                                           b.CreateFMul(x, y);
                    return pack_into_i32_vector(result).first;
                });
            } else {
                LUISA_ERROR_WITH_LOCATION("Invalid warp prefix op.");
            }
            return from_compute_value(
                unpack_from_i32_vector(llvm_result_packed, llvm_value_type), value_type);
        }
        case xir::ThreadGroupOp::WARP_READ_LANE: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE: {
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_lane_id = op == xir::ThreadGroupOp::WARP_READ_LANE ?
                                    _get_llvm_value(b, func_ctx, inst->operand(1)) :
                                    static_cast<llvm::Value *>(b.CreateBinaryIntrinsic(
                                        llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true)));
            llvm_lane_id = as_i32(llvm_lane_id);
            return shuffle_arbitrary_value(
                shuffle_arbitrary_value, llvm_value, llvm_active_mask, llvm_lane_id, ShuffleMode::Index);
        }
        case xir::ThreadGroupOp::WARP_BROADCAST: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *lane = as_i32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            return shuffle_arbitrary_value(
                shuffle_arbitrary_value, value, active_mask, lane, ShuffleMode::Index);
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_XOR: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *lane_mask = as_i32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            return shuffle_arbitrary_value(
                shuffle_arbitrary_value, value, active_mask, lane_mask, ShuffleMode::Bfly);
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_UP: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *delta = as_i32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            return shuffle_arbitrary_value(
                shuffle_arbitrary_value, value, active_mask, delta, ShuffleMode::Up);
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *delta = as_i32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            return shuffle_arbitrary_value(
                shuffle_arbitrary_value, value, active_mask, delta, ShuffleMode::Down);
        }
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE: {
            LUISA_DEBUG_ASSERT(inst->type()->is_int32() || inst->type()->is_uint32());
            auto *pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(pred->getType()->isIntegerTy(1));
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *le_mask = read_ptx_lane_mask(llvm::Intrinsic::nvvm_read_ptx_sreg_lanemask_le);
            llvm::Value *ballot = nullptr;
            if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(pred)) {
                ballot = constant->isZero() ? static_cast<llvm::Value *>(b.getInt32(0)) : active_mask;
            } else {
                auto *call = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::nvvm_vote_ballot_sync, {active_mask, pred});
                call->setConvergent();
                ballot = call;
            }
            return b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, b.CreateAnd(ballot, le_mask));
        }
        case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE: {
            auto *value_type = inst->operand(0)->type();
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            value = to_compute_value(value, value_type);
            auto *compute_type = value->getType();
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *lane = _read_warp_lane_id(b, func_ctx);
            auto is_sum = op == xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE;
            auto *unit = is_sum ?
                             static_cast<llvm::Value *>(llvm::Constant::getNullValue(compute_type)) :
                             (compute_type->isIntOrIntVectorTy() ?
                                  static_cast<llvm::Value *>(llvm::ConstantInt::get(compute_type, 1)) :
                                  static_cast<llvm::Value *>(llvm::ConstantFP::get(compute_type, 1.0)));
            auto *packed_value = pack_into_i32_vector(value).first;
            auto *packed_unit = pack_into_i32_vector(unit).first;
            auto binary_op = make_binary_op(value_type, op);
            auto *packed_result = reduce_prefix(
                active_mask, active_mask, lane, packed_unit, packed_value,
                [&](llvm::Value *x, llvm::Value *y) noexcept {
                    x = unpack_from_i32_vector(x, compute_type);
                    y = unpack_from_i32_vector(y, compute_type);
                    return pack_into_i32_vector(binary_op(x, y)).first;
                });
            auto *exclusive = unpack_from_i32_vector(packed_result, compute_type);
            auto *inclusive = binary_op(exclusive, value);
            return from_compute_value(inclusive, value_type);
        }
        case xir::ThreadGroupOp::WARP_LAST_ACTIVE_LANE: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *is_zero = b.CreateICmpEQ(active_mask, b.getInt32(0));
            auto *clz = b.CreateBinaryIntrinsic(llvm::Intrinsic::ctlz, active_mask, b.getInt1(false));
            auto *lane = b.CreateSub(b.getInt32(31), clz);
            return b.CreateSelect(is_zero, b.getInt32(0), lane);
        }
        case xir::ThreadGroupOp::WARP_BALLOT_FIND_MSB: {
            auto *mask_vector = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto extract_word = [&](uint32_t idx) noexcept -> llvm::Value * {
                return as_i32(b.CreateExtractElement(mask_vector, b.getInt64(idx)));
            };
            auto word_msb = [&](llvm::Value *word, uint32_t base_bit) noexcept -> llvm::Value * {
                auto *clz = b.CreateBinaryIntrinsic(llvm::Intrinsic::ctlz, word, b.getInt1(false));
                return b.CreateSub(b.getInt32(base_bit + 31u), clz);
            };
            auto *w0 = extract_word(0u);
            auto *w1 = extract_word(1u);
            auto *w2 = extract_word(2u);
            auto *w3 = extract_word(3u);
            auto *res = b.CreateSelect(b.CreateICmpNE(w0, b.getInt32(0u)), word_msb(w0, 0u), b.getInt32(0u));
            res = b.CreateSelect(b.CreateICmpNE(w1, b.getInt32(0u)), word_msb(w1, 32u), res);
            res = b.CreateSelect(b.CreateICmpNE(w2, b.getInt32(0u)), word_msb(w2, 64u), res);
            res = b.CreateSelect(b.CreateICmpNE(w3, b.getInt32(0u)), word_msb(w3, 96u), res);
            return res;
        }
        case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT: {
            auto *mask_vector = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *lane = as_i32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            auto *word_idx = b.CreateLShr(lane, b.getInt32(5u));
            auto *w0 = as_i32(b.CreateExtractElement(mask_vector, b.getInt64(0)));
            auto *w1 = as_i32(b.CreateExtractElement(mask_vector, b.getInt64(1)));
            auto *w2 = as_i32(b.CreateExtractElement(mask_vector, b.getInt64(2)));
            auto *w3 = as_i32(b.CreateExtractElement(mask_vector, b.getInt64(3)));
            auto *word = b.CreateSelect(b.CreateICmpEQ(word_idx, b.getInt32(2u)), w2, w3);
            word = b.CreateSelect(b.CreateICmpEQ(word_idx, b.getInt32(1u)), w1, word);
            word = b.CreateSelect(b.CreateICmpEQ(word_idx, b.getInt32(0u)), w0, word);
            auto *safe_lane = b.CreateAnd(lane, b.getInt32(31u));
            auto *bit = b.CreateAnd(b.CreateLShr(word, safe_lane), b.getInt32(1u));
            auto *pred = b.CreateICmpNE(bit, b.getInt32(0u));
            auto *in_range = b.CreateICmpULT(lane, b.getInt32(128u));
            return b.CreateAnd(in_range, pred);
        }
        case xir::ThreadGroupOp::WARP_INVERSE_BALLOT: {
            auto *mask_vector = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *x = extract_mask_word0(mask_vector);
            auto *lane = b.CreateAnd(_read_warp_lane_id(b, func_ctx), b.getInt32(31u));
            auto *bit = b.CreateAnd(b.CreateLShr(x, lane), b.getInt32(1u));
            return b.CreateICmpNE(bit, b.getInt32(0));
        }
        case xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *barrier = b.CreateIntrinsic(llvm::Intrinsic::nvvm_bar_warp_sync, {active_mask});
            barrier->setConvergent();
            func_ctx.invalidate_warp_active_mask();
            return barrier;
        }
        case xir::ThreadGroupOp::WARP_MATCH_ANY: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<int4>() || inst->type() == Type::of<uint4>());
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *match_mask = match_any_value(value, active_mask);
            auto *zero4 = llvm::Constant::getNullValue(llvm::VectorType::get(b.getInt32Ty(), 4, false));
            return b.CreateInsertElement(zero4, match_mask, b.getInt64(0));
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR: {
            auto *value_type = inst->operand(0)->type();
            auto *partition_vector = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto *partition = extract_mask_word0(partition_vector);
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *member_mask = b.CreateAnd(active_mask, partition);
            auto *lane = _read_warp_lane_id(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            value = to_compute_value(value, value_type);
            auto *compute_type = value->getType();
            llvm::Value *unit = nullptr;
            if (op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM) {
                unit = llvm::Constant::getNullValue(compute_type);
            } else if (op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT) {
                unit = compute_type->isIntOrIntVectorTy() ?
                           static_cast<llvm::Value *>(llvm::ConstantInt::get(compute_type, 1)) :
                           static_cast<llvm::Value *>(llvm::ConstantFP::get(compute_type, 1.0));
            } else if (op == xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND) {
                unit = llvm::Constant::getAllOnesValue(compute_type);
            } else {
                unit = llvm::Constant::getNullValue(compute_type);
            }
            auto *packed_value = pack_into_i32_vector(value).first;
            auto *packed_unit = pack_into_i32_vector(unit).first;
            auto binary_op = make_binary_op(value_type, op);
            auto *packed_result = reduce_prefix(
                active_mask, member_mask, lane, packed_unit, packed_value,
                [&](llvm::Value *x, llvm::Value *y) noexcept {
                    x = unpack_from_i32_vector(x, compute_type);
                    y = unpack_from_i32_vector(y, compute_type);
                    return pack_into_i32_vector(binary_op(x, y)).first;
                });
            return from_compute_value(
                unpack_from_i32_vector(packed_result, compute_type), value_type);
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS: {
            auto *pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(pred->getType()->isIntegerTy(1));
            auto *partition_vector = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto *partition = extract_mask_word0(partition_vector);
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *ballot = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::nvvm_vote_ballot_sync, {active_mask, pred});
            ballot->setConvergent();
            auto *lt_mask = read_ptx_lane_mask(llvm::Intrinsic::nvvm_read_ptx_sreg_lanemask_lt);
            auto *count_mask = b.CreateAnd(b.CreateAnd(ballot, partition), lt_mask);
            return b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, count_mask);
        }
        case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
        case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR: {
            auto *value_type = inst->operand(0)->type();
            auto cluster_size = decode_cluster_size(inst->operand(1), false);
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *lane = _read_warp_lane_id(b, func_ctx);
            llvm::Value *member_mask = active_mask;
            if (cluster_size > 0u && cluster_size < 32u) {
                auto *cluster_bits = b.getInt32((1u << cluster_size) - 1u);
                auto *cluster_base = b.CreateAnd(lane, b.getInt32(~(cluster_size - 1u)));
                member_mask = b.CreateAnd(active_mask, b.CreateShl(cluster_bits, cluster_base));
            }
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            value = to_compute_value(value, value_type);
            auto *compute_type = value->getType();
            auto *packed_value = pack_into_i32_vector(value).first;
            auto binary_op = make_binary_op(value_type, op);
            auto *packed_result = reduce_active(
                active_mask, member_mask, lane, packed_value,
                [&](llvm::Value *x, llvm::Value *y) noexcept {
                    x = unpack_from_i32_vector(x, compute_type);
                    y = unpack_from_i32_vector(y, compute_type);
                    return pack_into_i32_vector(binary_op(x, y)).first;
                });
            return from_compute_value(
                unpack_from_i32_vector(packed_result, compute_type), value_type);
        }
        case xir::ThreadGroupOp::QUAD_READ_LANE_AT: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *lane_in_quad = b.CreateAnd(
                as_i32(_get_llvm_value(b, func_ctx, inst->operand(1))), b.getInt32(3u));
            auto *lane = _read_warp_lane_id(b, func_ctx);
            auto *quad_base = b.CreateAnd(lane, b.getInt32(~3u));
            auto *src = b.CreateOr(quad_base, lane_in_quad);
            return shuffle_arbitrary_value(
                shuffle_arbitrary_value, value, active_mask, src, ShuffleMode::Index);
        }
        case xir::ThreadGroupOp::QUAD_SWAP_X:
        case xir::ThreadGroupOp::QUAD_SWAP_Y:
        case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto delta = op == xir::ThreadGroupOp::QUAD_SWAP_X ? 1u :
                         op == xir::ThreadGroupOp::QUAD_SWAP_Y ? 2u :
                                                                 3u;
            return shuffle_arbitrary_value(
                shuffle_arbitrary_value, value, active_mask, b.getInt32(delta), ShuffleMode::Bfly);
        }
        case xir::ThreadGroupOp::QUAD_ALL:
        case xir::ThreadGroupOp::QUAD_ANY: {
            auto *pred = _get_llvm_value(b, func_ctx, inst->operand(0));
            LUISA_DEBUG_ASSERT(pred->getType()->isIntegerTy(1));
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *ballot = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::nvvm_vote_ballot_sync, {active_mask, pred});
            ballot->setConvergent();
            auto *lane = _read_warp_lane_id(b, func_ctx);
            auto *quad_base = b.CreateAnd(lane, b.getInt32(~3u));
            auto *quad_mask = b.CreateAnd(b.CreateLShr(active_mask, quad_base), b.getInt32(0xfu));
            auto *pred_mask = b.CreateAnd(b.CreateLShr(ballot, quad_base), b.getInt32(0xfu));
            if (op == xir::ThreadGroupOp::QUAD_ALL) {
                return b.CreateICmpEQ(b.CreateAnd(pred_mask, quad_mask), quad_mask);
            }
            return b.CreateICmpNE(b.CreateAnd(pred_mask, quad_mask), b.getInt32(0));
        }
        case xir::ThreadGroupOp::WARP_ROTATE: {
            auto *active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto *value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto *lane = _read_warp_lane_id(b, func_ctx);
            auto *delta = as_i32(_get_llvm_value(b, func_ctx, inst->operand(1)));
            auto cluster_size = inst->operand_count() == 3u ?
                                    decode_cluster_size(inst->operand(2), true) :
                                    0u;
            llvm::Value *src = nullptr;
            if (cluster_size == 0u || cluster_size >= 32u) {
                src = b.CreateAnd(b.CreateAdd(lane, delta), b.getInt32(31u));
            } else {
                auto *cluster_base = b.CreateAnd(lane, b.getInt32(~(cluster_size - 1u)));
                auto *offset = b.CreateAnd(b.CreateAdd(lane, delta), b.getInt32(cluster_size - 1u));
                src = b.CreateOr(cluster_base, offset);
            }
            return shuffle_arbitrary_value(
                shuffle_arbitrary_value, value, active_mask, src, ShuffleMode::Index);
        }
        case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK: {
            func_ctx.invalidate_warp_active_mask();
#if LLVM_VERSION_MAJOR >= 21
            auto *barrier = b.CreateIntrinsic(llvm::Intrinsic::nvvm_barrier_cta_sync_aligned_all, {b.getInt32(0)});
#else
            auto *barrier = b.CreateIntrinsic(llvm::Intrinsic::nvvm_barrier0, {});
#endif
            barrier->setConvergent();
            return barrier;
        }
        case xir::ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
        case xir::ThreadGroupOp::SPLIT_BARRIER_WAIT:
            // Split workgroup barriers are a Vulkan-only shader feature
            // (SPV_EXT_split_barrier); no CUDA emulation is provided.
            LUISA_ERROR_WITH_LOCATION(
                "Split workgroup barriers (SPLIT_BARRIER_ARRIVE/WAIT) are not "
                "supported by the CUDA XIR-to-LLVM backend.");
        // CUDA-only thread-group hardware hints (inline PTX in the CUDA AST
        // backend); this LLVM codegen fails closed instead of dropping them.
        case xir::ThreadGroupOp::PREFETCH_L2:
        case xir::ThreadGroupOp::SET_MAX_NREG:
            LUISA_ERROR_WITH_LOCATION(
                "Thread-group operation '{}' is CUDA-only (inline PTX hardware hint) "
                "and is not supported by the CUDA XIR-to-LLVM backend. Compile the "
                "kernel for the CUDA AST/NVRTC backend.",
                xir::to_string(op));
    }
    LUISA_NOT_IMPLEMENTED();
}

}// namespace luisa::compute::cuda
