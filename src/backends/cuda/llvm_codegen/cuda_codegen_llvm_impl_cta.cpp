//
// Created by mike on 11/1/25.
//

#include "cuda_codegen_llvm_impl.h"
#include <luisa/core/stl/memory.h>

namespace luisa::compute::cuda {

llvm::Value *CUDACodegenLLVMImpl::_translate_thread_group_inst(IB &b, FunctionContext &func_ctx, const xir::ThreadGroupInst *inst) noexcept {

    auto pack_into_i32_vector = [&](llvm::Value *v) noexcept {
        LUISA_DEBUG_ASSERT(v->getType()->isIntOrIntVectorTy() || v->getType()->isFPOrFPVectorTy());
        auto bitwidth = _data_layout->getTypeSizeInBits(v->getType());
        if (bitwidth < 32) {
            v = b.CreateZExt(b.CreateBitCast(v, b.getIntNTy(bitwidth)), b.getInt32Ty());
        }
        auto n = (bitwidth + 31) / 32;
        return std::make_pair(b.CreateBitCast(v, llvm::VectorType::get(b.getInt32Ty(), n, false)), n);
    };

    auto unpack_from_i32_vector = [&](llvm::Value *v, llvm::Type *target_type) noexcept {
        LUISA_DEBUG_ASSERT(v->getType()->isIntOrIntVectorTy(32));
        LUISA_DEBUG_ASSERT(target_type->isIntOrIntVectorTy() || target_type->isFPOrFPVectorTy());
        auto bitwidth = _data_layout->getTypeSizeInBits(target_type);
        if (bitwidth < 32) {
            v = b.CreateTrunc(b.CreateExtractElement(v, b.getInt32(0)), b.getIntNTy(bitwidth));
        }
        return b.CreateBitCast(v, target_type);
    };

    auto reduce_active = [&](llvm::Value *mask, llvm::Value *lane, llvm::Value *value, auto binary_op) noexcept -> llvm::Value * {
        LUISA_DEBUG_ASSERT(value->getType()->isIntOrIntVectorTy(32));
        auto shuffle_idx = [&b, mask](llvm::Value *x, llvm::Value *src_lane) noexcept {
            auto *shfl = b.CreateIntrinsic(llvm::Intrinsic::nvvm_shfl_sync_idx_i32,
                                           {mask, x, src_lane, b.getInt32(31)});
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
        // Compressed up-sweep over the active lanes. The previous butterfly
        // `lane ^ offset` / active-check sequence did not connect sparse masks
        // (e.g. {0, 2, 5}); every active lane executes these shuffles with the
        // full active mask, so the tree is both connected and deadlock-free.
        for (auto d = 1u; d < 32u; d <<= 1u) {
            auto peer = fns(mask, lane, b.getInt32(static_cast<int32_t>(d + 1u)));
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
        auto first_lane = b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, mask, b.getInt1(true));
        return shuffle_value(value, first_lane);
    };

    auto reduce_prefix = [&](llvm::Value *mask, llvm::Value *lane, llvm::Value *unit, llvm::Value *value, auto binary_op) noexcept {
        LUISA_DEBUG_ASSERT(value->getType()->isIntOrIntVectorTy(32));
        auto shuffle_idx = [&b, mask](llvm::Value *x, llvm::Value *src_lane) noexcept {
            auto *shfl = b.CreateIntrinsic(llvm::Intrinsic::nvvm_shfl_sync_idx_i32,
                                           {mask, x, src_lane, b.getInt32(31)});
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
        // Exclusive shift: each active lane receives its immediate active predecessor's value (or unit).
        auto prev_peer = fns(mask, lane, b.getInt32(-2));
        auto has_prev = b.CreateICmpULT(prev_peer, const_32);
        auto prev_src = b.CreateSelect(has_prev, prev_peer, lane);
        value = select_value(has_prev, shuffle_value(value, prev_src), unit);
        // Compressed Hillis-Steele doubling over active lane ranks.
        for (auto d = 1u; d < 32u; d <<= 1u) {
            auto peer = fns(mask, lane, b.getInt32(-static_cast<int32_t>(d + 1u)));
            auto has_peer = b.CreateICmpULT(peer, const_32);
            auto src_lane = b.CreateSelect(has_peer, peer, lane);
            auto shuffled_value = shuffle_value(value, src_lane);
            auto combined = binary_op(shuffled_value, value);
            value = select_value(has_peer, combined, value);
        }
        return value;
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
                llvm_packed_value_from_first = b.CreateInsertElement(llvm_packed_value_from_first, llvm_elem_from_first, i);
            }
            // decode the value from packed i32 vector
            auto llvm_value_from_first = unpack_from_i32_vector(llvm_packed_value_from_first, llvm_value_type);
            auto llvm_cmp = llvm_value_type->isFPOrFPVectorTy() ?
                                b.CreateFCmpOEQ(llvm_value, llvm_value_from_first) :
                                b.CreateICmpEQ(llvm_value, llvm_value_from_first);
            // vote the comparison result
            if (inst->type()->is_bool()) {// scalar
                return b.CreateIntrinsic(b.getInt1Ty(), llvm::Intrinsic::nvvm_vote_all_sync, {llvm_active_mask, llvm_cmp});
            }
            // vector
            auto llvm_result = static_cast<llvm::Value *>(llvm::PoisonValue::get(llvm_cmp->getType()));
            for (auto i = 0u; i < inst->type()->dimension(); i++) {
                auto llvm_elem = b.CreateExtractElement(llvm_cmp, i);
                auto llvm_elem_voted = b.CreateIntrinsic(b.getInt1Ty(), llvm::Intrinsic::nvvm_vote_all_sync, {llvm_active_mask, llvm_elem});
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
                    return b.CreateIntrinsic(b.getInt32Ty(), llvm_op, {llvm_local_i32, llvm_active_mask});
                }
                // otherwise, we fall back to shuffle and manual reduction
                return reduce_active(llvm_active_mask, llvm_lane_id, llvm_local_i32, [&](auto x, auto y) noexcept {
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
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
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
                    v = b.CreateZExt(v, b.getInt32Ty());
                    if (op == xir::ThreadGroupOp::WARP_ACTIVE_MAX) {
                        auto llvm_op = inst->type()->is_int_or_int_vector() ? llvm::Intrinsic::nvvm_redux_sync_max :
                                                                              llvm::Intrinsic::nvvm_redux_sync_umax;
                        v = b.CreateIntrinsic(b.getInt32Ty(), llvm_op, {v, llvm_active_mask});
                    } else if (op == xir::ThreadGroupOp::WARP_ACTIVE_MIN) {
                        auto llvm_op = inst->type()->is_int_or_int_vector() ? llvm::Intrinsic::nvvm_redux_sync_min :
                                                                              llvm::Intrinsic::nvvm_redux_sync_umin;
                        v = b.CreateIntrinsic(b.getInt32Ty(), llvm_op, {v, llvm_active_mask});
                    } else if (op == xir::ThreadGroupOp::WARP_ACTIVE_SUM) {
                        v = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::nvvm_redux_sync_add, {v, llvm_active_mask});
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
                    return _create_llvm_vector(b, llvm_reduced_elems);
                }
                return reduce_scalar(llvm_value);
            }
            if (op != xir::ThreadGroupOp::WARP_ACTIVE_SUM &&
                op != xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT &&
                _config.cuda_arch >= nvvm_required_arch_redux_f32 &&
                llvm_value_type->isFPOrFPVectorTy() &&
                llvm_value_type->getScalarType()->getPrimitiveSizeInBits() <= 32) {
                auto reduce_scalar = [&](llvm::Value *v) noexcept -> llvm::Value * {
                    auto scalar_t = v->getType();
                    v = _safe_fp_cast(b, v, b.getFloatTy());
                    if (op == xir::ThreadGroupOp::WARP_ACTIVE_MAX) {
                        v = b.CreateIntrinsic(b.getFloatTy(), llvm::Intrinsic::nvvm_redux_sync_fmax, {v, llvm_active_mask});
                    } else if (op == xir::ThreadGroupOp::WARP_ACTIVE_MIN) {
                        v = b.CreateIntrinsic(b.getFloatTy(), llvm::Intrinsic::nvvm_redux_sync_fmin, {v, llvm_active_mask});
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
                    return _create_llvm_vector(b, llvm_reduced_elems);
                }
                return reduce_scalar(llvm_value);
            }
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_packed_value = pack_into_i32_vector(llvm_value).first;
            auto llvm_result_packed = reduce_active(llvm_active_mask, llvm_lane_id, llvm_packed_value, [&](auto x, auto y) noexcept {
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
                            return inst->type()->is_int_or_int_vector()   ? b.CreateNSWMul(x, y) :
                                   inst->type()->is_uint_or_uint_vector() ? b.CreateMul(x, y) :
                                                                            b.CreateFMul(x, y);
                        case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
                            return inst->type()->is_int_or_int_vector()   ? b.CreateNSWAdd(x, y) :
                                   inst->type()->is_uint_or_uint_vector() ? b.CreateAdd(x, y) :
                                                                            b.CreateFAdd(x, y);
                        default: break;
                    }
                    LUISA_ERROR_WITH_LOCATION("Invalid warp reduction op.");
                }();
                return pack_into_i32_vector(reduced).first;
            });
            return unpack_from_i32_vector(llvm_result_packed, llvm_value_type);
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
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_value_type = llvm_value->getType();
            LUISA_DEBUG_ASSERT(llvm_value_type->isIntOrIntVectorTy() || llvm_value_type->isFPOrFPVectorTy());
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
            auto llvm_packed_value = pack_into_i32_vector(llvm_value).first;
            auto llvm_result_packed = static_cast<llvm::Value *>(nullptr);
            if (op == xir::ThreadGroupOp::WARP_PREFIX_SUM) {
                auto llvm_unit = pack_into_i32_vector(llvm::Constant::getNullValue(llvm_value_type)).first;
                llvm_result_packed = reduce_prefix(llvm_active_mask, llvm_lane_id, llvm_unit, llvm_packed_value, [&](auto x, auto y) noexcept {
                    x = unpack_from_i32_vector(x, llvm_value_type);
                    y = unpack_from_i32_vector(y, llvm_value_type);
                    auto result = inst->type()->is_int_or_int_vector()   ? b.CreateNSWAdd(x, y) :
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
                llvm_result_packed = reduce_prefix(llvm_active_mask, llvm_lane_id, llvm_unit, llvm_packed_value, [&](auto x, auto y) noexcept {
                    x = unpack_from_i32_vector(x, llvm_value_type);
                    y = unpack_from_i32_vector(y, llvm_value_type);
                    auto result = inst->type()->is_int_or_int_vector()   ? b.CreateNSWMul(x, y) :
                                  inst->type()->is_uint_or_uint_vector() ? b.CreateMul(x, y) :
                                                                           b.CreateFMul(x, y);
                    return pack_into_i32_vector(result).first;
                });
            } else {
                LUISA_ERROR_WITH_LOCATION("Invalid warp prefix op.");
            }
            return unpack_from_i32_vector(llvm_result_packed, llvm_value_type);
        }
        case xir::ThreadGroupOp::WARP_READ_LANE: [[fallthrough]];
        case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE: {
            auto llvm_active_mask = _read_warp_active_lane_mask(b, func_ctx);
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_lane_id = op == xir::ThreadGroupOp::WARP_READ_LANE ?
                                    _get_llvm_value(b, func_ctx, inst->operand(1)) :
                                    b.CreateBinaryIntrinsic(llvm::Intrinsic::cttz, llvm_active_mask, b.getInt1(true));
            LUISA_DEBUG_ASSERT(llvm_lane_id->getType()->isIntegerTy(32));
            auto [llvm_value_packed, llvm_packed_i32_count] = pack_into_i32_vector(llvm_value);
            auto llvm_result_packed = static_cast<llvm::Value *>(llvm::PoisonValue::get(llvm_value_packed->getType()));
            for (auto i = 0; i < llvm_packed_i32_count; i++) {
                auto llvm_local_elem = b.CreateExtractElement(llvm_value_packed, i);
                auto *llvm_elem_from_lane = b.CreateIntrinsic(
                    llvm::Intrinsic::nvvm_shfl_sync_idx_i32,
                    {llvm_active_mask, llvm_local_elem, llvm_lane_id, b.getInt32(31)});
                llvm_elem_from_lane->setConvergent();
                llvm_result_packed = b.CreateInsertElement(llvm_result_packed, llvm_elem_from_lane, i);
            }
            return unpack_from_i32_vector(llvm_result_packed, llvm_value->getType());
        }
        case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK: {
            func_ctx.invalidate_warp_active_mask();
#if LLVM_VERSION_MAJOR >= 21
            return b.CreateIntrinsic(llvm::Intrinsic::nvvm_barrier_cta_sync_aligned_all, {b.getInt32(0)});
#else
            return b.CreateIntrinsic(llvm::Intrinsic::nvvm_barrier0, {});
#endif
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
