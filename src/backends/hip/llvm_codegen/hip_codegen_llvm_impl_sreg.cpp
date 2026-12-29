//
// Created by mike on 3/18/26.
//

#include "hip_codegen_llvm_impl.h"

namespace luisa::compute::hip {

llvm::Value *HIPCodegenLLVMImpl::_read_special_register(IB &b, const FunctionContext &func_ctx,
                                                        xir::DerivedSpecialRegisterTag tag) noexcept {
    switch (tag) {
        case xir::DerivedSpecialRegisterTag::THREAD_ID: return _read_thread_id(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::BLOCK_ID: return _read_block_id(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::WARP_LANE_ID: return _read_warp_lane_id(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::DISPATCH_ID: return _read_dispatch_id(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::KERNEL_ID: return _read_kernel_id(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::BLOCK_SIZE: return _read_block_size(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::WARP_SIZE: return _read_warp_size(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::DISPATCH_SIZE: return _read_dispatch_size(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::SUBGROUP_COUNT: return _read_subgroup_count(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::SUBGROUP_ID: return _read_subgroup_id(b, func_ctx);
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ:
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GE:
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GT:
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LE:
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LT:
            return _read_warp_lane_mask(b, func_ctx, tag);
        default: break;
    }
    LUISA_NOT_IMPLEMENTED("Special register {} not implemented.", xir::to_string(tag));
}

llvm::Value *HIPCodegenLLVMImpl::_read_block_id(IB &b, const FunctionContext &) noexcept {
    auto llvm_i32_type = b.getInt32Ty();
    auto llvm_wgid_x = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workgroup_id_x, {}, {}, "sreg.block.id.x");
    auto llvm_wgid_y = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workgroup_id_y, {}, {}, "sreg.block.id.y");
    auto llvm_wgid_z = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workgroup_id_z, {}, {}, "sreg.block.id.z");
    llvm::SmallVector<llvm::Value *, 3> elems;
    elems.push_back(llvm_wgid_x);
    elems.push_back(llvm_wgid_y);
    elems.push_back(llvm_wgid_z);
    auto llvm_bid = _create_llvm_vector(b, elems);
    llvm_bid->setName("sreg.block.id");
    return llvm_bid;
}

llvm::Value *HIPCodegenLLVMImpl::_read_block_size(IB &, const FunctionContext &) noexcept {
    auto [bx, by, bz] = _config.block_size;
    return llvm::ConstantDataVector::get(_llvm_context, std::array{bx, by, bz});
}

llvm::Value *HIPCodegenLLVMImpl::_read_thread_id(IB &b, const FunctionContext &) noexcept {
    auto llvm_i32_type = b.getInt32Ty();
    auto llvm_wi_x = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workitem_id_x, {}, {}, "sreg.thread.id.x");
    auto llvm_wi_y = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workitem_id_y, {}, {}, "sreg.thread.id.y");
    auto llvm_wi_z = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workitem_id_z, {}, {}, "sreg.thread.id.z");
    llvm::SmallVector<llvm::Value *, 3> elems;
    elems.push_back(llvm_wi_x);
    elems.push_back(llvm_wi_y);
    elems.push_back(llvm_wi_z);
    auto llvm_tid = _create_llvm_vector(b, elems);
    llvm_tid->setName("sreg.thread.id");
    return llvm_tid;
}

llvm::Value *HIPCodegenLLVMImpl::_read_dispatch_size(IB &, const FunctionContext &func_ctx) noexcept {
    return func_ctx.llvm_dispatch_size;
}

llvm::Value *HIPCodegenLLVMImpl::_read_dispatch_id(IB &b, const FunctionContext &func_ctx) noexcept {
    auto llvm_tid = _read_thread_id(b, func_ctx);
    auto llvm_bid = _read_block_id(b, func_ctx);
    auto llvm_block_size = _read_block_size(b, func_ctx);
    auto llvm_dispatch_offset = b.CreateMul(llvm_bid, llvm_block_size, "", true, true);
    auto llvm_dispatch_id = b.CreateAdd(llvm_tid, llvm_dispatch_offset, "sreg.dispatch.id", true, true);
    return llvm_dispatch_id;
}

llvm::Value *HIPCodegenLLVMImpl::_read_warp_size(IB &b, const FunctionContext &) const noexcept {
    return b.getInt32(_config.wave_size);
}

llvm::Value *HIPCodegenLLVMImpl::_read_warp_lane_id(IB &b, const FunctionContext &) const noexcept {
    auto llvm_i32_type = b.getInt32Ty();
    auto llvm_lane_id_lo = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_mbcnt_lo,
                                             {b.getInt32(~0u), b.getInt32(0u)}, {},
                                             _config.wave_size == 32u ? "sreg.warp.lane.id" : "sreg.warp.lane.id.lo");
    if (_config.wave_size == 64u) {
        return b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_mbcnt_hi,
                                 {b.getInt32(~0u), llvm_lane_id_lo}, {}, "sreg.warp.lane.id");
    }
    return llvm_lane_id_lo;
}

llvm::Value *HIPCodegenLLVMImpl::_read_kernel_id(IB &, const FunctionContext &func_ctx) noexcept {
    return func_ctx.llvm_kernel_id;
}

llvm::Value *HIPCodegenLLVMImpl::_read_subgroup_count(IB &b, const FunctionContext &) const noexcept {
    auto [bx, by, bz] = _config.block_size;
    auto block_threads = static_cast<uint64_t>(bx) * static_cast<uint64_t>(by) * static_cast<uint64_t>(bz);
    auto wave_size = static_cast<uint64_t>(_config.wave_size);
    auto subgroup_count = (block_threads + wave_size - 1u) / wave_size;
    return b.getInt32(static_cast<uint32_t>(subgroup_count));
}

llvm::Value *HIPCodegenLLVMImpl::_read_subgroup_id(IB &b, const FunctionContext &) const noexcept {
    auto llvm_i32_type = b.getInt32Ty();
    auto llvm_wi_x = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workitem_id_x, {}, {}, "sreg.subgroup.id.tid.x");
    auto llvm_wi_y = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workitem_id_y, {}, {}, "sreg.subgroup.id.tid.y");
    auto llvm_wi_z = b.CreateIntrinsic(llvm_i32_type, llvm::Intrinsic::amdgcn_workitem_id_z, {}, {}, "sreg.subgroup.id.tid.z");
    auto [bx, by, bz] = _config.block_size;
    (void)bz;
    auto llvm_bx = b.getInt32(bx);
    auto llvm_by = b.getInt32(by);
    auto llvm_y_offset = b.CreateMul(llvm_wi_y, llvm_bx, "sreg.subgroup.id.y.offset");
    auto llvm_xy = b.CreateMul(llvm_bx, llvm_by, "sreg.subgroup.id.block.xy");
    auto llvm_z_offset = b.CreateMul(llvm_wi_z, llvm_xy, "sreg.subgroup.id.z.offset");
    auto llvm_linear_tid = b.CreateAdd(
        b.CreateAdd(llvm_wi_x, llvm_y_offset, "sreg.subgroup.id.xy.tid"),
        llvm_z_offset, "sreg.subgroup.id.linear.tid");
    LUISA_DEBUG_ASSERT(_config.wave_size == 32u || _config.wave_size == 64u);
    auto shift = _config.wave_size == 64u ? 6u : 5u;
    return b.CreateLShr(llvm_linear_tid, b.getInt32(shift), "sreg.subgroup.id");
}

llvm::Value *HIPCodegenLLVMImpl::_read_warp_lane_mask(
    IB &b, const FunctionContext &func_ctx,
    xir::DerivedSpecialRegisterTag tag) const noexcept {
    auto llvm_lane_id = _read_warp_lane_id(b, func_ctx);
    auto llvm_lane64 = b.CreateZExt(llvm_lane_id, b.getInt64Ty());
    auto llvm_one64 = b.getInt64(1u);
    auto llvm_eq64 = b.CreateShl(llvm_one64, llvm_lane64, "sreg.warp.lane.mask.eq");
    auto llvm_wave_mask = _config.wave_size == 64u ?
                              static_cast<llvm::Value *>(b.getInt64(~0ull)) :
                              static_cast<llvm::Value *>(b.getInt64(0xffffffffull));
    auto llvm_lt64 = b.CreateSub(llvm_eq64, llvm_one64);
    auto llvm_le64 = b.CreateOr(llvm_lt64, llvm_eq64);
    llvm::Value *llvm_mask64 = nullptr;
    switch (tag) {
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_EQ:
            llvm_mask64 = llvm_eq64;
            break;
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GE:
            llvm_mask64 = b.CreateAnd(b.CreateNot(llvm_lt64), llvm_wave_mask);
            break;
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_GT:
            llvm_mask64 = b.CreateAnd(b.CreateNot(llvm_le64), llvm_wave_mask);
            break;
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LE:
            llvm_mask64 = b.CreateAnd(llvm_le64, llvm_wave_mask);
            break;
        case xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LT:
            llvm_mask64 = b.CreateAnd(llvm_lt64, llvm_wave_mask);
            break;
        default:
            LUISA_ERROR_WITH_LOCATION("Invalid warp lane mask tag {}.", xir::to_string(tag));
    }
    auto llvm_lo = b.CreateTrunc(llvm_mask64, b.getInt32Ty(), "sreg.warp.lane.mask.lo");
    auto llvm_hi = b.CreateTrunc(
        b.CreateLShr(llvm_mask64, b.getInt64(32u)), b.getInt32Ty(), "sreg.warp.lane.mask.hi");
    llvm::SmallVector<llvm::Value *, 4> elems;
    elems.push_back(llvm_lo);
    elems.push_back(llvm_hi);
    elems.push_back(b.getInt32(0u));
    elems.push_back(b.getInt32(0u));
    return _create_llvm_vector(b, elems);
}

llvm::Value *HIPCodegenLLVMImpl::_read_warp_active_lane_mask(IB &b) const noexcept {
    auto llvm_true = b.getInt1(true);
    auto mask_type = _config.wave_size == 64 ? b.getInt64Ty() : b.getInt32Ty();
    auto mask = b.CreateIntrinsic(mask_type, llvm::Intrinsic::amdgcn_ballot, {llvm_true});
    mask->setName("sreg.warp.active.mask");
    return mask;
}

llvm::Value *HIPCodegenLLVMImpl::_read_warp_prefix_lane_mask(IB &b, const FunctionContext &func_ctx) const noexcept {
    auto lane_id = _read_warp_lane_id(b, func_ctx);
    if (_config.wave_size == 64) {
        auto lane_id_64 = b.CreateZExt(lane_id, b.getInt64Ty());
        auto one = b.getInt64(1);
        auto lane_mask = b.CreateSub(b.CreateShl(one, lane_id_64), one, "sreg.warp.prefix.lane.mask");
        return lane_mask;
    }
    auto one = b.getInt32(1);
    auto lane_mask = b.CreateSub(b.CreateShl(one, lane_id), one, "sreg.warp.prefix.lane.mask");
    return lane_mask;
}

}// namespace luisa::compute::hip
