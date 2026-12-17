//
// Created by mike on 11/1/25.
//

#include <luisa/runtime/rtx/hit.h>
#include <luisa/runtime/rtx/motion_transform.h>
#include <luisa/dsl/rtx/ray_query.h>
#include <luisa/core/stl/string.h>

#include "../optix_api.h"
#include "cuda_codegen_llvm_impl.h"

namespace luisa::compute::cuda {

namespace {

[[nodiscard]] llvm::Value *emit_ptx_lane_id(llvm::IRBuilder<> &b) noexcept {
    auto i32_ty = b.getInt32Ty();
    auto fn_ty = llvm::FunctionType::get(i32_ty, false);
    auto ia = llvm::InlineAsm::get(fn_ty, "mov.u32 $0, %laneid;", "=r", false);
    return b.CreateCall(ia);
}

[[nodiscard]] llvm::Value *emit_ptx_shfl_idx_b32(llvm::IRBuilder<> &b, llvm::Value *val, llvm::Value *src_lane) noexcept {
    auto i32_ty = b.getInt32Ty();
    auto fn_ty = llvm::FunctionType::get(i32_ty, {i32_ty, i32_ty}, false);
    auto ia = llvm::InlineAsm::get(fn_ty, "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", true);
    return b.CreateCall(ia, {val, src_lane});
}

[[nodiscard]] llvm::Value *emit_ptx_shfl_bfly_b32(llvm::IRBuilder<> &b, llvm::Value *val, uint32_t lane_mask) noexcept {
    auto i32_ty = b.getInt32Ty();
    auto fn_ty = llvm::FunctionType::get(i32_ty, {i32_ty, i32_ty}, false);
    auto ia = llvm::InlineAsm::get(fn_ty, "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r", true);
    return b.CreateCall(ia, {val, b.getInt32(lane_mask)});
}

[[nodiscard]] llvm::Value *pack_half2_i32(llvm::IRBuilder<> &b, llvm::Value *h0, llvm::Value *h1) noexcept {
    auto h2_ty = llvm::FixedVectorType::get(b.getHalfTy(), 2);
    llvm::Value *v = llvm::PoisonValue::get(h2_ty);
    v = b.CreateInsertElement(v, h0, b.getInt32(0));
    v = b.CreateInsertElement(v, h1, b.getInt32(1));
    return b.CreateBitCast(v, b.getInt32Ty());
}

[[nodiscard]] std::pair<llvm::Value *, llvm::Value *> unpack_i32_half2(llvm::IRBuilder<> &b, llvm::Value *u) noexcept {
    auto h2_ty = llvm::FixedVectorType::get(b.getHalfTy(), 2);
    auto v = b.CreateBitCast(u, h2_ty);
    return {b.CreateExtractElement(v, b.getInt32(0)), b.CreateExtractElement(v, b.getInt32(1))};
}

[[nodiscard]] std::pair<llvm::Value *, llvm::Value *> emit_mma_m16n8k16_f16(
    llvm::IRBuilder<> &b,
    llvm::Value *a0, llvm::Value *a1, llvm::Value *a2, llvm::Value *a3,
    llvm::Value *b0, llvm::Value *b1,
    llvm::Value *c0, llvm::Value *c1) noexcept {
    auto i32_ty = b.getInt32Ty();
    auto ret_ty = llvm::StructType::get(b.getContext(), {i32_ty, i32_ty});
    auto fn_ty = llvm::FunctionType::get(ret_ty, {i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty}, false);
    auto ia = llvm::InlineAsm::get(
        fn_ty,
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {$0, $1}, {$2, $3, $4, $5}, {$6, $7}, {$8, $9};",
        "=r,=r,r,r,r,r,r,r,r,r", true);
    auto res = b.CreateCall(ia, {a0, a1, a2, a3, b0, b1, c0, c1});
    return {b.CreateExtractValue(res, 0), b.CreateExtractValue(res, 1)};
}

[[nodiscard]] std::array<llvm::Value *, 4> emit_mma_m16n8k16_f32(
    llvm::IRBuilder<> &b,
    llvm::Value *a0, llvm::Value *a1, llvm::Value *a2, llvm::Value *a3,
    llvm::Value *b0, llvm::Value *b1,
    llvm::Value *c0, llvm::Value *c1, llvm::Value *c2, llvm::Value *c3) noexcept {
    auto i32_ty = b.getInt32Ty();
    auto f32_ty = b.getFloatTy();
    auto ret_ty = llvm::StructType::get(b.getContext(), {f32_ty, f32_ty, f32_ty, f32_ty});
    auto fn_ty = llvm::FunctionType::get(
        ret_ty, {i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, i32_ty, f32_ty, f32_ty, f32_ty, f32_ty}, false);
    auto ia = llvm::InlineAsm::get(
        fn_ty,
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", true);
    auto res = b.CreateCall(ia, {a0, a1, a2, a3, b0, b1, c0, c1, c2, c3});
    return {b.CreateExtractValue(res, 0), b.CreateExtractValue(res, 1),
            b.CreateExtractValue(res, 2), b.CreateExtractValue(res, 3)};
}

void emit_global_atomic_add_f16(llvm::IRBuilder<> &b, llvm::Value *ptr, llvm::Value *val_h) noexcept {
    auto i16_ty = b.getInt16Ty();
    auto i64_ty = b.getInt64Ty();
    auto addr = b.CreatePtrToInt(ptr, i64_ty);
    auto val_i16 = b.CreateBitCast(val_h, i16_ty);
    auto fn_ty = llvm::FunctionType::get(b.getVoidTy(), {i64_ty, i16_ty}, false);
    auto ia = llvm::InlineAsm::get(fn_ty, "red.relaxed.gpu.global.add.noftz.f16 [$0], $1;", "l,h", true);
    b.CreateCall(ia, {addr, val_i16});
}

[[nodiscard]] CoopRefVecType decode_coop_interp(const xir::Value *v) noexcept {
    auto c = dynamic_cast<const xir::Constant *>(v);
    LUISA_ASSERT(c != nullptr, "Cooperative interpretation operand must be a uint32 constant.");
    return static_cast<CoopRefVecType>(c->as<uint32_t>());
}

}// namespace

llvm::Value *CUDACodegenLLVMImpl::_translate_resource_query_inst(IB &b, FunctionContext &func_ctx, const xir::ResourceQueryInst *inst) noexcept {
    switch (auto op = inst->op()) {
        case xir::ResourceQueryOp::BUFFER_SIZE: {
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_size_bytes = b.CreateExtractValue(llvm_buffer, llvm_buffer_type_size_index);
            auto elem_type = inst->operand(0)->type()->element();
            auto llvm_size_elements = b.CreateUDiv(llvm_size_bytes, b.getInt64(elem_type->size()));
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            return b.CreateZExtOrTrunc(llvm_size_elements, llvm_result_type);
        }
        case xir::ResourceQueryOp::BYTE_BUFFER_SIZE: {
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_size = b.CreateExtractValue(llvm_buffer, llvm_buffer_type_size_index);
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            return b.CreateZExtOrTrunc(llvm_size, llvm_result_type);
        }
        case xir::ResourceQueryOp::TEXTURE2D_SIZE: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<luisa::int2>() || inst->type() == Type::of<luisa::uint2>());
            auto llvm_texture = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_storage = b.CreateExtractValue(llvm_texture, llvm_texture_type_storage_index);
            // extract width from bits [0:15] and height from bits [16:31]
            auto llvm_width = b.CreateTrunc(b.CreateAnd(llvm_storage, b.getInt64(0xFFFF)), b.getInt32Ty());
            auto llvm_height = b.CreateTrunc(b.CreateAnd(b.CreateLShr(llvm_storage, b.getInt64(16)), b.getInt64(0xFFFF)), b.getInt32Ty());
            return _create_llvm_vector(b, {llvm_width, llvm_height});
        }
        case xir::ResourceQueryOp::TEXTURE3D_SIZE: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<luisa::int3>() || inst->type() == Type::of<luisa::uint3>());
            auto llvm_texture = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_storage = b.CreateExtractValue(llvm_texture, llvm_texture_type_storage_index);
            // extract width from bits [0:15], height from bits [16:31], depth from bits [32:47]
            auto llvm_width = b.CreateTrunc(b.CreateAnd(llvm_storage, b.getInt64(0xFFFF)), b.getInt32Ty());
            auto llvm_height = b.CreateTrunc(b.CreateAnd(b.CreateLShr(llvm_storage, b.getInt64(16)), b.getInt64(0xFFFF)), b.getInt32Ty());
            auto llvm_depth = b.CreateTrunc(b.CreateAnd(b.CreateLShr(llvm_storage, b.getInt64(32)), b.getInt64(0xFFFF)), b.getInt32Ty());
            return _create_llvm_vector(b, {llvm_width, llvm_height, llvm_depth});
        }
        case xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE: {
            auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_slot_ptr = _get_bindless_array_slot_pointer(b, llvm_bindless_array, llvm_index);
            auto llvm_slot_type = _get_llvm_bindless_array_slot_type();
            auto llvm_buffer_size_ptr = b.CreateStructGEP(llvm_slot_type, llvm_slot_ptr, llvm_bindless_array_slot_type_buffer_size_index);
            auto llvm_buffer_size = static_cast<llvm::Value *>(b.CreateLoad(
                llvm_slot_type->getStructElementType(llvm_bindless_array_slot_type_buffer_size_index), llvm_buffer_size_ptr));
            if (op == xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE) {
                auto elem_stride = b.CreateZExt(_get_llvm_value(b, func_ctx, inst->operand(2)), llvm_buffer_size->getType());
                llvm_buffer_size = b.CreateUDiv(llvm_buffer_size, elem_stride);
            }
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            return b.CreateZExtOrTrunc(llvm_buffer_size, llvm_result_type);
        }
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<luisa::int2>() || inst->type() == Type::of<luisa::uint2>());
            auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_handle = _get_bindless_array_texture_handle(b, llvm_bindless_array, llvm_index, 2);
            auto llvm_width = b.CreateIntrinsic(llvm::Intrinsic::nvvm_txq_width, {llvm_handle});
            auto llvm_height = b.CreateIntrinsic(llvm::Intrinsic::nvvm_txq_height, {llvm_handle});
            auto llvm_size = _create_llvm_vector(b, {llvm_width, llvm_height});
            if (op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL) {
                auto llvm_level = b.CreateVectorSplat(2, _get_llvm_value(b, func_ctx, inst->operand(2)));
                llvm_size = b.CreateLShr(llvm_size, llvm_level);
            }
            return llvm_size;
        }
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<luisa::int3>() || inst->type() == Type::of<luisa::uint3>());
            auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_handle = _get_bindless_array_texture_handle(b, llvm_bindless_array, llvm_index, 3);
            auto llvm_width = b.CreateIntrinsic(llvm::Intrinsic::nvvm_txq_width, {llvm_handle});
            auto llvm_height = b.CreateIntrinsic(llvm::Intrinsic::nvvm_txq_height, {llvm_handle});
            auto llvm_depth = b.CreateIntrinsic(llvm::Intrinsic::nvvm_txq_depth, {llvm_handle});
            auto llvm_size = _create_llvm_vector(b, {llvm_width, llvm_height, llvm_depth});
            if (op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL) {
                auto llvm_level = b.CreateVectorSplat(3, _get_llvm_value(b, func_ctx, inst->operand(2)));
                llvm_size = b.CreateLShr(llvm_size, llvm_level);
            }
            return llvm_size;
        }
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE: [[fallthrough]];
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL: [[fallthrough]];
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD: [[fallthrough]];
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
            return _translate_texture_sample(b, func_ctx, inst, 2);
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE: [[fallthrough]];
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL: [[fallthrough]];
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD: [[fallthrough]];
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
            return _translate_texture_sample(b, func_ctx, inst, 3);
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
            return _translate_bindless_texture_sample(b, func_ctx, inst, 2, false);
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
            return _translate_bindless_texture_sample(b, func_ctx, inst, 3, false);
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
            return _translate_bindless_texture_sample(b, func_ctx, inst, 2, true);
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER: [[fallthrough]];
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER:
            return _translate_bindless_texture_sample(b, func_ctx, inst, 3, true);
        case xir::ResourceQueryOp::LOCAL_DEVICE_ADDRESS:
            LUISA_ERROR_WITH_LOCATION("Host-JIT local addresses are not available in CUDA LLVM code generation.");
        case xir::ResourceQueryOp::BUFFER_DEVICE_ADDRESS: {
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            return b.CreatePtrToInt(b.CreateExtractValue(llvm_buffer, llvm_buffer_type_ptr_index), llvm_result_type);
        }
        case xir::ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS: {
            auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_slot_ptr = _get_bindless_array_slot_pointer(b, llvm_bindless_array, llvm_index);
            auto llvm_slot_type = _get_llvm_bindless_array_slot_type();
            auto llvm_buffer_ptr = b.CreateLoad(llvm_slot_type->getStructElementType(llvm_bindless_array_slot_type_buffer_ptr_index), llvm_slot_ptr);
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            return b.CreatePtrToInt(llvm_buffer_ptr, llvm_result_type);
        }
        case xir::ResourceQueryOp::ACCEL_SIZE: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_count = b.CreateExtractValue(llvm_accel, llvm_accel_type_instance_count_index);
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            return b.CreateZExtOrTrunc(llvm_instance_count, llvm_result_type);
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<luisa::float4x4>());
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_instance_ptr = _get_accel_instance_pointer(b, llvm_accel, llvm_instance_index);
            auto llvm_affine_ptr = b.CreateStructGEP(_get_llvm_accel_instance_type(), llvm_instance_ptr, llvm_accel_instance_type_affine_index);
            return _load_accel_affine_matrix(b, llvm_affine_ptr);
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_instance_ptr = _get_accel_instance_pointer(b, llvm_accel, llvm_instance_index);
            auto llvm_instance_type = _get_llvm_accel_instance_type();
            auto llvm_user_id_ptr = b.CreateStructGEP(llvm_instance_type, llvm_instance_ptr, llvm_accel_instance_type_user_id_index);
            auto llvm_user_id = b.CreateLoad(llvm_instance_type->getStructElementType(llvm_accel_instance_type_user_id_index), llvm_user_id_ptr);
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            return b.CreateZExtOrTrunc(llvm_user_id, llvm_result_type);
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_instance_ptr = _get_accel_instance_pointer(b, llvm_accel, llvm_instance_index);
            auto llvm_instance_type = _get_llvm_accel_instance_type();
            auto llvm_mask_ptr = b.CreateStructGEP(llvm_instance_type, llvm_instance_ptr, llvm_accel_instance_type_mask_index);
            auto llvm_mask = b.CreateLoad(llvm_instance_type->getStructElementType(llvm_accel_instance_type_mask_index), llvm_mask_ptr);
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            return b.CreateZExtOrTrunc(llvm_mask, llvm_result_type);
        }
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST: [[fallthrough]];
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_ray = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_mask = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_zero = llvm::ConstantFP::getZero(b.getFloatTy());
            constexpr auto flags_closest = OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT;
            constexpr auto flags_any = OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;
            return op == xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST ?
                       _accel_trace_closest(b, flags_closest, llvm_accel, llvm_ray, llvm_zero, llvm_mask) :
                       _accel_trace_any(b, flags_any, llvm_accel, llvm_ray, llvm_zero, llvm_mask);
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_MATRIX: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<luisa::float4x4>());
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_key_index = _get_llvm_value(b, func_ctx, inst->operand(2));
            struct alignas(16) MatrixTransform {
                float affine[12];
            };
            static_assert(sizeof(MatrixTransform) == 48);
            auto llvm_motion_matrix_ptr = _get_accel_instance_motion_data(b, llvm_accel, llvm_instance_index, llvm_key_index, sizeof(MatrixTransform));
            return _load_accel_affine_matrix(b, llvm_motion_matrix_ptr);
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_SRT: {
            LUISA_DEBUG_ASSERT(inst->type() == Type::of<luisa::compute::MotionInstanceTransformSRT>());
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_key_index = _get_llvm_value(b, func_ctx, inst->operand(2));
            static_assert(sizeof(OptixSRTData) == 64);
            auto llvm_motion_srt_ptr = _get_accel_instance_motion_data(b, llvm_accel, llvm_instance_index, llvm_key_index, sizeof(OptixSRTData));
            b.CreateAlignmentAssumption(*_data_layout, llvm_motion_srt_ptr, 16);
            auto llvm_srt = llvm::PoisonValue::get(_get_llvm_type(inst->type())->reg_type);
            auto llvm_f32_type = b.getFloatTy();
#define LUISA_MAKE_SRT_FIELD_LOAD(field, i0, i1) \
    b.CreateInsertValue(llvm_srt, b.CreateLoad(llvm_f32_type, b.CreateInBoundsPtrAdd(llvm_motion_srt_ptr, b.getInt64(offsetof(OptixSRTData, field)))), {i0, i1});
            LUISA_MAKE_SRT_FIELD_LOAD(pvx, 0, 0);
            LUISA_MAKE_SRT_FIELD_LOAD(pvy, 0, 1);
            LUISA_MAKE_SRT_FIELD_LOAD(pvz, 0, 2);
            LUISA_MAKE_SRT_FIELD_LOAD(qx, 1, 0);
            LUISA_MAKE_SRT_FIELD_LOAD(qy, 1, 1);
            LUISA_MAKE_SRT_FIELD_LOAD(qz, 1, 2);
            LUISA_MAKE_SRT_FIELD_LOAD(qw, 1, 3);
            LUISA_MAKE_SRT_FIELD_LOAD(sx, 2, 0);
            LUISA_MAKE_SRT_FIELD_LOAD(sy, 2, 1);
            LUISA_MAKE_SRT_FIELD_LOAD(sz, 2, 2);
            LUISA_MAKE_SRT_FIELD_LOAD(a, 3, 0);
            LUISA_MAKE_SRT_FIELD_LOAD(b, 3, 1);
            LUISA_MAKE_SRT_FIELD_LOAD(c, 3, 2);
            LUISA_MAKE_SRT_FIELD_LOAD(tx, 4, 0);
            LUISA_MAKE_SRT_FIELD_LOAD(ty, 4, 1);
            LUISA_MAKE_SRT_FIELD_LOAD(tz, 4, 2);
#undef LUISA_MAKE_SRT_FIELD_LOAD
            return llvm_srt;
        }
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR: [[fallthrough]];
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_ray = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_time = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_mask = _get_llvm_value(b, func_ctx, inst->operand(3));
            constexpr auto flags_closest = OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT;
            constexpr auto flags_any = OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;
            return op == xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR ?
                       _accel_trace_closest(b, flags_closest, llvm_accel, llvm_ray, llvm_time, llvm_mask) :
                       _accel_trace_any(b, flags_any, llvm_accel, llvm_ray, llvm_time, llvm_mask);
        }
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL: [[fallthrough]];
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY: [[fallthrough]];
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR: [[fallthrough]];
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR: {
            auto is_any = (op == xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY ||
                           op == xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR);
            LUISA_DEBUG_ASSERT(is_any ? inst->type() == Type::of<RayQueryAny>() : inst->type() == Type::of<RayQueryAll>());
            auto uses_motion_blur = (op == xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR ||
                                     op == xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR);
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_ray = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_time = uses_motion_blur ? _get_llvm_value(b, func_ctx, inst->operand(2)) :
                                                llvm::ConstantFP::getZero(b.getFloatTy());
            auto llvm_mask = uses_motion_blur ? _get_llvm_value(b, func_ctx, inst->operand(3)) :
                                                _get_llvm_value(b, func_ctx, inst->operand(2));
            auto hit = static_cast<llvm::Value *>(llvm::Constant::getNullValue(_get_llvm_committed_hit_type()));
            hit = b.CreateInsertValue(hit, b.getInt32(~0u), llvm_committed_hit_type_inst_id_index);
            hit = b.CreateInsertValue(hit, b.getInt32(~0u), llvm_committed_hit_type_prim_id_index);
            hit = b.CreateInsertValue(hit, b.CreateExtractValue(llvm_ray, llvm_ray_type_t_max_index), llvm_committed_hit_type_t_index);
            auto query_type = _get_llvm_ray_query_type();
            auto query_accel = static_cast<llvm::Value *>(llvm::Constant::getNullValue(query_type->getStructElementType(llvm_ray_query_type_accel_index)));
            query_accel = b.CreateInsertValue(query_accel, b.CreateExtractValue(llvm_accel, llvm_accel_type_handle_index), llvm_accel_type_handle_index);
            query_accel = b.CreateInsertValue(query_accel, b.CreateExtractValue(llvm_accel, llvm_accel_type_instances_index), llvm_accel_type_instances_index);
            auto query = static_cast<llvm::Value *>(llvm::Constant::getNullValue(query_type));
            query = b.CreateInsertValue(query, query_accel, llvm_ray_query_type_accel_index);
            query = b.CreateInsertValue(query, llvm_ray, llvm_ray_query_type_ray_index);
            query = b.CreateInsertValue(query, llvm_time, llvm_ray_query_type_time_index);
            query = b.CreateInsertValue(query, b.CreateZExtOrTrunc(llvm_mask, b.getInt32Ty()), llvm_ray_query_type_mask_index);
            query = b.CreateInsertValue(query, hit, llvm_ray_query_type_hit_index);
            return b.CreateInsertValue(query, b.getInt8(llvm_ray_query_state_initialized), llvm_ray_query_type_state_index);
        }
    }
    LUISA_NOT_IMPLEMENTED();
}

llvm::Value *CUDACodegenLLVMImpl::_translate_resource_read_inst(IB &b, const FunctionContext &func_ctx, const xir::ResourceReadInst *inst) noexcept {
    switch (auto op = inst->op()) {
        case xir::ResourceReadOp::BUFFER_READ: [[fallthrough]];
        case xir::ResourceReadOp::BUFFER_VOLATILE_READ: {
            // create a fence before volatile read if volatile read is requested
            if (op == xir::ResourceReadOp::BUFFER_VOLATILE_READ) { b.CreateIntrinsic(llvm::Intrinsic::nvvm_membar_gl, {}); }
            // load from buffer with element index
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            LUISA_DEBUG_ASSERT(inst->type() == inst->operand(0)->type()->element());
            auto elem_type = inst->type();
            auto llvm_elem_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_index, elem_type->size(), elem_type->size());
            return _load_llvm_value(b, llvm_elem_ptr, elem_type);
        }
        case xir::ResourceReadOp::BYTE_BUFFER_READ: [[fallthrough]];
        case xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ: {
            // create a fence before volatile read if volatile read is requested
            if (op == xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ) { b.CreateIntrinsic(llvm::Intrinsic::nvvm_membar_gl, {}); }
            // load from byte buffer with byte offset
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_byte_offset = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto elem_type = inst->type();
            auto llvm_elem_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_byte_offset, 1, elem_type->size());
            return _load_llvm_value(b, llvm_elem_ptr, elem_type);
        }
        case xir::ResourceReadOp::TEXTURE2D_READ: {
            auto llvm_texture = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_texture_handle = b.CreateExtractValue(llvm_texture, llvm_texture_type_handle_index);
            auto llvm_texture_storage_packed = b.CreateExtractValue(llvm_texture, llvm_texture_type_storage_index);
            // extract pixel storage enum from bits [48:55]
            auto llvm_texture_storage = b.CreateAnd(b.CreateLShr(llvm_texture_storage_packed, b.getInt64(48)), b.getInt64(0xFF));
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            LUISA_DEBUG_ASSERT(llvm_result_type->isVectorTy());
            auto llvm_func = _get_texture2d_read_function(llvm::cast<llvm::VectorType>(llvm_result_type));
            return b.CreateCall(llvm_func, {llvm_texture_handle, llvm_texture_storage, llvm_coord});
        }
        case xir::ResourceReadOp::TEXTURE3D_READ: {
            auto llvm_texture = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_texture_handle = b.CreateExtractValue(llvm_texture, llvm_texture_type_handle_index);
            auto llvm_texture_storage_packed = b.CreateExtractValue(llvm_texture, llvm_texture_type_storage_index);
            // extract pixel storage enum from bits [48:55]
            auto llvm_texture_storage = b.CreateAnd(b.CreateLShr(llvm_texture_storage_packed, b.getInt64(48)), b.getInt64(0xFF));
            auto llvm_result_type = _get_llvm_type(inst->type())->reg_type;
            LUISA_DEBUG_ASSERT(llvm_result_type->isVectorTy());
            auto llvm_func = _get_texture3d_read_function(llvm::cast<llvm::VectorType>(llvm_result_type));
            return b.CreateCall(llvm_func, {llvm_texture_handle, llvm_texture_storage, llvm_coord});
        }
        case xir::ResourceReadOp::BINDLESS_BUFFER_READ: [[fallthrough]];
        case xir::ResourceReadOp::BINDLESS_BYTE_BUFFER_READ: {
            auto llvm_bindless = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_slot_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_slot_ptr = _get_bindless_array_slot_pointer(b, llvm_bindless, llvm_slot_index);
            auto llvm_buffer_type = _get_llvm_buffer_type();
            LUISA_DEBUG_ASSERT(llvm_buffer_type->getStructNumElements() == 2 &&
                               llvm_buffer_type->getStructElementType(llvm_buffer_type_ptr_index) ==
                                   _get_llvm_bindless_array_slot_type()->getStructElementType(llvm_buffer_type_ptr_index) &&
                               llvm_buffer_type->getStructElementType(llvm_buffer_type_size_index) ==
                                   _get_llvm_bindless_array_slot_type()->getStructElementType(llvm_buffer_type_size_index));
            auto llvm_buffer = b.CreateLoad(llvm_buffer_type, llvm_slot_ptr);
            auto llvm_index_or_offset = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto elem_type = inst->type();
            auto index_stride = (op == xir::ResourceReadOp::BINDLESS_BUFFER_READ) ? elem_type->size() : 1;
            auto llvm_elem_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_index_or_offset, index_stride, elem_type->size());
            return _load_llvm_value(b, llvm_elem_ptr, elem_type);
        }
        case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ: {
            auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_handle = _get_bindless_array_texture_handle(b, llvm_bindless_array, llvm_index, 2);
            auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_coord_x = b.CreateExtractElement(llvm_coord, b.getInt64(0));
            auto llvm_coord_y = b.CreateExtractElement(llvm_coord, b.getInt64(1));
            auto llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_2d_v4f32_s32,
                                                 {llvm_handle, llvm_coord_x, llvm_coord_y});
            auto llvm_result_x = b.CreateExtractValue(llvm_result, 0);
            auto llvm_result_y = b.CreateExtractValue(llvm_result, 1);
            auto llvm_result_z = b.CreateExtractValue(llvm_result, 2);
            auto llvm_result_w = b.CreateExtractValue(llvm_result, 3);
            auto llvm_value = _create_llvm_vector(b, {llvm_result_x, llvm_result_y, llvm_result_z, llvm_result_w});
            return _safe_fp_cast(b, llvm_value, _get_llvm_type(inst->type())->reg_type);
        }
        case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ: {
            auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_handle = _get_bindless_array_texture_handle(b, llvm_bindless_array, llvm_index, 3);
            auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_coord_x = b.CreateExtractElement(llvm_coord, b.getInt64(0));
            auto llvm_coord_y = b.CreateExtractElement(llvm_coord, b.getInt64(1));
            auto llvm_coord_z = b.CreateExtractElement(llvm_coord, b.getInt64(2));
            auto llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_3d_v4f32_s32,
                                                 {llvm_handle, llvm_coord_x, llvm_coord_y, llvm_coord_z});
            auto llvm_result_x = b.CreateExtractValue(llvm_result, 0);
            auto llvm_result_y = b.CreateExtractValue(llvm_result, 1);
            auto llvm_result_z = b.CreateExtractValue(llvm_result, 2);
            auto llvm_result_w = b.CreateExtractValue(llvm_result, 3);
            auto llvm_value = _create_llvm_vector(b, {llvm_result_x, llvm_result_y, llvm_result_z, llvm_result_w});
            return _safe_fp_cast(b, llvm_value, _get_llvm_type(inst->type())->reg_type);
        }
        case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL: {
            auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_handle = _get_bindless_array_texture_handle(b, llvm_bindless_array, llvm_index, 2);
            auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_level = _get_llvm_value(b, func_ctx, inst->operand(3));
            auto llvm_coord_x = b.CreateExtractElement(llvm_coord, b.getInt64(0));
            auto llvm_coord_y = b.CreateExtractElement(llvm_coord, b.getInt64(1));
            auto llvm_asm = _get_inline_asm("tex.level.2d.v4.f32.s32 {$0, $1, $2, $3}, [$4, {$5, $6}], $7;",
                                            "=f,=f,=f,=f,l,r,r,r", false);
            auto llvm_i32_type = b.getInt32Ty();
            auto llvm_result = b.CreateCall(llvm_asm, {llvm_handle,
                                                       b.CreateZExtOrTrunc(llvm_coord_x, llvm_i32_type),
                                                       b.CreateZExtOrTrunc(llvm_coord_y, llvm_i32_type),
                                                       b.CreateZExtOrTrunc(llvm_level, llvm_i32_type)});
            auto llvm_result_x = b.CreateExtractValue(llvm_result, 0);
            auto llvm_result_y = b.CreateExtractValue(llvm_result, 1);
            auto llvm_result_z = b.CreateExtractValue(llvm_result, 2);
            auto llvm_result_w = b.CreateExtractValue(llvm_result, 3);
            auto llvm_value = _create_llvm_vector(b, {llvm_result_x, llvm_result_y, llvm_result_z, llvm_result_w});
            return _safe_fp_cast(b, llvm_value, _get_llvm_type(inst->type())->reg_type);
        }
        case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL: {
            auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_handle = _get_bindless_array_texture_handle(b, llvm_bindless_array, llvm_index, 3);
            auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_level = _get_llvm_value(b, func_ctx, inst->operand(3));
            auto llvm_coord_x = b.CreateExtractElement(llvm_coord, b.getInt64(0));
            auto llvm_coord_y = b.CreateExtractElement(llvm_coord, b.getInt64(1));
            auto llvm_coord_z = b.CreateExtractElement(llvm_coord, b.getInt64(2));
            auto llvm_asm = _get_inline_asm("tex.level.3d.v4.f32.s32 {$0, $1, $2, $3}, [$4, {$5, $6, $7, $8}], $9;",
                                            "=f,=f,=f,=f,l,r,r,r,r,r", false);
            auto llvm_i32_type = b.getInt32Ty();
            auto llvm_result = b.CreateCall(llvm_asm, {llvm_handle,
                                                       b.CreateZExtOrTrunc(llvm_coord_x, llvm_i32_type),
                                                       b.CreateZExtOrTrunc(llvm_coord_y, llvm_i32_type),
                                                       b.CreateZExtOrTrunc(llvm_coord_z, llvm_i32_type),
                                                       b.getInt32(0),
                                                       b.CreateZExtOrTrunc(llvm_level, llvm_i32_type)});
            auto llvm_result_x = b.CreateExtractValue(llvm_result, 0);
            auto llvm_result_y = b.CreateExtractValue(llvm_result, 1);
            auto llvm_result_z = b.CreateExtractValue(llvm_result, 2);
            auto llvm_result_w = b.CreateExtractValue(llvm_result, 3);
            auto llvm_value = _create_llvm_vector(b, {llvm_result_x, llvm_result_y, llvm_result_z, llvm_result_w});
            return _safe_fp_cast(b, llvm_value, _get_llvm_type(inst->type())->reg_type);
        }
        case xir::ResourceReadOp::DEVICE_ADDRESS_READ: {
            auto llvm_address = b.CreateZExt(_get_llvm_value(b, func_ctx, inst->operand(0)), b.getInt64Ty(), "", true);
            auto llvm_ptr = b.CreateIntToPtr(llvm_address, b.getPtrTy());
            return _load_llvm_value(b, llvm_ptr, inst->type());
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SPLAT: {
            auto llvm_scalar = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto dim = inst->type()->dimension();
            auto llvm_res_ty = _get_llvm_type(inst->type())->reg_type;
            llvm::Value *res = llvm::PoisonValue::get(llvm_res_ty);
            for (size_t i = 0u; i < dim; ++i) {
                res = b.CreateInsertValue(res, llvm_scalar, static_cast<unsigned>(i));
            }
            return res;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_CAST: {
            auto src_val = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto src_elem_type = inst->operand(0)->type()->element();
            auto dst_elem_type = inst->type()->element();
            auto dim = inst->type()->dimension();
            auto llvm_res_ty = _get_llvm_type(inst->type())->reg_type;
            auto llvm_dst_elem = _get_llvm_type(dst_elem_type)->reg_type;
            llvm::Value *res = llvm::PoisonValue::get(llvm_res_ty);
            for (size_t i = 0u; i < dim; ++i) {
                auto elem = b.CreateExtractValue(src_val, static_cast<unsigned>(i));
                llvm::Value *casted = elem;
                if (src_elem_type != dst_elem_type) {
                    if (src_elem_type->is_float() && dst_elem_type->is_float()) {
                        casted = b.CreateFPCast(elem, llvm_dst_elem);
                    } else if (src_elem_type->is_float() && dst_elem_type->is_int()) {
                        casted = b.CreateFPToSI(elem, llvm_dst_elem);
                    } else if (src_elem_type->is_float() && dst_elem_type->is_uint()) {
                        casted = b.CreateFPToUI(elem, llvm_dst_elem);
                    } else if (src_elem_type->is_int() && dst_elem_type->is_float()) {
                        casted = b.CreateSIToFP(elem, llvm_dst_elem);
                    } else if (src_elem_type->is_uint() && dst_elem_type->is_float()) {
                        casted = b.CreateUIToFP(elem, llvm_dst_elem);
                    } else {
                        casted = b.CreateIntCast(elem, llvm_dst_elem, src_elem_type->is_int());
                    }
                }
                res = b.CreateInsertValue(res, casted, static_cast<unsigned>(i));
            }
            return res;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOAD:
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD: {
            auto bindless = op == xir::ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD;
            llvm::Value *llvm_buffer = nullptr;
            llvm::Value *llvm_offset = nullptr;
            if (bindless) {
                auto llvm_slot_ptr = _get_bindless_array_slot_pointer(
                    b, _get_llvm_value(b, func_ctx, inst->operand(0)),
                    _get_llvm_value(b, func_ctx, inst->operand(1)));
                llvm_buffer = b.CreateLoad(_get_llvm_buffer_type(), llvm_slot_ptr);
                llvm_offset = _get_llvm_value(b, func_ctx, inst->operand(2));
            } else {
                llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
                llvm_offset = _get_llvm_value(b, func_ctx, inst->operand(1));
            }
            auto elem_type = inst->type()->element();
            auto dim = inst->type()->dimension();
            auto base_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_offset, 1, elem_type->size() * dim);
            auto llvm_elem_ty = _get_llvm_type(elem_type)->mem_type;
            auto llvm_res_ty = _get_llvm_type(inst->type())->reg_type;
            llvm::Value *res = llvm::PoisonValue::get(llvm_res_ty);
            for (size_t i = 0u; i < dim; ++i) {
                auto ep = b.CreateConstInBoundsGEP1_64(llvm_elem_ty, base_ptr, i);
                res = b.CreateInsertValue(res, b.CreateLoad(llvm_elem_ty, ep), static_cast<unsigned>(i));
            }
            return res;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD: {
            auto shared_ptr = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto index = b.CreateZExt(_get_llvm_value(b, func_ctx, inst->operand(1)), b.getInt64Ty());
            auto elem_type = inst->type()->element();
            auto dim = inst->type()->dimension();
            auto llvm_elem_ty = _get_llvm_type(elem_type)->mem_type;
            auto llvm_res_ty = _get_llvm_type(inst->type())->reg_type;
            llvm::Value *res = llvm::PoisonValue::get(llvm_res_ty);
            for (size_t i = 0u; i < dim; ++i) {
                auto idx = b.CreateAdd(index, b.getInt64(i));
                auto ep = b.CreateInBoundsGEP(llvm_elem_ty, shared_ptr, {idx});
                res = b.CreateInsertValue(res, b.CreateLoad(llvm_elem_ty, ep), static_cast<unsigned>(i));
            }
            return res;
        }
        case xir::ResourceReadOp::COOPERATIVE_MUL:
        case xir::ResourceReadOp::COOPERATIVE_MUL_ADD:
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL:
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD: {
            auto bindless = op == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL ||
                            op == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD;
            auto mul_add = op == xir::ResourceReadOp::COOPERATIVE_MUL_ADD ||
                           op == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD;
            auto input_index = bindless ? (mul_add ? 5u : 3u) : (mul_add ? 4u : 2u);
            auto interp_index = input_index + 1u;

            llvm::Value *mat_buf = nullptr;
            llvm::Value *mat_off = nullptr;
            llvm::Value *bias_buf = nullptr;
            llvm::Value *bias_off = nullptr;
            if (bindless) {
                auto bdls = _get_llvm_value(b, func_ctx, inst->operand(0));
                auto mat_slot = _get_bindless_array_slot_pointer(b, bdls, _get_llvm_value(b, func_ctx, inst->operand(1)));
                mat_buf = b.CreateLoad(_get_llvm_buffer_type(), mat_slot);
                mat_off = _get_llvm_value(b, func_ctx, inst->operand(2));
                if (mul_add) {
                    auto bias_slot = _get_bindless_array_slot_pointer(b, bdls, _get_llvm_value(b, func_ctx, inst->operand(3)));
                    bias_buf = b.CreateLoad(_get_llvm_buffer_type(), bias_slot);
                    bias_off = _get_llvm_value(b, func_ctx, inst->operand(4));
                }
            } else {
                mat_buf = _get_llvm_value(b, func_ctx, inst->operand(0));
                mat_off = _get_llvm_value(b, func_ctx, inst->operand(1));
                if (mul_add) {
                    bias_buf = _get_llvm_value(b, func_ctx, inst->operand(2));
                    bias_off = _get_llvm_value(b, func_ctx, inst->operand(3));
                }
            }

            auto input_val = _get_llvm_value(b, func_ctx, inst->operand(input_index));
            auto in_type = inst->operand(input_index)->type();
            auto out_type = inst->type();
            auto K = in_type->dimension();
            auto M = out_type->dimension();
            auto in_elem = in_type->element();
            auto out_elem = out_type->element();
            auto mat_interp = decode_coop_interp(inst->operand(interp_index));
            auto bias_interp = mul_add ? decode_coop_interp(inst->operand(interp_index + 1u)) : mat_interp;

            auto mat_elem_size = coop_ref_vec_type_size(mat_interp);
            auto mat_ptr = _get_buffer_element_pointer(b, mat_buf, mat_off, 1, M * K * mat_elem_size);
            llvm::Value *bias_ptr = nullptr;
            if (mul_add) {
                auto bias_elem_size = coop_ref_vec_type_size(bias_interp);
                bias_ptr = _get_buffer_element_pointer(b, bias_buf, bias_off, 1, M * bias_elem_size);
            }

            // Hardware Tensor Core path (sm_80+, FP16 weights & input, M % 8 == 0, K % 16 == 0):
            // Warp-cooperative 32xK * (MxK)^T -> 32xM using mma.sync.aligned.m16n8k16.row.col!
            const bool can_tensor_core =
                _config.cuda_arch >= 80u &&
                mat_interp == CoopRefVecType::FLOAT16 &&
                in_elem->is_float16() &&
                (out_elem->is_float16() || out_elem->is_float32()) &&
                (!mul_add || bias_interp == CoopRefVecType::FLOAT16 || bias_interp == CoopRefVecType::FLOAT32) &&
                M >= 8u && (M % 8u == 0u) &&
                K >= 16u && (K % 16u == 0u);

            if (can_tensor_core) {
                auto i32_ty = b.getInt32Ty();
                auto f32_ty = b.getFloatTy();
                auto f16_ty = b.getHalfTy();
                const bool out_is_f32 = out_elem->is_float32();

                llvm::SmallVector<llvm::Value *> in_pairs(K / 2u);
                for (size_t k2 = 0u; k2 < K / 2u; ++k2) {
                    auto h0 = b.CreateExtractValue(input_val, static_cast<unsigned>(k2 * 2u + 0u));
                    auto h1 = b.CreateExtractValue(input_val, static_cast<unsigned>(k2 * 2u + 1u));
                    in_pairs[k2] = pack_half2_i32(b, h0, h1);
                }

                llvm::SmallVector<llvm::Value *> out_pairs(out_is_f32 ? 0u : (M / 2u), b.getInt32(0));
                llvm::SmallVector<llvm::Value *> out_f32(out_is_f32 ? M : 0u, llvm::ConstantFP::get(f32_ty, 0.0));

                auto lane = emit_ptx_lane_id(b);
                auto group = b.CreateLShr(lane, b.getInt32(2));        // 0..7
                auto tid = b.CreateAnd(lane, b.getInt32(3));           // 0..3
                auto my_half = b.CreateLShr(lane, b.getInt32(4));      // 0..1
                auto my_in_half = b.CreateAnd(lane, b.getInt32(15));   // 0..15
                auto my_group = b.CreateAnd(my_in_half, b.getInt32(7));// 0..7
                auto is_upper = b.CreateICmpUGE(my_in_half, b.getInt32(8));
                auto tid2 = b.CreateShl(tid, b.getInt32(1));           // 0, 2, 4, 6
                auto group64 = b.CreateZExt(group, b.getInt64Ty());
                auto tid2_64 = b.CreateZExt(tid2, b.getInt64Ty());
                auto my_group4 = b.CreateShl(my_group, b.getInt32(2));

                const size_t n_tiles = M / 8u;
                const size_t k_tiles = K / 16u;

                auto cur_fn = b.GetInsertBlock()->getParent();
                auto attach_no_unroll = [&](llvm::BranchInst *br) {
                    auto *str = llvm::MDString::get(_llvm_context, "llvm.loop.unroll.disable");
                    auto *opt_node = llvm::MDNode::get(_llvm_context, {str});
                    auto temp = llvm::MDNode::getTemporary(_llvm_context, {});
                    auto *loop_id = llvm::MDNode::getDistinct(_llvm_context, {temp.get(), opt_node});
                    loop_id->replaceOperandWith(0, loop_id);
                    br->setMetadata(llvm::LLVMContext::MD_loop, loop_id);
                };
                llvm::IRBuilder<> entry_b(&cur_fn->getEntryBlock(), cur_fn->getEntryBlock().getFirstInsertionPt());
                auto in_arr_ty = llvm::ArrayType::get(i32_ty, K / 2u);
                auto in_alloca = entry_b.CreateAlloca(in_arr_ty, nullptr, "coop.mul.in");
                for (size_t k2 = 0u; k2 < K / 2u; ++k2) {
                    auto ep = b.CreateConstInBoundsGEP2_32(in_arr_ty, in_alloca, 0u, static_cast<unsigned>(k2));
                    b.CreateStore(in_pairs[k2], ep);
                }

                auto a_arr_ty = llvm::ArrayType::get(i32_ty, 2u * k_tiles * 4u);
                auto a_alloca = entry_b.CreateAlloca(a_arr_ty, nullptr, "coop.mul.a");
                llvm::Type *out_elem_slot_ty = out_is_f32 ? static_cast<llvm::Type *>(f32_ty) : static_cast<llvm::Type *>(i32_ty);
                const size_t out_slots = out_is_f32 ? M : (M / 2u);
                auto out_arr_ty = llvm::ArrayType::get(out_elem_slot_ty, out_slots);
                auto out_alloca = entry_b.CreateAlloca(out_arr_ty, nullptr, "coop.mul.out");

                // Pre-gather A fragments into a_alloca via compact loop over (hw, kt)
                auto gather_pre = b.GetInsertBlock();
                auto gather_hdr = llvm::BasicBlock::Create(_llvm_context, "coop.mul.gather", cur_fn);
                auto gather_done = llvm::BasicBlock::Create(_llvm_context, "coop.mul.gather.done", cur_fn);
                b.CreateBr(gather_hdr);
                b.SetInsertPoint(gather_hdr);
                auto g_idx = b.CreatePHI(i32_ty, 2u);
                g_idx->addIncoming(b.getInt32(0), gather_pre);
                auto g_hw = b.CreateUDiv(g_idx, b.getInt32(static_cast<uint32_t>(k_tiles)));
                auto g_kt = b.CreateURem(g_idx, b.getInt32(static_cast<uint32_t>(k_tiles)));
                auto g_src0 = b.CreateAdd(group, b.CreateShl(g_hw, b.getInt32(4)));
                auto g_src1 = b.CreateAdd(g_src0, b.getInt32(8));
                auto g_kbase = b.CreateShl(g_kt, b.getInt32(3));
                llvm::Value *ga0 = b.getInt32(0), *ga1 = b.getInt32(0);
                llvm::Value *ga2 = b.getInt32(0), *ga3 = b.getInt32(0);
                for (uint32_t kp = 0u; kp < 4u; ++kp) {
                    auto cmp = b.CreateICmpEQ(tid, b.getInt32(kp));
                    auto idx_lo = b.CreateAdd(g_kbase, b.getInt32(kp));
                    auto idx_hi = b.CreateAdd(g_kbase, b.getInt32(4u + kp));
                    auto v_lo = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(in_arr_ty, in_alloca, {b.getInt32(0), idx_lo}));
                    auto v_hi = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(in_arr_ty, in_alloca, {b.getInt32(0), idx_hi}));
                    ga0 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, v_lo, g_src0), ga0);
                    ga1 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, v_lo, g_src1), ga1);
                    ga2 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, v_hi, g_src0), ga2);
                    ga3 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, v_hi, g_src1), ga3);
                }
                auto a_slot_base = b.CreateShl(g_idx, b.getInt32(2));
                b.CreateStore(ga0, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), a_slot_base}));
                b.CreateStore(ga1, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_slot_base, b.getInt32(1))}));
                b.CreateStore(ga2, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_slot_base, b.getInt32(2))}));
                b.CreateStore(ga3, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_slot_base, b.getInt32(3))}));
                auto g_next = b.CreateAdd(g_idx, b.getInt32(1));
                g_idx->addIncoming(g_next, b.GetInsertBlock());
                attach_no_unroll(b.CreateCondBr(b.CreateICmpULT(g_next, b.getInt32(static_cast<uint32_t>(2u * k_tiles))), gather_hdr, gather_done));
                b.SetInsertPoint(gather_done);

                // Looped Tensor Core GEMM over hw (0..1), nt (0..n_tiles-1), kt (0..k_tiles-1):
                // Emits ONLY ONE mma.sync.aligned.m16n8k16 instruction per layer -> tiny PTX & instant compile!
                for (uint32_t hw = 0u; hw < 2u; ++hw) {
                    auto is_my_half = b.CreateICmpEQ(my_half, b.getInt32(hw));
                    auto nt_pre = b.GetInsertBlock();
                    auto nt_hdr = llvm::BasicBlock::Create(_llvm_context, "coop.mul.nt", cur_fn);
                    auto kt_hdr = llvm::BasicBlock::Create(_llvm_context, "coop.mul.kt", cur_fn);
                    auto nt_latch = llvm::BasicBlock::Create(_llvm_context, "coop.mul.nt.latch", cur_fn);
                    auto hw_done = llvm::BasicBlock::Create(_llvm_context, "coop.mul.hw.done", cur_fn);
                    b.CreateBr(nt_hdr);

                    b.SetInsertPoint(nt_hdr);
                    auto nt_phi = b.CreatePHI(i32_ty, 2u);
                    nt_phi->addIncoming(b.getInt32(0), nt_pre);
                    auto n_base64 = b.CreateShl(b.CreateZExt(nt_phi, b.getInt64Ty()), b.getInt64(3));
                    auto row_idx = b.CreateAdd(group64, n_base64);
                    auto row_off = b.CreateMul(row_idx, b.getInt64(K));

                    if (!out_is_f32) {
                        llvm::Value *c0_init = b.getInt32(0), *c1_init = b.getInt32(0);
                        if (mul_add) {
                            auto b_idx = b.CreateAdd(tid2_64, n_base64);
                            if (bias_interp == CoopRefVecType::FLOAT16) {
                                c0_init = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(f16_ty, bias_ptr, {b_idx}));
                            } else {
                                auto bh0 = b.CreateFPTrunc(b.CreateLoad(f32_ty, b.CreateInBoundsGEP(f32_ty, bias_ptr, {b_idx})), f16_ty);
                                auto bh1 = b.CreateFPTrunc(b.CreateLoad(f32_ty, b.CreateInBoundsGEP(f32_ty, bias_ptr, {b.CreateAdd(b_idx, b.getInt64(1))})), f16_ty);
                                c0_init = pack_half2_i32(b, bh0, bh1);
                            }
                            c1_init = c0_init;
                        }
                        auto kt_pre = b.GetInsertBlock();
                        b.CreateBr(kt_hdr);
                        b.SetInsertPoint(kt_hdr);
                        auto kt_phi = b.CreatePHI(i32_ty, 2u);
                        auto c0_phi = b.CreatePHI(i32_ty, 2u);
                        auto c1_phi = b.CreatePHI(i32_ty, 2u);
                        kt_phi->addIncoming(b.getInt32(0), kt_pre);
                        c0_phi->addIncoming(c0_init, kt_pre);
                        c1_phi->addIncoming(c1_init, kt_pre);

                        auto k_base64 = b.CreateShl(b.CreateZExt(kt_phi, b.getInt64Ty()), b.getInt64(4));
                        auto k_off0 = b.CreateAdd(row_off, b.CreateAdd(tid2_64, k_base64));
                        auto k_off1 = b.CreateAdd(k_off0, b.getInt64(8));
                        auto b0 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(f16_ty, mat_ptr, {k_off0}));
                        auto b1 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(f16_ty, mat_ptr, {k_off1}));
                        auto a_idx = b.CreateShl(b.CreateAdd(b.getInt32(static_cast<uint32_t>(hw * k_tiles)), kt_phi), b.getInt32(2));
                        auto a0 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), a_idx}));
                        auto a1 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_idx, b.getInt32(1))}));
                        auto a2 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_idx, b.getInt32(2))}));
                        auto a3 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_idx, b.getInt32(3))}));
                        auto [c0_n, c1_n] = emit_mma_m16n8k16_f16(b, a0, a1, a2, a3, b0, b1, c0_phi, c1_phi);
                        auto kt_next = b.CreateAdd(kt_phi, b.getInt32(1));
                        kt_phi->addIncoming(kt_next, b.GetInsertBlock());
                        c0_phi->addIncoming(c0_n, b.GetInsertBlock());
                        c1_phi->addIncoming(c1_n, b.GetInsertBlock());
                        attach_no_unroll(b.CreateCondBr(b.CreateICmpULT(kt_next, b.getInt32(static_cast<uint32_t>(k_tiles))), kt_hdr, nt_latch));

                        b.SetInsertPoint(nt_latch);
                        auto nt4 = b.CreateShl(nt_phi, b.getInt32(2));
                        for (uint32_t kp = 0u; kp < 4u; ++kp) {
                            auto src_d = b.CreateAdd(my_group4, b.getInt32(kp));
                            auto v0 = emit_ptx_shfl_idx_b32(b, c0_n, src_d);
                            auto v1 = emit_ptx_shfl_idx_b32(b, c1_n, src_d);
                            auto v = b.CreateSelect(is_upper, v1, v0);
                            auto out_p = b.CreateInBoundsGEP(out_arr_ty, out_alloca, {b.getInt32(0), b.CreateAdd(nt4, b.getInt32(kp))});
                            if (hw == 0u) {
                                b.CreateStore(v, out_p);
                            } else {
                                auto prev = b.CreateLoad(i32_ty, out_p);
                                b.CreateStore(b.CreateSelect(is_my_half, v, prev), out_p);
                            }
                        }
                    } else {
                        llvm::Value *c0_init = llvm::ConstantFP::get(f32_ty, 0.0);
                        llvm::Value *c1_init = c0_init, *c2_init = c0_init, *c3_init = c0_init;
                        if (mul_add) {
                            auto b_idx = b.CreateAdd(tid2_64, n_base64);
                            if (bias_interp == CoopRefVecType::FLOAT32) {
                                c0_init = b.CreateLoad(f32_ty, b.CreateInBoundsGEP(f32_ty, bias_ptr, {b_idx}));
                                c1_init = b.CreateLoad(f32_ty, b.CreateInBoundsGEP(f32_ty, bias_ptr, {b.CreateAdd(b_idx, b.getInt64(1))}));
                            } else {
                                auto [bh0, bh1] = unpack_i32_half2(b, b.CreateLoad(i32_ty, b.CreateInBoundsGEP(f16_ty, bias_ptr, {b_idx})));
                                c0_init = b.CreateFPExt(bh0, f32_ty);
                                c1_init = b.CreateFPExt(bh1, f32_ty);
                            }
                            c2_init = c0_init; c3_init = c1_init;
                        }
                        auto kt_pre = b.GetInsertBlock();
                        b.CreateBr(kt_hdr);
                        b.SetInsertPoint(kt_hdr);
                        auto kt_phi = b.CreatePHI(i32_ty, 2u);
                        auto c0_phi = b.CreatePHI(f32_ty, 2u);
                        auto c1_phi = b.CreatePHI(f32_ty, 2u);
                        auto c2_phi = b.CreatePHI(f32_ty, 2u);
                        auto c3_phi = b.CreatePHI(f32_ty, 2u);
                        kt_phi->addIncoming(b.getInt32(0), kt_pre);
                        c0_phi->addIncoming(c0_init, kt_pre); c1_phi->addIncoming(c1_init, kt_pre);
                        c2_phi->addIncoming(c2_init, kt_pre); c3_phi->addIncoming(c3_init, kt_pre);

                        auto k_base64 = b.CreateShl(b.CreateZExt(kt_phi, b.getInt64Ty()), b.getInt64(4));
                        auto k_off0 = b.CreateAdd(row_off, b.CreateAdd(tid2_64, k_base64));
                        auto k_off1 = b.CreateAdd(k_off0, b.getInt64(8));
                        auto b0 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(f16_ty, mat_ptr, {k_off0}));
                        auto b1 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(f16_ty, mat_ptr, {k_off1}));
                        auto a_idx = b.CreateShl(b.CreateAdd(b.getInt32(static_cast<uint32_t>(hw * k_tiles)), kt_phi), b.getInt32(2));
                        auto a0 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), a_idx}));
                        auto a1 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_idx, b.getInt32(1))}));
                        auto a2 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_idx, b.getInt32(2))}));
                        auto a3 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(a_arr_ty, a_alloca, {b.getInt32(0), b.CreateAdd(a_idx, b.getInt32(3))}));
                        auto d = emit_mma_m16n8k16_f32(b, a0, a1, a2, a3, b0, b1, c0_phi, c1_phi, c2_phi, c3_phi);
                        auto kt_next = b.CreateAdd(kt_phi, b.getInt32(1));
                        kt_phi->addIncoming(kt_next, b.GetInsertBlock());
                        c0_phi->addIncoming(d[0], b.GetInsertBlock()); c1_phi->addIncoming(d[1], b.GetInsertBlock());
                        c2_phi->addIncoming(d[2], b.GetInsertBlock()); c3_phi->addIncoming(d[3], b.GetInsertBlock());
                        attach_no_unroll(b.CreateCondBr(b.CreateICmpULT(kt_next, b.getInt32(static_cast<uint32_t>(k_tiles))), kt_hdr, nt_latch));

                        b.SetInsertPoint(nt_latch);
                        auto i0 = b.CreateBitCast(d[0], i32_ty), i1 = b.CreateBitCast(d[1], i32_ty);
                        auto i2 = b.CreateBitCast(d[2], i32_ty), i3 = b.CreateBitCast(d[3], i32_ty);
                        auto nt8 = b.CreateShl(nt_phi, b.getInt32(3));
                        for (uint32_t kp = 0u; kp < 4u; ++kp) {
                            auto src_d = b.CreateAdd(my_group4, b.getInt32(kp));
                            auto v0a = b.CreateBitCast(emit_ptx_shfl_idx_b32(b, i0, src_d), f32_ty);
                            auto v0b = b.CreateBitCast(emit_ptx_shfl_idx_b32(b, i1, src_d), f32_ty);
                            auto v1a = b.CreateBitCast(emit_ptx_shfl_idx_b32(b, i2, src_d), f32_ty);
                            auto v1b = b.CreateBitCast(emit_ptx_shfl_idx_b32(b, i3, src_d), f32_ty);
                            auto va = b.CreateSelect(is_upper, v1a, v0a);
                            auto vb = b.CreateSelect(is_upper, v1b, v0b);
                            auto pA = b.CreateInBoundsGEP(out_arr_ty, out_alloca, {b.getInt32(0), b.CreateAdd(nt8, b.getInt32(kp * 2u + 0u))});
                            auto pB = b.CreateInBoundsGEP(out_arr_ty, out_alloca, {b.getInt32(0), b.CreateAdd(nt8, b.getInt32(kp * 2u + 1u))});
                            if (hw == 0u) {
                                b.CreateStore(va, pA); b.CreateStore(vb, pB);
                            } else {
                                b.CreateStore(b.CreateSelect(is_my_half, va, b.CreateLoad(f32_ty, pA)), pA);
                                b.CreateStore(b.CreateSelect(is_my_half, vb, b.CreateLoad(f32_ty, pB)), pB);
                            }
                        }
                    }

                    auto nt_next = b.CreateAdd(nt_phi, b.getInt32(1));
                    nt_phi->addIncoming(nt_next, b.GetInsertBlock());
                    attach_no_unroll(b.CreateCondBr(b.CreateICmpULT(nt_next, b.getInt32(static_cast<uint32_t>(n_tiles))), nt_hdr, hw_done));
                    b.SetInsertPoint(hw_done);
                }

                auto llvm_res_ty = _get_llvm_type(out_type)->reg_type;
                llvm::Value *res = llvm::PoisonValue::get(llvm_res_ty);
                if (!out_is_f32) {
                    for (size_t m2 = 0u; m2 < M / 2u; ++m2) {
                        auto p = b.CreateLoad(i32_ty, b.CreateConstInBoundsGEP2_32(out_arr_ty, out_alloca, 0u, static_cast<unsigned>(m2)));
                        auto [h0, h1] = unpack_i32_half2(b, p);
                        res = b.CreateInsertValue(res, h0, static_cast<unsigned>(m2 * 2u + 0u));
                        res = b.CreateInsertValue(res, h1, static_cast<unsigned>(m2 * 2u + 1u));
                    }
                } else {
                    for (size_t m = 0u; m < M; ++m) {
                        auto v = b.CreateLoad(f32_ty, b.CreateConstInBoundsGEP2_32(out_arr_ty, out_alloca, 0u, static_cast<unsigned>(m)));
                        res = b.CreateInsertValue(res, v, static_cast<unsigned>(m));
                    }
                }
                return res;
            }

            // General fallback for non-multiple dimensions or FP32 matrices
            auto f32_ty = b.getFloatTy();
            auto f16_ty = b.getHalfTy();
            auto llvm_out_elem = _get_llvm_type(out_elem)->reg_type;
            auto llvm_res_ty = _get_llvm_type(out_type)->reg_type;
            auto mat_llvm_ty = (mat_interp == CoopRefVecType::FLOAT16) ? static_cast<llvm::Type *>(f16_ty) : static_cast<llvm::Type *>(f32_ty);
            auto bias_llvm_ty = (bias_interp == CoopRefVecType::FLOAT16) ? static_cast<llvm::Type *>(f16_ty) : static_cast<llvm::Type *>(f32_ty);

            llvm::SmallVector<llvm::Value *> in_f32(K);
            for (size_t k = 0u; k < K; ++k) {
                auto v = b.CreateExtractValue(input_val, static_cast<unsigned>(k));
                in_f32[k] = in_elem->is_float32() ? v : b.CreateFPExt(v, f32_ty);
            }
            llvm::Value *res = llvm::PoisonValue::get(llvm_res_ty);
            for (size_t m = 0u; m < M; ++m) {
                llvm::Value *acc = llvm::ConstantFP::get(f32_ty, 0.0);
                if (mul_add) {
                    auto bv = b.CreateLoad(bias_llvm_ty, b.CreateConstInBoundsGEP1_64(bias_llvm_ty, bias_ptr, m));
                    acc = (bias_interp == CoopRefVecType::FLOAT32) ? static_cast<llvm::Value *>(bv) : b.CreateFPExt(bv, f32_ty);
                }
                for (size_t k = 0u; k < K; ++k) {
                    auto mv = b.CreateLoad(mat_llvm_ty, b.CreateConstInBoundsGEP1_64(mat_llvm_ty, mat_ptr, m * K + k));
                    auto mf = (mat_interp == CoopRefVecType::FLOAT32) ? static_cast<llvm::Value *>(mv) : b.CreateFPExt(mv, f32_ty);
                    acc = b.CreateFMA(mf, in_f32[k], acc);
                }
                auto out_v = out_elem->is_float32() ? acc : b.CreateFPTrunc(acc, llvm_out_elem);
                res = b.CreateInsertValue(res, out_v, static_cast<unsigned>(m));
            }
            return res;
        }
        // Future cooperative-vector element-wise operations — TODO: implement
        // in the CUDA LLVM backend.
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_DOT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ABS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SIGN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_FLOOR:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_CEIL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_FRACT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_TRUNC:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ROUND:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_RINT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SQRT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_RSQRT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EXP2:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EXP10:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOG2:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOG10:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SATURATE:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ISINF:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ISNAN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SIN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_COS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_TAN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ASIN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ACOS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SINH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_COSH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ASINH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ACOSH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ATANH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_MIX:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LERP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_POW:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_STEP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SMOOTHSTEP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ADD:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SUB:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_MUL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_DIV:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LESS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LESS_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_GREATER:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_GREATER_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_NOT_EQUAL: break;
    }
    LUISA_NOT_IMPLEMENTED();
}

void CUDACodegenLLVMImpl::_translate_resource_write_inst(IB &b, FunctionContext &func_ctx, const xir::ResourceWriteInst *inst) noexcept {
    switch (auto op = inst->op()) {
        case xir::ResourceWriteOp::BUFFER_WRITE: [[fallthrough]];
        case xir::ResourceWriteOp::BUFFER_VOLATILE_WRITE: {
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(2));
            LUISA_DEBUG_ASSERT(inst->operand(2)->type() == inst->operand(0)->type()->element());
            auto elem_type = inst->operand(2)->type();
            auto llvm_elem_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_index, elem_type->size(), elem_type->size());
            _store_llvm_value(b, llvm_elem_ptr, llvm_value, elem_type);
            // create a fence after volatile write if volatile write is requested
            if (op == xir::ResourceWriteOp::BUFFER_VOLATILE_WRITE) { b.CreateIntrinsic(llvm::Intrinsic::nvvm_membar_gl, {}); }
            return;
        }
        case xir::ResourceWriteOp::BYTE_BUFFER_WRITE: [[fallthrough]];
        case xir::ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE: {
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_byte_offset = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto elem_type = inst->operand(2)->type();
            auto llvm_elem_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_byte_offset, 1, elem_type->size());
            _store_llvm_value(b, llvm_elem_ptr, llvm_value, elem_type);
            // create a fence after volatile write if volatile write is requested
            if (op == xir::ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE) { b.CreateIntrinsic(llvm::Intrinsic::nvvm_membar_gl, {}); }
            return;
        }
        case xir::ResourceWriteOp::TEXTURE2D_WRITE: {
            auto llvm_texture = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_texture_handle = b.CreateExtractValue(llvm_texture, llvm_texture_type_handle_index);
            auto llvm_texture_storage_packed = b.CreateExtractValue(llvm_texture, llvm_texture_type_storage_index);
            // extract pixel storage enum from bits [48:55]
            auto llvm_texture_storage = b.CreateAnd(b.CreateLShr(llvm_texture_storage_packed, b.getInt64(48)), b.getInt64(0xFF));
            LUISA_DEBUG_ASSERT(llvm_value->getType()->isVectorTy());
            auto llvm_func = _get_texture2d_write_function(llvm::cast<llvm::VectorType>(llvm_value->getType()));
            b.CreateCall(llvm_func, {llvm_texture_handle, llvm_texture_storage, llvm_coord, llvm_value});
            return;
        }
        case xir::ResourceWriteOp::TEXTURE3D_WRITE: {
            auto llvm_texture = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_texture_handle = b.CreateExtractValue(llvm_texture, llvm_texture_type_handle_index);
            auto llvm_texture_storage_packed = b.CreateExtractValue(llvm_texture, llvm_texture_type_storage_index);
            // extract pixel storage enum from bits [48:55]
            auto llvm_texture_storage = b.CreateAnd(b.CreateLShr(llvm_texture_storage_packed, b.getInt64(48)), b.getInt64(0xFF));
            LUISA_DEBUG_ASSERT(llvm_value->getType()->isVectorTy());
            auto llvm_func = _get_texture3d_write_function(llvm::cast<llvm::VectorType>(llvm_value->getType()));
            b.CreateCall(llvm_func, {llvm_texture_handle, llvm_texture_storage, llvm_coord, llvm_value});
            return;
        }
        case xir::ResourceWriteOp::BINDLESS_BUFFER_WRITE: [[fallthrough]];
        case xir::ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE: {
            auto llvm_bindless = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_slot_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_slot_ptr = _get_bindless_array_slot_pointer(b, llvm_bindless, llvm_slot_index);
            auto llvm_buffer_type = _get_llvm_buffer_type();
            LUISA_DEBUG_ASSERT(llvm_buffer_type->getStructNumElements() == 2 &&
                               llvm_buffer_type->getStructElementType(llvm_buffer_type_ptr_index) ==
                                   _get_llvm_bindless_array_slot_type()->getStructElementType(llvm_buffer_type_ptr_index) &&
                               llvm_buffer_type->getStructElementType(llvm_buffer_type_size_index) ==
                                   _get_llvm_bindless_array_slot_type()->getStructElementType(llvm_buffer_type_size_index));
            auto llvm_buffer = b.CreateLoad(llvm_buffer_type, llvm_slot_ptr);
            auto llvm_index_or_offset = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto value = inst->operand(3);
            auto elem_type = value->type();
            auto index_stride = (op == xir::ResourceWriteOp::BINDLESS_BUFFER_WRITE) ? elem_type->size() : 1;
            auto llvm_elem_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_index_or_offset, index_stride, elem_type->size());
            auto llvm_value = _get_llvm_value(b, func_ctx, value);
            return _store_llvm_value(b, llvm_elem_ptr, llvm_value, elem_type);
        }
        case xir::ResourceWriteOp::DEVICE_ADDRESS_WRITE: {
            auto llvm_address = b.CreateZExt(_get_llvm_value(b, func_ctx, inst->operand(0)), b.getInt64Ty(), "", true);
            auto llvm_value = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_ptr = b.CreateIntToPtr(llvm_address, b.getPtrTy());
            _store_llvm_value(b, llvm_ptr, llvm_value, inst->operand(1)->type());
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_transform = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_instance_ptr = _get_accel_instance_pointer(b, llvm_accel, llvm_instance_index);
            auto llvm_affine_ptr = b.CreateStructGEP(_get_llvm_accel_instance_type(), llvm_instance_ptr, llvm_accel_instance_type_affine_index);
            _store_accel_affine_matrix(b, llvm_affine_ptr, llvm_transform);
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_instance_type = _get_llvm_accel_instance_type();
            auto llvm_mask_type = llvm_instance_type->getStructElementType(llvm_accel_instance_type_mask_index);
            auto llvm_mask = b.CreateZExtOrTrunc(_get_llvm_value(b, func_ctx, inst->operand(2)), llvm_mask_type);
            auto llvm_instance_ptr = _get_accel_instance_pointer(b, llvm_accel, llvm_instance_index);
            auto llvm_mask_ptr = b.CreateStructGEP(llvm_instance_type, llvm_instance_ptr, llvm_accel_instance_type_mask_index);
            b.CreateStore(llvm_mask, llvm_mask_ptr);
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_is_opaque = _get_llvm_value(b, func_ctx, inst->operand(2));
            _set_accel_instance_opacity(b, llvm_accel, llvm_instance_index, llvm_is_opaque);
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_instance_type = _get_llvm_accel_instance_type();
            auto llvm_user_id_type = llvm_instance_type->getStructElementType(llvm_accel_instance_type_user_id_index);
            auto llvm_user_id = b.CreateZExtOrTrunc(_get_llvm_value(b, func_ctx, inst->operand(2)), llvm_user_id_type);
            auto llvm_instance_ptr = _get_accel_instance_pointer(b, llvm_accel, llvm_instance_index);
            auto llvm_user_id_ptr = b.CreateStructGEP(llvm_instance_type, llvm_instance_ptr, llvm_accel_instance_type_user_id_index);
            b.CreateStore(llvm_user_id, llvm_user_id_ptr);
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_MATRIX: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_key_index = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_transform = _get_llvm_value(b, func_ctx, inst->operand(3));
            struct alignas(16) MatrixTransform {
                float affine[12];
            };
            static_assert(sizeof(MatrixTransform) == 48);
            auto llvm_motion_matrix_ptr = _get_accel_instance_motion_data(b, llvm_accel, llvm_instance_index, llvm_key_index, sizeof(MatrixTransform));
            _store_accel_affine_matrix(b, llvm_motion_matrix_ptr, llvm_transform);
            return;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_MOTION_SRT: {
            auto llvm_accel = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_instance_index = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto llvm_key_index = _get_llvm_value(b, func_ctx, inst->operand(2));
            auto llvm_srt = _get_llvm_value(b, func_ctx, inst->operand(3));
            static_assert(sizeof(OptixSRTData) == 64);
            auto llvm_motion_srt_ptr = _get_accel_instance_motion_data(b, llvm_accel, llvm_instance_index, llvm_key_index, sizeof(OptixSRTData));
            b.CreateAlignmentAssumption(*_data_layout, llvm_motion_srt_ptr, 16);
            auto llvm_srt_pvx = b.CreateExtractValue(llvm_srt, {0, 0});
            auto llvm_srt_pvy = b.CreateExtractValue(llvm_srt, {0, 1});
            auto llvm_srt_pvz = b.CreateExtractValue(llvm_srt, {0, 2});
            auto llvm_srt_qx = b.CreateExtractValue(llvm_srt, {1, 0});
            auto llvm_srt_qy = b.CreateExtractValue(llvm_srt, {1, 1});
            auto llvm_srt_qz = b.CreateExtractValue(llvm_srt, {1, 2});
            auto llvm_srt_qw = b.CreateExtractValue(llvm_srt, {1, 3});
            auto llvm_srt_sx = b.CreateExtractValue(llvm_srt, {2, 0});
            auto llvm_srt_sy = b.CreateExtractValue(llvm_srt, {2, 1});
            auto llvm_srt_sz = b.CreateExtractValue(llvm_srt, {2, 2});
            auto llvm_srt_a = b.CreateExtractValue(llvm_srt, {3, 0});
            auto llvm_srt_b = b.CreateExtractValue(llvm_srt, {3, 1});
            auto llvm_srt_c = b.CreateExtractValue(llvm_srt, {3, 2});
            auto llvm_srt_tx = b.CreateExtractValue(llvm_srt, {4, 0});
            auto llvm_srt_ty = b.CreateExtractValue(llvm_srt, {4, 1});
            auto llvm_srt_tz = b.CreateExtractValue(llvm_srt, {4, 2});
            // store
#define LUISA_MAKE_SRT_FIELD_STORE(field) \
    b.CreateStore(llvm_srt_##field, b.CreateInBoundsPtrAdd(llvm_motion_srt_ptr, b.getInt64(offsetof(OptixSRTData, field))));
            LUISA_MAKE_SRT_FIELD_STORE(pvx)
            LUISA_MAKE_SRT_FIELD_STORE(pvy)
            LUISA_MAKE_SRT_FIELD_STORE(pvz)
            LUISA_MAKE_SRT_FIELD_STORE(qx)
            LUISA_MAKE_SRT_FIELD_STORE(qy)
            LUISA_MAKE_SRT_FIELD_STORE(qz)
            LUISA_MAKE_SRT_FIELD_STORE(qw)
            LUISA_MAKE_SRT_FIELD_STORE(sx)
            LUISA_MAKE_SRT_FIELD_STORE(sy)
            LUISA_MAKE_SRT_FIELD_STORE(sz)
            LUISA_MAKE_SRT_FIELD_STORE(a)
            LUISA_MAKE_SRT_FIELD_STORE(b)
            LUISA_MAKE_SRT_FIELD_STORE(c)
            LUISA_MAKE_SRT_FIELD_STORE(tx)
            LUISA_MAKE_SRT_FIELD_STORE(ty)
            LUISA_MAKE_SRT_FIELD_STORE(tz)
#undef LUISA_MAKE_SRT_FIELD_STORE
            return;
        }
        case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL: break;
        case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT: break;
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_STORE:
        case xir::ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE: {
            auto bindless = op == xir::ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE;
            llvm::Value *llvm_buffer = nullptr;
            llvm::Value *llvm_offset = nullptr;
            const xir::Value *xir_vec = nullptr;
            if (bindless) {
                auto llvm_slot_ptr = _get_bindless_array_slot_pointer(
                    b, _get_llvm_value(b, func_ctx, inst->operand(0)),
                    _get_llvm_value(b, func_ctx, inst->operand(1)));
                llvm_buffer = b.CreateLoad(_get_llvm_buffer_type(), llvm_slot_ptr);
                llvm_offset = _get_llvm_value(b, func_ctx, inst->operand(2));
                xir_vec = inst->operand(3);
            } else {
                llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
                llvm_offset = _get_llvm_value(b, func_ctx, inst->operand(1));
                xir_vec = inst->operand(2);
            }
            auto vec_val = _get_llvm_value(b, func_ctx, xir_vec);
            auto elem_type = xir_vec->type()->element();
            auto dim = xir_vec->type()->dimension();
            auto base_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_offset, 1, elem_type->size() * dim);
            auto llvm_elem_ty = _get_llvm_type(elem_type)->mem_type;
            for (size_t i = 0u; i < dim; ++i) {
                auto ep = b.CreateConstInBoundsGEP1_64(llvm_elem_ty, base_ptr, i);
                b.CreateStore(b.CreateExtractValue(vec_val, static_cast<unsigned>(i)), ep);
            }
            return;
        }
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE: {
            auto shared_ptr = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto index = b.CreateZExt(_get_llvm_value(b, func_ctx, inst->operand(1)), b.getInt64Ty());
            auto xir_vec = inst->operand(2);
            auto vec_val = _get_llvm_value(b, func_ctx, xir_vec);
            auto elem_type = xir_vec->type()->element();
            auto dim = xir_vec->type()->dimension();
            auto llvm_elem_ty = _get_llvm_type(elem_type)->mem_type;
            for (size_t i = 0u; i < dim; ++i) {
                auto idx = b.CreateAdd(index, b.getInt64(i));
                auto ep = b.CreateInBoundsGEP(llvm_elem_ty, shared_ptr, {idx});
                b.CreateStore(b.CreateExtractValue(vec_val, static_cast<unsigned>(i)), ep);
            }
            return;
        }
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE: {
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_offset = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto xir_vec = inst->operand(2);
            auto vec_val = _get_llvm_value(b, func_ctx, xir_vec);
            auto elem_type = xir_vec->type()->element();
            auto dim = xir_vec->type()->dimension();
            auto base_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_offset, 1, elem_type->size() * dim);
            auto f32_ty = b.getFloatTy();
            auto f16_ty = b.getHalfTy();
            auto i32_ty = b.getInt32Ty();
            auto lane = emit_ptx_lane_id(b);
            auto is_lane0 = b.CreateICmpEQ(lane, b.getInt32(0));

            auto cur_fn = b.GetInsertBlock()->getParent();
            llvm::IRBuilder<> entry_b(&cur_fn->getEntryBlock(), cur_fn->getEntryBlock().getFirstInsertionPt());
            auto v_arr_ty = llvm::ArrayType::get(f32_ty, dim);
            auto v_alloca = entry_b.CreateAlloca(v_arr_ty, nullptr, "coop.va.in");
            for (size_t i = 0u; i < dim; ++i) {
                auto v = b.CreateExtractValue(vec_val, static_cast<unsigned>(i));
                llvm::Value *vf = elem_type->is_float32() ? v : b.CreateFPExt(v, f32_ty);
                b.CreateStore(vf, b.CreateConstInBoundsGEP2_32(v_arr_ty, v_alloca, 0u, static_cast<unsigned>(i)));
            }
            auto loop_pre = b.GetInsertBlock();
            auto loop_hdr = llvm::BasicBlock::Create(_llvm_context, "coop_vec_acc_hdr", cur_fn);
            auto then_bb = llvm::BasicBlock::Create(_llvm_context, "coop_vec_acc_lane0", cur_fn);
            auto latch_bb = llvm::BasicBlock::Create(_llvm_context, "coop_vec_acc_latch", cur_fn);
            auto merge_bb = llvm::BasicBlock::Create(_llvm_context, "coop_vec_acc_done", cur_fn);
            b.CreateBr(loop_hdr);
            b.SetInsertPoint(loop_hdr);
            auto i_phi = b.CreatePHI(i32_ty, 2u);
            i_phi->addIncoming(b.getInt32(0), loop_pre);
            llvm::Value *acc = b.CreateLoad(f32_ty, b.CreateInBoundsGEP(v_arr_ty, v_alloca, {b.getInt32(0), i_phi}));
            for (uint32_t mask : {16u, 8u, 4u, 2u, 1u}) {
                auto other_i = emit_ptx_shfl_bfly_b32(b, b.CreateBitCast(acc, i32_ty), mask);
                acc = b.CreateFAdd(acc, b.CreateBitCast(other_i, f32_ty));
            }
            b.CreateCondBr(is_lane0, then_bb, latch_bb);
            b.SetInsertPoint(then_bb);
            auto i64 = b.CreateZExt(i_phi, b.getInt64Ty());
            if (elem_type->is_float32()) {
                auto ep = b.CreateInBoundsGEP(f32_ty, base_ptr, {i64});
                b.CreateAtomicRMW(llvm::AtomicRMWInst::FAdd, ep, acc, llvm::MaybeAlign(4), llvm::AtomicOrdering::Monotonic);
            } else {
                auto ep = b.CreateInBoundsGEP(f16_ty, base_ptr, {i64});
                emit_global_atomic_add_f16(b, ep, b.CreateFPTrunc(acc, f16_ty));
            }
            b.CreateBr(latch_bb);
            b.SetInsertPoint(latch_bb);
            auto i_next = b.CreateAdd(i_phi, b.getInt32(1));
            i_phi->addIncoming(i_next, latch_bb);
            {
                auto *str = llvm::MDString::get(_llvm_context, "llvm.loop.unroll.disable");
                auto *opt_node = llvm::MDNode::get(_llvm_context, {str});
                auto temp = llvm::MDNode::getTemporary(_llvm_context, {});
                auto *loop_id = llvm::MDNode::getDistinct(_llvm_context, {temp.get(), opt_node});
                loop_id->replaceOperandWith(0, loop_id);
                b.CreateCondBr(b.CreateICmpULT(i_next, b.getInt32(static_cast<uint32_t>(dim))), loop_hdr, merge_bb)
                    ->setMetadata(llvm::LLVMContext::MD_loop, loop_id);
            }
            b.SetInsertPoint(merge_bb);
            return;
        }
        case xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE: {
            auto llvm_buffer = _get_llvm_value(b, func_ctx, inst->operand(0));
            auto llvm_offset = _get_llvm_value(b, func_ctx, inst->operand(1));
            auto xir_v1 = inst->operand(2);
            auto xir_v2 = inst->operand(3);
            auto mat_interp = decode_coop_interp(inst->operand(4));
            auto v1_val = _get_llvm_value(b, func_ctx, xir_v1);
            auto v2_val = _get_llvm_value(b, func_ctx, xir_v2);
            auto v1_elem = xir_v1->type()->element();
            auto v2_elem = xir_v2->type()->element();
            auto M = xir_v1->type()->dimension();
            auto K = xir_v2->type()->dimension();
            auto mat_elem_size = coop_ref_vec_type_size(mat_interp);
            auto mat_ptr = _get_buffer_element_pointer(b, llvm_buffer, llvm_offset, 1, M * K * mat_elem_size);

            auto i32_ty = b.getInt32Ty();
            auto f32_ty = b.getFloatTy();
            auto f16_ty = b.getHalfTy();
            auto lane = emit_ptx_lane_id(b);

            auto atomic_add_mat = [&](llvm::Value *elem_idx64, llvm::Value *val_f32) {
                if (mat_interp == CoopRefVecType::FLOAT32) {
                    auto ep = b.CreateInBoundsGEP(f32_ty, mat_ptr, {elem_idx64});
                    b.CreateAtomicRMW(llvm::AtomicRMWInst::FAdd, ep, val_f32, llvm::MaybeAlign(4), llvm::AtomicOrdering::Monotonic);
                } else {
                    auto ep = b.CreateInBoundsGEP(f16_ty, mat_ptr, {elem_idx64});
                    emit_global_atomic_add_f16(b, ep, b.CreateFPTrunc(val_f32, f16_ty));
                }
            };

            // Hardware Tensor Core path (sm_80+, FP16 v1 & v2, M % 16 == 0, K % 8 == 0):
            // Warp outer-product sum_{lane=0..31} v1[lane] * v2[lane]^T via mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32!
            const bool can_tensor_core =
                _config.cuda_arch >= 80u &&
                v1_elem->is_float16() && v2_elem->is_float16() &&
                (mat_interp == CoopRefVecType::FLOAT32 || mat_interp == CoopRefVecType::FLOAT16) &&
                M >= 16u && (M % 16u == 0u) &&
                K >= 8u && (K % 8u == 0u);

            if (can_tensor_core) {
                auto group = b.CreateLShr(lane, b.getInt32(2));         // 0..7
                auto tid = b.CreateAnd(lane, b.getInt32(3));            // 0..3
                auto tid2 = b.CreateShl(tid, b.getInt32(1));            // 0, 2, 4, 6
                auto g_pair = b.CreateLShr(group, b.getInt32(1));       // 0..3
                auto g_odd = b.CreateICmpNE(b.CreateAnd(group, b.getInt32(1)), b.getInt32(0));
                auto group64 = b.CreateZExt(group, b.getInt64Ty());
                auto tid2_64 = b.CreateZExt(tid2, b.getInt64Ty());

                const size_t m_tiles = M / 16u;
                const size_t k_tiles = K / 8u;

                auto cur_fn = b.GetInsertBlock()->getParent();
                auto attach_no_unroll = [&](llvm::BranchInst *br) {
                    auto *str = llvm::MDString::get(_llvm_context, "llvm.loop.unroll.disable");
                    auto *opt_node = llvm::MDNode::get(_llvm_context, {str});
                    auto temp = llvm::MDNode::getTemporary(_llvm_context, {});
                    auto *loop_id = llvm::MDNode::getDistinct(_llvm_context, {temp.get(), opt_node});
                    loop_id->replaceOperandWith(0, loop_id);
                    br->setMetadata(llvm::LLVMContext::MD_loop, loop_id);
                };
                llvm::IRBuilder<> entry_b(&cur_fn->getEntryBlock(), cur_fn->getEntryBlock().getFirstInsertionPt());
                auto v1_arr_ty = llvm::ArrayType::get(i32_ty, m_tiles * 8u);
                auto v1_alloca = entry_b.CreateAlloca(v1_arr_ty, nullptr, "coop.op.v1");
                for (size_t mt = 0u; mt < m_tiles; ++mt) {
                    for (size_t m = 0u; m < 8u; ++m) {
                        auto h_lo = b.CreateExtractValue(v1_val, static_cast<unsigned>(mt * 16u + m));
                        auto h_hi = b.CreateExtractValue(v1_val, static_cast<unsigned>(mt * 16u + m + 8u));
                        b.CreateStore(pack_half2_i32(b, h_lo, h_hi),
                                      b.CreateConstInBoundsGEP2_32(v1_arr_ty, v1_alloca, 0u, static_cast<unsigned>(mt * 8u + m)));
                    }
                }
                auto v2_arr_ty = llvm::ArrayType::get(i32_ty, k_tiles * 4u);
                auto v2_alloca = entry_b.CreateAlloca(v2_arr_ty, nullptr, "coop.op.v2");
                for (size_t kt = 0u; kt < k_tiles; ++kt) {
                    for (size_t kp = 0u; kp < 4u; ++kp) {
                        auto h0 = b.CreateExtractValue(v2_val, static_cast<unsigned>(kt * 8u + kp * 2u + 0u));
                        auto h1 = b.CreateExtractValue(v2_val, static_cast<unsigned>(kt * 8u + kp * 2u + 1u));
                        b.CreateStore(pack_half2_i32(b, h0, h1),
                                      b.CreateConstInBoundsGEP2_32(v2_arr_ty, v2_alloca, 0u, static_cast<unsigned>(kt * 4u + kp)));
                    }
                }

                // Pre-gather B fragments for all k_tiles across both half-warps in a compact loop!
                auto b_arr_ty = llvm::ArrayType::get(i32_ty, k_tiles * 4u);
                auto b_alloca = entry_b.CreateAlloca(b_arr_ty, nullptr, "coop.op.bfrag");
                auto bg_pre = b.GetInsertBlock();
                auto bg_hdr = llvm::BasicBlock::Create(_llvm_context, "coop.op.bgather", cur_fn);
                auto bg_done = llvm::BasicBlock::Create(_llvm_context, "coop.op.bgather.done", cur_fn);
                b.CreateBr(bg_hdr);
                b.SetInsertPoint(bg_hdr);
                auto bg_kt = b.CreatePHI(i32_ty, 2u);
                bg_kt->addIncoming(b.getInt32(0), bg_pre);
                auto bg_kbase = b.CreateShl(bg_kt, b.getInt32(2));
                for (uint32_t hw = 0u; hw < 2u; ++hw) {
                    auto src0 = b.CreateAdd(tid2, b.getInt32(hw * 16u));
                    auto src1 = b.CreateAdd(src0, b.getInt32(1u));
                    auto src2 = b.CreateAdd(src0, b.getInt32(8u));
                    auto src3 = b.CreateAdd(src2, b.getInt32(1u));
                    llvm::Value *q0 = b.getInt32(0), *q1 = b.getInt32(0);
                    llvm::Value *q2 = b.getInt32(0), *q3 = b.getInt32(0);
                    for (uint32_t kp = 0u; kp < 4u; ++kp) {
                        auto cmp = b.CreateICmpEQ(g_pair, b.getInt32(kp));
                        auto vp = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(v2_arr_ty, v2_alloca, {b.getInt32(0), b.CreateAdd(bg_kbase, b.getInt32(kp))}));
                        q0 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, vp, src0), q0);
                        q1 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, vp, src1), q1);
                        q2 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, vp, src2), q2);
                        q3 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, vp, src3), q3);
                    }
                    auto [h0a, h0b] = unpack_i32_half2(b, q0);
                    auto [h1a, h1b] = unpack_i32_half2(b, q1);
                    auto [h2a, h2b] = unpack_i32_half2(b, q2);
                    auto [h3a, h3b] = unpack_i32_half2(b, q3);
                    auto b0 = pack_half2_i32(b, b.CreateSelect(g_odd, h0b, h0a), b.CreateSelect(g_odd, h1b, h1a));
                    auto b1 = pack_half2_i32(b, b.CreateSelect(g_odd, h2b, h2a), b.CreateSelect(g_odd, h3b, h3a));
                    b.CreateStore(b0, b.CreateInBoundsGEP(b_arr_ty, b_alloca, {b.getInt32(0), b.CreateAdd(bg_kbase, b.getInt32(hw * 2u + 0u))}));
                    b.CreateStore(b1, b.CreateInBoundsGEP(b_arr_ty, b_alloca, {b.getInt32(0), b.CreateAdd(bg_kbase, b.getInt32(hw * 2u + 1u))}));
                }
                auto bg_next = b.CreateAdd(bg_kt, b.getInt32(1));
                bg_kt->addIncoming(bg_next, b.GetInsertBlock());
                attach_no_unroll(b.CreateCondBr(b.CreateICmpULT(bg_next, b.getInt32(static_cast<uint32_t>(k_tiles))), bg_hdr, bg_done));
                b.SetInsertPoint(bg_done);

                // 2-level looped Tensor Core outer-product: emits ONLY 2 mma.sync + 4 atomicrmw!
                auto mt_pre = b.GetInsertBlock();
                auto mt_hdr = llvm::BasicBlock::Create(_llvm_context, "coop.op.mt", cur_fn);
                auto kt_hdr = llvm::BasicBlock::Create(_llvm_context, "coop.op.kt", cur_fn);
                auto mt_latch = llvm::BasicBlock::Create(_llvm_context, "coop.op.mt.latch", cur_fn);
                auto op_done = llvm::BasicBlock::Create(_llvm_context, "coop.op.done", cur_fn);
                b.CreateBr(mt_hdr);

                b.SetInsertPoint(mt_hdr);
                auto mt_phi = b.CreatePHI(i32_ty, 2u);
                mt_phi->addIncoming(b.getInt32(0), mt_pre);
                auto mt8 = b.CreateShl(mt_phi, b.getInt32(3));
                std::array<std::array<llvm::Value *, 4>, 2> a_frags{};
                for (uint32_t hw = 0u; hw < 2u; ++hw) {
                    auto src0 = b.CreateAdd(tid2, b.getInt32(hw * 16u));
                    auto src1 = b.CreateAdd(src0, b.getInt32(1u));
                    auto src2 = b.CreateAdd(src0, b.getInt32(8u));
                    auto src3 = b.CreateAdd(src2, b.getInt32(1u));
                    llvm::Value *p0 = b.getInt32(0), *p1 = b.getInt32(0);
                    llvm::Value *p2 = b.getInt32(0), *p3 = b.getInt32(0);
                    for (uint32_t m = 0u; m < 8u; ++m) {
                        auto cmp = b.CreateICmpEQ(group, b.getInt32(m));
                        auto vp = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(v1_arr_ty, v1_alloca, {b.getInt32(0), b.CreateAdd(mt8, b.getInt32(m))}));
                        p0 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, vp, src0), p0);
                        p1 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, vp, src1), p1);
                        p2 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, vp, src2), p2);
                        p3 = b.CreateSelect(cmp, emit_ptx_shfl_idx_b32(b, vp, src3), p3);
                    }
                    auto [l0, u0] = unpack_i32_half2(b, p0);
                    auto [l1, u1] = unpack_i32_half2(b, p1);
                    auto [l2, u2] = unpack_i32_half2(b, p2);
                    auto [l3, u3] = unpack_i32_half2(b, p3);
                    a_frags[hw] = {pack_half2_i32(b, l0, l1), pack_half2_i32(b, u0, u1),
                                   pack_half2_i32(b, l2, l3), pack_half2_i32(b, u2, u3)};
                }
                auto m_base64 = b.CreateShl(b.CreateZExt(mt_phi, b.getInt64Ty()), b.getInt64(4));
                auto row0_off = b.CreateMul(b.CreateAdd(group64, m_base64), b.getInt64(K));
                auto row1_off = b.CreateAdd(row0_off, b.getInt64(8u * K));
                auto kt_pre = b.GetInsertBlock();
                b.CreateBr(kt_hdr);

                b.SetInsertPoint(kt_hdr);
                auto kt_phi = b.CreatePHI(i32_ty, 2u);
                kt_phi->addIncoming(b.getInt32(0), kt_pre);
                auto kt4 = b.CreateShl(kt_phi, b.getInt32(2));
                llvm::Value *c0 = llvm::ConstantFP::get(f32_ty, 0.0);
                llvm::Value *c1 = c0, *c2 = c0, *c3 = c0;
                for (uint32_t hw = 0u; hw < 2u; ++hw) {
                    auto &af = a_frags[hw];
                    auto b0 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(b_arr_ty, b_alloca, {b.getInt32(0), b.CreateAdd(kt4, b.getInt32(hw * 2u + 0u))}));
                    auto b1 = b.CreateLoad(i32_ty, b.CreateInBoundsGEP(b_arr_ty, b_alloca, {b.getInt32(0), b.CreateAdd(kt4, b.getInt32(hw * 2u + 1u))}));
                    auto d = emit_mma_m16n8k16_f32(b, af[0], af[1], af[2], af[3], b0, b1, c0, c1, c2, c3);
                    c0 = d[0]; c1 = d[1]; c2 = d[2]; c3 = d[3];
                }
                auto k_base64 = b.CreateShl(b.CreateZExt(kt_phi, b.getInt64Ty()), b.getInt64(3));
                auto col0 = b.CreateAdd(tid2_64, k_base64);
                auto col1 = b.CreateAdd(col0, b.getInt64(1));
                atomic_add_mat(b.CreateAdd(row0_off, col0), c0);
                atomic_add_mat(b.CreateAdd(row0_off, col1), c1);
                atomic_add_mat(b.CreateAdd(row1_off, col0), c2);
                atomic_add_mat(b.CreateAdd(row1_off, col1), c3);
                auto kt_next = b.CreateAdd(kt_phi, b.getInt32(1));
                kt_phi->addIncoming(kt_next, b.GetInsertBlock());
                attach_no_unroll(b.CreateCondBr(b.CreateICmpULT(kt_next, b.getInt32(static_cast<uint32_t>(k_tiles))), kt_hdr, mt_latch));

                b.SetInsertPoint(mt_latch);
                auto mt_next = b.CreateAdd(mt_phi, b.getInt32(1));
                mt_phi->addIncoming(mt_next, b.GetInsertBlock());
                attach_no_unroll(b.CreateCondBr(b.CreateICmpULT(mt_next, b.getInt32(static_cast<uint32_t>(m_tiles))), mt_hdr, op_done));
                b.SetInsertPoint(op_done);
                return;
            }

            // General warp-reduced fallback for non-multiple dimensions or FP32 vectors
            llvm::SmallVector<llvm::Value *> v1_f(M);
            llvm::SmallVector<llvm::Value *> v2_f(K);
            for (size_t m = 0u; m < M; ++m) {
                auto v = b.CreateExtractValue(v1_val, static_cast<unsigned>(m));
                v1_f[m] = v1_elem->is_float32() ? v : b.CreateFPExt(v, f32_ty);
            }
            for (size_t k = 0u; k < K; ++k) {
                auto v = b.CreateExtractValue(v2_val, static_cast<unsigned>(k));
                v2_f[k] = v2_elem->is_float32() ? v : b.CreateFPExt(v, f32_ty);
            }
            auto is_lane0 = b.CreateICmpEQ(lane, b.getInt32(0));
            llvm::SmallVector<llvm::Value *> sums(M * K);
            for (size_t m = 0u; m < M; ++m) {
                for (size_t k = 0u; k < K; ++k) {
                    llvm::Value *acc = b.CreateFMul(v1_f[m], v2_f[k]);
                    for (uint32_t mask : {16u, 8u, 4u, 2u, 1u}) {
                        auto other_i = emit_ptx_shfl_bfly_b32(b, b.CreateBitCast(acc, i32_ty), mask);
                        acc = b.CreateFAdd(acc, b.CreateBitCast(other_i, f32_ty));
                    }
                    sums[m * K + k] = acc;
                }
            }
            auto cur_fn = b.GetInsertBlock()->getParent();
            auto then_bb = llvm::BasicBlock::Create(_llvm_context, "coop_op_lane0", cur_fn);
            auto merge_bb = llvm::BasicBlock::Create(_llvm_context, "coop_op_done", cur_fn);
            b.CreateCondBr(is_lane0, then_bb, merge_bb);
            b.SetInsertPoint(then_bb);
            for (size_t m = 0u; m < M; ++m) {
                for (size_t k = 0u; k < K; ++k) {
                    atomic_add_mat(b.getInt64(m * K + k), sums[m * K + k]);
                }
            }
            b.CreateBr(merge_bb);
            b.SetInsertPoint(merge_bb);
            return;
        }
    }
    LUISA_NOT_IMPLEMENTED();
}

llvm::Value *CUDACodegenLLVMImpl::_get_buffer_element_pointer(IB &b, llvm::Value *buffer, llvm::Value *index, size_t index_stride, size_t element_size) noexcept {
    auto buffer_data_ptr = b.CreateExtractValue(buffer, llvm_buffer_type_ptr_index);
    auto buffer_size_bytes = b.CreateExtractValue(buffer, llvm_buffer_type_size_index);
    auto size_type = buffer_size_bytes->getType();
    LUISA_DEBUG_ASSERT(size_type->isIntegerTy(64));
    index = b.CreateZExt(index, size_type, "", true);
    auto offset_bytes = index_stride == 1 ? index : b.CreateMul(index, b.getInt64(index_stride), "", true, true);
    // check oob if debug mode
    if (_config.enable_debug_info) {
        auto element_end = b.CreateAdd(offset_bytes, b.getInt64(element_size), "", true, true);
        auto inbounds = b.CreateICmpULE(element_end, buffer_size_bytes);
        _create_assertion_with_message(b, inbounds, "Buffer access out of bounds");
    }
    // get element pointer
    return b.CreateInBoundsGEP(b.getInt8Ty(), buffer_data_ptr, offset_bytes);
}

llvm::Value *CUDACodegenLLVMImpl::_get_bindless_array_slot_pointer(IB &b, llvm::Value *bindless_array, llvm::Value *slot_index) noexcept {
    auto slots = b.CreateExtractValue(bindless_array, llvm_bindless_array_type_slots_index);
    auto slot_count = b.CreateExtractValue(bindless_array, llvm_bindless_array_type_size_index);
    slot_index = b.CreateZExt(slot_index, slot_count->getType(), "", true);
    auto slot_index_in_bounds = b.CreateICmpULT(slot_index, slot_count);
    _create_assertion_with_message(b, slot_index_in_bounds, "Bindless array slot index out of bounds.");
    auto slot_type = _get_llvm_bindless_array_slot_type();
    return b.CreateInBoundsGEP(slot_type, slots, slot_index);
}

llvm::Value *CUDACodegenLLVMImpl::_get_bindless_array_texture_handle(IB &b, llvm::Value *bindless_array, llvm::Value *slot_index, int dim) noexcept {
    auto slot_ptr = _get_bindless_array_slot_pointer(b, bindless_array, slot_index);
    auto slot_type = _get_llvm_bindless_array_slot_type();
    auto i = dim == 2 ? llvm_bindless_array_slot_type_texture2d_handle_index :
                        llvm_bindless_array_slot_type_texture3d_handle_index;
    auto handle_ptr = b.CreateStructGEP(slot_type, slot_ptr, i);
    return b.CreateLoad(slot_type->getStructElementType(i), handle_ptr);
}

llvm::Value *CUDACodegenLLVMImpl::_get_bindless_array_texture_handle_with_sampler(
    IB &b, llvm::Value *bindless_array, llvm::Value *slot_index,
    llvm::Value *filter, llvm::Value *address, int dim) noexcept {
    auto slots = b.CreateExtractValue(bindless_array, llvm_bindless_array_type_slots_index);
    auto slot_count = b.CreateExtractValue(bindless_array, llvm_bindless_array_type_size_index);
    slot_index = b.CreateZExt(slot_index, slot_count->getType(), "", true);
    auto slot_index_in_bounds = b.CreateICmpULT(slot_index, slot_count);
    _create_assertion_with_message(b, slot_index_in_bounds, "Bindless array slot index out of bounds.");
    auto slot_type = _get_llvm_bindless_array_slot_type();
    auto llvm_i64_type = b.getInt64Ty();
    auto tables_base = b.CreateInBoundsGEP(slot_type, slots, slot_count);
    if (dim == 3) {
        tables_base = b.CreateInBoundsGEP(llvm_i64_type, tables_base, slot_count);
    }
    auto table_ptr_addr = b.CreateLoad(
        llvm_i64_type, b.CreateInBoundsGEP(llvm_i64_type, tables_base, slot_index));
    auto global_ptr_type = llvm::PointerType::get(_llvm_context, nvptx_address_space_global);
    auto table_ptr = b.CreateIntToPtr(table_ptr_addr, global_ptr_type);
    auto f = b.CreateAnd(b.CreateZExtOrTrunc(filter, llvm_i64_type), b.getInt64(3));
    auto a = b.CreateAnd(b.CreateZExtOrTrunc(address, llvm_i64_type), b.getInt64(3));
    auto sampler_code = b.CreateOr(b.CreateShl(f, b.getInt64(2)), a);
    return b.CreateLoad(llvm_i64_type, b.CreateInBoundsGEP(llvm_i64_type, table_ptr, sampler_code));
}

llvm::Value *CUDACodegenLLVMImpl::_translate_bindless_texture_sample(
    IB &b, const FunctionContext &func_ctx, const xir::ResourceQueryInst *inst,
    int dim, bool with_sampler) noexcept {
    auto op = inst->op();
    auto llvm_bindless_array = _get_llvm_value(b, func_ctx, inst->operand(0));
    auto llvm_index = _get_llvm_value(b, func_ctx, inst->operand(1));
    llvm::Value *llvm_handle = nullptr;
    if (with_sampler) {
        auto arg_count = inst->operand_count();
        auto llvm_filter = _get_llvm_value(b, func_ctx, inst->operand(arg_count - 2u));
        auto llvm_address = _get_llvm_value(b, func_ctx, inst->operand(arg_count - 1u));
        llvm_handle = _get_bindless_array_texture_handle_with_sampler(
            b, llvm_bindless_array, llvm_index, llvm_filter, llvm_address, dim);
    } else {
        llvm_handle = _get_bindless_array_texture_handle(b, llvm_bindless_array, llvm_index, dim);
    }
    auto llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(2));
    auto llvm_coord_x = b.CreateExtractElement(llvm_coord, b.getInt64(0));
    auto llvm_coord_y = b.CreateExtractElement(llvm_coord, b.getInt64(1));
    auto is_default = op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE ||
                      op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE ||
                      op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER ||
                      op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER;
    auto is_level = op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL ||
                    op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL ||
                    op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER ||
                    op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER;
    auto is_grad_level = op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER ||
                         op == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER;
    if (is_grad_level) {
        LUISA_WARNING_WITH_LOCATION("Level parameter in BINDLESS_TEXTURE*D_SAMPLE_GRAD_LEVEL is ignored in CUDA backend.");
    }
    llvm::Value *llvm_result = nullptr;
    if (dim == 2) {
        if (is_default) {
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_2d_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y});
        } else if (is_level) {
            auto llvm_level = _get_llvm_value(b, func_ctx, inst->operand(3));
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_2d_level_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y, llvm_level});
        } else {
            auto llvm_ddx = _get_llvm_value(b, func_ctx, inst->operand(3));
            auto llvm_ddy = _get_llvm_value(b, func_ctx, inst->operand(4));
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_2d_grad_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y,
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(0)),
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(1)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(0)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(1))});
        }
    } else {
        auto llvm_coord_z = b.CreateExtractElement(llvm_coord, b.getInt64(2));
        if (is_default) {
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_3d_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y, llvm_coord_z});
        } else if (is_level) {
            auto llvm_level = _get_llvm_value(b, func_ctx, inst->operand(3));
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_3d_level_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y, llvm_coord_z, llvm_level});
        } else {
            auto llvm_ddx = _get_llvm_value(b, func_ctx, inst->operand(3));
            auto llvm_ddy = _get_llvm_value(b, func_ctx, inst->operand(4));
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_3d_grad_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y, llvm_coord_z,
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(0)),
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(1)),
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(2)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(0)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(1)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(2))});
        }
    }
    auto llvm_value = _create_llvm_vector(b, {b.CreateExtractValue(llvm_result, 0),
                                              b.CreateExtractValue(llvm_result, 1),
                                              b.CreateExtractValue(llvm_result, 2),
                                              b.CreateExtractValue(llvm_result, 3)});
    return _safe_fp_cast(b, llvm_value, _get_llvm_type(inst->type())->reg_type);
}

llvm::Value *CUDACodegenLLVMImpl::_translate_texture_sample(
    IB &b, FunctionContext &func_ctx, const xir::ResourceQueryInst *inst, int dim) noexcept {
    const auto op = inst->op();
    const auto arg_count = inst->operand_count();
    auto *llvm_texture = _get_llvm_value(b, func_ctx, inst->operand(0));
    auto *llvm_coord = _get_llvm_value(b, func_ctx, inst->operand(1));
    auto *llvm_filter = _get_llvm_value(b, func_ctx, inst->operand(arg_count - 2u));
    auto *llvm_address = _get_llvm_value(b, func_ctx, inst->operand(arg_count - 1u));

    auto *llvm_i64_type = b.getInt64Ty();
    auto *llvm_sampler_table = b.CreateExtractValue(llvm_texture, llvm_texture_type_sampler_table_index);
    auto *llvm_single_tex = b.CreateExtractValue(llvm_texture, llvm_texture_type_single_tex_index);
    auto *llvm_func = b.GetInsertBlock()->getParent();
    auto *bb_entry = b.GetInsertBlock();
    auto *bb_table = llvm::BasicBlock::Create(_llvm_context, "tex.table", llvm_func);
    auto *bb_merge = llvm::BasicBlock::Create(_llvm_context, "tex.merge", llvm_func);
    b.CreateCondBr(b.CreateICmpNE(llvm_sampler_table, b.getInt64(0)), bb_table, bb_merge);

    b.SetInsertPoint(bb_table);
    auto *global_ptr_type = llvm::PointerType::get(_llvm_context, nvptx_address_space_global);
    auto *table_ptr = b.CreateIntToPtr(llvm_sampler_table, global_ptr_type);
    auto *f = b.CreateAnd(b.CreateZExtOrTrunc(llvm_filter, llvm_i64_type), b.getInt64(3));
    auto *a = b.CreateAnd(b.CreateZExtOrTrunc(llvm_address, llvm_i64_type), b.getInt64(3));
    auto *sampler_code = b.CreateOr(b.CreateShl(f, b.getInt64(2)), a);
    auto *loaded_handle = b.CreateLoad(llvm_i64_type, b.CreateInBoundsGEP(llvm_i64_type, table_ptr, sampler_code));
    b.CreateBr(bb_merge);

    b.SetInsertPoint(bb_merge);
    auto *handle_phi = b.CreatePHI(llvm_i64_type, 2);
    handle_phi->addIncoming(loaded_handle, bb_table);
    handle_phi->addIncoming(llvm_single_tex, bb_entry);
    llvm::Value *llvm_handle = handle_phi;

    auto *llvm_storage = b.CreateExtractValue(llvm_texture, llvm_texture_type_storage_index);
    auto *llvm_base_level_i32 = b.CreateTrunc(
        b.CreateAnd(b.CreateLShr(llvm_storage, b.getInt64(56)), b.getInt64(0xFF)), b.getInt32Ty());
    auto *llvm_base_level_f32 = b.CreateUIToFP(llvm_base_level_i32, b.getFloatTy());

    auto *llvm_coord_x = b.CreateExtractElement(llvm_coord, b.getInt64(0));
    auto *llvm_coord_y = b.CreateExtractElement(llvm_coord, b.getInt64(1));
    const bool is_default = op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE ||
                            op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE;
    const bool is_level = op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL ||
                          op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL;
    const bool is_grad_level = op == xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL ||
                               op == xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL;
    if (is_grad_level) {
        LUISA_WARNING_WITH_LOCATION("Level parameter in TEXTURE*D_SAMPLE_GRAD_LEVEL is ignored in CUDA backend.");
    }

    auto emit_default_with_base = [&](llvm::SmallVector<llvm::Value *, 4> coords) noexcept -> llvm::Value * {
        auto *bb_cur = b.GetInsertBlock();
        auto *bb_lod0 = llvm::BasicBlock::Create(_llvm_context, "tex.lod0", llvm_func);
        auto *bb_lodn = llvm::BasicBlock::Create(_llvm_context, "tex.lodn", llvm_func);
        auto *bb_done = llvm::BasicBlock::Create(_llvm_context, "tex.done", llvm_func);
        b.CreateCondBr(b.CreateICmpEQ(llvm_base_level_i32, b.getInt32(0)), bb_lod0, bb_lodn);

        b.SetInsertPoint(bb_lod0);
        llvm::SmallVector<llvm::Value *, 5> args0;
        args0.emplace_back(llvm_handle);
        args0.append(coords.begin(), coords.end());
        auto *res0 = b.CreateIntrinsic(
            dim == 2 ? llvm::Intrinsic::nvvm_tex_unified_2d_v4f32_f32 :
                       llvm::Intrinsic::nvvm_tex_unified_3d_v4f32_f32,
            args0);
        b.CreateBr(bb_done);

        b.SetInsertPoint(bb_lodn);
        llvm::SmallVector<llvm::Value *, 6> argsn;
        argsn.emplace_back(llvm_handle);
        argsn.append(coords.begin(), coords.end());
        argsn.emplace_back(llvm_base_level_f32);
        auto *resn = b.CreateIntrinsic(
            dim == 2 ? llvm::Intrinsic::nvvm_tex_unified_2d_level_v4f32_f32 :
                       llvm::Intrinsic::nvvm_tex_unified_3d_level_v4f32_f32,
            argsn);
        b.CreateBr(bb_done);

        b.SetInsertPoint(bb_done);
        auto *phi = b.CreatePHI(res0->getType(), 2);
        phi->addIncoming(res0, bb_lod0);
        phi->addIncoming(resn, bb_lodn);
        static_cast<void>(bb_cur);
        return phi;
    };

    llvm::Value *llvm_result = nullptr;
    if (dim == 2) {
        if (is_default) {
            llvm_result = emit_default_with_base({llvm_coord_x, llvm_coord_y});
        } else if (is_level) {
            auto *llvm_level = b.CreateFAdd(_get_llvm_value(b, func_ctx, inst->operand(2)), llvm_base_level_f32);
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_2d_level_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y, llvm_level});
        } else {
            auto *llvm_scale = b.CreateBitCast(
                b.CreateShl(b.CreateAdd(llvm_base_level_i32, b.getInt32(127)), b.getInt32(23)), b.getFloatTy());
            auto *llvm_scale_vec = b.CreateVectorSplat(2, llvm_scale);
            auto *llvm_ddx = b.CreateFMul(_get_llvm_value(b, func_ctx, inst->operand(2)), llvm_scale_vec);
            auto *llvm_ddy = b.CreateFMul(_get_llvm_value(b, func_ctx, inst->operand(3)), llvm_scale_vec);
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_2d_grad_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y,
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(0)),
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(1)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(0)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(1))});
        }
    } else {
        auto *llvm_coord_z = b.CreateExtractElement(llvm_coord, b.getInt64(2));
        if (is_default) {
            llvm_result = emit_default_with_base({llvm_coord_x, llvm_coord_y, llvm_coord_z});
        } else if (is_level) {
            auto *llvm_level = b.CreateFAdd(_get_llvm_value(b, func_ctx, inst->operand(2)), llvm_base_level_f32);
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_3d_level_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y, llvm_coord_z, llvm_level});
        } else {
            auto *llvm_scale = b.CreateBitCast(
                b.CreateShl(b.CreateAdd(llvm_base_level_i32, b.getInt32(127)), b.getInt32(23)), b.getFloatTy());
            auto *llvm_scale_vec = b.CreateVectorSplat(3, llvm_scale);
            auto *llvm_ddx = b.CreateFMul(_get_llvm_value(b, func_ctx, inst->operand(2)), llvm_scale_vec);
            auto *llvm_ddy = b.CreateFMul(_get_llvm_value(b, func_ctx, inst->operand(3)), llvm_scale_vec);
            llvm_result = b.CreateIntrinsic(llvm::Intrinsic::nvvm_tex_unified_3d_grad_v4f32_f32,
                                            {llvm_handle, llvm_coord_x, llvm_coord_y, llvm_coord_z,
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(0)),
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(1)),
                                             b.CreateExtractElement(llvm_ddx, b.getInt64(2)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(0)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(1)),
                                             b.CreateExtractElement(llvm_ddy, b.getInt64(2))});
        }
    }
    auto *llvm_value = _create_llvm_vector(b, {b.CreateExtractValue(llvm_result, 0),
                                               b.CreateExtractValue(llvm_result, 1),
                                               b.CreateExtractValue(llvm_result, 2),
                                               b.CreateExtractValue(llvm_result, 3)});
    return _safe_fp_cast(b, llvm_value, _get_llvm_type(inst->type())->reg_type);
}

llvm::Value *CUDACodegenLLVMImpl::_get_accel_instance_pointer(IB &b, llvm::Value *accel, llvm::Value *instance_index) noexcept {
    auto instances = b.CreateExtractValue(accel, llvm_accel_type_instances_index);
    instance_index = b.CreateZExt(instance_index, b.getInt64Ty(), "", true);
    return b.CreateInBoundsGEP(_get_llvm_accel_instance_type(), instances, instance_index);
}

llvm::Value *CUDACodegenLLVMImpl::_get_accel_instance_motion_data(IB &b, llvm::Value *accel, llvm::Value *instance_index, llvm::Value *key_index, size_t stride) noexcept {
    auto instance_ptr = _get_accel_instance_pointer(b, accel, instance_index);
    auto instance_type = _get_llvm_accel_instance_type();
    auto instance_handle_type = instance_type->getStructElementType(llvm_accel_instance_type_handle_index);
    auto instance_handle_ptr = b.CreateStructGEP(instance_type, instance_ptr, llvm_accel_instance_type_handle_index);
    auto instance_handle = b.CreateLoad(instance_handle_type, instance_handle_ptr);
    constexpr auto optix_instance_address_mask = ~0x0full;
    auto instance_address = b.CreateAnd(instance_handle, optix_instance_address_mask);
    auto instance_data = b.CreateIntToPtr(instance_address, b.getPtrTy(nvptx_address_space_global));
    struct alignas(16) MotionDataHeader {
        uint64_t child;
        OptixMotionOptions options;
        uint32_t pad[3];
    };
    static_assert(sizeof(MotionDataHeader) == 32);
    key_index = b.CreateZExt(key_index, b.getInt64Ty(), "", true);
    auto offset = b.CreateAdd(b.getInt64(sizeof(MotionDataHeader)),
                              b.CreateMul(key_index, b.getInt64(stride), "", true, true),
                              "", true, true);
    return b.CreateInBoundsPtrAdd(instance_data, offset);
}

void CUDACodegenLLVMImpl::_set_accel_instance_opacity(IB &b, llvm::Value *accel, llvm::Value *instance_index, llvm::Value *is_opaque) noexcept {
    LUISA_DEBUG_ASSERT(is_opaque->getType()->isIntegerTy(1));
    auto instance_ptr = _get_accel_instance_pointer(b, accel, instance_index);
    using namespace std::string_view_literals;
    auto name = "luisa.accel.set.instance.opacity"sv;
    auto f = _llvm_module->getFunction(name);
    if (f == nullptr) {
        auto void_type = llvm::Type::getVoidTy(_llvm_context);
        auto f_type = llvm::FunctionType::get(void_type, {instance_ptr->getType(), is_opaque->getType()}, false);
        f = llvm::Function::Create(f_type, llvm::Function::PrivateLinkage, name, *_llvm_module);
        f->addFnAttr(llvm::Attribute::AlwaysInline);
        auto entry = llvm::BasicBlock::Create(_llvm_context, "entry", f);
        IB fb{entry};
        auto flags_ptr = fb.CreateStructGEP(_get_llvm_accel_instance_type(), f->getArg(0), llvm_accel_instance_type_flags_index);
        auto flags = fb.CreateLoad(fb.getInt32Ty(), flags_ptr);
        auto cleared_flags = fb.CreateAnd(flags, ~(OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT | OPTIX_INSTANCE_FLAG_ENFORCE_ANYHIT));
        auto new_flag_bit = fb.CreateSelect(f->getArg(1),
                                            fb.getInt32(OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT),
                                            fb.getInt32(OPTIX_INSTANCE_FLAG_ENFORCE_ANYHIT));
        fb.CreateStore(fb.CreateOr(cleared_flags, new_flag_bit), flags_ptr);
        fb.CreateRetVoid();
    }
    b.CreateCall(f, {instance_ptr, is_opaque});
}

llvm::Value *CUDACodegenLLVMImpl::_load_accel_affine_matrix(IB &b, llvm::Value *affine_ptr) noexcept {
    auto llvm_f32_type = b.getFloatTy();
    auto llvm_f32x4_type = llvm::VectorType::get(llvm_f32_type, 4, false);
    auto llvm_align = llvm::Align{alignof(float4)};
    auto llvm_a0 = b.CreateAlignedLoad(llvm_f32x4_type, b.CreateInBoundsGEP(llvm_f32x4_type, affine_ptr, b.getInt64(0)), llvm_align);
    auto llvm_a1 = b.CreateAlignedLoad(llvm_f32x4_type, b.CreateInBoundsGEP(llvm_f32x4_type, affine_ptr, b.getInt64(1)), llvm_align);
    auto llvm_a2 = b.CreateAlignedLoad(llvm_f32x4_type, b.CreateInBoundsGEP(llvm_f32x4_type, affine_ptr, b.getInt64(2)), llvm_align);
    auto llvm_one = llvm::ConstantFP::get(llvm_f32_type, 1.);
    auto llvm_a3 = b.CreateInsertElement(llvm::Constant::getNullValue(llvm_f32x4_type), llvm_one, b.getInt64(3));
    auto llvm_transform = static_cast<llvm::Value *>(llvm::PoisonValue::get(_get_llvm_type(Type::of<float4x4>())->reg_type));
    llvm_transform = b.CreateInsertValue(llvm_transform, llvm_a0, 0);
    llvm_transform = b.CreateInsertValue(llvm_transform, llvm_a1, 1);
    llvm_transform = b.CreateInsertValue(llvm_transform, llvm_a2, 2);
    llvm_transform = b.CreateInsertValue(llvm_transform, llvm_a3, 3);
    return _translate_matrix_transpose(b, llvm_transform);
}

void CUDACodegenLLVMImpl::_store_accel_affine_matrix(IB &b, llvm::Value *affine_ptr, llvm::Value *matrix) noexcept {
    auto llvm_transform = _translate_matrix_transpose(b, matrix);
    auto llvm_a0 = b.CreateExtractValue(llvm_transform, 0);
    auto llvm_a1 = b.CreateExtractValue(llvm_transform, 1);
    auto llvm_a2 = b.CreateExtractValue(llvm_transform, 2);
    auto llvm_align = llvm::Align{alignof(float4)};
    b.CreateAlignedStore(llvm_a0, b.CreateInBoundsGEP(llvm_a0->getType(), affine_ptr, b.getInt64(0)), llvm_align);
    b.CreateAlignedStore(llvm_a1, b.CreateInBoundsGEP(llvm_a1->getType(), affine_ptr, b.getInt64(1)), llvm_align);
    b.CreateAlignedStore(llvm_a2, b.CreateInBoundsGEP(llvm_a2->getType(), affine_ptr, b.getInt64(2)), llvm_align);
}

llvm::Value *CUDACodegenLLVMImpl::_accel_trace_closest(IB &b, uint32_t flags, llvm::Value *accel, llvm::Value *ray, llvm::Value *time, llvm::Value *mask) noexcept {
    _call_optix_trace(b, OPTIX_PAYLOAD_TYPE_ID_0, 0u, flags, accel, ray, time, mask, {});
    auto is_hit = _call_optix_hit_object_is_hit(b);
    auto invalid_id = b.getInt32(~0u);
    auto inst_id = b.CreateSelect(is_hit, _call_optix_hit_object_instance_index(b), invalid_id);
    auto prim_id = _call_optix_hit_object_primitive_index(b);
    auto bary = _call_optix_hit_object_triangle_barycentrics(b);
    if (_rt_analysis.curve_basis_set.any()) {// might be a curve
        auto hit_kind = _call_optix_hit_object_hit_kind(b);
        auto is_triangle_front = b.CreateICmpEQ(hit_kind, b.getInt32(OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE));
        auto is_triangle_back = b.CreateICmpEQ(hit_kind, b.getInt32(OPTIX_HIT_KIND_TRIANGLE_BACK_FACE));
        auto is_triangle = b.CreateOr(is_triangle_front, is_triangle_back);
        auto curve_param = b.CreateInsertElement(bary, llvm::ConstantFP::get(b.getFloatTy(), -1.), b.getInt64(1));
        bary = b.CreateSelect(is_triangle, bary, curve_param);
    }
    auto t = _call_optix_hit_object_ray_t_max(b);
    _call_optix_hit_object_reset(b);
    auto result_type = _get_llvm_surface_hit_type();
    auto result = static_cast<llvm::Value *>(llvm::PoisonValue::get(result_type));
    result = b.CreateInsertValue(result, inst_id, llvm_surface_hit_type_inst_id_index);
    result = b.CreateInsertValue(result, prim_id, llvm_surface_hit_type_prim_id_index);
    result = b.CreateInsertValue(result, bary, llvm_surface_hit_type_bary_index);
    result = b.CreateInsertValue(result, t, llvm_surface_hit_type_t_index);
    return result;
}

llvm::Value *CUDACodegenLLVMImpl::_accel_trace_any(IB &b, uint32_t flags, llvm::Value *accel, llvm::Value *ray, llvm::Value *time, llvm::Value *mask) noexcept {
    _call_optix_trace(b, OPTIX_PAYLOAD_TYPE_ID_0, 0u, flags, accel, ray, time, mask, {});
    auto is_hit = _call_optix_hit_object_is_hit(b);
    _call_optix_hit_object_reset(b);
    return is_hit;
}

llvm::CallInst *CUDACodegenLLVMImpl::_call_optix_trace(IB &b, uint32_t payload_type, uint32_t sbt_offset, uint32_t flags,
                                                       llvm::Value *accel, llvm::Value *ray, llvm::Value *time, llvm::Value *mask,
                                                       llvm::ArrayRef<llvm::Value *> registers) noexcept {
    LUISA_DEBUG_ASSERT(registers.size() <= 32u);
    auto handle = b.CreateExtractValue(accel, llvm_accel_type_handle_index);
    auto ox = b.CreateExtractValue(ray, {llvm_ray_type_origin_index, 0});
    auto oy = b.CreateExtractValue(ray, {llvm_ray_type_origin_index, 1});
    auto oz = b.CreateExtractValue(ray, {llvm_ray_type_origin_index, 2});
    auto dx = b.CreateExtractValue(ray, {llvm_ray_type_direction_index, 0});
    auto dy = b.CreateExtractValue(ray, {llvm_ray_type_direction_index, 1});
    auto dz = b.CreateExtractValue(ray, {llvm_ray_type_direction_index, 2});
    auto tmin = b.CreateExtractValue(ray, llvm_ray_type_t_min_index);
    auto tmax = b.CreateExtractValue(ray, llvm_ray_type_t_max_index);
    auto undef = _call_optix_undef(b);
    time = _safe_fp_cast(b, time, b.getFloatTy());
    mask = b.CreateAnd(b.CreateZExtOrTrunc(mask, b.getInt32Ty()), 0xffu);
    auto llvm_asm = _get_inline_asm("{\n"// work around OptiX's trash implementation of ptx2llvm, which stupidly complains that b32 registers cannot be used as f32...
                                    "\t\t.reg .f32 luisa_ray_ox;\n"
                                    "\t\t.reg .f32 luisa_ray_oy;\n"
                                    "\t\t.reg .f32 luisa_ray_oz;\n"
                                    "\t\t.reg .f32 luisa_ray_dx;\n"
                                    "\t\t.reg .f32 luisa_ray_dy;\n"
                                    "\t\t.reg .f32 luisa_ray_dz;\n"
                                    "\t\t.reg .f32 luisa_ray_tmin;\n"
                                    "\t\t.reg .f32 luisa_ray_tmax;\n"
                                    "\t\t.reg .f32 luisa_ray_time;\n"
                                    "\t\tmov.b32 luisa_ray_ox, $34;\n"
                                    "\t\tmov.b32 luisa_ray_oy, $35;\n"
                                    "\t\tmov.b32 luisa_ray_oz, $36;\n"
                                    "\t\tmov.b32 luisa_ray_dx, $37;\n"
                                    "\t\tmov.b32 luisa_ray_dy, $38;\n"
                                    "\t\tmov.b32 luisa_ray_dz, $39;\n"
                                    "\t\tmov.b32 luisa_ray_tmin, $40;\n"
                                    "\t\tmov.b32 luisa_ray_tmax, $41;\n"
                                    "\t\tmov.b32 luisa_ray_time, $42;\n"
                                    "\t\tcall($0,$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26,$27,$28,$29,$30,$31),_optix_hitobject_traverse,"
                                    "($32,$33,luisa_ray_ox,luisa_ray_oy,luisa_ray_oz,luisa_ray_dx,luisa_ray_dy,luisa_ray_dz,luisa_ray_tmin,luisa_ray_tmax,luisa_ray_time,$43,$44,$45,$46,$47,$48,$49,$50,$51,$52,$53,$54,$55,$56,$57,$58,$59,$60,$61,$62,$63,$64,$65,$66,$67,$68,$69,$70,$71,$72,$73,$74,$75,$76,$77,$78,$79,$80);\n"
                                    "\t}",
                                    "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,r,l,f,f,f,f,f,f,f,f,f,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
                                    true);
    llvm::SmallVector<llvm::Value *, 80 - 31> args;
    args.emplace_back(b.getInt32(payload_type));
    args.emplace_back(handle);
    args.emplace_back(ox);
    args.emplace_back(oy);
    args.emplace_back(oz);
    args.emplace_back(dx);
    args.emplace_back(dy);
    args.emplace_back(dz);
    args.emplace_back(tmin);
    args.emplace_back(tmax);
    args.emplace_back(time);
    args.emplace_back(mask);
    args.emplace_back(b.getInt32(flags));
    args.emplace_back(b.getInt32(sbt_offset));
    args.emplace_back(b.getInt32(0u));
    args.emplace_back(b.getInt32(0u));
    args.emplace_back(b.getInt32(static_cast<uint32_t>(registers.size())));
    for (auto i = 0; i < 32; i++) {
        if (i < registers.size()) {
            args.emplace_back(registers[i]);
        } else {
            args.emplace_back(undef);
        }
    }
    if (_config.output_format == CUDACodegenLLVMConfig::OutputFormat::OPTIX_IR) {
        // Direct IR already carries float operand types, as in the SDK's optixTraverse.
        // Retain the typed-register workaround for PTX ingestion only.
        llvm_asm = llvm::InlineAsm::get(llvm_asm->getFunctionType(),
                                      "call ($0,$1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24,$25,$26,$27,$28,$29,$30,$31), _optix_hitobject_traverse, ($32,$33,$34,$35,$36,$37,$38,$39,$40,$41,$42,$43,$44,$45,$46,$47,$48,$49,$50,$51,$52,$53,$54,$55,$56,$57,$58,$59,$60,$61,$62,$63,$64,$65,$66,$67,$68,$69,$70,$71,$72,$73,$74,$75,$76,$77,$78,$79,$80);",
                                      llvm_asm->getConstraintString(), true);
    }
    if (payload_type == OPTIX_PAYLOAD_TYPE_ID_1) {
        // The payload can contain pointers to mutable traversal state and captures.
        // OptiX invokes hit programs that access that memory before returning.
        llvm_asm = llvm::InlineAsm::get(llvm_asm->getFunctionType(), llvm_asm->getAsmString(),
                                        (llvm_asm->getConstraintString() + ",~{memory}").str(), true);
    }
    auto call = b.CreateCall(llvm_asm, args);
    if (payload_type == OPTIX_PAYLOAD_TYPE_ID_1) {
        _ray_query_trace_calls.emplace_back(call);
        _ray_query_payload_count = std::max(_ray_query_payload_count, static_cast<uint32_t>(registers.size()));
    }
    return call;
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_undef(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_undef_value, ();", "=r", false);
    return b.CreateCall(llvm_asm, {});
}

void CUDACodegenLLVMImpl::_call_optix_hit_object_reset(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call (), _optix_hitobject_make_nop, ();", "", true);
    b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_hit_object_is_hit(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_hitobject_is_hit, ();", "=r", true);
    auto llvm_result = b.CreateCall(llvm_asm, {});
    return b.CreateTrunc(llvm_result, b.getInt1Ty());
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_hit_object_triangle_barycentrics(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_hitobject_get_attribute, ($1);", "=r,r", true);
    auto llvm_u = b.CreateBitCast(b.CreateCall(llvm_asm, {b.getInt32(0)}), b.getFloatTy());
    auto llvm_v = b.CreateBitCast(b.CreateCall(llvm_asm, {b.getInt32(1)}), b.getFloatTy());
    return _create_llvm_vector(b, {llvm_u, llvm_v});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_hit_object_curve_parameter(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_hitobject_get_attribute, ($1);", "=r,r", true);
    return b.CreateBitCast(b.CreateCall(llvm_asm, {b.getInt32(0)}), b.getFloatTy());
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_hit_object_instance_index(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_hitobject_get_instance_idx, ();", "=r", true);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_hit_object_primitive_index(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_hitobject_get_primitive_idx, ();", "=r", true);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_hit_object_ray_t_max(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_hitobject_get_ray_tmax, ();", "=f", true);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_hit_object_hit_kind(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_hitobject_get_hitkind, ();", "=r", true);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_read_instance_index(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_read_instance_idx, ();", "=r", false);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_read_primitive_index(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_read_primitive_idx, ();", "=r", false);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_get_triangle_barycentrics(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0, $1), _optix_get_triangle_barycentrics, ();", "=f,=f", false);
    auto llvm_uv = b.CreateCall(llvm_asm, {});
    auto llvm_u = b.CreateExtractValue(llvm_uv, 0);
    auto llvm_v = b.CreateExtractValue(llvm_uv, 1);
    return _create_llvm_vector(b, {llvm_u, llvm_v});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_get_curve_parameter(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_get_curve_parameter, ();", "=f", false);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_get_hit_distance(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_get_ray_tmax, ();", "=f", false);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_get_hit_kind(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_get_hit_kind, ();", "=r", false);
    return b.CreateCall(llvm_asm, {});
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_get_world_space_ray(IB &b) noexcept {
    auto f = [&](luisa::string_view component) {
        auto asm_str = fmt::format("call ($0), _optix_get_{}, ();", component);
        auto llvm_asm = _get_inline_asm(asm_str, "=f", false);
        return b.CreateCall(llvm_asm, {});
    };
    auto ox = f("world_ray_origin_x");
    auto oy = f("world_ray_origin_y");
    auto oz = f("world_ray_origin_z");
    auto dx = f("world_ray_direction_x");
    auto dy = f("world_ray_direction_y");
    auto dz = f("world_ray_direction_z");
    auto tmin = f("ray_tmin");
    auto tmax = f("ray_tmax");
    auto result = static_cast<llvm::Value *>(llvm::PoisonValue::get(_get_llvm_ray_type()));
    result = b.CreateInsertValue(result, ox, {llvm_ray_type_origin_index, 0});
    result = b.CreateInsertValue(result, oy, {llvm_ray_type_origin_index, 1});
    result = b.CreateInsertValue(result, oz, {llvm_ray_type_origin_index, 2});
    result = b.CreateInsertValue(result, dx, {llvm_ray_type_direction_index, 0});
    result = b.CreateInsertValue(result, dy, {llvm_ray_type_direction_index, 1});
    result = b.CreateInsertValue(result, dz, {llvm_ray_type_direction_index, 2});
    result = b.CreateInsertValue(result, tmin, llvm_ray_type_t_min_index);
    result = b.CreateInsertValue(result, tmax, llvm_ray_type_t_max_index);
    return result;
}

llvm::Value *CUDACodegenLLVMImpl::_call_optix_get_object_space_ray(IB &b) noexcept {
    auto f = [&](luisa::string_view component) {
        auto asm_str = fmt::format("call ($0), _optix_get_{}, ();", component);
        auto llvm_asm = _get_inline_asm(asm_str, "=f", false);
        return b.CreateCall(llvm_asm, {});
    };
    auto ox = f("object_ray_origin_x");
    auto oy = f("object_ray_origin_y");
    auto oz = f("object_ray_origin_z");
    auto dx = f("object_ray_direction_x");
    auto dy = f("object_ray_direction_y");
    auto dz = f("object_ray_direction_z");
    auto tmin = f("ray_tmin");
    auto tmax = f("ray_tmax");
    auto result = static_cast<llvm::Value *>(
        llvm::PoisonValue::get(_get_llvm_ray_type()));
    result = b.CreateInsertValue(
        result, ox, {llvm_ray_type_origin_index, 0});
    result = b.CreateInsertValue(
        result, oy, {llvm_ray_type_origin_index, 1});
    result = b.CreateInsertValue(
        result, oz, {llvm_ray_type_origin_index, 2});
    result = b.CreateInsertValue(
        result, dx, {llvm_ray_type_direction_index, 0});
    result = b.CreateInsertValue(
        result, dy, {llvm_ray_type_direction_index, 1});
    result = b.CreateInsertValue(
        result, dz, {llvm_ray_type_direction_index, 2});
    result = b.CreateInsertValue(
        result, tmin, llvm_ray_type_t_min_index);
    result = b.CreateInsertValue(
        result, tmax, llvm_ray_type_t_max_index);
    return result;
}

void CUDACodegenLLVMImpl::_call_optix_report_intersection(IB &b, llvm::Value *hit_kind, llvm::Value *t) noexcept {
    auto llvm_asm = _get_inline_asm("call ($0), _optix_report_intersection_0, ($1, $2);", "=r,f,r", true);
    b.CreateCall(llvm_asm, {t, hit_kind});
}

void CUDACodegenLLVMImpl::_call_optix_ignore_intersection(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call (), _optix_ignore_intersection, ();", "", true);
    b.CreateCall(llvm_asm, {});
}

void CUDACodegenLLVMImpl::_call_optix_terminate_ray(IB &b) noexcept {
    auto llvm_asm = _get_inline_asm("call (), _optix_terminate_ray, ();", "", true);
    b.CreateCall(llvm_asm, {});
}

}// namespace luisa::compute::cuda
