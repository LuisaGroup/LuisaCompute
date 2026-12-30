#include "metal_air_pipeline.h"

#include <array>
#include <cstdlib>
#include <fstream>
#include <string>

#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Passes/OptimizationLevel.h>
#include "../common/llvm_pass_builder.h"
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/InstCombine/InstCombine.h>
#include <llvm/Transforms/Scalar/SimplifyCFG.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/LoopUtils.h>
#include <llvm/Transforms/Vectorize/LoadStoreVectorizer.h>

#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/raster/raster_state.h>
#include <luisa/xir/module.h>
#include <luisa/xir/verifier.h>

#include "llvm_codegen/metal_codegen_llvm.h"
#include "metal_api.h"
#include "metal_metallib.h"
#include "metal_raster_archive.h"
#include "../../ext/llvm_downgrade.h"

namespace luisa::compute::metal {

namespace {

[[nodiscard]] MetalAIRVersion host_macos_version() noexcept {
    auto version = NS::ProcessInfo::processInfo()->operatingSystemVersion();
    auto major = static_cast<uint32_t>(version.majorVersion);
    if (major >= 16u && major < 26u) { major += 10u; }
    return {major,
            static_cast<uint32_t>(version.minorVersion),
            static_cast<uint32_t>(version.patchVersion)};
}

[[nodiscard]] MetalAIRVersion host_ios_version() noexcept {
    auto version = NS::ProcessInfo::processInfo()->operatingSystemVersion();
    return {static_cast<uint32_t>(version.majorVersion),
            static_cast<uint32_t>(version.minorVersion),
            static_cast<uint32_t>(version.patchVersion)};
}

[[nodiscard]] MetalAIRVersion parse_macos_version(luisa::string_view text) noexcept {
    MetalAIRVersion version{};
    auto component = 0u;
    for (auto c : text) {
        if (c == '.') {
            component++;
            if (component > 2u) { break; }
        } else if (c >= '0' && c <= '9') {
            auto *value = component == 0u ? &version.major :
                          component == 1u ? &version.minor :
                                            &version.patch;
            *value = *value * 10u + static_cast<uint32_t>(c - '0');
        }
    }
    if (version.major >= 16u && version.major < 26u) {
        version.major += 10u;
    }
    return version;
}

[[nodiscard]] MetalAIRVersion sdk_macos_version() noexcept {
#ifdef LUISA_METAL_AIR_SDK_VERSION
    auto text = luisa::string_view{LUISA_METAL_AIR_SDK_VERSION};
    auto version = parse_macos_version(text);
    LUISA_ASSERT(version.major >= 13u,
                 "Invalid Metal AIR SDK version '{}'.", text);
    return version;
#else
    return host_macos_version();
#endif
}

[[nodiscard]] MetalAIRVersion sdk_ios_version() noexcept {
#ifdef LUISA_METAL_AIR_SDK_VERSION
    auto text = luisa::string_view{LUISA_METAL_AIR_SDK_VERSION};
    MetalAIRVersion version{};
    auto component = 0u;
    for (auto c : text) {
        if (c == '.') {
            component++;
            if (component > 2u) { break; }
        } else if (c >= '0' && c <= '9') {
            auto *value = component == 0u ? &version.major :
                          component == 1u ? &version.minor :
                                            &version.patch;
            *value = *value * 10u + static_cast<uint32_t>(c - '0');
        }
    }
    LUISA_ASSERT(version.major >= 16u,
                 "Invalid Metal AIR iOS SDK version '{}'.", text);
    return version;
#else
    return host_ios_version();
#endif
}

[[nodiscard]] MetalAIRVersion air_version_for_target(
    MetalAIRPlatform platform, uint32_t major) noexcept {
    if (major >= 27u) { return {2u, 9u, 0u}; }
    if (major >= 26u ||
        (platform == MetalAIRPlatform::MACOS && major >= 16u && major < 26u)) {
        return {2u, 8u, 0u};
    }
    if ((platform == MetalAIRPlatform::MACOS && major >= 15u) ||
        (platform == MetalAIRPlatform::IOS && major >= 18u)) {
        return {2u, 7u, 0u};
    }
    if ((platform == MetalAIRPlatform::MACOS && major >= 14u) ||
        (platform == MetalAIRPlatform::IOS && major >= 17u)) {
        return {2u, 6u, 0u};
    }
    return {2u, 5u, 0u};
}

[[nodiscard]] MetalAIRVersion metal_version_for_target(
    MetalAIRPlatform platform, uint32_t major) noexcept {
    auto air = air_version_for_target(platform, major);
    if (air.major == 2u && air.minor >= 9u) { return {4u, 1u, 0u}; }
    if (air.major == 2u && air.minor >= 8u) { return {4u, 0u, 0u}; }
    if (air.major == 2u && air.minor >= 7u) { return {3u, 2u, 0u}; }
    if (air.major == 2u && air.minor >= 6u) { return {3u, 1u, 0u}; }
    return {3u, 0u, 0u};
}

[[nodiscard]] bool version_less(
    MetalAIRVersion lhs, MetalAIRVersion rhs) noexcept {
    if (lhs.major != rhs.major) { return lhs.major < rhs.major; }
    if (lhs.minor != rhs.minor) { return lhs.minor < rhs.minor; }
    return lhs.patch < rhs.patch;
}

[[nodiscard]] constexpr bool current_device_sdk_compatible(
    MetalAIRVersion operating_system_version,
    MetalAIRVersion sdk_version) noexcept {
    return sdk_version.major >= operating_system_version.major;
}

static_assert(current_device_sdk_compatible(
    MetalAIRVersion{26u, 6u, 0u},
    MetalAIRVersion{26u, 4u, 0u}));
static_assert(!current_device_sdk_compatible(
    MetalAIRVersion{27u, 0u, 0u},
    MetalAIRVersion{26u, 4u, 0u}));

[[nodiscard]] MetalLibTarget metallib_target_for_air(
    const MetalAIRTarget &target) noexcept {
    auto version = target.operating_system_version;
    switch (target.platform) {
        case MetalAIRPlatform::MACOS:
            return metallib_target_for_macos(
                static_cast<uint16_t>(version.major),
                static_cast<uint16_t>(version.minor),
                static_cast<uint16_t>(version.patch));
        case MetalAIRPlatform::IOS:
            return metallib_target_for_ios(
                static_cast<uint16_t>(version.major),
                static_cast<uint16_t>(version.minor),
                static_cast<uint16_t>(version.patch));
    }
    LUISA_ERROR_WITH_LOCATION("Invalid Metal AIR target platform.");
}

[[nodiscard]] llvm::Value *emit_air_bool_reduction(
    llvm::IRBuilder<> &builder, llvm::Module &module,
    llvm::Value *vec, bool is_all) noexcept {
    auto *vec_ty = llvm::cast<llvm::FixedVectorType>(vec->getType());
    auto n = static_cast<unsigned>(vec_ty->getNumElements());
    LUISA_ASSERT(vec_ty->getElementType()->isIntegerTy(1u) && n > 0u,
                 "Invalid boolean vector type for AIR reduction.");
    if (n == 1u) {
        return builder.CreateExtractElement(vec, uint64_t{0u});
    }
    if (n >= 2u && n <= 4u) {
        auto name = luisa::format("air.{}.v{}i1", is_all ? "all" : "any", n);
        auto *fn_ty = llvm::FunctionType::get(
            builder.getInt1Ty(), {vec_ty}, false);
        auto *air_fn = llvm::cast<llvm::Function>(
            module.getOrInsertFunction(
                llvm::StringRef{name.data(), name.size()}, fn_ty)
                .getCallee());
        air_fn->setDoesNotAccessMemory();
        air_fn->setDoesNotFreeMemory();
        air_fn->setDoesNotThrow();
        air_fn->setNoSync();
        air_fn->setWillReturn();
        return builder.CreateCall(air_fn, {vec});
    }
    llvm::Value *acc = builder.CreateExtractElement(vec, uint64_t{0u});
    for (auto i = 1u; i < n; i++) {
        auto *lane = builder.CreateExtractElement(
            vec, static_cast<uint64_t>(i));
        acc = is_all ? builder.CreateAnd(acc, lane) :
                       builder.CreateOr(acc, lane);
    }
    return acc;
}

[[nodiscard]] llvm::Value *pack_bool_vector_to_legal_int(
    llvm::IRBuilder<> &builder, llvm::Value *vec,
    unsigned target_bits, bool sign_extend) noexcept {
    auto *vec_ty = llvm::cast<llvm::FixedVectorType>(vec->getType());
    auto n = static_cast<unsigned>(vec_ty->getNumElements());
    LUISA_ASSERT(vec_ty->getElementType()->isIntegerTy(1u) &&
                     n > 0u && n <= target_bits,
                 "Invalid boolean vector width for integer packing.");
    auto *int_ty = llvm::Type::getIntNTy(builder.getContext(), target_bits);
    auto *zero = llvm::ConstantInt::get(int_ty, 0u);
    llvm::Value *acc = zero;
    for (auto i = 0u; i < n; i++) {
        auto *lane = builder.CreateExtractElement(
            vec, static_cast<uint64_t>(i));
        auto mask = (sign_extend && i + 1u == n && target_bits > n) ?
                        llvm::APInt::getHighBitsSet(target_bits, target_bits - i) :
                        llvm::APInt::getOneBitSet(target_bits, i);
        auto *bit = builder.CreateSelect(
            lane, llvm::ConstantInt::get(int_ty, mask), zero);
        acc = builder.CreateOr(acc, bit);
    }
    return acc;
}

void lower_llvm_post_opt_for_air(llvm::Module &module) noexcept {
    // LLVM O2 (SLPVectorizer / InstCombine / VectorCombine) can form generic
    // vector reductions and <N x i1> <-> iN bitcasts (such as i2/i3/i4) that
    // AGX GlobalISel cannot legalize. Lower them to AIR-legal scalar/intrinsic
    // operations after optimization.
    llvm::SmallVector<llvm::IntrinsicInst *, 16u> reductions;
    for (auto &function : module) {
        for (auto &block : function) {
            for (auto &instruction : block) {
                if (auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&instruction)) {
                    switch (intrinsic->getIntrinsicID()) {
                        case llvm::Intrinsic::vector_reduce_fadd:
                        case llvm::Intrinsic::vector_reduce_fmul:
                        case llvm::Intrinsic::vector_reduce_add:
                        case llvm::Intrinsic::vector_reduce_mul:
                        case llvm::Intrinsic::vector_reduce_and:
                        case llvm::Intrinsic::vector_reduce_or:
                        case llvm::Intrinsic::vector_reduce_xor:
                        case llvm::Intrinsic::vector_reduce_smin:
                        case llvm::Intrinsic::vector_reduce_smax:
                        case llvm::Intrinsic::vector_reduce_umin:
                        case llvm::Intrinsic::vector_reduce_umax:
                        case llvm::Intrinsic::vector_reduce_fmin:
                        case llvm::Intrinsic::vector_reduce_fmax:
                            reductions.emplace_back(intrinsic);
                            break;
                        default: break;
                    }
                }
            }
        }
    }
    for (auto *reduction : reductions) {
        auto id = reduction->getIntrinsicID();
        llvm::IRBuilder<> builder{reduction};
        if (llvm::isa<llvm::FPMathOperator>(reduction)) {
            builder.setFastMathFlags(reduction->getFastMathFlags());
        }
        llvm::Value *result = nullptr;
        if (id == llvm::Intrinsic::vector_reduce_fadd ||
            id == llvm::Intrinsic::vector_reduce_fmul) {
            LUISA_ASSERT(
                llvm::isa<llvm::FixedVectorType>(
                    reduction->getArgOperand(1u)->getType()),
                "Metal AIR does not support scalable floating-point reductions.");
            auto opcode = id == llvm::Intrinsic::vector_reduce_fadd ?
                              llvm::Instruction::FAdd :
                              llvm::Instruction::FMul;
            result = llvm::getOrderedReduction(
                builder, reduction->getArgOperand(0u),
                reduction->getArgOperand(1u), opcode);
        } else {
            auto *vec = reduction->getArgOperand(0u);
            auto *vec_ty = llvm::cast<llvm::FixedVectorType>(vec->getType());
            auto n = static_cast<unsigned>(vec_ty->getNumElements());
            if ((id == llvm::Intrinsic::vector_reduce_and ||
                 id == llvm::Intrinsic::vector_reduce_or) &&
                vec_ty->getElementType()->isIntegerTy(1u)) {
                result = emit_air_bool_reduction(
                    builder, module, vec,
                    id == llvm::Intrinsic::vector_reduce_and);
            } else {
                result = builder.CreateExtractElement(vec, uint64_t{0u});
                for (auto i = 1u; i < n; i++) {
                    auto *lane = builder.CreateExtractElement(
                        vec, static_cast<uint64_t>(i));
                    switch (id) {
                        case llvm::Intrinsic::vector_reduce_add:
                            result = builder.CreateAdd(result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_mul:
                            result = builder.CreateMul(result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_and:
                            result = builder.CreateAnd(result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_or:
                            result = builder.CreateOr(result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_xor:
                            result = builder.CreateXor(result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_smin:
                            result = builder.CreateBinaryIntrinsic(
                                llvm::Intrinsic::smin, result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_smax:
                            result = builder.CreateBinaryIntrinsic(
                                llvm::Intrinsic::smax, result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_umin:
                            result = builder.CreateBinaryIntrinsic(
                                llvm::Intrinsic::umin, result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_umax:
                            result = builder.CreateBinaryIntrinsic(
                                llvm::Intrinsic::umax, result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_fmin:
                            result = builder.CreateBinaryIntrinsic(
                                llvm::Intrinsic::minnum, result, lane);
                            break;
                        case llvm::Intrinsic::vector_reduce_fmax:
                            result = builder.CreateBinaryIntrinsic(
                                llvm::Intrinsic::maxnum, result, lane);
                            break;
                        default:
                            LUISA_ERROR_WITH_LOCATION(
                                "Unhandled vector reduction intrinsic.");
                    }
                }
            }
        }
        reduction->replaceAllUsesWith(result);
        reduction->eraseFromParent();
    }

    llvm::SmallVector<llvm::Function *, 8u> dead_decls;
    for (auto &function : module) {
        if (function.isDeclaration() && function.use_empty() &&
            function.getName().starts_with("llvm.vector.reduce.")) {
            dead_decls.emplace_back(&function);
        }
    }
    for (auto *decl : dead_decls) { decl->eraseFromParent(); }

    llvm::SmallVector<llvm::LoadInst *, 8u> bool_vec_loads;
    llvm::SmallVector<llvm::StoreInst *, 8u> bool_vec_stores;
    for (auto &function : module) {
        for (auto &block : function) {
            for (auto &instruction : block) {
                if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&instruction)) {
                    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ld->getType());
                        vt != nullptr && vt->getElementType()->isIntegerTy(1u)) {
                        auto n = static_cast<unsigned>(vt->getNumElements());
                        if (n == 8u || n == 16u || n == 32u || n == 64u ||
                            (n > 64u && n % 32u == 0u)) {
                            bool_vec_loads.emplace_back(ld);
                        }
                    }
                } else if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&instruction)) {
                    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(
                            st->getValueOperand()->getType());
                        vt != nullptr && vt->getElementType()->isIntegerTy(1u)) {
                        auto n = static_cast<unsigned>(vt->getNumElements());
                        if (n == 8u || n == 16u || n == 32u || n == 64u ||
                            (n > 64u && n % 32u == 0u)) {
                            bool_vec_stores.emplace_back(st);
                        }
                    }
                }
            }
        }
    }
    auto packed_carrier_type_for_bool_bits =
        [&](llvm::LLVMContext &ctx, unsigned n) -> llvm::Type * {
        if (n == 8u || n == 16u || n == 32u) {
            return llvm::Type::getIntNTy(ctx, n);
        }
        return llvm::FixedVectorType::get(llvm::Type::getInt32Ty(ctx), n / 32u);
    };
    for (auto *ld : bool_vec_loads) {
        auto *vt = llvm::cast<llvm::FixedVectorType>(ld->getType());
        auto n = static_cast<unsigned>(vt->getNumElements());
        llvm::IRBuilder<> builder{ld};
        auto *carrier_ty = packed_carrier_type_for_bool_bits(builder.getContext(), n);
        llvm::Value *loaded = nullptr;
        if (auto *carrier_vt = llvm::dyn_cast<llvm::FixedVectorType>(carrier_ty);
            carrier_vt != nullptr && carrier_vt->getNumElements() > 4u) {
            auto num_words = static_cast<unsigned>(carrier_vt->getNumElements());
            auto *i32_ty = builder.getInt32Ty();
            auto *v4i32_ty = llvm::FixedVectorType::get(i32_ty, 4u);
            auto base_align = ld->getAlign();
            auto *inv_md = ld->getMetadata(llvm::LLVMContext::MD_invariant_load);
            llvm::Value *acc = llvm::PoisonValue::get(carrier_vt);
            for (unsigned offset = 0u; offset < num_words;) {
                unsigned width = (num_words - offset >= 4u) ? 4u : 1u;
                auto byte_offset = static_cast<uint64_t>(offset) * 4ull;
                auto *ptr = offset == 0u ?
                                ld->getPointerOperand() :
                                builder.CreateInBoundsGEP(
                                    builder.getInt8Ty(), ld->getPointerOperand(),
                                    builder.getInt64(byte_offset));
                auto chunk_align = llvm::commonAlignment(base_align, byte_offset);
                if (width == 1u) {
                    auto *nl = builder.CreateAlignedLoad(
                        i32_ty, ptr, chunk_align, ld->isVolatile());
                    if (inv_md && !ld->isVolatile()) {
                        nl->setMetadata(llvm::LLVMContext::MD_invariant_load, inv_md);
                    }
                    acc = builder.CreateInsertElement(acc, nl, static_cast<uint64_t>(offset));
                } else {
                    auto *nl = builder.CreateAlignedLoad(
                        v4i32_ty, ptr, chunk_align, ld->isVolatile());
                    if (inv_md && !ld->isVolatile()) {
                        nl->setMetadata(llvm::LLVMContext::MD_invariant_load, inv_md);
                    }
                    for (unsigned k = 0u; k < 4u; ++k) {
                        auto *lane = builder.CreateExtractElement(nl, static_cast<uint64_t>(k));
                        acc = builder.CreateInsertElement(
                            acc, lane, static_cast<uint64_t>(offset + k));
                    }
                }
                offset += width;
            }
            loaded = acc;
        } else {
            auto *nl = builder.CreateAlignedLoad(
                carrier_ty, ld->getPointerOperand(), ld->getAlign(), ld->isVolatile());
            if (auto *inv_md = ld->getMetadata(llvm::LLVMContext::MD_invariant_load);
                inv_md && !ld->isVolatile()) {
                nl->setMetadata(llvm::LLVMContext::MD_invariant_load, inv_md);
            }
            loaded = nl;
        }
        auto *bc = builder.CreateBitCast(loaded, vt);
        ld->replaceAllUsesWith(bc);
        ld->eraseFromParent();
    }
    for (auto *st : bool_vec_stores) {
        auto *val = st->getValueOperand();
        auto *vt = llvm::cast<llvm::FixedVectorType>(val->getType());
        auto n = static_cast<unsigned>(vt->getNumElements());
        llvm::IRBuilder<> builder{st};
        auto *carrier_ty = packed_carrier_type_for_bool_bits(builder.getContext(), n);
        auto *bc = builder.CreateBitCast(val, carrier_ty);
        builder.CreateAlignedStore(
            bc, st->getPointerOperand(), st->getAlign(), st->isVolatile());
        st->eraseFromParent();
    }

    llvm::SmallVector<llvm::BitCastInst *, 16u> bool_to_int_casts;
    llvm::SmallVector<llvm::BitCastInst *, 16u> int_to_bool_casts;
    for (auto &function : module) {
        for (auto &block : function) {
            for (auto &instruction : block) {
                auto *bc = llvm::dyn_cast<llvm::BitCastInst>(&instruction);
                if (bc == nullptr) { continue; }
                auto *src_vec = llvm::dyn_cast<llvm::FixedVectorType>(bc->getSrcTy());
                auto *dst_vec = llvm::dyn_cast<llvm::FixedVectorType>(bc->getDestTy());
                const bool src_is_bool_vec =
                    src_vec != nullptr && src_vec->getElementType()->isIntegerTy(1u);
                const bool dst_is_bool_vec =
                    dst_vec != nullptr && dst_vec->getElementType()->isIntegerTy(1u);
                if (src_is_bool_vec && !dst_is_bool_vec) {
                    bool_to_int_casts.emplace_back(bc);
                } else if (dst_is_bool_vec && !src_is_bool_vec) {
                    int_to_bool_casts.emplace_back(bc);
                }
            }
        }
    }

    for (auto *bc : bool_to_int_casts) {
        auto *vec = bc->getOperand(0u);
        auto *vec_ty = llvm::cast<llvm::FixedVectorType>(vec->getType());
        auto n = static_cast<unsigned>(vec_ty->getNumElements());
        if (!bc->getDestTy()->isIntegerTy()) {
            llvm::IRBuilder<> builder{bc};
            llvm::Value *packed_carrier = nullptr;
            if (n <= 64u && (n == 8u || n == 16u || n == 32u || n == 64u)) {
                packed_carrier = pack_bool_vector_to_legal_int(builder, vec, n, false);
            } else if (n > 64u && n % 32u == 0u) {
                auto num_words = n / 32u;
                auto *i32_ty = builder.getInt32Ty();
                auto *zero32 = builder.getInt32(0u);
                llvm::Value *words = llvm::PoisonValue::get(
                    llvm::FixedVectorType::get(i32_ty, num_words));
                for (unsigned w = 0u; w < num_words; ++w) {
                    llvm::Value *acc = zero32;
                    for (unsigned b = 0u; b < 32u; ++b) {
                        auto *lane = builder.CreateExtractElement(
                            vec, static_cast<uint64_t>(w * 32u + b));
                        auto *bit = builder.CreateSelect(
                            lane, builder.getInt32(1u << b), zero32);
                        acc = builder.CreateOr(acc, bit);
                    }
                    words = builder.CreateInsertElement(words, acc, static_cast<uint64_t>(w));
                }
                packed_carrier = words;
            }
            LUISA_ASSERT(packed_carrier != nullptr,
                         "Unhandled Metal AIR <{} x i1> non-integer bitcast.", n);
            bc->replaceAllUsesWith(builder.CreateBitCast(packed_carrier, bc->getDestTy()));
            bc->eraseFromParent();
            continue;
        }
        auto legal_bits = n <= 8u  ? 8u :
                          n <= 16u ? 16u :
                          n <= 32u ? 32u :
                                     64u;
        llvm::SmallVector<llvm::User *, 8u> users(bc->users());
        for (auto *user : users) {
            if (auto *icmp = llvm::dyn_cast<llvm::ICmpInst>(user)) {
                auto *lhs = icmp->getOperand(0u);
                auto *rhs = icmp->getOperand(1u);
                auto pred = icmp->getPredicate();
                if (lhs != bc && rhs == bc) {
                    std::swap(lhs, rhs);
                    pred = icmp->getSwappedPredicate();
                }
                if (lhs != bc) { continue; }
                llvm::IRBuilder<> builder{icmp};
                llvm::Value *replacement = nullptr;
                if (auto *const_rhs = llvm::dyn_cast<llvm::ConstantInt>(rhs)) {
                    if (pred == llvm::CmpInst::ICMP_EQ && const_rhs->isAllOnesValue()) {
                        replacement = emit_air_bool_reduction(builder, module, vec, true);
                    } else if (pred == llvm::CmpInst::ICMP_NE && const_rhs->isAllOnesValue()) {
                        replacement = builder.CreateNot(
                            emit_air_bool_reduction(builder, module, vec, true));
                    } else if (pred == llvm::CmpInst::ICMP_NE && const_rhs->isZero()) {
                        replacement = emit_air_bool_reduction(builder, module, vec, false);
                    } else if (pred == llvm::CmpInst::ICMP_EQ && const_rhs->isZero()) {
                        replacement = builder.CreateNot(
                            emit_air_bool_reduction(builder, module, vec, false));
                    } else {
                        auto is_signed = icmp->isSigned();
                        auto *packed = pack_bool_vector_to_legal_int(
                            builder, vec, legal_bits, is_signed);
                        auto ext_val = is_signed ?
                                           const_rhs->getValue().sextOrTrunc(legal_bits) :
                                           const_rhs->getValue().zextOrTrunc(legal_bits);
                        replacement = builder.CreateICmp(
                            pred, packed,
                            llvm::ConstantInt::get(builder.getContext(), ext_val));
                    }
                } else if (auto *other_bc = llvm::dyn_cast<llvm::BitCastInst>(rhs);
                           other_bc != nullptr && other_bc->getSrcTy() == vec_ty) {
                    if (pred == llvm::CmpInst::ICMP_EQ ||
                        pred == llvm::CmpInst::ICMP_NE) {
                        auto *lane_eq = builder.CreateICmpEQ(
                            vec, other_bc->getOperand(0u));
                        auto *all_eq = emit_air_bool_reduction(
                            builder, module, lane_eq, true);
                        replacement = pred == llvm::CmpInst::ICMP_EQ ?
                                          all_eq :
                                          builder.CreateNot(all_eq);
                    } else {
                        auto is_signed = icmp->isSigned();
                        auto *p0 = pack_bool_vector_to_legal_int(
                            builder, vec, legal_bits, is_signed);
                        auto *p1 = pack_bool_vector_to_legal_int(
                            builder, other_bc->getOperand(0u), legal_bits, is_signed);
                        replacement = builder.CreateICmp(pred, p0, p1);
                    }
                }
                if (replacement != nullptr) {
                    icmp->replaceAllUsesWith(replacement);
                    icmp->eraseFromParent();
                }
            } else if (auto *zext = llvm::dyn_cast<llvm::ZExtInst>(user)) {
                auto dst_bits = zext->getDestTy()->getIntegerBitWidth();
                if (dst_bits == 8u || dst_bits == 16u ||
                    dst_bits == 32u || dst_bits == 64u) {
                    llvm::IRBuilder<> builder{zext};
                    zext->replaceAllUsesWith(
                        pack_bool_vector_to_legal_int(builder, vec, dst_bits, false));
                    zext->eraseFromParent();
                }
            } else if (auto *sext = llvm::dyn_cast<llvm::SExtInst>(user)) {
                auto dst_bits = sext->getDestTy()->getIntegerBitWidth();
                if (dst_bits == 8u || dst_bits == 16u ||
                    dst_bits == 32u || dst_bits == 64u) {
                    llvm::IRBuilder<> builder{sext};
                    sext->replaceAllUsesWith(
                        pack_bool_vector_to_legal_int(builder, vec, dst_bits, true));
                    sext->eraseFromParent();
                }
            }
        }
        if (!bc->use_empty() &&
            (n == 8u || n == 16u || n == 32u || n == 64u)) {
            llvm::IRBuilder<> builder{bc};
            bc->replaceAllUsesWith(
                pack_bool_vector_to_legal_int(builder, vec, n, false));
        }
        LUISA_ASSERT(
            bc->use_empty(),
            "Unhandled Metal AIR <{} x i1> to i{} bitcast consumer.",
            n, bc->getDestTy()->getIntegerBitWidth());
        bc->eraseFromParent();
    }

    for (auto *bc : int_to_bool_casts) {
        auto *dst_vec = llvm::cast<llvm::FixedVectorType>(bc->getDestTy());
        auto n = static_cast<unsigned>(dst_vec->getNumElements());
        llvm::IRBuilder<> builder{bc};
        auto *src = bc->getOperand(0u);
        llvm::Value *words_vec = nullptr;
        llvm::Value *scalar_bits = nullptr;
        unsigned scalar_bits_width = 0u;

        if (n >= 64u && n % 32u == 0u) {
            auto num_words = n / 32u;
            words_vec = builder.CreateBitCast(
                src, llvm::FixedVectorType::get(builder.getInt32Ty(), num_words));
        } else {
            auto *bits = src;
            if (!bits->getType()->isIntegerTy()) {
                bits = builder.CreateBitCast(
                    bits, llvm::Type::getIntNTy(builder.getContext(), n));
            }
            if (auto *trunc = llvm::dyn_cast<llvm::TruncInst>(bits)) {
                auto src_bits = trunc->getSrcTy()->getIntegerBitWidth();
                if (src_bits == 8u || src_bits == 16u ||
                    src_bits == 32u || src_bits == 64u) {
                    bits = trunc->getOperand(0u);
                }
            }
            auto bits_width = bits->getType()->getIntegerBitWidth();
            if (bits_width != 8u && bits_width != 16u &&
                bits_width != 32u && bits_width != 64u) {
                auto legal_bits = bits_width <= 32u ? 32u : 64u;
                bits = builder.CreateZExt(
                    bits, llvm::Type::getIntNTy(builder.getContext(), legal_bits));
                bits_width = legal_bits;
            }
            scalar_bits = bits;
            scalar_bits_width = bits_width;
        }

        auto extract_bit_at = [&](llvm::IRBuilder<> &b, llvm::Value *idx_val) -> llvm::Value * {
            if (words_vec != nullptr) {
                auto *idx32 = b.CreateZExtOrTrunc(idx_val, b.getInt32Ty());
                auto *word_idx = b.CreateLShr(idx32, b.getInt32(5u));
                auto *bit_idx = b.CreateAnd(idx32, b.getInt32(31u));
                auto *word = b.CreateExtractElement(words_vec, word_idx);
                auto *mask = b.CreateShl(b.getInt32(1u), bit_idx);
                return b.CreateICmpNE(b.CreateAnd(word, mask), b.getInt32(0u));
            }
            auto *int_ty = llvm::Type::getIntNTy(b.getContext(), scalar_bits_width);
            auto *idx_w = b.CreateZExtOrTrunc(idx_val, int_ty);
            auto *mask = b.CreateShl(llvm::ConstantInt::get(int_ty, 1u), idx_w);
            return b.CreateICmpNE(
                b.CreateAnd(scalar_bits, mask), llvm::ConstantInt::get(int_ty, 0u));
        };

        llvm::SmallVector<llvm::User *, 8u> users(bc->users());
        for (auto *user : users) {
            if (auto *ee = llvm::dyn_cast<llvm::ExtractElementInst>(user)) {
                if (ee->getVectorOperand() == bc) {
                    llvm::IRBuilder<> ee_builder{ee};
                    ee->replaceAllUsesWith(extract_bit_at(ee_builder, ee->getIndexOperand()));
                    ee->eraseFromParent();
                }
            } else if (auto *sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(user)) {
                auto *sv_ty = llvm::dyn_cast<llvm::FixedVectorType>(sv->getType());
                if (sv_ty != nullptr && sv_ty->getNumElements() <= 4u &&
                    sv->getOperand(0u) == bc &&
                    llvm::isa<llvm::UndefValue>(sv->getOperand(1u))) {
                    llvm::IRBuilder<> sv_builder{sv};
                    llvm::Value *narrow = llvm::PoisonValue::get(sv_ty);
                    auto mask = sv->getShuffleMask();
                    for (unsigned i = 0u; i < mask.size(); ++i) {
                        if (mask[i] >= 0) {
                            auto *lane = extract_bit_at(
                                sv_builder, sv_builder.getInt32(static_cast<uint32_t>(mask[i])));
                            narrow = sv_builder.CreateInsertElement(
                                narrow, lane, static_cast<uint64_t>(i));
                        }
                    }
                    sv->replaceAllUsesWith(narrow);
                    sv->eraseFromParent();
                }
            }
        }

        if (!bc->use_empty()) {
            LUISA_ASSERT(
                n <= 4u,
                "Unhandled wide Metal AIR <{} x i1> bitcast consumer.", n);
            llvm::Value *vec = llvm::PoisonValue::get(dst_vec);
            for (auto i = 0u; i < n; i++) {
                auto *lane = extract_bit_at(builder, builder.getInt32(i));
                vec = builder.CreateInsertElement(
                    vec, lane, static_cast<uint64_t>(i));
            }
            bc->replaceAllUsesWith(vec);
        }
        bc->eraseFromParent();
    }

    for (auto &function : module) {
        if (!function.isDeclaration() &&
            function.getFnAttribute("unsafe-fp-math").getValueAsString() == "true") {
            function.addFnAttr("no-infs-fp-math", "true");
            function.addFnAttr("no-nans-fp-math", "true");
            for (auto &block : function) {
                for (auto &inst : block) {
                    if (llvm::isa<llvm::FPMathOperator>(&inst)) {
                        inst.setFast(true);
                    }
                }
            }
        }
    }
}

struct AIRWideVectorLoadStoreLegalizePass : llvm::PassInfoMixin<AIRWideVectorLoadStoreLegalizePass> {
    llvm::PreservedAnalyses run(llvm::Function &function, llvm::FunctionAnalysisManager &) {
        const auto &dl = function.getDataLayout();
        llvm::SmallVector<llvm::LoadInst *, 8u> wide_loads;
        llvm::SmallVector<llvm::StoreInst *, 8u> wide_stores;
        for (auto &block : function) {
            for (auto &inst : block) {
                if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(ld->getType());
                        vt != nullptr && vt->getNumElements() > 4u) {
                        wide_loads.emplace_back(ld);
                    }
                } else if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                    if (auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(st->getValueOperand()->getType());
                        vt != nullptr && vt->getNumElements() > 4u) {
                        wide_stores.emplace_back(st);
                    }
                }
            }
        }
        if (wide_loads.empty() && wide_stores.empty()) {
            return llvm::PreservedAnalyses::all();
        }
        for (auto *st : wide_stores) {
            auto *val = st->getValueOperand();
            auto *vt = llvm::cast<llvm::FixedVectorType>(val->getType());
            auto *elem_ty = vt->getElementType();
            auto n = static_cast<unsigned>(vt->getNumElements());
            auto elem_bytes = static_cast<uint64_t>(dl.getTypeStoreSize(elem_ty));
            auto base_align = st->getAlign();
            auto addr_space = st->getPointerAddressSpace();
            llvm::IRBuilder<> builder{st};
            for (unsigned offset = 0u; offset < n;) {
                unsigned width = (n - offset >= 4u) ? 4u : ((n - offset >= 2u) ? 2u : 1u);
                auto byte_offset = static_cast<uint64_t>(offset) * elem_bytes;
                auto *ptr = offset == 0u ?
                                st->getPointerOperand() :
                                builder.CreateInBoundsGEP(
                                    builder.getInt8Ty(), st->getPointerOperand(),
                                    builder.getInt64(byte_offset));
                auto chunk_align = llvm::commonAlignment(base_align, byte_offset);
                if (width == 1u) {
                    auto *lane = builder.CreateExtractElement(val, static_cast<uint64_t>(offset));
                    auto *ns = builder.CreateAlignedStore(lane, ptr, chunk_align, st->isVolatile());
                    (void)ns;
                } else {
                    auto *chunk_ty = llvm::FixedVectorType::get(elem_ty, width);
                    llvm::Value *chunk = llvm::PoisonValue::get(chunk_ty);
                    for (unsigned k = 0u; k < width; ++k) {
                        auto *lane = builder.CreateExtractElement(val, static_cast<uint64_t>(offset + k));
                        chunk = builder.CreateInsertElement(chunk, lane, static_cast<uint64_t>(k));
                    }
                    auto *ns = builder.CreateAlignedStore(chunk, ptr, chunk_align, st->isVolatile());
                    (void)ns;
                }
                offset += width;
                (void)addr_space;
            }
            st->eraseFromParent();
        }
        for (auto *ld : wide_loads) {
            auto *vt = llvm::cast<llvm::FixedVectorType>(ld->getType());
            auto *elem_ty = vt->getElementType();
            auto n = static_cast<unsigned>(vt->getNumElements());
            auto elem_bytes = static_cast<uint64_t>(dl.getTypeStoreSize(elem_ty));
            auto base_align = ld->getAlign();
            auto *inv_md = ld->getMetadata(llvm::LLVMContext::MD_invariant_load);
            llvm::IRBuilder<> builder{ld};
            llvm::SmallVector<llvm::Value *, 16u> lanes(n, nullptr);
            for (unsigned offset = 0u; offset < n;) {
                unsigned width = (n - offset >= 4u) ? 4u : ((n - offset >= 2u) ? 2u : 1u);
                auto byte_offset = static_cast<uint64_t>(offset) * elem_bytes;
                auto *ptr = offset == 0u ?
                                ld->getPointerOperand() :
                                builder.CreateInBoundsGEP(
                                    builder.getInt8Ty(), ld->getPointerOperand(),
                                    builder.getInt64(byte_offset));
                auto chunk_align = llvm::commonAlignment(base_align, byte_offset);
                if (width == 1u) {
                    auto *nl = builder.CreateAlignedLoad(elem_ty, ptr, chunk_align, ld->isVolatile());
                    if (inv_md && !ld->isVolatile()) {
                        nl->setMetadata(llvm::LLVMContext::MD_invariant_load, inv_md);
                    }
                    lanes[offset] = nl;
                } else {
                    auto *chunk_ty = llvm::FixedVectorType::get(elem_ty, width);
                    auto *nl = builder.CreateAlignedLoad(chunk_ty, ptr, chunk_align, ld->isVolatile());
                    if (inv_md && !ld->isVolatile()) {
                        nl->setMetadata(llvm::LLVMContext::MD_invariant_load, inv_md);
                    }
                    for (unsigned k = 0u; k < width; ++k) {
                        lanes[offset + k] = builder.CreateExtractElement(nl, static_cast<uint64_t>(k));
                    }
                }
                offset += width;
            }
            llvm::Value *rebuilt = llvm::PoisonValue::get(vt);
            for (unsigned i = 0u; i < n; ++i) {
                rebuilt = builder.CreateInsertElement(rebuilt, lanes[i], static_cast<uint64_t>(i));
            }
            ld->replaceAllUsesWith(rebuilt);
            ld->eraseFromParent();
        }
        return llvm::PreservedAnalyses::none();
    }
};

void optimize_llvm_module(llvm::Module &module) noexcept {
    // LLVM creates globals for transformations such as switch-to-lookup using
    // the module's default global address space. AIR's ordinary address space
    // is thread-local, so such definitions cannot be linked there. Tell the
    // optimizer to create its immutable tables in AIR constant storage (2).
    // Existing globals have explicit address spaces and are not changed. Keep
    // the public/native-include data layout unchanged outside optimization.
    auto original_data_layout = module.getDataLayoutStr();
    module.setDataLayout(original_data_layout + "-G2");
    llvm::LoopAnalysisManager loop_analysis;
    llvm::FunctionAnalysisManager function_analysis;
    llvm::CGSCCAnalysisManager cgscc_analysis;
    llvm::ModuleAnalysisManager module_analysis;
    llvm::PipelineTuningOptions tuning;
    // Apple metalfe keeps ordinary constant-trip loops in AIR and leaves the
    // final GPU compiler to choose its machine-level policy. Full LLVM loop
    // unrolling substantially increased AIR size and register pressure for
    // arithmetic kernels, so keep the same division of responsibility here.
    tuning.LoopUnrolling = false;
    auto pass_builder = luisa::compute::detail::make_llvm_pass_builder(
        module.getContext(), nullptr, tuning);
    const bool enable_lsv = []() noexcept {
        if (const auto *env = std::getenv("LUISA_METAL4_ENABLE_LSV")) {
            return luisa::string_view{env} != "0";
        }
        return false;
    }();
    if (enable_lsv) {
        pass_builder.registerVectorizerStartEPCallback(
            [](llvm::FunctionPassManager &fpm, llvm::OptimizationLevel) {
                fpm.addPass(llvm::LoadStoreVectorizerPass());
                fpm.addPass(AIRWideVectorLoadStoreLegalizePass{});
                fpm.addPass(llvm::InstCombinePass());
            });
    }
    pass_builder.registerModuleAnalyses(module_analysis);
    pass_builder.registerCGSCCAnalyses(cgscc_analysis);
    pass_builder.registerFunctionAnalyses(function_analysis);
    pass_builder.registerLoopAnalyses(loop_analysis);
    pass_builder.crossRegisterProxies(
        loop_analysis, function_analysis, cgscc_analysis, module_analysis);
    auto pipeline = pass_builder.buildPerModuleDefaultPipeline(
        llvm::OptimizationLevel::O2);
    pipeline.run(module, module_analysis);
    lower_llvm_post_opt_for_air(module);
    // Normalize non-entry helpers surviving optimization (e.g. NoInline callables):
    // LLVM O2 promotes private helpers to fastcc and may attach fast-math flags to
    // aggregate-returning calls, both of which LLVM 14 / Metal AIR rejects.
    for (auto &function : module) {
        if (function.isDeclaration()) { continue; }
        if (function.getCallingConv() != llvm::CallingConv::C) {
            function.setCallingConv(llvm::CallingConv::C);
        }
        if (function.hasPrivateLinkage()) {
            function.setLinkage(llvm::GlobalValue::InternalLinkage);
        }
        for (auto &block : function) {
            for (auto &inst : block) {
                if (auto *call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
                    if (call->getCallingConv() != llvm::CallingConv::C) {
                        call->setCallingConv(llvm::CallingConv::C);
                    }
                }
                if (llvm::isa<llvm::FPMathOperator>(&inst) &&
                    !inst.getType()->isFPOrFPVectorTy() &&
                    inst.getFastMathFlags().any()) {
                    inst.copyFastMathFlags(llvm::FastMathFlags{});
                }
            }
        }
    }
    module.setDataLayout(original_data_layout);
}

void verify_llvm_module(const llvm::Module &module, luisa::string_view phase) noexcept {
    std::string error;
    llvm::raw_string_ostream stream{error};
    if (llvm::verifyModule(module, &stream)) {
        stream.flush();
        LUISA_ERROR_WITH_LOCATION("Invalid Metal LLVM IR after {}: {}", phase, error);
    }
}

[[nodiscard]] bool dump_llvm_enabled() noexcept {
    if (auto value = std::getenv("LUISA_DUMP_LLVM_IR")) {
        return luisa::string_view{value} != "0";
    }
    return false;
}

void dump_llvm_module(const llvm::Module &module, luisa::string_view path) noexcept {
    std::error_code error;
    llvm::raw_fd_ostream stream{llvm::StringRef{path.data(), path.size()}, error};
    if (error) {
        LUISA_WARNING_WITH_LOCATION("Failed to dump Metal LLVM IR to '{}': {}.",
                                    path, error.message());
        return;
    }
    module.print(stream, nullptr, false, true);
}

struct AIRCodegenEntry {
    std::vector<std::byte> bitcode;
    luisa::vector<std::vector<std::byte>> intersection_bitcodes;
    luisa::vector<std::pair<luisa::string, luisa::string>> format_types;
    luisa::vector<luisa::string> intersection_functions;
    size_t root_argument_size;
};

[[nodiscard]] AIRCodegenEntry codegen_entry(
    const xir::Module &module, const MetalCodegenLLVMConfig &base_config,
    MetalAIRKernelEntry entry, luisa::string_view dump_suffix) noexcept {
    auto optimize_ray_query_dynamic_force_opaque =
        [](llvm::Module &mod,
           luisa::span<const luisa::string> intersection_functions) noexcept {
            if (intersection_functions.empty()) { return; }
            if (const auto *env = std::getenv("LUISA_METAL4_DISABLE_DYN_FORCE_OPAQUE");
                env != nullptr && luisa::string_view{env} != "0") {
                return;
            }
            const auto &dl = mod.getDataLayout();
            auto is_constant_opaque_commit =
                [](const llvm::Function &fn, bool accept_any) noexcept {
                    if (fn.size() != 1u) { return false; }
                    for (const auto &inst : fn.front()) {
                        if (inst.mayWriteToMemory() ||
                            llvm::isa<llvm::CallBase>(&inst)) {
                            return false;
                        }
                    }
                    const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(
                        fn.front().getTerminator());
                    if (ret == nullptr) { return false; }
                    const auto *rv = llvm::dyn_cast_or_null<llvm::Constant>(
                        ret->getReturnValue());
                    if (rv == nullptr) { return false; }
                    const auto *acc = llvm::dyn_cast_or_null<llvm::ConstantInt>(
                        rv->getAggregateElement(0u));
                    const auto *cont = llvm::dyn_cast_or_null<llvm::ConstantInt>(
                        rv->getAggregateElement(1u));
                    return acc != nullptr && acc->isOne() &&
                           cont != nullptr && (accept_any || cont->isOne());
                };

            if (intersection_functions.size() % 2u != 0u) { return; }
            for (size_t idx = 0u; idx * 2u + 1u < intersection_functions.size(); ++idx) {
                auto *surf_fn = mod.getFunction(
                    llvm::StringRef{intersection_functions[idx * 2u].data(),
                                    intersection_functions[idx * 2u].size()});
                auto *proc_fn = mod.getFunction(
                    llvm::StringRef{intersection_functions[idx * 2u + 1u].data(),
                                    intersection_functions[idx * 2u + 1u].size()});
                if (surf_fn == nullptr || surf_fn->isDeclaration() ||
                    surf_fn->arg_size() == 0u ||
                    proc_fn == nullptr || proc_fn->isDeclaration() ||
                    proc_fn->arg_size() != 0u) {
                    continue;
                }
                bool has_writes = false;
                for (const auto &bb : *surf_fn) {
                    for (const auto &inst : bb) {
                        if (inst.mayWriteToMemory()) {
                            has_writes = true;
                            break;
                        }
                    }
                    if (has_writes) { break; }
                }
                if (has_writes) { continue; }

                auto prefix = luisa::format("ray.query.payload.{}", idx);
                llvm::CallInst *matched_call = nullptr;
                llvm::AllocaInst *matched_alloca = nullptr;
                bool ambiguous = false;
                for (auto &fn : mod) {
                    if (fn.isDeclaration() || &fn == surf_fn || &fn == proc_fn) {
                        continue;
                    }
                    for (auto &bb : fn) {
                        for (auto &inst : bb) {
                            auto *ci = llvm::dyn_cast<llvm::CallInst>(&inst);
                            if (ci == nullptr || ci->arg_size() < 20u) { continue; }
                            auto *callee = ci->getCalledFunction();
                            if (callee == nullptr ||
                                !callee->getName().starts_with("air.intersect.")) {
                                continue;
                            }
                            auto payload_arg_idx = static_cast<unsigned>(
                                ci->arg_size() - 13u);
                            auto *base = ci->getArgOperand(payload_arg_idx)
                                             ->stripPointerCasts();
                            auto *ai = llvm::dyn_cast<llvm::AllocaInst>(base);
                            if (ai == nullptr) { continue; }
                            auto name = ai->getName();
                            llvm::StringRef prefix_ref{prefix.data(), prefix.size()};
                            if (name == prefix_ref ||
                                (name.starts_with(prefix_ref) &&
                                 name[prefix_ref.size()] == '.')) {
                                if (matched_call != nullptr) {
                                    ambiguous = true;
                                } else {
                                    matched_call = ci;
                                    matched_alloca = ai;
                                }
                            }
                        }
                    }
                }
                if (ambiguous || matched_call == nullptr || matched_alloca == nullptr) {
                    continue;
                }
                auto payload_arg_idx = static_cast<unsigned>(
                    matched_call->arg_size() - 13u);
                auto force_opaque_idx = payload_arg_idx + 6u;
                auto accept_any_idx = static_cast<unsigned>(
                    matched_call->arg_size() - 1u);
                auto *fo_const = llvm::dyn_cast<llvm::ConstantInt>(
                    matched_call->getArgOperand(force_opaque_idx));
                auto *aa_const = llvm::dyn_cast<llvm::ConstantInt>(
                    matched_call->getArgOperand(accept_any_idx));
                if (fo_const == nullptr || aa_const == nullptr) {
                    continue;
                }
                const auto orig_fo = fo_const->getZExtValue();
                if (orig_fo != 0u && orig_fo != 2u) {
                    continue;
                }
                const bool accept_any = aa_const->isOne();
                if (is_constant_opaque_commit(*surf_fn, accept_any)) {
                    llvm::IRBuilder<> b{matched_call};
                    matched_call->setArgOperand(force_opaque_idx, b.getInt32(1u));
                    continue;
                }

                // Collect candidate i8 stores into matched_alloca preceding matched_call.
                llvm::SmallVector<std::pair<int64_t, llvm::Value *>, 4u> bool_stores;
                llvm::SmallVector<int64_t, 4u> seen_offsets;
                for (auto it = llvm::BasicBlock::reverse_iterator(matched_call->getIterator());
                     it != matched_call->getParent()->rend(); ++it) {
                    auto &prev = *it;
                    if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&prev)) {
                        if (st->isVolatile()) { break; }
                        llvm::APInt off(
                            dl.getIndexTypeSizeInBits(st->getPointerOperandType()), 0u);
                        auto *base = st->getPointerOperand()
                                         ->stripAndAccumulateConstantOffsets(dl, off, true);
                        if (base == matched_alloca) {
                            auto byte_off = off.getSExtValue();
                            if (std::find(seen_offsets.begin(), seen_offsets.end(),
                                          byte_off) == seen_offsets.end()) {
                                seen_offsets.push_back(byte_off);
                                auto *val = st->getValueOperand();
                                if ((val->getType()->isIntegerTy(1u) ||
                                     val->getType()->isIntegerTy(8u)) &&
                                    !llvm::isa<llvm::Constant>(val)) {
                                    bool_stores.emplace_back(byte_off, val);
                                }
                            }
                        }
                    } else if (prev.mayWriteToMemory()) {
                        break;
                    }
                }
                if (bool_stores.empty()) { continue; }

                bool applied = false;
                for (auto [byte_off, val_i8] : bool_stores) {
                    for (uint8_t c : {uint8_t{1u}, uint8_t{0u}}) {
                        llvm::ValueToValueMapTy vmap;
                        auto *cloned = llvm::CloneFunction(surf_fn, vmap);
                        cloned->setLinkage(llvm::GlobalValue::InternalLinkage);
                        auto *cloned_payload = cloned->getArg(0u);
                        llvm::SmallVector<llvm::LoadInst *, 4u> matching_loads;
                        for (auto &bb : *cloned) {
                            for (auto &inst : bb) {
                                auto *ld = llvm::dyn_cast<llvm::LoadInst>(&inst);
                                if (ld == nullptr || ld->isVolatile() ||
                                    (!ld->getType()->isIntegerTy(1u) &&
                                     !ld->getType()->isIntegerTy(8u))) {
                                    continue;
                                }
                                llvm::APInt off(
                                    dl.getIndexTypeSizeInBits(ld->getPointerOperandType()),
                                    0u);
                                auto *base =
                                    ld->getPointerOperand()
                                        ->stripAndAccumulateConstantOffsets(dl, off, true);
                                if (base == cloned_payload &&
                                    off.getSExtValue() == byte_off) {
                                    matching_loads.push_back(ld);
                                }
                            }
                        }
                        if (matching_loads.empty()) {
                            cloned->eraseFromParent();
                            continue;
                        }
                        for (auto *ld : matching_loads) {
                            ld->replaceAllUsesWith(
                                llvm::ConstantInt::get(ld->getType(), c));
                            ld->eraseFromParent();
                        }
                        {
                            llvm::LoopAnalysisManager lam;
                            llvm::FunctionAnalysisManager fam;
                            llvm::CGSCCAnalysisManager cgam;
                            llvm::ModuleAnalysisManager mam;
                            auto pb = luisa::compute::detail::make_llvm_pass_builder(
                                mod.getContext(), nullptr);
                            pb.registerModuleAnalyses(mam);
                            pb.registerCGSCCAnalyses(cgam);
                            pb.registerFunctionAnalyses(fam);
                            pb.registerLoopAnalyses(lam);
                            pb.crossRegisterProxies(lam, fam, cgam, mam);
                            llvm::FunctionPassManager fpm;
                            fpm.addPass(llvm::InstCombinePass());
                            fpm.addPass(llvm::SimplifyCFGPass());
                            fpm.addPass(llvm::InstCombinePass());
                            fpm.addPass(llvm::SimplifyCFGPass());
                            fpm.run(*cloned, fam);
                        }
                        const bool ok = is_constant_opaque_commit(*cloned, accept_any);
                        cloned->eraseFromParent();
                        if (!ok) { continue; }

                        llvm::IRBuilder<> b{matched_call};
                        llvm::Value *cond = nullptr;
                        if (val_i8->getType()->isIntegerTy(1u)) {
                            cond = c == 1u ? val_i8 :
                                             b.CreateXor(val_i8, b.getTrue());
                        } else {
                            cond = c == 1u ?
                                       b.CreateICmpNE(val_i8, b.getInt8(0u)) :
                                       b.CreateICmpEQ(val_i8, b.getInt8(0u));
                        }
                        auto *dyn_fo = b.CreateSelect(
                            cond, b.getInt32(1u),
                            b.getInt32(static_cast<uint32_t>(orig_fo)));
                        matched_call->setArgOperand(force_opaque_idx, dyn_fo);

                        // In surf_fn (invoked only when !cond), fold load to (1 - c).
                        auto *surf_payload = surf_fn->getArg(0u);
                        llvm::SmallVector<llvm::LoadInst *, 4u> real_loads;
                        for (auto &bb : *surf_fn) {
                            for (auto &inst : bb) {
                                auto *ld = llvm::dyn_cast<llvm::LoadInst>(&inst);
                                if (ld == nullptr || ld->isVolatile() ||
                                    (!ld->getType()->isIntegerTy(1u) &&
                                     !ld->getType()->isIntegerTy(8u))) {
                                    continue;
                                }
                                llvm::APInt off(
                                    dl.getIndexTypeSizeInBits(ld->getPointerOperandType()),
                                    0u);
                                auto *base =
                                    ld->getPointerOperand()
                                        ->stripAndAccumulateConstantOffsets(dl, off, true);
                                if (base == surf_payload &&
                                    off.getSExtValue() == byte_off) {
                                    real_loads.push_back(ld);
                                }
                            }
                        }
                        for (auto *ld : real_loads) {
                            ld->replaceAllUsesWith(
                                llvm::ConstantInt::get(ld->getType(), 1u - c));
                            ld->eraseFromParent();
                        }
                        applied = true;
                        break;
                    }
                    if (applied) { break; }
                }
            }
        };

    auto config = base_config;
    config.entry = entry;
    auto result = luisa_compute_metal_codegen_llvm(module, config);
    LUISA_ASSERT(result.module, "Metal XIR to LLVM code generation failed.");
    verify_llvm_module(*result.module, "XIR translation");
    optimize_llvm_module(*result.module);
    optimize_ray_query_dynamic_force_opaque(
        *result.module, result.intersection_functions);
    verify_llvm_module(*result.module, "LLVM optimization");
    if (dump_llvm_enabled()) {
        auto path = luisa::format("{}.{}.ll", base_config.source_file, dump_suffix);
        dump_llvm_module(*result.module, path);
    }
    luisa::vector<std::vector<std::byte>> intersection_bitcodes;
    intersection_bitcodes.reserve(result.intersection_functions.size());
    for (auto &&entry_name : result.intersection_functions) {
        auto intersection_module = llvm::CloneModule(*result.module);
        if (auto metadata = intersection_module->getNamedMetadata(
                "air.intersection")) {
            llvm::MDNode *selected_operand = nullptr;
            for (auto i = 0u; i < metadata->getNumOperands(); i++) {
                auto operand = metadata->getOperand(i);
                auto value = llvm::dyn_cast<llvm::ValueAsMetadata>(
                    operand->getOperand(0u));
                auto function = value == nullptr ? nullptr :
                                                     llvm::dyn_cast<llvm::Function>(
                                                         value->getValue());
                if (function != nullptr &&
                    function->getName() == entry_name) {
                    selected_operand = operand;
                    break;
                }
            }
            metadata->clearOperands();
            LUISA_ASSERT(selected_operand != nullptr,
                         "Missing AIR intersection metadata for '{}'.",
                         entry_name);
            metadata->addOperand(selected_operand);
        }
        if (auto metadata = intersection_module->getNamedMetadata(
                "air.kernel")) {
            metadata->clearOperands();
        }
        for (auto &function : *intersection_module) {
            if (!function.isDeclaration() &&
                function.getName() != entry_name) {
                function.setLinkage(llvm::GlobalValue::InternalLinkage);
            }
        }
        optimize_llvm_module(*intersection_module);
        verify_llvm_module(*intersection_module,
                           "intersection module extraction");
        if (dump_llvm_enabled()) {
            auto path = luisa::format(
                "{}.{}.{}.ll", base_config.source_file,
                dump_suffix, entry_name);
            dump_llvm_module(*intersection_module, path);
        }
        intersection_bitcodes.emplace_back(
            llvm_downgrade_to_14(std::move(intersection_module)));
    }
    if (auto metadata = result.module->getNamedMetadata(
            "air.intersection")) {
        metadata->clearOperands();
    }
    for (auto &&entry_name : result.intersection_functions) {
        if (auto intersection = result.module->getFunction(entry_name)) {
            intersection->eraseFromParent();
        }
    }
    return {.bitcode = llvm_downgrade_to_14(std::move(result.module)),
            .intersection_bitcodes = std::move(intersection_bitcodes),
            .format_types = std::move(result.format_types),
            .intersection_functions =
                std::move(result.intersection_functions),
            .root_argument_size = result.root_argument_size};
}

struct RasterAIRCodegenEntry {
    std::vector<std::byte> bitcode;
    size_t root_argument_size;
    uint32_t fragment_output_count;
};

[[nodiscard]] RasterAIRCodegenEntry codegen_raster_entry(
    const xir::Module &module, MetalCodegenLLVMConfig config,
    luisa::string_view dump_suffix) noexcept {
    luisa::string unsupported_reason;
    LUISA_ASSERT(
        luisa_compute_metal_codegen_llvm_supported(
            module, config, &unsupported_reason),
        "Metal raster XIR is unsupported by the AIR emitter: {}",
        unsupported_reason);
    auto result = luisa_compute_metal_codegen_llvm(module, config);
    LUISA_ASSERT(result.module,
                 "Metal raster XIR to LLVM code generation failed.");
    verify_llvm_module(*result.module, "raster XIR translation");
    optimize_llvm_module(*result.module);
    verify_llvm_module(*result.module, "raster LLVM optimization");
    if (dump_llvm_enabled()) {
        auto path = luisa::format("{}.{}.ll", config.source_file, dump_suffix);
        dump_llvm_module(*result.module, path);
    }
    return {
        .bitcode = llvm_downgrade_to_14(std::move(result.module)),
        .root_argument_size = result.root_argument_size,
        .fragment_output_count = result.fragment_output_count};
}

[[nodiscard]] const xir::RasterStageFunction *find_raster_stage(
    const xir::Module &module, xir::RasterStage expected) noexcept {
    const xir::RasterStageFunction *result = nullptr;
    for (auto function : module.function_list()) {
        if (!function->isa<xir::RasterStageFunction>()) { continue; }
        auto stage = static_cast<const xir::RasterStageFunction *>(function);
        LUISA_ASSERT(result == nullptr,
                     "Metal raster AIR module contains multiple stage entries.");
        LUISA_ASSERT(stage->stage() == expected,
                     "Metal raster AIR module has the wrong stage identity.");
        result = stage;
    }
    LUISA_ASSERT(result != nullptr,
                 "Metal raster AIR module has no stage entry.");
    return result;
}

}// namespace

MetalAIRTarget metal_air_target_for_ios(
    MetalAIRVersion operating_system_version,
    MetalAIRVersion sdk_version) noexcept {
    LUISA_ASSERT(operating_system_version.major >= 16u,
                 "Metal AIR iOS target requires iOS 16 or newer.");
    LUISA_ASSERT(!version_less(sdk_version, operating_system_version),
                 "Metal AIR iOS SDK {}.{}.{} is older than deployment target {}.{}.{}.",
                 sdk_version.major, sdk_version.minor, sdk_version.patch,
                 operating_system_version.major,
                 operating_system_version.minor,
                 operating_system_version.patch);
    return {
        .platform = MetalAIRPlatform::IOS,
        .operating_system_version = operating_system_version,
        .sdk_version = sdk_version};
}

MetalAIRTarget metal_air_target_for_current_device() noexcept {
#if defined(LUISA_PLATFORM_IOS) && LUISA_PLATFORM_IOS
    auto operating_system_version = host_ios_version();
    auto sdk_version = sdk_ios_version();
    // A signed application built with (for example) the iOS 26.4 SDK must
    // continue to generate AIR after the device receives an iOS 26.6 update.
    // The current device proves that its own minor/patch target is executable;
    // reject only a newer OS major, whose AIR/language ABI may be unknown to
    // this SDK and emitter. Explicit cross-target AOT retains the stricter
    // full-version ordering in metal_air_target_for_ios().
    LUISA_ASSERT(
        current_device_sdk_compatible(
            operating_system_version, sdk_version),
        "Metal AIR generation on iOS {}.{}.{} requires an SDK with major "
        "version {} or newer, but SDK {}.{}.{} is linked.",
        operating_system_version.major,
        operating_system_version.minor,
        operating_system_version.patch,
        operating_system_version.major,
        sdk_version.major,
        sdk_version.minor,
        sdk_version.patch);
    return {
        .platform = MetalAIRPlatform::IOS,
        .operating_system_version = operating_system_version,
        .sdk_version = sdk_version};
#else
    return {
        .platform = MetalAIRPlatform::MACOS,
        .operating_system_version = host_macos_version(),
        .sdk_version = sdk_macos_version()};
#endif
}

MetalCodegenLLVMConfig metal_air_codegen_config(
    const MetalAIRTarget &target,
    luisa::string source_file) noexcept {
    auto platform_version = target.operating_system_version;
    return {
        .platform = target.platform,
        .platform_version = platform_version,
        .sdk_version = target.sdk_version,
        .air_version = air_version_for_target(
            target.platform, platform_version.major),
        .metal_version = metal_version_for_target(
            target.platform, platform_version.major),
        .source_file = std::move(source_file)};
}

MetalAIRCodegenResult
metal_codegen_air(const xir::Module &module, const ShaderOption &option) noexcept {
    return metal_codegen_air(
        module, option, metal_air_target_for_current_device());
}

MetalAIRCodegenResult metal_codegen_air(
    const xir::Module &module, const ShaderOption &option,
    const MetalAIRTarget &target) noexcept {
    auto verification = xir::xir_verify_module(
        &module, {.require_reachable_blocks = true});
    if (!verification.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Invalid XIR at Metal LLVM handoff: {} ({} error(s) total).",
            verification.errors.front().message,
            verification.errors.size());
    }
    auto source_file = option.name;
    if (source_file.empty()) {
        source_file = module.name().value_or("kernel");
    }
    auto config = metal_air_codegen_config(
        target, std::move(source_file));
    config.native_include = option.native_include;
    config.enable_fast_math = option.enable_fast_math;
    config.enable_extended_accel_limits =
        option.enable_extended_accel_limits;
    config.entry = MetalAIRKernelEntry::DIRECT;
    luisa::string unsupported_reason;
    LUISA_ASSERT(
        luisa_compute_metal_codegen_llvm_supported(
            module, config, &unsupported_reason),
        "Metal compute XIR is unsupported by the AIR emitter: {}",
        unsupported_reason);
    auto direct = codegen_entry(
        module, config, MetalAIRKernelEntry::DIRECT, "direct.air");
    auto indirect = codegen_entry(
        module, config, MetalAIRKernelEntry::INDIRECT, "indirect.air");
    LUISA_ASSERT(direct.format_types == indirect.format_types,
                 "Metal AIR direct and indirect printer format tables differ.");
    LUISA_ASSERT(direct.root_argument_size == indirect.root_argument_size,
                 "Metal AIR direct and indirect root argument layouts differ.");
    LUISA_ASSERT(
        direct.intersection_functions == indirect.intersection_functions,
        "Metal AIR direct and indirect intersection function tables differ.");

    auto library_target = metallib_target_for_air(target);
    luisa::vector<MetalLibFunction> functions;
    functions.reserve(2u + direct.intersection_functions.size());
    functions.emplace_back(MetalLibFunction{
        "kernel_main", direct.bitcode, MetalLibProgramType::KERNEL});
    functions.emplace_back(MetalLibFunction{
        "kernel_main_indirect", indirect.bitcode,
        MetalLibProgramType::KERNEL});
    for (auto i = 0u; i < direct.intersection_functions.size(); i++) {
        auto &&name = direct.intersection_functions[i];
        functions.emplace_back(MetalLibFunction{
            name, direct.intersection_bitcodes[i],
            MetalLibProgramType::INTERSECTION});
    }
    auto library = make_metallib(library_target, functions);
    luisa::vector<luisa::string_view> entry_points;
    luisa::vector<MetalLibProgramType> program_types;
    entry_points.reserve(functions.size());
    program_types.reserve(functions.size());
    for (auto &&function : functions) {
        entry_points.emplace_back(function.name);
        program_types.emplace_back(function.type);
    }
    LUISA_ASSERT(validate_metallib(library, entry_points, program_types),
                 "Generated Metal library failed structural validation.");
    return {.library = std::move(library),
            .format_types = std::move(direct.format_types),
            .intersection_functions =
                std::move(direct.intersection_functions),
            .root_argument_size = direct.root_argument_size};
}

MetalAIRRasterCodegenResult metal_codegen_air(
    const xir::Module &vertex_module,
    const xir::Module &fragment_module,
    const MeshFormat &mesh_format,
    const ShaderOption &option) noexcept {
    luisa::string mesh_format_reason;
    LUISA_ASSERT(validate_metal_raster_mesh_format(
                     mesh_format, &mesh_format_reason),
                 "Invalid Metal raster mesh format: {}", mesh_format_reason);
    auto verify_stage = [](const xir::Module &module,
                           luisa::string_view name) noexcept {
        auto verification = xir::xir_verify_module(
            &module, {.require_reachable_blocks = true});
        if (!verification.succeeded()) {
            LUISA_ERROR_WITH_LOCATION(
                "Invalid {} XIR at Metal raster LLVM handoff: {} "
                "({} error(s) total).",
                name, verification.errors.front().message,
                verification.errors.size());
        }
    };
    verify_stage(vertex_module, "vertex");
    verify_stage(fragment_module, "fragment");
    auto vertex = find_raster_stage(
        vertex_module, xir::RasterStage::VERTEX);
    auto fragment = find_raster_stage(
        fragment_module, xir::RasterStage::FRAGMENT);
    luisa::vector<const xir::Argument *> vertex_arguments;
    luisa::vector<const xir::Argument *> fragment_arguments;
    for (auto argument : vertex->arguments()) {
        vertex_arguments.emplace_back(argument);
    }
    for (auto argument : fragment->arguments()) {
        fragment_arguments.emplace_back(argument);
    }
    LUISA_ASSERT(!vertex_arguments.empty() && !fragment_arguments.empty(),
                 "Metal raster stages require payload arguments.");
    LUISA_ASSERT(
        vertex->type() == fragment_arguments.front()->type(),
        "Metal raster vertex return and fragment payload types differ.");

    MetalAIRRasterConfig raster_config;
    raster_config.root_arguments.reserve(
        vertex_arguments.size() + fragment_arguments.size() - 2u);
    for (auto argument : luisa::span{vertex_arguments}.subspan(1u)) {
        raster_config.root_arguments.emplace_back(argument);
    }
    auto fragment_root_offset = raster_config.root_arguments.size();
    for (auto argument : luisa::span{fragment_arguments}.subspan(1u)) {
        raster_config.root_arguments.emplace_back(argument);
    }
    raster_config.vertex_attributes.reserve(
        mesh_format.vertex_attribute_count());
    for (auto stream : mesh_format) {
        for (auto attribute : stream) {
            raster_config.vertex_attributes.emplace_back(
                MetalAIRRasterVertexAttribute{
                    .semantic = attribute.type,
                    .format = attribute.format});
        }
    }

    auto target = metal_air_target_for_current_device();
    auto source_file = option.name;
    if (source_file.empty()) { source_file = "raster"; }
    auto base_config = metal_air_codegen_config(target, source_file);
    base_config.native_include = option.native_include;
    base_config.enable_fast_math = option.enable_fast_math;
    base_config.entry = MetalAIRKernelEntry::DIRECT;
    base_config.program = MetalAIRProgram::RASTER_VERTEX;
    base_config.raster = raster_config;
    auto vertex_config = base_config;
    vertex_config.source_file.append(".vertex");
    auto vertex_air = codegen_raster_entry(
        vertex_module, std::move(vertex_config), "air");
    auto fragment_config = base_config;
    fragment_config.source_file.append(".fragment");
    fragment_config.program = MetalAIRProgram::RASTER_FRAGMENT;
    fragment_config.raster.stage_root_argument_offset =
        fragment_root_offset;
    auto fragment_air = codegen_raster_entry(
        fragment_module, std::move(fragment_config), "air");
    LUISA_ASSERT(
        vertex_air.root_argument_size == fragment_air.root_argument_size,
        "Metal raster stage root argument layouts differ.");
    LUISA_ASSERT(vertex_air.fragment_output_count == 0u,
                 "Metal AIR vertex stage unexpectedly reported fragment outputs.");
    LUISA_ASSERT(fragment_air.fragment_output_count <= 8u,
                 "Metal AIR fragment stage reported an invalid output count {}.",
                 fragment_air.fragment_output_count);

    auto library_target = metallib_target_for_air(target);
    std::array functions{
        MetalLibFunction{
            "vertex_main", vertex_air.bitcode,
            MetalLibProgramType::VERTEX},
        MetalLibFunction{
            "fragment_main", fragment_air.bitcode,
            MetalLibProgramType::FRAGMENT}};
    auto library = make_metallib(library_target, functions);
    std::array<luisa::string_view, 2u> entry_points{
        "vertex_main", "fragment_main"};
    constexpr std::array program_types{
        MetalLibProgramType::VERTEX,
        MetalLibProgramType::FRAGMENT};
    LUISA_ASSERT(validate_metallib(library, entry_points, program_types),
                 "Generated Metal raster library failed structural validation.");
    return {
        .library = std::move(library),
        .root_argument_size = vertex_air.root_argument_size,
        .fragment_output_count = fragment_air.fragment_output_count,
        .vertex_entry = "vertex_main",
        .fragment_entry = "fragment_main"};
}

}// namespace luisa::compute::metal
