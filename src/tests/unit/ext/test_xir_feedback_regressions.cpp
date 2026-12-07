// Host-only regression and benchmark test suite for XIR -> DXIL and XIR -> SPIR-V
// compiler defects and scaling issues reported in feedback.
//
// Coverage:
//   Bug 1: lc-dxil-codegen scalarized vector zero() in signed integer vector abs()
//          and unary minus on vectors.
//   Bug 2: lc-dxil-codegen dynamic sub-element indexing on Buffer<T>::atomic
//          (Buffer<uint4>::atomic(i)[dyn], Buffer<Struct>::atomic(i).arr[dyn],
//          and sub-word structured offset verification).
//   Bug 3: lc-spirv convergence preservation across pointer legalization and
//          SYNCHRONIZE_BLOCK UniformMemory visibility semantics.
//   Bug 4: Iterative DFS in XIR BasicBlock traversal and SPIR-V structural
//          closure (no 1 MB stack overflow on 6,000-block chains).
//   Bug 5: glslang SPIR-V disassembler OpFmaKHR support and distinct backend
//          CustomCommandUUID guards.
//   Perf:  restructure_cfg multi-loop scaling and callable size/compile-time checks.

#include "ut/ut.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <SPIRV/disassemble.h>
#include <spirv/unified1/spirv.hpp11>
#include <spirv-tools/libspirv.hpp>

#include <luisa/backends/ext/registry.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/verifier.h>

#include "dxil_codegen/entry.h"
#include "dxil_codegen/target.h"
#include "dxil_test_utils.h"
#include "spirv_codegen/entry.h"
#include "spirv_codegen/optimizer.h"
#include "spirv_codegen/structural_closure.h"
#include "spirv_codegen/utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;

struct FeedbackAtomicArrayStruct {
    uint32_t header;
    std::array<uint32_t, 4u> counters;
};
LUISA_STRUCT(FeedbackAtomicArrayStruct, header, counters) {};

struct FeedbackNestedStrideStruct {
    uint32_t a;
    uint32_t b;
    uint32_t c;
};
LUISA_STRUCT(FeedbackNestedStrideStruct, a, b, c) {};

struct FeedbackOuterStruct {
    uint32_t tag;
    std::array<FeedbackNestedStrideStruct, 4u> items;
};
LUISA_STRUCT(FeedbackOuterStruct, tag, items) {};

namespace {

[[nodiscard]] bool spirv_validates(luisa::span<const uint32_t> words) noexcept {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    return tools.Validate(words.data(), words.size());
}

[[nodiscard]] std::string disassemble_spirv(luisa::span<const uint32_t> words) {
    std::vector<uint32_t> copy(words.begin(), words.end());
    std::ostringstream out;
    spv::Disassemble(out, copy);
    return out.str();
}

[[nodiscard]] lc::spirv::SpirvResult compile_kernel_to_spirv(
    Function kernel,
    ShaderOption option = {},
    lc::spirv::SpirvTargetFeatures features = {}) {
    auto xir_module = luisa::compute::spirv::luisa_spirv_backend_translate_ast_to_xir(
        kernel, option, true);
    expect(xir_module != nullptr);
    return lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
        kernel, xir_module.get(), option, features);
}

// Finds the uint32 constant value for a given SPIR-V result ID in a raw word stream.
[[nodiscard]] bool find_spirv_u32_constant(
    luisa::span<const uint32_t> words, uint32_t id, uint32_t &out_value) noexcept {
    for (size_t i = 5u; i < words.size();) {
        auto wc = words[i] >> 16u;
        auto op = static_cast<spv::Op>(words[i] & 0xffffu);
        if (wc == 0u || wc > words.size() - i) { break; }
        if (op == spv::Op::OpConstant && wc == 4u && words[i + 2u] == id) {
            out_value = words[i + 3u];
            return true;
        }
        i += wc;
    }
    return false;
}

}// namespace

int main() {
    "bug1_dxil_signed_vector_abs_and_unary_minus"_test = [] {
        Kernel1D kernel = [](BufferInt4 in_i4, BufferInt3 in_i3, BufferInt2 in_i2,
                             BufferFloat3 in_f3,
                             BufferInt4 out_i4, BufferInt3 out_i3, BufferInt2 out_i2,
                             BufferFloat3 out_f3) noexcept {
            auto idx = dispatch_x();
            auto v4 = in_i4.read(idx);
            auto v3 = in_i3.read(idx);
            auto v2 = in_i2.read(idx);
            auto f3 = in_f3.read(idx);
            out_i4.write(idx, abs(v4) + (-v4));
            out_i3.write(idx, abs(v3) + (-v3));
            out_i2.write(idx, abs(v2) + (-v2));
            out_f3.write(idx, -f3);
        };
        auto target = lc::dxil::test::make_default_test_target(6u);
        ShaderOption opt{};
        auto result = lc::dxil::compile_dxil(Function{kernel.function().get()}, opt, target);
        if (!result.succeeded()) {
            for (auto &&d : result.diagnostics) {
                LUISA_WARNING("Bug 1 DXIL diagnostic [{}]: {}", d.stage, d.message);
            }
        }
        expect(result.succeeded());
        luisa::string err;
        expect(lc::dxil::test::validate_dxil_container(result.dxil_container, &err)) << err;
    };

    "bug2_dxil_dynamic_subelement_atomic_on_uint4_and_struct_array"_test = [] {
        Kernel1D kernel_uint4 = [](BufferUInt4 buf, BufferUInt indices, BufferUInt out) noexcept {
            auto tid = dispatch_x();
            auto slot = tid >> 2u;
            auto comp = indices.read(tid) & 3u;
            auto prev = buf.atomic(slot)[comp].fetch_add(1u);
            auto cas = buf.atomic(slot)[comp].compare_exchange(prev + 1u, prev + 2u);
            out.write(tid, prev ^ cas);
        };
        auto target = lc::dxil::test::make_default_test_target(6u);
        ShaderOption opt{};
        auto res_u4 = lc::dxil::compile_dxil(Function{kernel_uint4.function().get()}, opt, target);
        if (!res_u4.succeeded()) {
            for (auto &&d : res_u4.diagnostics) {
                LUISA_WARNING("Bug 2 (uint4) DXIL diagnostic [{}]: {}", d.stage, d.message);
            }
        }
        expect(res_u4.succeeded());
        luisa::string err;
        expect(lc::dxil::test::validate_dxil_container(res_u4.dxil_container, &err)) << err;

        Kernel1D kernel_struct = [](BufferVar<FeedbackAtomicArrayStruct> buf,
                                    BufferUInt indices, BufferUInt out) noexcept {
            auto tid = dispatch_x();
            auto comp = indices.read(tid) & 3u;
            auto prev = buf.atomic(tid).counters[comp].fetch_or(1u << comp);
            out.write(tid, prev);
        };
        auto res_struct = lc::dxil::compile_dxil(Function{kernel_struct.function().get()}, opt, target);
        if (!res_struct.succeeded()) {
            for (auto &&d : res_struct.diagnostics) {
                LUISA_WARNING("Bug 2 (struct array) DXIL diagnostic [{}]: {}", d.stage, d.message);
            }
        }
        expect(res_struct.succeeded());
        expect(lc::dxil::test::validate_dxil_container(res_struct.dxil_container, &err)) << err;

        // Nested struct array (element stride = 12 bytes, field offset = 4 + dyn*12 + 4).
        Kernel1D kernel_nested = [](BufferVar<FeedbackOuterStruct> buf,
                                    BufferUInt indices, BufferUInt out) noexcept {
            auto tid = dispatch_x();
            auto elem = indices.read(tid) & 3u;
            auto prev = buf.atomic(tid).items[elem].b.fetch_add(1u);
            out.write(tid, prev);
        };
        auto res_nested = lc::dxil::compile_dxil(Function{kernel_nested.function().get()}, opt, target);
        if (!res_nested.succeeded()) {
            for (auto &&d : res_nested.diagnostics) {
                LUISA_WARNING("Bug 2 (nested struct) DXIL diagnostic [{}]: {}", d.stage, d.message);
            }
        }
        expect(res_nested.succeeded());
        expect(lc::dxil::test::validate_dxil_container(res_nested.dxil_container, &err)) << err;
    };

    "bug3_spirv_sync_block_includes_uniform_memory_semantics"_test = [] {
        Kernel1D kernel = [](BufferUInt buf) noexcept {
            set_block_size(64u, 1u, 1u);
            auto tid = thread_x();
            auto bid = block_x();
            auto base = bid * 64u;
            buf.write(base + tid, tid + 1u);
            sync_block();
            auto neighbor = buf.read(base + ((tid + 1u) & 63u));
            buf.write(base + tid, neighbor);
        };
        auto res = compile_kernel_to_spirv(Function{kernel.function().get()});
        expect(!res.spv_bin.empty());
        expect(spirv_validates(res.spv_bin));

        bool found_barrier = false;
        uint32_t semantics_mask = 0u;
        for (size_t i = 5u; i < res.spv_bin.size();) {
            auto wc = res.spv_bin[i] >> 16u;
            auto op = static_cast<spv::Op>(res.spv_bin[i] & 0xffffu);
            if (wc == 0u || wc > res.spv_bin.size() - i) { break; }
            if (op == spv::Op::OpControlBarrier && wc == 4u) {
                found_barrier = true;
                expect(find_spirv_u32_constant(res.spv_bin, res.spv_bin[i + 3u], semantics_mask));
            }
            i += wc;
        }
        expect(found_barrier);
        constexpr auto kAcquireRelease = static_cast<uint32_t>(spv::MemorySemanticsMask::AcquireRelease);
        constexpr auto kWorkgroupMemory = static_cast<uint32_t>(spv::MemorySemanticsMask::WorkgroupMemory);
        constexpr auto kUniformMemory = static_cast<uint32_t>(spv::MemorySemanticsMask::UniformMemory);
        expect((semantics_mask & kAcquireRelease) == kAcquireRelease);
        expect((semantics_mask & kWorkgroupMemory) == kWorkgroupMemory);
        expect((semantics_mask & kUniformMemory) == kUniformMemory);
    };

    "bug3_spirv_pointer_legalization_early_return_callable_with_warp_and_barrier"_test = [] {
        // A Buffer-taking Callable with a loop + early return called on two distinct buffers,
        // followed in the kernel by subgroup collectives and sync_block().
        Callable probe = [](BufferUInt table, UInt key) noexcept -> UInt {
            $for (i, 0u, 8u) {
                auto slot = (key + i) & 63u;
                $if (table.read(slot) == key) {
                    $return(slot);
                };
            };
            return def(0xffffffffu);
        };
        Kernel1D kernel = [&probe](BufferUInt table_a, BufferUInt table_b,
                                   BufferUInt keys, BufferUInt out) noexcept {
            set_block_size(64u, 1u, 1u);
            auto tid = dispatch_x();
            auto key = keys.read(tid);
            auto a = probe(table_a, key);
            auto b = probe(table_b, key + 1u);
            auto hit = (a != 0xffffffffu) | (b != 0xffffffffu);
            auto count = warp_active_count_bits(hit);
            auto prefix = warp_prefix_count_bits(hit);
            sync_block();
            out.write(tid, (count << 16u) | prefix);
        };
        lc::spirv::SpirvTargetFeatures features{};
        features.subgroup_basic = true;
        features.subgroup_ballot = true;
        auto res = compile_kernel_to_spirv(Function{kernel.function().get()}, {}, features);
        expect(!res.spv_bin.empty());
        expect(spirv_validates(res.spv_bin));
    };

    "bug5_distinct_backend_custom_dispatch_uuids"_test = [] {
        auto generic_id = luisa::to_underlying(CustomCommandUUID::CUSTOM_DISPATCH);
        auto vk_id = luisa::to_underlying(CustomCommandUUID::VK_CUSTOM_DISPATCH);
        auto dx_id = luisa::to_underlying(CustomCommandUUID::DX_CUSTOM_DISPATCH);
        expect(generic_id != vk_id);
        expect(generic_id != dx_id);
        expect(vk_id != dx_id);
        expect(luisa::to_string(CustomCommandUUID::CUSTOM_DISPATCH) == "CUSTOM_DISPATCH");
        expect(luisa::to_string(CustomCommandUUID::VK_CUSTOM_DISPATCH) == "VK_CUSTOM_DISPATCH");
        expect(luisa::to_string(CustomCommandUUID::DX_CUSTOM_DISPATCH) == "DX_CUSTOM_DISPATCH");
    };

    "bug5_glslang_disassembler_supports_op_fma_khr"_test = [] {
        Kernel1D kernel = [](BufferFloat a, BufferFloat b, BufferFloat c, BufferFloat out) noexcept {
            auto i = dispatch_x();
            out.write(i, fma(a.read(i), b.read(i), c.read(i)));
        };
        ShaderOption opt{};
        lc::spirv::SpirvTargetFeatures features{};
        features.shader_fma_float32 = true;
        auto res = compile_kernel_to_spirv(Function{kernel.function().get()}, opt, features);
        expect(!res.spv_bin.empty());
        expect(spirv_validates(res.spv_bin));

        auto text = disassemble_spirv(res.spv_bin);
        expect(text.find("FmaKHR") != std::string::npos) << text;
        expect(text.find("ERROR, incorrect number of operands consumed") == std::string::npos) << text;
    };

    "perf_restructure_cfg_multi_loop_scaling"_test = [] {
        // Construct a destructured function with 40 sequential loops and 80 branches
        // to benchmark restructure_cfg scaling.
        constexpr size_t kLoopCount = 40u;
        xir::Module module;
        auto *kernel = module.create_kernel();
        kernel->set_block_size(make_uint3(64u, 1u, 1u));
        auto *cond_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *entry = kernel->create_body_block();
        xir::XIRBuilder b;
        b.set_insertion_point(entry);
        auto *acc = b.alloca_local(Type::of<uint32_t>());
        auto zero_val = uint32_t{0u};
        auto one_val = uint32_t{1u};
        auto limit_val = uint32_t{8u};
        auto *c_zero = module.create_constant(Type::of<uint32_t>(), &zero_val);
        auto *c_one = module.create_constant(Type::of<uint32_t>(), &one_val);
        auto *c_limit = module.create_constant(Type::of<uint32_t>(), &limit_val);
        b.store(acc, cond_arg);
        luisa::vector<xir::AllocaInst *> iter_slots;
        iter_slots.reserve(kLoopCount);
        for (size_t i = 0u; i < kLoopCount; ++i) {
            iter_slots.emplace_back(b.alloca_local(Type::of<uint32_t>()));
        }

        auto *prev = entry;
        for (size_t i = 0u; i < kLoopCount; ++i) {
            auto *iter_slot = iter_slots[i];
            auto *pre = kernel->create_basic_block();
            auto *hdr = kernel->create_basic_block();
            auto *body = kernel->create_basic_block();
            auto *then_bb = kernel->create_basic_block();
            auto *else_bb = kernel->create_basic_block();
            auto *join_bb = kernel->create_basic_block();
            auto *exit_bb = kernel->create_basic_block();

            b.set_insertion_point(prev);
            b.br(pre);

            b.set_insertion_point(pre);
            b.store(iter_slot, c_zero);
            b.br(hdr);

            b.set_insertion_point(hdr);
            auto *iv = b.load(Type::of<uint32_t>(), iter_slot);
            auto *lt = b.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {iv, c_limit});
            b.cond_br(lt, body, exit_bb);

            b.set_insertion_point(body);
            auto *cur = b.load(Type::of<uint32_t>(), acc);
            auto *odd = b.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND, {cur, c_one});
            auto *is_odd = b.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL, {odd, c_zero});
            b.cond_br(is_odd, then_bb, else_bb);

            b.set_insertion_point(then_bb);
            auto *v1 = b.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {cur, c_one});
            b.store(acc, v1);
            b.br(join_bb);

            b.set_insertion_point(else_bb);
            auto *v2 = b.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {cur, c_limit});
            b.store(acc, v2);
            b.br(join_bb);

            b.set_insertion_point(join_bb);
            auto *iv_next = b.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {iv, c_one});
            b.store(iter_slot, iv_next);
            b.br(hdr);

            prev = exit_bb;
        }
        b.set_insertion_point(prev);
        b.return_void();

        expect(xir::xir_verify_module(&module).succeeded());
        auto t0 = std::chrono::steady_clock::now();
        auto info = xir::restructure_cfg_pass_run_on_module(&module);
        auto t1 = std::chrono::steady_clock::now();
        auto ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        LUISA_INFO("restructure_cfg (40 loops, 80 branches): {:.2f} ms (loops={}, ifs={})",
                   ms, info.restructured_loop_count, info.restructured_if_count);
        expect(info.succeeded());
        expect(info.restructured_loop_count == kLoopCount);
        expect(xir::xir_verify_module(&module).succeeded());
    };

    "bug4_deep_cfg_traversal_no_stack_overflow"_test = [] {
        // Build a 6,000-block linear CFG chain and traverse it on a fresh thread
        // with the default 1 MB Windows stack. Recursive DFS overflows ~3,000-4,000
        // frames in unoptimized/debug builds; iterative DFS uses O(1) stack.
        constexpr size_t kChainLength = 6000u;
        xir::Module module;
        auto *kernel = module.create_kernel();
        kernel->set_block_size(make_uint3(64u, 1u, 1u));
        auto *entry = kernel->create_body_block();
        xir::XIRBuilder b;
        auto *curr = entry;
        for (size_t i = 1u; i < kChainLength; ++i) {
            auto *next = kernel->create_basic_block();
            b.set_insertion_point(curr);
            b.br(next);
            curr = next;
        }
        b.set_insertion_point(curr);
        b.return_void();

        size_t pre_count = 0u;
        size_t post_count = 0u;
        size_t rpo_count = 0u;
        size_t closure_count = 0u;
        bool closure_ok = false;

        std::thread worker([&] {
            kernel->traverse_basic_blocks(
                xir::BasicBlockTraversalOrder::PRE_ORDER,
                [&](xir::BasicBlock *) noexcept { ++pre_count; });
            kernel->traverse_basic_blocks(
                xir::BasicBlockTraversalOrder::POST_ORDER,
                [&](xir::BasicBlock *) noexcept { ++post_count; });
            kernel->traverse_basic_blocks(
                xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
                [&](xir::BasicBlock *) noexcept { ++rpo_count; });
            auto closure = lc::spirv::plan_spirv_codegen_structural_closure(kernel);
            closure_ok = closure.succeeded();
            closure_count = closure.blocks.size();
        });
        worker.join();

        expect(pre_count == kChainLength);
        expect(post_count == kChainLength);
        expect(rpo_count == kChainLength);
        expect(closure_ok);
        expect(closure_count == kChainLength);
    };

    return 0;
}
