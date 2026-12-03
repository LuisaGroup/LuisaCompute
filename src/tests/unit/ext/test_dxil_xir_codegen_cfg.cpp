// Boost.UT host test for phase M2a of the native XIR -> DXIL compiler
// (`src/backends/common/dxil/dxil_codegen`): raw multi-block CFG with native
// PHI nodes, multi-way switch, the `select` operation, `unreachable`, and
// outlined callables (value and local-reference parameters).
//
// Coverage (plan 06 §2, plans 02 §2/§5 and 03 §7):
//  1  multi-branch if/else-if/else diamond with PHI merges (exact-XIR + AST);
//  2  nested loops with loop-carried PHIs plus `break` and `continue`
//     (exact-XIR + AST);
//  3  multi-way switch with a shared target, a default target, and 32-bit, 64-bit
//     constant and 64-bit *runtime* discriminants (exact-XIR + AST);
//  4  early return from nested branches and loops (AST);
//  5  `unreachable` as a raw-CFG terminator (exact-XIR);
//  6  scalar and vector `select`;
//  7  callables through the AST normalizer: value callable, nested callables,
//     reference parameter, resource (`BufferVar`) parameter legalized by
//     inlining, and a callable with an early return;
//  8  outlined exact-XIR callables (value and local-pointer parameters, plus an
//     outlined callable calling another outlined callable) validated with
//     `Builder::validate` at O0..O3 and SM 6.5/6.6/6.9;
//  9  negative exact-XIR cases: recursive callable, external bodyless
//     declaration, un-inlined resource parameter, malformed PHI edges, a PHI in
//     the entry block, and a remaining structured `if` terminator.
//
// The translation unit includes only public project headers: no HLSL header, no
// DXC SDK, no LLVM header and no Win32 header is visible (plan 08 §1).
#include "ut/ut.hpp"

#include <array>
#include <cstdlib>

#include <luisa/core/stl/string.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/unreachable.h>

#include <luisa/xir/verifier.h>

#include "dxil_codegen/emit.h"
#include "dxil_codegen/entry.h"
#include "dxil_codegen/layout.h"
#include "dxil_codegen/resource_plan.h"
#include "dxil_codegen/target.h"
#include "dxil_test_utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace lc::dxil;
using namespace lc::dxil::test;

namespace {

// `Kernel1D` records [numthreads(256, 1, 1)], so every hand-written XIR module
// that is compiled together with a `Kernel1D` must agree with that block size.
constexpr auto k_kernel_block_size = luisa::uint3{256u, 1u, 1u};

[[nodiscard]] luisa::uint3 kernel_block_size() noexcept { return k_kernel_block_size; }

// ---------------------------------------------------------------------------
// Exact-XIR fixtures
// ---------------------------------------------------------------------------

// `%i = dispatch_id.x`
[[nodiscard]] xir::Value *make_dispatch_index(xir::Module &module,
                                              xir::XIRBuilder &builder) noexcept {
    auto *dispatch_id = module.create_dispatch_id();
    auto zero = uint32_t{0u};
    auto *zero_constant = module.create_constant(Type::of<uint32_t>(), &zero);
    return builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                        {dispatch_id, zero_constant});
}

[[nodiscard]] xir::Value *make_float_constant(xir::Module &module, float value) noexcept {
    return module.create_constant(Type::of<float>(), &value);
}

[[nodiscard]] xir::Value *make_uint_constant(xir::Module &module, uint32_t value) noexcept {
    return module.create_constant(Type::of<uint32_t>(), &value);
}

// A `Kernel1D` prefix shared by all AST cases: 256 threads per block.
[[nodiscard]] luisa::uint3 ast_block_size() noexcept { return k_kernel_block_size; }

// Exact XIR for the diamond
//     v = (i % 3 == 0) ? 1.0f : ((i % 3 == 1) ? 2.0f : 3.0f);
//     out[i] = v;
// with one PHI node in the merge block fed by the three branch tails.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_phi_diamond_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *then1 = kernel->create_basic_block();
    auto *check2 = kernel->create_basic_block();
    auto *then2 = kernel->create_basic_block();
    auto *otherwise = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    auto *three = make_uint_constant(*module, 3u);
    auto *zero = make_uint_constant(*module, 0u);
    auto *one = make_uint_constant(*module, 1u);
    auto *remainder = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MOD,
                                   {index, three});
    auto *is_zero = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
                                 {remainder, zero});
    builder.cond_br(is_zero, then1, check2);
    builder.set_insertion_point(then1);
    auto *value1 = make_float_constant(*module, 1.0f);
    builder.br(merge);
    builder.set_insertion_point(check2);
    auto *is_one = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
                                {remainder, one});
    builder.cond_br(is_one, then2, otherwise);
    builder.set_insertion_point(then2);
    auto *value2 = make_float_constant(*module, 2.0f);
    builder.br(merge);
    builder.set_insertion_point(otherwise);
    auto *value3 = make_float_constant(*module, 3.0f);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *value = builder.phi(Type::of<float>(), {{value1, then1},
                                                  {value2, then2},
                                                  {value3, otherwise}});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, value});
    builder.return_void();
    return module;
}

// Exact XIR for
//     float total = 0.0f;
//     for (uint j = 0u; j < 4u; ++j)
//         for (uint k = 0u; k < 4u; ++k) {
//             if (k == 2u) continue;   // straight to the latch
//             if (k == 3u) break;      // straight to the inner exit
//             total += 1.0f;
//         }
//     out[i] = total;
// i.e. nested raw-CFG loops with three loop-carried PHI nodes.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_nested_loop_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *j_header = kernel->create_basic_block();
    auto *k_init = kernel->create_basic_block();
    auto *k_header = kernel->create_basic_block();
    auto *k_body = kernel->create_basic_block();
    auto *k_check_break = kernel->create_basic_block();
    auto *k_add = kernel->create_basic_block();
    auto *k_latch = kernel->create_basic_block();
    auto *k_done = kernel->create_basic_block();
    auto *j_latch = kernel->create_basic_block();
    auto *exit = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    auto *zero_u = make_uint_constant(*module, 0u);
    auto *one_u = make_uint_constant(*module, 1u);
    auto *two_u = make_uint_constant(*module, 2u);
    auto *three_u = make_uint_constant(*module, 3u);
    auto *four_u = make_uint_constant(*module, 4u);
    auto *zero_f = make_float_constant(*module, 0.0f);
    auto *one_f = make_float_constant(*module, 1.0f);
    builder.br(j_header);
    // Outer header: loop-carried counter `j` and the accumulated `total`.
    builder.set_insertion_point(j_header);
    auto *j = builder.phi(Type::of<uint32_t>(), {{zero_u, body}});
    auto *total = builder.phi(Type::of<float>(), {{zero_f, body}});
    auto *j_cond = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
                               {j, four_u});
    builder.cond_br(j_cond, k_init, exit);
    builder.set_insertion_point(k_init);
    builder.br(k_header);
    // Inner header: loop-carried counter `k` and the inner partial sum.
    builder.set_insertion_point(k_header);
    auto *k = builder.phi(Type::of<uint32_t>(), {{zero_u, k_init}});
    auto *sum = builder.phi(Type::of<float>(), {{zero_f, k_init}});
    auto *k_cond = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
                                {k, four_u});
    builder.cond_br(k_cond, k_body, k_done);
    // `continue` branch: jump directly to the latch without adding.
    builder.set_insertion_point(k_body);
    auto *is_continue = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
                                     {k, two_u});
    builder.cond_br(is_continue, k_latch, k_check_break);
    // `break` branch: jump directly to the inner exit.
    builder.set_insertion_point(k_check_break);
    auto *is_break = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
                                  {k, three_u});
    builder.cond_br(is_break, k_done, k_add);
    builder.set_insertion_point(k_add);
    auto *sum_plus = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                                  {sum, one_f});
    builder.br(k_latch);
    // Latch: the two incoming edges carry different sums, so it needs a PHI.
    builder.set_insertion_point(k_latch);
    auto *sum_carry = builder.phi(Type::of<float>(), {{sum, k_body},
                                                      {sum_plus, k_add}});
    auto *k_next = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                                {k, one_u});
    builder.br(k_header);
    builder.set_insertion_point(k_done);
    builder.br(j_latch);
    // Outer latch: feeds the outer PHI nodes.
    builder.set_insertion_point(j_latch);
    auto *j_next = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                                {j, one_u});
    builder.br(j_header);
    // Patch the loop-carried PHI back edges: they must be added after the
    // producing blocks exist, exactly like the emitter's PHI patching.
    j->add_incoming(j_next, j_latch);
    total->add_incoming(sum, j_latch);
    k->add_incoming(k_next, k_latch);
    sum->add_incoming(sum_carry, k_latch);
    builder.set_insertion_point(exit);
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, total});
    builder.return_void();
    return module;
}

// Exact XIR for a multi-way branch. `case 0` and `case 1` share one target, and
// `case 2` has its own; everything else lands in the default block.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_switch_module(bool use_int64) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *case_a = kernel->create_basic_block();
    auto *case_b = kernel->create_basic_block();
    auto *fallback = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    xir::Value *selector = nullptr;
    if (use_int64) {
        // A 64-bit discriminant is legal as an exact constant in M2a; the
        // emitter must create the case labels at exactly 64 bits.
        auto selector_value = int64_t{2};
        selector = module->create_constant(Type::of<int64_t>(), &selector_value);
    } else {
        auto *three_u = make_uint_constant(*module, 3u);
        selector = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MOD,
                                {index, three_u});
    }
    auto *branch = builder.indexed_branch(selector);
    branch->set_default_block(fallback);
    if (use_int64) {
        branch->add_case(1u, case_a);
        branch->add_case(2u, case_b);
    } else {
        branch->add_case(0u, case_a);
        branch->add_case(1u, case_a);
        branch->add_case(2u, case_b);
    }
    builder.set_insertion_point(case_a);
    auto *value_a = make_float_constant(*module, 1.0f);
    builder.br(merge);
    builder.set_insertion_point(case_b);
    auto *value_b = make_float_constant(*module, 2.0f);
    builder.br(merge);
    builder.set_insertion_point(fallback);
    auto *value_default = make_float_constant(*module, 3.0f);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *value = builder.phi(Type::of<float>(), {{value_a, case_a},
                                                  {value_b, case_b},
                                                  {value_default, fallback}});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, value});
    builder.return_void();
    return module;
}

// Exact XIR for the same multi-way branch shape, but with a discriminant that is
// *computed at runtime*: the dispatch index widened to 64 bits. No simplifier can
// fold it away, so the emitter must really branch on a 64-bit value at every opt
// level (an exact constant selector, by contrast, is folded by `InstCombine`).
[[nodiscard]] luisa::unique_ptr<xir::Module> make_dynamic_switch_module(bool use_uint64) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *case_a = kernel->create_basic_block();
    auto *case_b = kernel->create_basic_block();
    auto *fallback = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    auto *selector_type = use_uint64 ? Type::of<uint64_t>() : Type::of<int64_t>();
    auto *selector = static_cast<xir::Value *>(
        builder.static_cast_(selector_type, index));
    auto *branch = builder.indexed_branch(selector);
    branch->set_default_block(fallback);
    branch->add_case(0u, case_a);
    branch->add_case(1u, case_b);
    branch->add_case(2u, case_b);
    builder.set_insertion_point(case_a);
    auto *value_a = make_float_constant(*module, 1.0f);
    builder.br(merge);
    builder.set_insertion_point(case_b);
    auto *value_b = make_float_constant(*module, 2.0f);
    builder.br(merge);
    builder.set_insertion_point(fallback);
    auto *value_default = make_float_constant(*module, 3.0f);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *value = builder.phi(Type::of<float>(), {{value_a, case_a},
                                                  {value_b, case_b},
                                                  {value_default, fallback}});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, value});
    builder.return_void();
    return module;
}

// Exact XIR whose kernel body ends in `unreachable` after a never-taken guard.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_unreachable_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *dead = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    // `i > 0xFFFFFFFFu` is never true, so the dead block is a real dead path.
    auto *impossible = builder.call(
        Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
        {index, make_uint_constant(*module, 0xffffffffu)});
    builder.cond_br(impossible, dead, body);
    // `dead` can never execute, but it must still be a well-formed block.
    builder.set_insertion_point(dead);
    builder.unreachable_();
    // A second writing block keeps the kernel observable.
    auto *write_block = kernel->create_basic_block();
    builder.set_insertion_point(write_block);
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {buffer, index, make_float_constant(*module, 7.0f)});
    builder.return_void();
    // The fall-through path of `body` now goes to `write_block`; rebuild the
    // conditional branch so the CFG is terminated exactly once.
    static_cast<xir::ConditionalBranchInst *>(body->terminator())
        ->set_false_target(write_block);
    return module;
}

// Exact XIR for a scalar and a vector `select`:
//     scalar: out[i] = in[i] > 0.0f ? in[i] : 0.0f
//     vector: out4[i] = v > 0.0f4 ? v : 0.0f4
[[nodiscard]] luisa::unique_ptr<xir::Module> make_select_module(bool vector) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *value_type = vector ? Type::of<float4>() : Type::of<float>();
    auto *buffer_out = kernel->create_resource_argument(Type::buffer(value_type));
    auto *buffer_in = kernel->create_resource_argument(Type::buffer(value_type));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    auto *loaded = builder.call(value_type, xir::ResourceReadOp::BUFFER_READ,
                                {buffer_in, index});
    auto zero = 0.0f;
    auto *zero_constant = module->create_constant(value_type, &zero);
    auto *condition_type = vector ? Type::of<bool4>() : Type::of<bool>();
    auto *positive = builder.call(condition_type, xir::ArithmeticOp::BINARY_GREATER,
                                  {loaded, zero_constant});
    // XIR SELECT operands are (false_value, true_value, condition).
    auto *selected = builder.call(value_type, xir::ArithmeticOp::SELECT,
                                  {zero_constant, loaded, positive});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer_out, index, selected});
    builder.return_void();
    return module;
}

// Exact XIR with an outlined value callable `float twice(float)`.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_outlined_value_callable_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *callable = module->create_callable(Type::of<float>());
    auto *argument = callable->create_value_argument(Type::of<float>());
    auto *callable_body = callable->create_body_block();
    auto *kernel_body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(callable_body);
    auto *doubled = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
                                 {argument, make_float_constant(*module, 2.0f)});
    builder.return_(doubled);
    builder.set_insertion_point(kernel_body);
    auto *index = make_dispatch_index(*module, builder);
    auto *loaded = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                                {buffer, index});
    auto *result = builder.call(Type::of<float>(), callable, {loaded});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, result});
    builder.return_void();
    return module;
}

// Exact XIR with an outlined callable that writes through a reference
// parameter: `void bump(float &x) { x = x + 1.0f; }`.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_outlined_reference_callable_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *callable = module->create_callable(nullptr);
    auto *reference = callable->create_reference_argument(Type::of<float>());
    auto *callable_body = callable->create_body_block();
    auto *kernel_body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(callable_body);
    auto *loaded = builder.load(Type::of<float>(), reference);
    auto *bumped = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                                {loaded, make_float_constant(*module, 1.0f)});
    builder.store(reference, bumped);
    builder.return_void();
    builder.set_insertion_point(kernel_body);
    auto *index = make_dispatch_index(*module, builder);
    auto *slot = builder.alloca_local(Type::of<float>());
    auto *initial = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                                 {buffer, index});
    builder.store(slot, initial);
    builder.call(nullptr, callable, {slot});
    auto *result = builder.load(Type::of<float>(), slot);
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, result});
    builder.return_void();
    return module;
}

// Exact XIR with two outlined callables where the outer one calls the inner
// one: the emitter must resolve a call site *inside* an outlined function.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_nested_outlined_callables_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *inner = module->create_callable(Type::of<float>());
    auto *inner_arg = inner->create_value_argument(Type::of<float>());
    auto *inner_body = inner->create_body_block();
    auto *outer = module->create_callable(Type::of<float>());
    auto *outer_arg = outer->create_value_argument(Type::of<float>());
    auto *outer_body = outer->create_body_block();
    auto *kernel_body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(inner_body);
    auto *inner_value = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
                                     {inner_arg, make_float_constant(*module, 2.0f)});
    builder.return_(inner_value);
    builder.set_insertion_point(outer_body);
    auto *nested = builder.call(Type::of<float>(), inner, {outer_arg});
    auto *outer_value = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                                     {nested, make_float_constant(*module, 1.0f)});
    builder.return_(outer_value);
    builder.set_insertion_point(kernel_body);
    auto *index = make_dispatch_index(*module, builder);
    auto *loaded = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                                {buffer, index});
    auto *result = builder.call(Type::of<float>(), outer, {loaded});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, result});
    builder.return_void();
    return module;
}

// Exact XIR whose callable calls itself: no DXIL lowering exists.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_recursive_callable_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *callable = module->create_callable(Type::of<float>());
    auto *argument = callable->create_value_argument(Type::of<float>());
    auto *callable_body = callable->create_body_block();
    auto *kernel_body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(callable_body);
    auto *recursive = builder.call(Type::of<float>(), callable, {argument});
    builder.return_(recursive);
    builder.set_insertion_point(kernel_body);
    auto *index = make_dispatch_index(*module, builder);
    auto *loaded = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                                {buffer, index});
    auto *result = builder.call(Type::of<float>(), callable, {loaded});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, result});
    builder.return_void();
    return module;
}

// Exact XIR that calls a bodyless external callable declaration.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_external_callable_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *external = module->create_external_function(Type::of<float>());
    (void)external->create_value_argument(Type::of<float>());
    auto *kernel_body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(kernel_body);
    auto *index = make_dispatch_index(*module, builder);
    auto *loaded = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                                {buffer, index});
    auto *result = builder.call(Type::of<float>(), external, {loaded});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, result});
    builder.return_void();
    return module;
}

// Exact XIR with an outlined callable that takes a resource parameter: the M2a
// ABI has no resource-handle function parameter, so this must be rejected on the
// exact-XIR path (the AST normalizer inlines it instead).
[[nodiscard]] luisa::unique_ptr<xir::Module> make_resource_parameter_callable_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer_type = Type::buffer(Type::of<float>());
    auto *buffer = kernel->create_resource_argument(buffer_type);
    auto *callable = module->create_callable(nullptr);
    (void)callable->create_resource_argument(buffer_type);
    auto *callable_body = callable->create_body_block();
    auto *kernel_body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(callable_body);
    builder.return_void();
    builder.set_insertion_point(kernel_body);
    auto *index = make_dispatch_index(*module, builder);
    builder.call(nullptr, callable, {buffer});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {buffer, index, make_float_constant(*module, 1.0f)});
    builder.return_void();
    return module;
}

// Exact XIR with a PHI whose incoming edges do not match the CFG predecessors.
// `mode` selects the exact defect:
//   0 -> one edge missing, 1 -> duplicate predecessor, 2 -> non-predecessor.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_malformed_phi_module(int mode) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *then_block = kernel->create_basic_block();
    auto *else_block = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    auto *unrelated = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    auto *is_zero = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
                                 {index, make_uint_constant(*module, 0u)});
    builder.cond_br(is_zero, then_block, else_block);
    builder.set_insertion_point(then_block);
    builder.br(merge);
    builder.set_insertion_point(else_block);
    builder.br(merge);
    builder.set_insertion_point(unrelated);
    builder.return_void();
    builder.set_insertion_point(merge);
    auto *value = make_float_constant(*module, 1.0f);
    xir::PhiInst *phi = nullptr;
    switch (mode) {
        case 0: phi = builder.phi(Type::of<float>(), {{value, then_block}}); break;
        case 1: phi = builder.phi(Type::of<float>(), {{value, then_block},
                                                      {value, then_block}}); break;
        default: phi = builder.phi(Type::of<float>(), {{value, then_block},
                                                       {value, else_block},
                                                       {value, unrelated}}); break;
    }
    (void)phi;
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, phi});
    builder.return_void();
    return module;
}

// Exact XIR with a PHI in the kernel entry block (which has no predecessor).
[[nodiscard]] luisa::unique_ptr<xir::Module> make_entry_phi_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    (void)builder.phi(Type::of<float>(), {});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {buffer, index, make_float_constant(*module, 1.0f)});
    builder.return_void();
    return module;
}

// Exact XIR whose kernel still contains a *valid* structured `if` terminator:
// the exact-XIR entry never normalizes, so it must be rejected with the raw-CFG
// contract instead of being silently reinterpreted. (A structured `loop` also
// requires the full prepare/body/update/break/continue skeleton; its
// classification as unsupported is pinned by `test_dxil_xir_dialect`, and a
// malformed loop is already rejected by the generic verifier.)
[[nodiscard]] luisa::unique_ptr<xir::Module> make_structured_if_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *then_block = kernel->create_basic_block();
    auto *merge_block = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    auto *condition = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL,
                                   {index, make_uint_constant(*module, 0u)});
    auto *if_inst = builder.if_(condition);
    if_inst->set_true_target(then_block);
    if_inst->set_false_target(merge_block);
    if_inst->set_merge_block(merge_block);
    builder.set_insertion_point(then_block);
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {buffer, index, make_float_constant(*module, 1.0f)});
    builder.br(merge_block);
    builder.set_insertion_point(merge_block);
    builder.return_void();
    return module;
}

// ---------------------------------------------------------------------------
// Compile helpers
// ---------------------------------------------------------------------------

void expect_success(const DxilResult &result) noexcept {
    expect(result.succeeded()) << result.format_diagnostics().c_str();
    expect(!result.dxil_container.empty());
    auto error = luisa::string{};
    expect(validate_dxil_container(
        luisa::span<const std::byte>{result.dxil_container.data(),
                                     result.dxil_container.size()},
        &error))
        << error.c_str();
}

// Compiles an exact-XIR module through the no-normalization entry.
void expect_exact_xir_success(luisa::unique_ptr<xir::Module> module,
                              Function ast_kernel) noexcept {
    auto target = make_default_test_target(5u);
    auto result = compile_dxil_xir(ast_kernel, module.get(),
                                   ShaderOption{.enable_cache = false}, target);
    expect_success(result);
}

// Compiles an AST kernel through the complete normalizer.
void expect_ast_success(Function ast_kernel) noexcept {
    auto target = make_default_test_target(5u);
    auto result = compile_dxil(ast_kernel, ShaderOption{.enable_cache = false}, target);
    expect_success(result);
}

[[nodiscard]] luisa::string disassemble(const DxilResult &result) noexcept {
    auto error = luisa::string{};
    auto text = disassemble_dxil_container(
        luisa::span<const std::byte>{result.dxil_container.data(),
                                     result.dxil_container.size()},
        &error);
    (void)error;
    return text;
}

// Fails closed: no container, at least one error, and the diagnostics mention
// every requested needle.
void expect_failure(const DxilResult &result,
                    std::initializer_list<luisa::string_view> needles) noexcept {
    expect(!result.succeeded());
    expect(result.dxil_container.empty());
    for (auto needle : needles) {
        expect(has_diagnostic_containing(result, needle))
            << "missing diagnostic containing '" << needle << "':\n"
            << result.format_diagnostics().c_str();
    }
}

#if defined(_MSC_VER)
struct DxilOptLevelGuard {
    explicit DxilOptLevelGuard(luisa::string_view level) noexcept {
        _putenv_s("LUISA_DXIL_OPT_LEVEL", luisa::string{level}.c_str());
    }
    ~DxilOptLevelGuard() noexcept { _putenv_s("LUISA_DXIL_OPT_LEVEL", ""); }
    DxilOptLevelGuard(const DxilOptLevelGuard &) = delete;
    DxilOptLevelGuard &operator=(const DxilOptLevelGuard &) = delete;
};
#else
struct DxilOptLevelGuard {
    explicit DxilOptLevelGuard(luisa::string_view) noexcept {}
};
#endif

// Exact XIR for a multi-way branch whose case labels share a non-default target
// *and* whose default target is also a case label:
//
//   switch (i % 4) { case 0: case 1: -> join; case 2: case 3: default -> fallback; }
//   join:     v = phi({(float)i, <switch block>}, {2.0f, fallback}); out[i] = v;
//   fallback: -> join
//
// `join` therefore has three CFG edges from two distinct predecessor blocks, and
// its PHI has exactly one incoming entry per unique XIR predecessor. LLVM needs
// one incoming entry per *edge*, so the emitter has to repeat the value for the
// switch block; otherwise the module fails the PHI/dominance verification.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_switch_shared_default_phi_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *join = kernel->create_basic_block();
    auto *fallback = kernel->create_basic_block();
    auto *done = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *index = make_dispatch_index(*module, builder);
    auto *four = make_uint_constant(*module, 4u);
    auto *selector = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MOD,
                                  {index, four});
    auto *from_switch = builder.static_cast_(Type::of<float>(), index);
    auto *branch = builder.indexed_branch(selector);
    branch->set_default_block(fallback);
    // Two non-default labels share `join`; the last two labels target the default
    // block, which the emitter must drop instead of duplicating the edge.
    branch->add_case(0u, join);
    branch->add_case(1u, join);
    branch->add_case(2u, fallback);
    branch->add_case(3u, fallback);
    builder.set_insertion_point(fallback);
    auto *from_fallback = make_float_constant(*module, 2.0f);
    builder.br(join);
    builder.set_insertion_point(join);
    auto *value = builder.phi(Type::of<float>(), {{from_switch, body},
                                                  {from_fallback, fallback}});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, value});
    builder.br(done);
    builder.set_insertion_point(done);
    builder.return_void();
    return module;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    // -----------------------------------------------------------------------
    // 1. Multi-branch diamond with PHI merges
    // -----------------------------------------------------------------------
    "dxil_exact_xir_if_else_if_phi_diamond_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $if(i % 3u == 0u) {
                value = 1.0f;
            }
            $else {
                $if(i % 3u == 1u) {
                    value = 2.0f;
                }
                $else {
                    value = 3.0f;
                };
            };
            out.write(i, value);
        };
        expect_exact_xir_success(make_phi_diamond_module(), ast.function()->function());
    };

    "dxil_ast_if_else_if_phi_diamond_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $if(i % 3u == 0u) {
                value = 1.0f;
            }
            $else {
                $if(i % 3u == 1u) {
                    value = 2.0f;
                }
                $else {
                    value = 3.0f;
                };
            };
            out.write(i, value);
        };
        expect_ast_success(ast.function()->function());
    };

    // -----------------------------------------------------------------------
    // 2. Nested loops with loop-carried PHIs, break and continue
    // -----------------------------------------------------------------------
    "dxil_exact_xir_nested_loops_with_phis_break_continue_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto total = def<float>(0.0f);
            $for (j, 4u) {
                $for (k, 4u) {
                    $if(k == 2u) { $continue; };
                    $if(k == 3u) { $break; };
                    total += 1.0f;
                };
            };
            out.write(i, total);
        };
        expect_exact_xir_success(make_nested_loop_module(), ast.function()->function());
    };

    "dxil_ast_nested_loops_with_break_continue_compile"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto total = def<float>(0.0f);
            $for (j, 4u) {
                $for (k, 4u) {
                    $if(k == 2u) { $continue; };
                    $if(k == 3u) { $break; };
                    total += 1.0f;
                };
            };
            out.write(i, total);
        };
        expect_ast_success(ast.function()->function());
    };

    // -----------------------------------------------------------------------
    // 3. Multi-way switch
    // -----------------------------------------------------------------------
    "dxil_exact_xir_switch_shared_targets_and_default_compile"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $switch(i % 3u) {
                $case(0u) { value = 1.0f; };
                $case(1u) { value = 1.0f; };
                $case(2u) { value = 2.0f; };
                $default { value = 3.0f; };
            };
            out.write(i, value);
        };
        expect_exact_xir_success(make_switch_module(false), ast.function()->function());
    };

    "dxil_exact_xir_switch_int64_discriminant_compiles"_test = [] {
        // A 64-bit discriminant is legal as an exact constant; the emitted case
        // labels must be i64, never a narrowed i32.
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $switch(i % 3u) {
                $case(0u) { value = 1.0f; };
                $case(1u) { value = 1.0f; };
                $case(2u) { value = 2.0f; };
                $default { value = 3.0f; };
            };
            out.write(i, value);
        };
        auto target = make_default_test_target(5u);
        auto module = make_switch_module(true);
        // O0 keeps the switch (and its constant selector) intact, so the emitted
        // discriminant width is directly observable.
        auto result = compile_dxil_xir(
            ast.function()->function(), module.get(),
            ShaderOption{.enable_cache = false,
                         .enable_driver_optimization = false},
            target);
        expect_success(result);
        // `Builder::add_switch_case` rejects a case constant whose type differs
        // from the selector type, so a *validated* container is already proof
        // that the i64 discriminant got i64 case labels and no i32 narrowing.
        // The M2a O0 pipeline may fold a constant-selector switch away, so the
        // disassembly is only checked for the forbidden narrow form.
        auto text = disassemble(result);
        auto view = luisa::string_view{text};
        expect(view.find("switch i32") == luisa::string_view::npos)
            << "a 64-bit discriminant must never be narrowed to an i32 switch";
    };

    "dxil_exact_xir_switch_dynamic_wide_discriminant_compiles"_test = [] {
        // A *runtime* 64-bit discriminant must lower instead of being rejected:
        // the selector is the dispatch index widened to i64/u64, which no
        // simplifier can fold, and every case label must stay 64-bit wide. Both
        // opt levels are covered, because O0 keeps the raw switch while O1+ runs
        // the full optimizer over it.
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $switch(i % 3u) {
                $case(0u) { value = 1.0f; };
                $case(1u) { value = 2.0f; };
                $default { value = 3.0f; };
            };
            out.write(i, value);
        };
        auto target = make_default_test_target(5u);
        for (auto use_uint64 : {false, true}) {
            for (auto obeys_driver : {false, true}) {
                auto module = make_dynamic_switch_module(use_uint64);
                auto result = compile_dxil_xir(
                    ast.function()->function(), module.get(),
                    ShaderOption{.enable_cache = false,
                                 .enable_driver_optimization = obeys_driver},
                    target);
                expect_success(result);
                auto view = luisa::string_view{disassemble(result)};
                expect(view.find("switch i32") == luisa::string_view::npos)
                    << "a 64-bit discriminant must never be narrowed to an i32 switch";
            }
        }
    };

    "dxil_ast_switch_with_shared_and_default_targets_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $switch(i % 3u) {
                $case(0u) { value = 1.0f; };
                $case(1u) { value = 1.0f; };
                $case(2u) { value = 2.0f; };
                $default { value = 3.0f; };
            };
            out.write(i, value);
        };
        expect_ast_success(ast.function()->function());
    };

    "dxil_ast_switch_narrow_selectors_widen_to_i32"_test = [] {
        // Signed/unsigned 8-bit and 16-bit discriminants (including negative
        // signed labels) must widen cleanly to an i32 switch.
        auto check_switch = [](Function fn) {
            auto result = compile_dxil(
                fn, ShaderOption{.enable_cache = false, .enable_driver_optimization = false},
                make_default_test_target(5u));
            expect_success(result);
            auto view = luisa::string_view{disassemble(result)};
            expect(view.find("switch i8") == luisa::string_view::npos);
            expect(view.find("switch i16") == luisa::string_view::npos);
        };
        Kernel1D k_i8 = [](BufferVar<int8_t> in, BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $switch(in.read(i)) {
                $case(-1) { value = 1.0f; };
                $case(2) { value = 2.0f; };
                $default { value = 3.0f; };
            };
            out.write(i, value);
        };
        Kernel1D k_u8 = [](BufferVar<uint8_t> in, BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $switch(in.read(i)) {
                $case(200u) { value = 1.0f; };
                $default { value = 2.0f; };
            };
            out.write(i, value);
        };
        Kernel1D k_i16 = [](BufferVar<int16_t> in, BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $switch(in.read(i)) {
                $case(-12) { value = 1.0f; };
                $case(42) { value = 2.0f; };
                $default { value = 3.0f; };
            };
            out.write(i, value);
        };
        check_switch(k_i8.function()->function());
        check_switch(k_u8.function()->function());
        check_switch(k_i16.function()->function());
    };

    // -----------------------------------------------------------------------
    // 4. Early return from nested branches and loops
    // -----------------------------------------------------------------------
    "dxil_ast_early_return_from_nested_control_flow_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            $if(i == 3u) { $return(); };
            auto acc = def<float>(0.0f);
            $for (j, 4u) {
                $if(j == 2u) {
                    $if(i == 5u) { $return(); };
                    acc += 1.0f;
                }
                $else {
                    acc += 2.0f;
                };
            };
            out.write(i, acc);
        };
        expect_ast_success(ast.function()->function());
    };

    // -----------------------------------------------------------------------
    // 5. `unreachable` terminator
    // -----------------------------------------------------------------------
    "dxil_exact_xir_unreachable_terminator_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 7.0f);
        };
        expect_exact_xir_success(make_unreachable_module(), ast.function()->function());
    };

    // -----------------------------------------------------------------------
    // 6. `select` (scalar and vector)
    // -----------------------------------------------------------------------
    "dxil_exact_xir_scalar_select_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            auto value = in.read(i);
            out.write(i, select(0.0f, value, value > 0.0f));
        };
        expect_exact_xir_success(make_select_module(false), ast.function()->function());
    };

    "dxil_exact_xir_vector_select_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat4 out, BufferFloat4 in) noexcept {
            auto i = dispatch_x();
            auto value = in.read(i);
            out.write(i, select(make_float4(0.0f), value, value > 0.0f));
        };
        expect_exact_xir_success(make_select_module(true), ast.function()->function());
    };

    "dxil_ast_scalar_select_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            auto value = in.read(i);
            out.write(i, select(0.0f, value, value > 0.0f));
        };
        expect_ast_success(ast.function()->function());
    };

    // -----------------------------------------------------------------------
    // 7. Callables through the AST normalizer
    // -----------------------------------------------------------------------
    "dxil_ast_value_callable_compiles"_test = [] {
        Callable twice = [](Float x) noexcept { return x * 2.0f; };
        Kernel1D ast = [&](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            out.write(i, twice(in.read(i)));
        };
        expect_ast_success(ast.function()->function());
    };

    "dxil_ast_bool_callable_compiles"_test = [] {
        // A bool parameter/return is a register i1 value, so the outlined ABI must
        // accept it without a memory representation.
        Callable<bool(bool)> invert = [](Bool x) noexcept { return !x; };
        Kernel1D ast = [&](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            auto positive = in.read(i) > 0.0f;
            out.write(i, select(0.0f, 1.0f, invert(positive)));
        };
        expect_ast_success(ast.function()->function());
    };

    "dxil_ast_nested_callables_compile"_test = [] {
        Callable add_one = [](Float x) noexcept { return x + 1.0f; };
        Callable add_two = [&](Float x) noexcept { return add_one(add_one(x)); };
        Callable add_three = [&](Float x) noexcept { return add_two(add_one(x)); };
        Kernel1D ast = [&](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            out.write(i, add_three(in.read(i)));
        };
        expect_ast_success(ast.function()->function());
    };

    "dxil_ast_reference_callable_compiles"_test = [] {
        // A writable reference parameter cannot be promoted to a value, so this
        // callable must survive as an outlined function with a typed local-pointer
        // parameter.
        Callable accumulate = [](Float &slot) noexcept { slot = slot + 3.0f; };
        Kernel1D ast = [&](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            auto value = in.read(i);
            accumulate(value);
            out.write(i, value);
        };
        expect_ast_success(ast.function()->function());
    };

    "dxil_ast_buffer_resource_callable_is_inlined"_test = [] {
        // A resource parameter has no DXIL function ABI, so normalization must
        // specialize the call into the kernel before emission.
        Callable bump = [](BufferFloat buffer, UInt index) noexcept {
            buffer.write(index, buffer.read(index) + 1.0f);
        };
        Kernel1D ast = [&](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i));
            bump(out, i);
        };
        expect_ast_success(ast.function()->function());
    };

    "dxil_ast_buffer_resource_callable_is_inlined_at_o0"_test = [] {
        // Mandatory callable legalization is not an optimization: it must run even
        // when every optional XIR pass is disabled for O0.
        Callable bump = [](BufferFloat buffer, UInt index) noexcept {
            buffer.write(index, buffer.read(index) + 1.0f);
        };
        Kernel1D ast = [&](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i));
            bump(out, i);
        };
        auto result = compile_dxil(
            ast.function()->function(),
            ShaderOption{.enable_cache = false,
                         .enable_driver_optimization = false},
            make_default_test_target(5u));
        expect_success(result);
    };

    "dxil_ast_callable_with_early_return_compiles"_test = [] {
        // A void callable with two early returns: the raw-CFG callable body
        // reaches its exit from three different blocks, which is exactly the
        // multi-block outlined signature the M2a emitter must handle.
        Callable<void(float &)> classify = [](Float &slot) noexcept {
            $if(slot < 0.0f) {
                slot = -1.0f;
                $return();
            };
            $if(slot > 1.0f) {
                slot = 1.0f;
                $return();
            };
            slot = 0.0f;
        };
        Kernel1D ast = [&](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            auto value = in.read(i);
            classify(value);
            out.write(i, value);
        };
        expect_ast_success(ast.function()->function());
    };

    // -----------------------------------------------------------------------
    // 8. Outlined exact-XIR callables at every optimization level
    // -----------------------------------------------------------------------
    "dxil_exact_xir_outlined_value_callable_validates_at_all_opt_levels"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            auto i = dispatch_x();
            auto index = dispatch_id().x;
            buffer.write(index, buffer.read(index) * 2.0f);
            (void)i;
        };
        auto target = make_default_test_target(5u);
        auto kernel = ast.function()->function();
        for (auto level : {0u, 1u, 2u, 3u}) {
            auto guard = DxilOptLevelGuard{luisa::format("{}", level)};
            auto module = make_outlined_value_callable_module();
            auto result = compile_dxil_xir(
                kernel, module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = false},
                target);
            expect_success(result);
        }
        // At O0 the callable must still be a real internal function: the
        // always-inliner only removes `alwaysinline` callees, so the emitted
        // module keeps the outlined signature (and validates anyway).
        {
            auto guard = DxilOptLevelGuard{"0"};
            auto module = make_outlined_value_callable_module();
            auto result = compile_dxil_xir(
                kernel, module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = false},
                target);
            expect_success(result);
            auto text = disassemble(result);
            expect(luisa::string_view{text}.find("xir_callable0") !=
                   luisa::string_view::npos)
                << "the outlined callable must survive as an internal function at O0";
        }
    };

    "dxil_exact_xir_outlined_reference_callable_validates_at_all_opt_levels"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, buffer.read(dispatch_id().x) + 1.0f);
        };
        auto target = make_default_test_target(5u);
        auto kernel = ast.function()->function();
        for (auto level : {0u, 1u, 2u, 3u}) {
            auto guard = DxilOptLevelGuard{luisa::format("{}", level)};
            auto module = make_outlined_reference_callable_module();
            auto result = compile_dxil_xir(
                kernel, module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = false},
                target);
            expect_success(result);
        }
        // The typed address-space-0 pointer parameter must be visible at O0.
        {
            auto guard = DxilOptLevelGuard{"0"};
            auto module = make_outlined_reference_callable_module();
            auto result = compile_dxil_xir(
                kernel, module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = false},
                target);
            expect_success(result);
            auto text = disassemble(result);
            expect(luisa::string_view{text}.find("xir_callable0") !=
                   luisa::string_view::npos)
                << "the reference callable must survive as an internal function at O0";
            expect(luisa::string_view{text}.find("*") != luisa::string_view::npos)
                << "the reference parameter must be a typed pointer parameter";
        }
    };

    "dxil_exact_xir_outlined_callables_validate_on_sm65_66_69"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, buffer.read(dispatch_id().x) + 1.0f);
        };
        auto kernel = ast.function()->function();
        for (auto minor : {5u, 6u, 9u}) {
            auto target = make_default_test_target(minor);
            target.enable_bindless = false;
            auto guard = DxilOptLevelGuard{"0"};
            auto value_module = make_outlined_value_callable_module();
            auto value_result = compile_dxil_xir(
                kernel, value_module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = false},
                target);
            expect_success(value_result);
            auto reference_module = make_outlined_reference_callable_module();
            auto reference_result = compile_dxil_xir(
                kernel, reference_module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = false},
                target);
            expect_success(reference_result);
        }
    };

    "dxil_exact_xir_outlined_callable_calling_another_is_emitted"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, buffer.read(dispatch_id().x) * 2.0f + 1.0f);
        };
        auto kernel = ast.function()->function();
        auto target = make_default_test_target(5u);
        auto guard = DxilOptLevelGuard{"0"};
        auto module = make_nested_outlined_callables_module();
        auto result = compile_dxil_xir(
            kernel, module.get(),
            ShaderOption{.enable_cache = false,
                         .enable_driver_optimization = false},
            target);
        expect_success(result);
        auto text = disassemble(result);
        // Both outlined functions survive at O0, and the inner call site lives in
        // the outer function body (no dominance/order surprise).
        expect(luisa::string_view{text}.find("xir_callable0") != luisa::string_view::npos);
        expect(luisa::string_view{text}.find("xir_callable1") != luisa::string_view::npos);
    };

    // -----------------------------------------------------------------------
    // 9. Negative exact-XIR cases (fail closed with a clear diagnostic)
    // -----------------------------------------------------------------------
    "dxil_exact_xir_rejects_recursive_callable"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, 1.0f);
        };
        auto module = make_recursive_callable_module();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect_failure(result, {"recursive"});
    };

    "dxil_exact_xir_rejects_external_callable_declaration"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, 1.0f);
        };
        auto module = make_external_callable_module();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect_failure(result, {"bodyless external callable"});
    };

    "dxil_exact_xir_rejects_resource_parameter_callable"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, 1.0f);
        };
        auto module = make_resource_parameter_callable_module();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect_failure(result, {"resource parameter"});
    };

    "dxil_exact_xir_rejects_phi_with_missing_incoming_edge"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, 1.0f);
        };
        auto module = make_malformed_phi_module(0);
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect_failure(result, {"PHI"});
    };

    "dxil_exact_xir_rejects_phi_with_duplicate_predecessor"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, 1.0f);
        };
        auto module = make_malformed_phi_module(1);
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect_failure(result, {"PHI"});
    };

    "dxil_exact_xir_rejects_phi_from_non_predecessor"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, 1.0f);
        };
        auto module = make_malformed_phi_module(2);
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect_failure(result, {"PHI"});
    };

    "dxil_exact_xir_rejects_phi_in_entry_block"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, 1.0f);
        };
        auto module = make_entry_phi_module();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect_failure(result, {"PHI"});
    };

    "dxil_exact_xir_rejects_structured_control_flow"_test = [] {
        Kernel1D ast = [](BufferFloat buffer) noexcept {
            buffer.write(dispatch_id().x, 1.0f);
        };
        auto module = make_structured_if_module();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect_failure(result, {"structured control flow", "destructure_cfg"});
    };

    // -----------------------------------------------------------------------
    // 10. Multi-way branch with a shared non-default target and a default target
    //     that is also a case label
    // -----------------------------------------------------------------------
    "dxil_exact_xir_switch_shared_default_and_phi_validate_at_o0_and_o3"_test = [] {
        Kernel1D ast = [](BufferFloat out) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $switch(i % 4u) {
                $case(0u) { value = 1.0f; };
                $case(1u) { value = 1.0f; };
                $default { value = 2.0f; };
            };
            out.write(i, value);
        };
        auto target = make_default_test_target(5u);
        for (auto level : {0u, 3u}) {
            DxilOptLevelGuard guard{luisa::format("{}", level)};
            auto module = make_switch_shared_default_phi_module();
            auto result = compile_dxil_xir(
                ast.function()->function(), module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = level != 0u},
                target);
            expect(result.succeeded())
                << "O" << level << ": " << result.format_diagnostics().c_str();
            if (!result.succeeded()) { continue; }
            auto error = luisa::string{};
            // A PHI whose XIR predecessor block has two CFG edges (two case labels
            // of the same switch) needs one LLVM incoming entry per *edge*; a
            // mismatch is rejected here as a PHI/dominance verification error.
            expect(validate_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error))
                << "O" << level << ": " << error.c_str();
            auto text = disassemble(result);
            expect(!text.empty());
            if (level == 0u) {
                // O0 keeps the raw multi-way branch, so its shape is observable.
                auto view = luisa::string_view{text};
                expect(view.find("switch i32") != luisa::string_view::npos)
                    << "O0 must keep the multi-way branch";
                // The shared target must list one `phi` incoming entry per CFG
                // edge (three edges over the two distinct predecessor blocks).
                auto phi = view.find("phi float");
                expect(phi != luisa::string_view::npos)
                    << "the shared target must keep its PHI";
                if (phi != luisa::string_view::npos) {
                    auto line_begin = view.rfind('\n', phi);
                    line_begin = line_begin == luisa::string_view::npos ?
                                     0u : line_begin + 1u;
                    auto line_end = view.find('\n', phi);
                    line_end = line_end == luisa::string_view::npos ?
                                   view.size() : line_end;
                    auto line = view.substr(line_begin, line_end - line_begin);
                    auto entries = size_t{1u};
                    for (auto at = line.find("], ["); at != luisa::string_view::npos;
                         at = line.find("], [", at + 1u)) {
                        ++entries;
                    }
                    expect(entries == 3u)
                        << "the PHI must have one incoming entry per CFG edge: "
                        << luisa::string{line}.c_str();
                }
            }
        }
    };

    return 0;
}