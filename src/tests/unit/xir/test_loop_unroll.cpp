// Test for XIR bounded GPU-aware loop unrolling.
// This test covers:
// - full unroll of header-tested loops with constant index exposure
// - full unroll of rotated latch-tested loops and LCSSA exit PHI values
// - zero-trip constant loop collapse
// - partial unroll exact multiples and constant-remainder peeling
// - loop peeling of symbolic loops with first-iteration-specific conditions
// - opt-in runtime unrolling with scalar prologue remainder loop
// - 32-bit register-pressure and code-size caps
// - convergence/barrier safety (constant allowed, divergent symbolic refused)
// - forbidden CALL/ALLOCA and structured-CFG fail-closed behavior
// - SPIR-V restructure_cfg round-trip on partially unrolled and peeled loops

#include "ut/ut.hpp"

#include "../../../../src/xir/passes/natural_loop.h"

#include <luisa/ast/type.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/loop_unroll.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/verifier.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/thread_group.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void expect_valid(Module &m) noexcept {
    auto verification = xir_verify_module(&m);
    expect(verification.succeeded())
        << (verification.errors.empty() ? "unknown XIR verification error" :
                                          verification.errors.front().message.c_str());
}

[[nodiscard]] Constant *make_integer_constant(Module &m, const Type *type,
                                              uint64_t bits) noexcept {
    switch (type->tag()) {
        case Type::Tag::INT32: {
            auto v = static_cast<int32_t>(bits);
            return m.create_constant(type, &v);
        }
        case Type::Tag::UINT32: {
            auto v = static_cast<uint32_t>(bits);
            return m.create_constant(type, &v);
        }
        case Type::Tag::INT64: {
            auto v = static_cast<int64_t>(bits);
            return m.create_constant(type, &v);
        }
        case Type::Tag::UINT64: {
            auto v = bits;
            return m.create_constant(type, &v);
        }
        case Type::Tag::FLOAT32: {
            auto v = static_cast<float>(bits);
            return m.create_constant(type, &v);
        }
        default: return nullptr;
    }
}

[[nodiscard]] bool constant_bits(const Value *value, uint64_t &bits) noexcept {
    if (value == nullptr || !value->isa<Constant>()) { return false; }
    auto *c = static_cast<const Constant *>(value);
    auto *t = c->type();
    if (t->is_uint32()) {
        bits = c->as<uint32_t>();
        return true;
    }
    if (t->is_int32()) {
        bits = static_cast<uint32_t>(c->as<int32_t>());
        return true;
    }
    if (t->is_uint64()) {
        bits = c->as<uint64_t>();
        return true;
    }
    if (t->is_int64()) {
        bits = static_cast<uint64_t>(c->as<int64_t>());
        return true;
    }
    return false;
}

struct BuiltLoop {
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    PhiInst *iv{nullptr};
    ArithmeticInst *cmp{nullptr};
    ArithmeticInst *inc{nullptr};
};

[[nodiscard]] size_t count_loops(KernelFunction *kernel) noexcept {
    auto dom = compute_dom_tree(kernel);
    return discover_natural_loops(kernel->definition(), dom).size();
}

[[nodiscard]] size_t count_reads(BasicBlock *block) noexcept {
    auto count = size_t{0u};
    for (auto *inst : block->instructions()) {
        if (inst->isa<ResourceReadInst>()) { ++count; }
    }
    return count;
}

[[nodiscard]] size_t count_sync_blocks(BasicBlock *block) noexcept {
    auto count = size_t{0u};
    for (auto *inst : block->instructions()) {
        if (inst->isa<ThreadGroupInst>()) { ++count; }
    }
    return count;
}

struct HeaderLoop {
    Module *module{nullptr};
    KernelFunction *kernel{nullptr};
    ResourceArgument *buffer{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    PhiInst *iv{nullptr};
    PhiInst *sum{nullptr};
    ArithmeticInst *cmp{nullptr};
    ArithmeticInst *inc{nullptr};
};

template<typename BuildBody>
[[nodiscard]] HeaderLoop make_header_loop(
    Module &m, const Type *type, uint64_t start_bits,
    uint64_t bound_bits, BuildBody &&build_body) noexcept {
    HeaderLoop loop;
    loop.module = &m;
    loop.kernel = m.create_kernel();
    auto *def = loop.kernel->definition();
    loop.buffer = loop.kernel->create_resource_argument(Type::buffer(nullptr));
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *start = make_integer_constant(m, type, start_bits);
    auto *bound = make_integer_constant(m, type, bound_bits);
    auto *one = make_integer_constant(m, type, 1u);
    static const auto zero_f = Type::of<float>();
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.iv = b.phi(type);
    loop.sum = b.phi(zero_f);
    loop.cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                      {loop.iv, bound});
    b.cond_br(loop.cmp, loop.latch, loop.exit);
    b.set_insertion_point(loop.latch);
    build_body(loop, b);
    loop.inc = b.call(type, ArithmeticOp::BINARY_ADD, {loop.iv, one});
    b.br(loop.header);
    b.set_insertion_point(loop.exit);
    b.return_void();
    loop.iv->add_incoming(start, loop.entry);
    loop.iv->add_incoming(loop.inc, loop.latch);
    loop.sum->add_incoming(make_integer_constant(m, zero_f, 0u), loop.entry);
    // The sum PHI latch incoming is supplied by the body callback through
    // `sum_next`; see make_sum_loop below.
    return loop;
}

struct SumLoop {
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    PhiInst *iv{nullptr};
    PhiInst *sum{nullptr};
    PhiInst *exit_sum{nullptr};
    ArithmeticInst *inc{nullptr};
};

[[nodiscard]] SumLoop make_sum_loop(Module &m, uint32_t bound_value) noexcept {
    SumLoop loop;
    loop.kernel = m.create_kernel();
    auto *def = loop.kernel->definition();
    auto *buffer = loop.kernel->create_resource_argument(Type::buffer(nullptr));
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *zero_u = make_integer_constant(m, Type::of<uint32_t>(), 0u);
    auto *one_u = make_integer_constant(m, Type::of<uint32_t>(), 1u);
    auto *bound = make_integer_constant(m, Type::of<uint32_t>(), bound_value);
    auto *zero_f = make_integer_constant(m, Type::of<float>(), 0u);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.iv = b.phi(Type::of<uint32_t>());
    loop.sum = b.phi(Type::of<float>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {loop.iv, bound});
    b.cond_br(cmp, loop.latch, loop.exit);
    b.set_insertion_point(loop.latch);
    auto *read = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                        {buffer, loop.iv});
    auto *sum_next = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                            {loop.sum, read});
    loop.inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                      {loop.iv, one_u});
    b.br(loop.header);
    // LCSSA exit PHI consuming the header accumulator.
    b.set_insertion_point(loop.exit->instructions().head_sentinel());
    loop.exit_sum = b.phi(Type::of<float>());
    loop.exit_sum->add_incoming(loop.sum, loop.header);
    b.set_insertion_point(loop.exit->instructions().tail_sentinel()->prev());
    b.return_void();
    loop.iv->add_incoming(zero_u, loop.entry);
    loop.iv->add_incoming(loop.inc, loop.latch);
    loop.sum->add_incoming(zero_f, loop.entry);
    loop.sum->add_incoming(sum_next, loop.latch);
    return loop;
}

struct PureRecurrenceLoop {
    KernelFunction *kernel{nullptr};
    PhiInst *iv{nullptr};
    PhiInst *acc{nullptr};
};

[[nodiscard]] PureRecurrenceLoop make_pure_recurrence_loop(
    Module &m, uint32_t bound_value) noexcept {
    PureRecurrenceLoop loop;
    loop.kernel = m.create_kernel();
    auto *def = loop.kernel->definition();
    auto *entry = loop.kernel->create_body_block();
    auto *header = def->create_basic_block();
    auto *latch = def->create_basic_block();
    auto *exit = def->create_basic_block();
    auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
    auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
    auto *bound = make_integer_constant(m, Type::of<uint32_t>(), bound_value);
    XIRBuilder b;
    b.set_insertion_point(entry);
    b.br(header);
    b.set_insertion_point(header);
    loop.iv = b.phi(Type::of<uint32_t>());
    loop.acc = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {loop.iv, bound});
    b.cond_br(cmp, latch, exit);
    b.set_insertion_point(latch);
    auto *acc_next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {loop.acc, loop.iv});
    auto *inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {loop.iv, one});
    b.br(header);
    b.set_insertion_point(exit);
    b.return_void();
    loop.iv->add_incoming(zero, entry);
    loop.iv->add_incoming(inc, latch);
    loop.acc->add_incoming(zero, entry);
    loop.acc->add_incoming(acc_next, latch);
    return loop;
}

struct LocalArrayLoop {
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    PhiInst *iv{nullptr};
};

[[nodiscard]] LocalArrayLoop make_iv_local_array_loop(
    Module &m, uint32_t bound_value) noexcept {
    LocalArrayLoop loop;
    loop.kernel = m.create_kernel();
    auto *def = loop.kernel->definition();
    loop.entry = loop.kernel->create_body_block();
    auto *header = def->create_basic_block();
    auto *latch = def->create_basic_block();
    auto *exit = def->create_basic_block();
    auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
    auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
    auto *bound = make_integer_constant(m, Type::of<uint32_t>(), bound_value);
    auto *array_type = Type::array(Type::of<uint32_t>(), bound_value);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    auto *alloca = b.alloca_local(array_type);
    b.br(header);
    b.set_insertion_point(header);
    loop.iv = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {loop.iv, bound});
    b.cond_br(cmp, latch, exit);
    b.set_insertion_point(latch);
    auto *gep = b.gep(Type::of<uint32_t>(), alloca, {loop.iv});
    auto *loaded = b.load(Type::of<uint32_t>(), gep);
    auto *next_value = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {loaded, one});
    b.store(gep, next_value);
    auto *inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                       {loop.iv, one});
    b.br(header);
    b.set_insertion_point(exit);
    b.return_void();
    loop.iv->add_incoming(zero, loop.entry);
    loop.iv->add_incoming(inc, latch);
    return loop;
}

[[nodiscard]] size_t count_reads_everywhere(KernelFunction *kernel) noexcept {
    auto count = size_t{0u};
    for (auto *block : kernel->definition()->basic_blocks()) {
        count += count_reads(block);
    }
    return count;
}

struct RotatedLoop {
    Module *module{nullptr};
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    PhiInst *iv{nullptr};
    PhiInst *exit_phi{nullptr};
    ArithmeticInst *inc{nullptr};
};

[[nodiscard]] RotatedLoop make_rotated_loop(
    Module &m, uint32_t bound_value) noexcept {
    RotatedLoop loop;
    loop.module = &m;
    loop.kernel = m.create_kernel();
    auto *def = loop.kernel->definition();
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
    auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
    auto *bound = make_integer_constant(m, Type::of<uint32_t>(), bound_value);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.iv = b.phi(Type::of<uint32_t>());
    b.br(loop.latch);
    b.set_insertion_point(loop.latch);
    loop.inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                      {loop.iv, one});
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {loop.inc, bound});
    b.cond_br(cmp, loop.header, loop.exit);
    b.set_insertion_point(loop.exit->instructions().head_sentinel());
    loop.exit_phi = b.phi(Type::of<uint32_t>());
    loop.exit_phi->add_incoming(loop.inc, loop.latch);
    b.set_insertion_point(loop.exit->instructions().tail_sentinel()->prev());
    b.return_void();
    loop.iv->add_incoming(zero, loop.entry);
    loop.iv->add_incoming(loop.inc, loop.latch);
    return loop;
}

struct SymbolicLoop {
    Module *module{nullptr};
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *latch{nullptr};
    BasicBlock *exit{nullptr};
    PhiInst *iv{nullptr};
    PhiInst *acc{nullptr};
    ArithmeticInst *inc{nullptr};
    Value *trip_bound{nullptr};
    bool non_uniform_bound{false};
};

[[nodiscard]] SymbolicLoop make_symbolic_loop(
    Module &m, bool with_first_iteration_select,
    bool with_barrier, bool non_uniform_bound) noexcept {
    SymbolicLoop loop;
    loop.module = &m;
    loop.kernel = m.create_kernel();
    auto *def = loop.kernel->definition();
    auto *buffer = loop.kernel->create_resource_argument(Type::buffer(nullptr));
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.latch = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
    auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    if (non_uniform_bound) {
        // A memory load at a lane-varying index is dynamically non-uniform
        // across the invocation group. (A read-only uniform-index load would
        // now be proven uniform by the upgraded UniformityAnalysis.)
        auto *lane = m.create_warp_lane_id();
        loop.trip_bound = b.call(
            Type::of<uint32_t>(), ResourceReadOp::BYTE_BUFFER_READ,
            {buffer, lane});
        loop.non_uniform_bound = true;
    } else {
        loop.trip_bound = loop.kernel->create_value_argument(Type::of<uint32_t>());
    }
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.iv = b.phi(Type::of<uint32_t>());
    loop.acc = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {loop.iv, loop.trip_bound});
    b.cond_br(cmp, loop.latch, loop.exit);
    b.set_insertion_point(loop.latch);
    auto *loaded = b.call(Type::of<uint32_t>(), ResourceReadOp::BYTE_BUFFER_READ,
                          {buffer, loop.iv});
    Value *acc_next = loop.acc;
    if (with_first_iteration_select) {
        auto *is_zero = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                               {loop.iv, zero});
        // SELECT operand order: false value, true value, condition.
        auto *selected = b.call(Type::of<uint32_t>(), ArithmeticOp::SELECT,
                                {zero, one, is_zero});
        static_cast<void>(loaded);
        acc_next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {loop.acc, selected});
    } else {
        acc_next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                          {loop.acc, loaded});
    }
    if (with_barrier) {
        static_cast<void>(b.synchronize_block());
    }
    loop.inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                      {loop.iv, one});
    b.br(loop.header);
    b.set_insertion_point(loop.exit);
    b.return_void();
    loop.iv->add_incoming(zero, loop.entry);
    loop.iv->add_incoming(loop.inc, loop.latch);
    loop.acc->add_incoming(zero, loop.entry);
    loop.acc->add_incoming(acc_next, loop.latch);
    return loop;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "loop_unroll_full_header_tested_exposes_constants"_test = [] {
        Module m;
        auto loop = make_sum_loop(m, 4u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);

        LoopUnrollOptions options;
        options.enable_full_unroll = true;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.fully_unrolled_loop_count == 1u);
        expect(info.partially_unrolled_loop_count == 0u);
        expect(info.peeled_loop_count == 0u);
        expect(info.runtime_unrolled_loop_count == 0u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 0u) << "loop must disappear";

        // Every cloned BYTE_BUFFER_READ index must be the constant iteration
        // number 0..3.
        luisa::vector<uint32_t> indices;
        for (auto *block : loop.kernel->definition()->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<ResourceReadInst>()) { continue; }
                auto *read = static_cast<ResourceReadInst *>(inst);
                expect(read->op() == ResourceReadOp::BYTE_BUFFER_READ);
                uint64_t bits = 0u;
                expect(constant_bits(read->operand(1u), bits))
                    << "read index must be exposed as a constant";
                indices.emplace_back(static_cast<uint32_t>(bits));
            }
        }
        expect(indices.size() == 4u);
        if (indices.size() == 4u) {
            expect(indices[0] == 0u);
            expect(indices[1] == 1u);
            expect(indices[2] == 2u);
            expect(indices[3] == 3u);
        }
    };

    "loop_unroll_full_latch_tested_exit_phi"_test = [] {
        Module m;
        auto loop = make_rotated_loop(m, 4u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);

        LoopUnrollOptions options;
        options.enable_full_unroll = true;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.fully_unrolled_loop_count == 1u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 0u);

        // The LCSSA exit PHI now receives the exact 4th-iteration value 4.
        expect(loop.exit_phi->incoming_count() == 1u);
        if (loop.exit_phi->incoming_count() == 1u) {
            auto incoming = loop.exit_phi->incoming(0u);
            uint64_t bits = 0u;
            expect(incoming.block != loop.latch);
            expect(constant_bits(incoming.value, bits))
                << "exit PHI value should fold to a constant";
            expect(bits == 4u) << "expected 4 after four do-while iterations";
        }
    };

    "loop_unroll_zero_trip_constant_collapses"_test = [] {
        Module m2;
        auto *kernel = m2.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *start = make_integer_constant(m2, Type::of<uint32_t>(), 5u);
        auto *bound = make_integer_constant(m2, Type::of<uint32_t>(), 4u);
        auto *one = make_integer_constant(m2, Type::of<uint32_t>(), 1u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {iv, bound});
        b.cond_br(cmp, latch, exit);
        b.set_insertion_point(latch);
        auto *inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        iv->add_incoming(start, entry);
        iv->add_incoming(inc, latch);
        expect_valid(m2);
        expect(count_loops(kernel) == 1u);

        LoopUnrollOptions options;
        options.enable_full_unroll = true;
        auto info = loop_unroll_pass_run_on_function(kernel, options);
        expect(info.changed());
        expect(info.fully_unrolled_loop_count == 1u);
        expect_valid(m2);
        expect(count_loops(kernel) == 0u);
    };

    "loop_unroll_single_block_full"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
        auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
        auto *four = make_integer_constant(m, Type::of<uint32_t>(), 4u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>());
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                            {iv, four});
        auto *inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {iv, one});
        b.cond_br(cond, header, exit);
        b.set_insertion_point(exit->instructions().head_sentinel());
        auto *out = b.phi(Type::of<uint32_t>());
        out->add_incoming(iv, header);
        b.set_insertion_point(exit->instructions().tail_sentinel()->prev());
        b.return_void();
        iv->add_incoming(zero, entry);
        iv->add_incoming(inc, header);
        expect_valid(m);
        expect(count_loops(kernel) == 1u);

        LoopUnrollOptions options;
        options.enable_full_unroll = true;
        auto info = loop_unroll_pass_run_on_function(kernel, options);
        expect(info.changed());
        expect(info.fully_unrolled_loop_count == 1u);
        expect_valid(m);
        expect(count_loops(kernel) == 0u);
        // The single-block loop executes trip_count + 1 times; the exit PHI
        // receives the induction value 4 of the final exiting execution.
        expect(out->incoming_count() == 1u);
        if (out->incoming_count() == 1u) {
            uint64_t bits = 0u;
            expect(constant_bits(out->incoming(0u).value, bits));
            expect(bits == 4u);
        }
    };

    "loop_unroll_partial_exact_multiple"_test = [] {
        Module m;
        auto loop = make_sum_loop(m, 16u);
        expect_valid(m);

        LoopUnrollOptions options;
        options.full_unroll_max_trip_count = 4u;
        options.partial_unroll_factor = 4u;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.partially_unrolled_loop_count == 1u);
        expect(info.fully_unrolled_loop_count == 0u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u) << "partial unroll keeps the loop";
        expect(count_reads_everywhere(loop.kernel) == 4u)
            << "loop body must be replicated 4 times";

        // SPIR-V restructure_cfg round-trip on the partially unrolled loop.
        static_cast<void>(reg2mem_pass_run_on_function(loop.kernel));
        expect_valid(m);
        auto restructured = restructure_cfg_pass_run_on_function(loop.kernel);
        expect(restructured.succeeded())
            << "unstructured=" << restructured.unstructured_branch_count
            << " irreducible=" << restructured.irreducible_region_count
            << " invalid=" << restructured.invalid_construct_count;
        expect(restructured.restructured_loop_count >= 1u);
        expect_valid(m);
    };

    "loop_unroll_partial_with_remainder_peel"_test = [] {
        Module m;
        auto loop = make_sum_loop(m, 10u);
        expect_valid(m);

        LoopUnrollOptions options;
        options.full_unroll_max_trip_count = 4u;
        options.partial_unroll_factor = 4u;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.partially_unrolled_loop_count == 1u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);
        // R = 10 % 4 = 2 peeled iterations + 4 main loop copies.
        expect(count_reads_everywhere(loop.kernel) == 6u)
            << "expected 2 peeled + 4 unrolled body copies";
    };

    "loop_unroll_partial_rotated_loop_with_remainder"_test = [] {
        Module m;
        auto loop = make_rotated_loop(m, 10u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);

        LoopUnrollOptions options;
        options.full_unroll_max_trip_count = 4u;
        options.partial_unroll_factor = 4u;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.partially_unrolled_loop_count == 1u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);
        // Exit PHI keeps a single incoming entry from the new latch clone.
        expect(loop.exit_phi->incoming_count() == 1u);
        if (loop.exit_phi->incoming_count() == 1u) {
            expect(loop.exit_phi->incoming(0u).block != loop.latch);
        }
    };

    "loop_unroll_full_mode_gate_refuses_full_but_keeps_partial"_test = [] {
        // Default options enable partial unrolling only.
        {
            LoopUnrollOptions defaults;
            expect(!defaults.enable_full_unroll);
            expect(defaults.enable_partial_unroll);
        }
        // Full unroll disabled by default: the 4-trip loop falls through to
        // partial unroll.
        {
            Module m;
            auto loop = make_sum_loop(m, 4u);
            expect_valid(m);
            auto info = loop_unroll_pass_run_on_function(loop.kernel);
            expect(info.changed());
            expect(info.fully_unrolled_loop_count == 0u);
            expect(info.partially_unrolled_loop_count == 1u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u)
                << "full unroll gate must fall through to partial unroll";
            expect(count_reads_everywhere(loop.kernel) == 4u);
        }
        // Full and partial unroll disabled: the 4-trip loop is untouched.
        {
            Module m;
            auto loop = make_sum_loop(m, 4u);
            expect_valid(m);
            LoopUnrollOptions options;
            options.enable_full_unroll = false;
            options.enable_partial_unroll = false;
            options.enable_peeling = false;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(!info.changed());
            expect(info.fully_unrolled_loop_count == 0u);
            expect(info.partially_unrolled_loop_count == 0u);
            expect(info.peeled_loop_count == 0u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
        }
        // Peeling remains independent of the full-unroll gate.
        {
            Module m;
            auto loop = make_symbolic_loop(m, true, false, false);
            expect_valid(m);
            LoopUnrollOptions options;
            options.enable_full_unroll = false;
            options.enable_partial_unroll = false;
            options.enable_peeling = true;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(info.changed());
            expect(info.fully_unrolled_loop_count == 0u);
            expect(info.partially_unrolled_loop_count == 0u);
            expect(info.peeled_loop_count == 1u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
        }
    };

    "loop_unroll_partial_mode_gate_refuses_partial"_test = [] {
        // Default limits make a 16-trip loop a partial-unroll candidate only.
        {
            Module m;
            auto loop = make_sum_loop(m, 16u);
            expect_valid(m);
            LoopUnrollOptions options;
            options.full_unroll_max_trip_count = 4u;
            options.partial_unroll_factor = 4u;
            options.enable_partial_unroll = false;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(!info.changed());
            expect(info.fully_unrolled_loop_count == 0u);
            expect(info.partially_unrolled_loop_count == 0u);
            expect(info.peeled_loop_count == 0u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u)
                << "partial unroll gate must keep the loop";
            expect(count_reads_everywhere(loop.kernel) == 1u);
        }
        // Sanity: enabling partial unroll with the same limits still works.
        {
            Module m;
            auto loop = make_sum_loop(m, 16u);
            expect_valid(m);
            LoopUnrollOptions options;
            options.full_unroll_max_trip_count = 4u;
            options.partial_unroll_factor = 4u;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(info.changed());
            expect(info.fully_unrolled_loop_count == 0u);
            expect(info.partially_unrolled_loop_count == 1u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
        }
        // The partial-unroll gate keeps peeling enabled on a peelable loop.
        {
            Module m;
            auto loop = make_symbolic_loop(m, true, false, false);
            expect_valid(m);
            LoopUnrollOptions options;
            options.enable_partial_unroll = false;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(info.changed());
            expect(info.partially_unrolled_loop_count == 0u);
            expect(info.peeled_loop_count == 1u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
        }
    };

    "loop_unroll_partial_is_idempotent"_test = [] {
        Module m;
        auto loop = make_sum_loop(m, 16u);
        expect_valid(m);
        LoopUnrollOptions options;
        options.full_unroll_max_trip_count = 4u;
        options.partial_unroll_factor = 4u;
        auto first = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(first.partially_unrolled_loop_count == 1u);
        expect_valid(m);
        auto second = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(!second.changed())
            << "partially unrolled loop stride must not be re-unrolled";
        expect_valid(m);
    };

    "loop_unroll_runtime_signed_symbolic"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *bound = kernel->create_value_argument(Type::of<int32_t>());
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = make_integer_constant(m, Type::of<int32_t>(), 0u);
        auto *one = make_integer_constant(m, Type::of<int32_t>(), 1u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<int32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {iv, bound});
        b.cond_br(cmp, body, exit);
        b.set_insertion_point(body);
        auto *inc = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                           {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        iv->add_incoming(zero, entry);
        iv->add_incoming(inc, body);
        expect_valid(m);

        LoopUnrollOptions options;
        options.enable_runtime_unroll = true;
        options.partial_unroll_factor = 4u;
        auto info = loop_unroll_pass_run_on_function(kernel, options);
        expect(info.changed());
        expect(info.runtime_unrolled_loop_count == 1u);
        expect_valid(m);
    };

    "loop_unroll_peeling_first_iteration"_test = [] {
        Module m;
        auto loop = make_symbolic_loop(m, true, false, false);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);

        auto info = loop_unroll_pass_run_on_function(loop.kernel);
        expect(info.changed());
        expect(info.peeled_loop_count == 1u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u)
            << "peeling keeps the steady-state loop";

        // Main loop header induction PHI must now start at constant 1.
        bool found_constant_one = false;
        for (auto i = 0u; i < loop.iv->incoming_count(); ++i) {
            auto incoming = loop.iv->incoming(i);
            if (incoming.block == loop.latch) { continue; }
            uint64_t bits = 0u;
            if (constant_bits(incoming.value, bits) && bits == 1u) {
                found_constant_one = true;
            }
        }
        expect(found_constant_one)
            << "steady-state loop induction should start at 1";

        // SPIR-V restructure_cfg round-trip on the peeled loop.
        static_cast<void>(reg2mem_pass_run_on_function(loop.kernel));
        expect_valid(m);
        auto restructured = restructure_cfg_pass_run_on_function(loop.kernel);
        expect(restructured.succeeded())
            << "unstructured=" << restructured.unstructured_branch_count
            << " irreducible=" << restructured.irreducible_region_count
            << " invalid=" << restructured.invalid_construct_count;
        expect(restructured.restructured_loop_count >= 1u);
        expect_valid(m);
    };

    "loop_unroll_peeling_non_profitable_skipped"_test = [] {
        Module m;
        auto loop = make_symbolic_loop(m, false, false, false);
        expect_valid(m);
        auto info = loop_unroll_pass_run_on_function(loop.kernel);
        expect(!info.changed());
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);
    };

    "loop_unroll_runtime_unroll_symbolic"_test = [] {
        Module m;
        auto loop = make_symbolic_loop(m, false, false, false);
        expect_valid(m);

        LoopUnrollOptions options;
        options.enable_runtime_unroll = true;
        options.partial_unroll_factor = 4u;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.runtime_unrolled_loop_count == 1u);
        expect_valid(m);
        expect(count_loops(loop.kernel) >= 1u);
        // Scalar prologue body copy + 4 main loop copies.
        expect(count_reads_everywhere(loop.kernel) == 5u)
            << "prologue + 4 unrolled main iterations";

        // The preheader must compute the remainder with a bit-and mask.
        bool saw_bit_and = false;
        for (auto *block : loop.kernel->definition()->basic_blocks()) {
            if (block != loop.entry) { continue; }
            for (auto *inst : block->instructions()) {
                if (inst->isa<ArithmeticInst>() &&
                    static_cast<ArithmeticInst *>(inst)->op() ==
                        ArithmeticOp::BINARY_BIT_AND) {
                    saw_bit_and = true;
                }
            }
        }
        expect(saw_bit_and);
    };

    "loop_unroll_register_pressure_guard"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
        auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
        auto *two = make_integer_constant(m, Type::of<uint32_t>(), 2u);
        luisa::vector<ValueArgument *> args;
        for (auto i = 0u; i < 25u; ++i) {
            args.emplace_back(kernel->create_value_argument(Type::of<uint32_t>()));
        }
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {iv, two});
        b.cond_br(cmp, latch, exit);
        b.set_insertion_point(latch);
        Value *acc = iv;
        for (auto *arg : args) {
            acc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                         {acc, arg});
        }
        auto *inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        iv->add_incoming(zero, entry);
        iv->add_incoming(inc, latch);
        expect_valid(m);

        // Default cap (24 live 32-bit registers) refuses the 25 live-in args.
        LoopUnrollOptions relaxed;
        relaxed.enable_full_unroll = true;
        auto refused = loop_unroll_pass_run_on_function(kernel, relaxed);
        expect(!refused.changed());
        expect_valid(m);
        expect(count_loops(kernel) == 1u);

        // Raising the cap allows full unrolling.
        relaxed.max_live_in_32b_regs = 64u;
        auto allowed = loop_unroll_pass_run_on_function(kernel, relaxed);
        expect(allowed.changed());
        expect(allowed.fully_unrolled_loop_count == 1u);
        expect_valid(m);
        expect(count_loops(kernel) == 0u);
    };

    "loop_unroll_code_size_cap"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *def = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
        auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
        auto *four = make_integer_constant(m, Type::of<uint32_t>(), 4u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {iv, four});
        b.cond_br(cmp, latch, exit);
        b.set_insertion_point(latch);
        Value *chain = iv;
        for (auto i = 0u; i < 40u; ++i) {
            chain = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {chain, one});
        }
        auto *inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        iv->add_incoming(zero, entry);
        iv->add_incoming(inc, latch);
        expect_valid(m);

        LoopUnrollOptions options;
        options.enable_full_unroll = true;
        options.full_unroll_max_insts = 64u;
        options.full_unroll_max_trip_count = 16u;
        options.partial_unroll_max_body_insts = 0u;
        options.enable_peeling = false;
        options.max_live_in_32b_regs = 64u;
        auto info = loop_unroll_pass_run_on_function(kernel, options);
        expect(!info.changed()) << "body_insts * T exceeds the code-size cap";
        expect_valid(m);
        expect(count_loops(kernel) == 1u);
    };

    "loop_unroll_convergent_constant_trip_allowed"_test = [] {
        Module m;
        auto loop = make_header_loop(
            m, Type::of<uint32_t>(), 0u, 4u,
            [](HeaderLoop &l, XIRBuilder &b) noexcept {
                static_cast<void>(b.synchronize_block());
                // Keep sum PHI consistent.
                auto *one_f = make_integer_constant(*l.module, Type::of<float>(), 1u);
                auto *sum_next = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                                        {l.sum, one_f});
                l.sum->add_incoming(sum_next, l.latch);
            });
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);

        LoopUnrollOptions options;
        options.enable_full_unroll = true;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.fully_unrolled_loop_count == 1u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 0u);
        // Four cloned SYNCHRONIZE_BLOCK instructions remain.
        auto sync_count = size_t{0u};
        for (auto *block : loop.kernel->definition()->basic_blocks()) {
            sync_count += count_sync_blocks(block);
        }
        expect(sync_count == 4u);
    };

    "loop_unroll_convergent_divergent_symbolic_refused"_test = [] {
        Module m;
        auto loop = make_symbolic_loop(m, true, true, true);
        expect_valid(m);

        LoopUnrollOptions options;
        options.enable_runtime_unroll = true;
        options.enable_peeling = true;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(!info.changed())
            << "non-uniform symbolic loop with a barrier must not be unrolled/peeled";
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);
    };

    "loop_unroll_convergent_uniform_symbolic_allowed"_test = [] {
        Module m;
        auto loop = make_symbolic_loop(m, false, true, false);
        expect_valid(m);
        LoopUnrollOptions options;
        options.enable_runtime_unroll = true;
        options.partial_unroll_factor = 4u;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.runtime_unrolled_loop_count == 1u);
        expect_valid(m);
    };

    "loop_unroll_rejects_call_and_alloca"_test = [] {
        // CALL inside loop.
        {
            Module m;
            auto *external = m.create_external_function(Type::of<uint32_t>());
            static_cast<void>(external->create_value_argument(Type::of<uint32_t>()));
            auto loop = make_header_loop(
                m, Type::of<uint32_t>(), 0u, 4u,
                [&](HeaderLoop &l, XIRBuilder &b) noexcept {
                    auto *called = b.call(Type::of<uint32_t>(), external,
                                          {l.iv});
                    auto *one_f = make_integer_constant(*l.module, Type::of<float>(), 1u);
                    auto *sum_next = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                                            {l.sum, one_f});
                    static_cast<void>(called);
                    l.sum->add_incoming(sum_next, l.latch);
                });
            expect_valid(m);
            auto info = loop_unroll_pass_run_on_function(loop.kernel);
            expect(!info.changed());
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
        }
        // ALLOCA inside loop.
        {
            Module m;
            auto loop = make_header_loop(
                m, Type::of<uint32_t>(), 0u, 4u,
                [](HeaderLoop &l, XIRBuilder &b) noexcept {
                    static_cast<void>(b.alloca_local(Type::of<uint32_t>()));
                    auto *one_f = make_integer_constant(*l.module, Type::of<float>(), 1u);
                    auto *sum_next = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                                            {l.sum, one_f});
                    l.sum->add_incoming(sum_next, l.latch);
                });
            expect_valid(m);
            auto info = loop_unroll_pass_run_on_function(loop.kernel);
            expect(!info.changed());
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
        }
    };

    "loop_unroll_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *body = kernel->create_body_block();
        auto *true_const = make_integer_constant(m, Type::of<float>(), 1u);
        auto *zero_i = make_integer_constant(m, Type::of<int>(), 0u);
        static_cast<void>(true_const);
        static_cast<void>(zero_i);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        auto *true_bool = m.create_constant_one(Type::of<bool>());
        b.set_insertion_point(prep);
        b.cond_br(true_bool, lbody, merge);
        b.set_insertion_point(lbody);
        b.br(upd);
        b.set_insertion_point(upd);
        b.cond_br(true_bool, prep, merge);
        b.set_insertion_point(merge);
        b.return_void();
        expect_valid(m);

        auto function_info = loop_unroll_pass_run_on_function(kernel);
        expect(!function_info.changed());
        auto module_info = loop_unroll_pass_run_on_module(&m);
        expect(!module_info.changed());
        expect_valid(m);
    };

    "loop_unroll_profitability_unrolls_iv_indexed_local_alloca"_test = [] {
        Module m;
        auto loop = make_iv_local_array_loop(m, 16u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 1u);

        LoopUnrollOptions options;
        options.enable_full_unroll = true;
        options.enable_partial_unroll = true;
        options.enable_profitability_heuristic = true;
        auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
        expect(info.changed());
        expect(info.fully_unrolled_loop_count == 1u);
        expect(info.partially_unrolled_loop_count == 0u);
        expect_valid(m);
        expect(count_loops(loop.kernel) == 0u)
            << "IV-indexed local alloca must unlock profitability-gated full unroll";
    };

    "loop_unroll_profitability_skips_medium_recurrence_and_mem_partial"_test = [] {
        {
            Module m;
            auto loop = make_pure_recurrence_loop(m, 16u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
            LoopUnrollOptions options;
            options.enable_full_unroll = true;
            options.enable_partial_unroll = true;
            options.enable_profitability_heuristic = true;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(!info.changed());
            expect(info.fully_unrolled_loop_count == 0u);
            expect(info.partially_unrolled_loop_count == 0u);
            expect(info.peeled_loop_count == 0u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);

            // Sanity: the same recurrence unrolls without the heuristic.
            auto unrestricted = options;
            unrestricted.enable_profitability_heuristic = false;
            auto raw_info =
                loop_unroll_pass_run_on_function(loop.kernel, unrestricted);
            expect(raw_info.fully_unrolled_loop_count == 1u);
            expect_valid(m);
        }
        {
            Module m;
            auto loop = make_sum_loop(m, 64u);
            expect_valid(m);
            LoopUnrollOptions options;
            options.enable_full_unroll = true;
            options.enable_partial_unroll = true;
            options.enable_profitability_heuristic = true;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(!info.changed());
            expect(info.fully_unrolled_loop_count == 0u);
            expect(info.partially_unrolled_loop_count == 0u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
            expect(count_reads_everywhere(loop.kernel) == 1u);

            // Sanity: the same memory loop partially unrolls without the heuristic.
            auto unrestricted = options;
            unrestricted.enable_profitability_heuristic = false;
            auto raw_info =
                loop_unroll_pass_run_on_function(loop.kernel, unrestricted);
            expect(raw_info.partially_unrolled_loop_count == 1u);
            expect(count_reads_everywhere(loop.kernel) == 4u);
            expect_valid(m);
        }
    };

    "loop_unroll_profitability_allows_tiny_pure_full_and_large_pure_partial"_test = [] {
        {
            Module m;
            auto loop = make_pure_recurrence_loop(m, 4u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
            LoopUnrollOptions options;
            options.enable_full_unroll = true;
            options.enable_partial_unroll = true;
            options.enable_profitability_heuristic = true;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(info.changed());
            expect(info.fully_unrolled_loop_count == 1u);
            expect(info.partially_unrolled_loop_count == 0u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 0u);
        }
        {
            Module m;
            auto loop = make_pure_recurrence_loop(m, 64u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
            LoopUnrollOptions options;
            options.enable_full_unroll = true;
            options.enable_partial_unroll = true;
            options.enable_profitability_heuristic = true;
            auto info = loop_unroll_pass_run_on_function(loop.kernel, options);
            expect(info.changed());
            expect(info.fully_unrolled_loop_count == 0u);
            expect(info.partially_unrolled_loop_count == 1u);
            expect_valid(m);
            expect(count_loops(loop.kernel) == 1u);
        }
    };

    return 0;
}
