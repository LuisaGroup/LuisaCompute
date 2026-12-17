// Test for XIR loop strength reduction (LSR).
// This test covers:
// - shared base + i * stride + {0,4,8,12} rewritten to one additive IV PHI
// - LSR + load_store_vectorizer coalescing the scalar reads into float4
// - hard cap on new IV PHIs per loop (5 distinct strides -> 2 new PHIs)
// - max_loop_iv_phis refusal when the header already has 6 PHIs
// - strict 32-bit type preservation (no i64/u64 widening)
// - non-profitable i + 1 rewrite refusal
// - resource write IV users and module/report aggregation
// - structured control flow fail-closed behavior

#include "ut/ut.hpp"

#include "../../../../src/xir/passes/natural_loop.h"

#include <array>

#include <luisa/ast/type.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/load_store_vectorizer.h>
#include <luisa/xir/passes/loop_strength_reduce.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/verifier.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>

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

[[nodiscard]] size_t header_phi_count(BasicBlock *header) noexcept {
    auto count = size_t{0u};
    for (auto *inst : header->instructions()) {
        if (!inst->isa<PhiInst>()) { break; }
        ++count;
    }
    return count;
}

[[nodiscard]] size_t count_op_in_blocks(
    const luisa::vector<BasicBlock *> &blocks, const Type *result_type,
    ResourceReadOp op) noexcept {
    auto count = size_t{0u};
    for (auto *block : blocks) {
        for (auto *inst : block->instructions()) {
            if (!inst->isa<ResourceReadInst>()) { continue; }
            auto *read = static_cast<ResourceReadInst *>(inst);
            if (read->op() == op && read->type() == result_type) { ++count; }
        }
    }
    return count;
}

[[nodiscard]] size_t count_arithmetic_mul(
    const luisa::vector<BasicBlock *> &blocks) noexcept {
    auto count = size_t{0u};
    for (auto *block : blocks) {
        for (auto *inst : block->instructions()) {
            if (inst->isa<ArithmeticInst>() &&
                static_cast<ArithmeticInst *>(inst)->op() ==
                    ArithmeticOp::BINARY_MUL) {
                ++count;
            }
        }
    }
    return count;
}

struct LSRFixture {
    Module *module{nullptr};
    KernelFunction *kernel{nullptr};
    ResourceArgument *buffer{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *exit{nullptr};
    PhiInst *iv{nullptr};
    ArithmeticInst *inc{nullptr};
};

template<typename BuildBody>
[[nodiscard]] LSRFixture make_lsr_loop(
    Module &m, const Type *iv_type, uint64_t bound_bits,
    uint32_t extra_header_phis, BuildBody &&build_body) noexcept {
    LSRFixture f;
    f.module = &m;
    f.kernel = m.create_kernel();
    auto *def = f.kernel->definition();
    f.buffer = f.kernel->create_resource_argument(Type::buffer(nullptr));
    f.entry = f.kernel->create_body_block();
    f.header = def->create_basic_block();
    f.body = def->create_basic_block();
    f.exit = def->create_basic_block();
    auto *zero = make_integer_constant(m, iv_type, 0u);
    auto *one = make_integer_constant(m, iv_type, 1u);
    auto *bound = make_integer_constant(m, iv_type, bound_bits);
    luisa::vector<PhiInst *> extra_phis;
    XIRBuilder b;
    b.set_insertion_point(f.entry);
    b.br(f.header);
    b.set_insertion_point(f.header);
    f.iv = b.phi(iv_type);
    for (auto i = 0u; i < extra_header_phis; ++i) {
        extra_phis.emplace_back(b.phi(iv_type));
    }
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {f.iv, bound});
    b.cond_br(cmp, f.body, f.exit);
    b.set_insertion_point(f.body);
    build_body(f, b);
    f.inc = b.call(iv_type, ArithmeticOp::BINARY_ADD, {f.iv, one});
    b.br(f.header);
    b.set_insertion_point(f.exit);
    b.return_void();
    f.iv->add_incoming(zero, f.entry);
    f.iv->add_incoming(f.inc, f.body);
    for (auto *phi : extra_phis) {
        phi->add_incoming(zero, f.entry);
        phi->add_incoming(zero, f.body);
    }
    return f;
}

struct SharedBaseLoop {
    Module *module{nullptr};
    KernelFunction *kernel{nullptr};
    ResourceArgument *in_buffer{nullptr};
    ResourceArgument *out_buffer{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *exit{nullptr};
    PhiInst *iv{nullptr};
    ArithmeticInst *inc{nullptr};
};

[[nodiscard]] SharedBaseLoop make_shared_base_loop(Module &m) noexcept {
    SharedBaseLoop loop;
    loop.module = &m;
    loop.kernel = m.create_kernel();
    auto *def = loop.kernel->definition();
    loop.in_buffer = loop.kernel->create_resource_argument(Type::buffer(nullptr));
    loop.out_buffer = loop.kernel->create_resource_argument(Type::buffer(nullptr));
    auto *arg = loop.kernel->create_value_argument(Type::of<uint32_t>());
    loop.entry = loop.kernel->create_body_block();
    loop.header = def->create_basic_block();
    loop.body = def->create_basic_block();
    loop.exit = def->create_basic_block();
    auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
    auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
    auto *four = make_integer_constant(m, Type::of<uint32_t>(), 4u);
    auto *eight = make_integer_constant(m, Type::of<uint32_t>(), 8u);
    auto *twelve = make_integer_constant(m, Type::of<uint32_t>(), 12u);
    auto *sixteen = make_integer_constant(m, Type::of<uint32_t>(), 16u);
    auto *bound = make_integer_constant(m, Type::of<uint32_t>(), 8u);
    XIRBuilder b;
    b.set_insertion_point(loop.entry);
    auto *base = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
                        {arg, four});
    b.br(loop.header);
    b.set_insertion_point(loop.header);
    loop.iv = b.phi(Type::of<uint32_t>());
    auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                       {loop.iv, bound});
    b.cond_br(cmp, loop.body, loop.exit);
    b.set_insertion_point(loop.body);
    auto *scaled = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_MUL,
                          {loop.iv, sixteen});
    auto *p0 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                      {base, scaled});
    auto *p1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                      {p0, four});
    auto *p2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                      {p0, eight});
    auto *p3 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                      {p0, twelve});
    auto *r0 = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                      {loop.in_buffer, p0});
    auto *r1 = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                      {loop.in_buffer, p1});
    auto *r2 = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                      {loop.in_buffer, p2});
    auto *r3 = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                      {loop.in_buffer, p3});
    auto *s01 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {r0, r1});
    auto *s23 = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {r2, r3});
    auto *sum = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD, {s01, s23});
    static_cast<void>(b.call(ResourceWriteOp::BYTE_BUFFER_WRITE,
                             {loop.out_buffer, zero, sum}));
    loop.inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                      {loop.iv, one});
    b.br(loop.header);
    b.set_insertion_point(loop.exit);
    b.return_void();
    loop.iv->add_incoming(zero, loop.entry);
    loop.iv->add_incoming(loop.inc, loop.body);
    return loop;
}

// Two independent innermost loops whose byte-buffer indices are
// `(iv << 4) + 4`. The SCEV for the shift synthesizes a stride constant 16
// that is deliberately absent from the module, so the analysis owns it as a
// detached constant; LSR must re-intern it instead of leaking it into the IR.
struct SyntheticStrideLoops {
    Module *module{nullptr};
    KernelFunction *kernel{nullptr};
    ResourceArgument *buffer{nullptr};
    BasicBlock *entry{nullptr};
    std::array<BasicBlock *, 2> headers{};
    std::array<BasicBlock *, 2> bodies{};
    std::array<PhiInst *, 2> ivs{};
};

[[nodiscard]] SyntheticStrideLoops make_synthetic_stride_loops(Module &m) noexcept {
    SyntheticStrideLoops f;
    f.module = &m;
    f.kernel = m.create_kernel();
    auto *def = f.kernel->definition();
    f.buffer = f.kernel->create_resource_argument(Type::buffer(nullptr));
    f.entry = f.kernel->create_body_block();
    auto *pre1 = def->create_basic_block();
    auto *exit = def->create_basic_block();
    for (auto i = 0u; i < 2u; ++i) {
        f.headers[i] = def->create_basic_block();
        f.bodies[i] = def->create_basic_block();
    }
    auto *zero = make_integer_constant(m, Type::of<uint32_t>(), 0u);
    auto *one = make_integer_constant(m, Type::of<uint32_t>(), 1u);
    auto *four = make_integer_constant(m, Type::of<uint32_t>(), 4u);
    auto *bound = make_integer_constant(m, Type::of<uint32_t>(), 8u);
    XIRBuilder b;
    b.set_insertion_point(f.entry);
    b.br(f.headers[0]);
    for (auto i = 0u; i < 2u; ++i) {
        auto *header = f.headers[i];
        auto *body = f.bodies[i];
        auto *next = i == 0u ? pre1 : exit;
        b.set_insertion_point(header);
        f.ivs[i] = b.phi(Type::of<uint32_t>());
        auto *cmp = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS,
                           {f.ivs[i], bound});
        b.cond_br(cmp, body, next);
        b.set_insertion_point(body);
        auto *scaled = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_SHIFT_LEFT,
                              {f.ivs[i], four});
        auto *index = b.call(Type::of<uint32_t>(),
                             ArithmeticOp::BINARY_ADD,
                             {scaled, four});
        static_cast<void>(b.call(Type::of<float>(),
                                 ResourceReadOp::BYTE_BUFFER_READ,
                                 {f.buffer, index}));
        auto *inc = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {f.ivs[i], one});
        b.br(header);
        f.ivs[i]->add_incoming(zero, i == 0u ? f.entry : pre1);
        f.ivs[i]->add_incoming(inc, body);
    }
    b.set_insertion_point(pre1);
    b.br(f.headers[1]);
    b.set_insertion_point(exit);
    b.return_void();
    return f;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "lsr_shared_base_offsets_and_lsv_chain"_test = [] {
        Module m;
        auto loop = make_shared_base_loop(m);
        expect_valid(m);
        expect(header_phi_count(loop.header) == 1u);

        auto info = loop_strength_reduce_pass_run_on_function(loop.kernel);
        expect(info.changed());
        expect(info.created_iv_phi_count == 1u);
        expect(info.reduced_user_count == 4u);
        expect_valid(m);

        expect(header_phi_count(loop.header) == 2u);
        auto *new_phi = static_cast<PhiInst *>(loop.header->instructions().front()->next());
        expect(new_phi->isa<PhiInst>());
        expect(new_phi->type() == Type::of<uint32_t>());
        expect(new_phi->incoming_count() == 2u);
        // Check additive latch recurrence p + stride.
        auto found_step = false;
        for (auto i = 0u; i < new_phi->incoming_count(); ++i) {
            auto incoming = new_phi->incoming(i);
            if (incoming.block != loop.body) { continue; }
            expect(incoming.value->isa<ArithmeticInst>());
            auto *step = static_cast<ArithmeticInst *>(incoming.value);
            expect(step->op() == ArithmeticOp::BINARY_ADD);
            expect(step->operand(0u) == new_phi || step->operand(1u) == new_phi);
            auto *stride_value = step->operand(0u) == new_phi ?
                                     step->operand(1u) :
                                     step->operand(0u);
            uint64_t bits = 0u;
            expect(constant_bits(stride_value, bits));
            expect(bits == 16u);
            found_step = true;
        }
        expect(found_step);

        // No BINARY_MUL remains inside the loop body after LSR cleanup.
        expect(count_arithmetic_mul({loop.header, loop.body}) == 0u)
            << "the i * stride multiply must be eliminated";

        // Reads use p, p + 4, p + 8, p + 12.
        std::array<bool, 4> offsets_seen{false, false, false, false};
        auto read_count = 0u;
        for (auto *inst : loop.body->instructions()) {
            if (!inst->isa<ResourceReadInst>()) { continue; }
            auto *read = static_cast<ResourceReadInst *>(inst);
            auto *index = read->operand(1u);
            ++read_count;
            uint64_t offset = 0u;
            if (index == new_phi) {
                offset = 0u;
            } else if (index->isa<ArithmeticInst>()) {
                auto *add = static_cast<ArithmeticInst *>(index);
                expect(add->op() == ArithmeticOp::BINARY_ADD);
                auto base_is_phi = add->operand(0u) == new_phi ||
                                   add->operand(1u) == new_phi;
                expect(base_is_phi);
                auto *offset_value = add->operand(0u) == new_phi ?
                                         add->operand(1u) :
                                         add->operand(0u);
                expect(constant_bits(offset_value, offset));
            } else {
                expect(false) << "unexpected read index shape after LSR";
            }
            if (offset == 0u) { offsets_seen[0] = true; }
            if (offset == 4u) { offsets_seen[1] = true; }
            if (offset == 8u) { offsets_seen[2] = true; }
            if (offset == 12u) { offsets_seen[3] = true; }
        }
        expect(read_count == 4u);
        expect(offsets_seen[0] && offsets_seen[1] &&
               offsets_seen[2] && offsets_seen[3]);

        // Idempotence: a second LSR run must not create more IV PHIs.
        auto second = loop_strength_reduce_pass_run_on_function(loop.kernel);
        expect(!second.changed());
        expect_valid(m);

        // Chained load-store vectorization coalesces all four scalar reads.
        auto lsv = load_store_vectorizer_pass_run_on_function(loop.kernel);
        expect(lsv.changed());
        expect(lsv.vectorized_load_group_count >= 1u);
        expect(lsv.merged_load_count >= 4u);
        expect_valid(m);
        expect(count_op_in_blocks({loop.header, loop.body},
                                  Type::vector(Type::of<float>(), 4u),
                                  ResourceReadOp::BYTE_BUFFER_READ) == 1u);
        expect(count_op_in_blocks({loop.header, loop.body},
                                  Type::of<float>(),
                                  ResourceReadOp::BYTE_BUFFER_READ) == 0u);
    };

    "lsr_zero_base_i_times_stride_offsets_share_group"_test = [] {
        Module m;
        auto f = make_lsr_loop(
            m, Type::of<uint32_t>(), 8u, 0u,
            [](LSRFixture &fixture, XIRBuilder &b) noexcept {
                auto *sixteen = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 16u);
                auto *four = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 4u);
                auto *eight = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 8u);
                auto *scaled = b.call(Type::of<uint32_t>(),
                                      ArithmeticOp::BINARY_MUL,
                                      {fixture.iv, sixteen});
                auto *p1 = b.call(Type::of<uint32_t>(),
                                  ArithmeticOp::BINARY_ADD, {scaled, four});
                auto *p2 = b.call(Type::of<uint32_t>(),
                                  ArithmeticOp::BINARY_ADD, {scaled, eight});
                for (auto *index : {scaled, p1, p2}) {
                    static_cast<void>(b.call(
                        Type::of<float>(),
                        ResourceReadOp::BYTE_BUFFER_READ,
                        {fixture.buffer, index}));
                }
            });
        expect_valid(m);
        auto info = loop_strength_reduce_pass_run_on_function(f.kernel);
        expect(info.changed());
        expect(info.created_iv_phi_count == 1u);
        expect(info.reduced_user_count == 3u);
        expect(header_phi_count(f.header) == 2u);
        expect(count_arithmetic_mul({f.header, f.body}) == 0u);
        expect_valid(m);
    };

    "lsr_hard_cap_five_strides"_test = [] {
        Module m;
        auto f = make_lsr_loop(
            m, Type::of<uint32_t>(), 8u, 0u,
            [](LSRFixture &fixture, XIRBuilder &b) noexcept {
                auto *base = fixture.kernel->create_value_argument(Type::of<uint32_t>());
                auto *zero_f = make_integer_constant(*fixture.module, Type::of<float>(), 0u);
                static_cast<void>(zero_f);
                Value *sum = nullptr;
                for (uint64_t stride : {16u, 32u, 48u, 64u, 80u}) {
                    auto *stride_c = make_integer_constant(
                        *fixture.module, Type::of<uint32_t>(), stride);
                    auto *scaled = b.call(Type::of<uint32_t>(),
                                          ArithmeticOp::BINARY_MUL,
                                          {fixture.iv, stride_c});
                    auto *index = b.call(Type::of<uint32_t>(),
                                         ArithmeticOp::BINARY_ADD,
                                         {base, scaled});
                    auto *read = b.call(Type::of<float>(),
                                        ResourceReadOp::BYTE_BUFFER_READ,
                                        {fixture.buffer, index});
                    if (sum == nullptr) {
                        sum = read;
                    } else {
                        sum = b.call(Type::of<float>(),
                                     ArithmeticOp::BINARY_ADD, {sum, read});
                    }
                }
                static_cast<void>(sum);
            });
        expect_valid(m);
        expect(header_phi_count(f.header) == 1u);

        auto info = loop_strength_reduce_pass_run_on_function(f.kernel);
        expect(info.changed());
        expect(info.created_iv_phi_count == 2u)
            << "must respect max_new_iv_phis_per_loop";
        expect(info.reduced_user_count == 2u);
        expect(header_phi_count(f.header) == 3u);
        expect_valid(m);
    };

    "lsr_max_loop_iv_phis_cap"_test = [] {
        Module m;
        auto f = make_lsr_loop(
            m, Type::of<uint32_t>(), 8u, 5u,
            [](LSRFixture &fixture, XIRBuilder &b) noexcept {
                auto *base = fixture.kernel->create_value_argument(Type::of<uint32_t>());
                auto *sixteen = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 16u);
                auto *scaled = b.call(Type::of<uint32_t>(),
                                      ArithmeticOp::BINARY_MUL,
                                      {fixture.iv, sixteen});
                auto *index = b.call(Type::of<uint32_t>(),
                                     ArithmeticOp::BINARY_ADD,
                                     {base, scaled});
                static_cast<void>(b.call(
                    Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                    {fixture.buffer, index}));
            });
        expect_valid(m);
        expect(header_phi_count(f.header) == 6u);

        auto info = loop_strength_reduce_pass_run_on_function(f.kernel);
        expect(!info.changed());
        expect(info.created_iv_phi_count == 0u);
        expect(info.reduced_user_count == 0u);
        expect(header_phi_count(f.header) == 6u);
        expect_valid(m);
    };

    "lsr_preserves_32bit_types"_test = [] {
        auto run = [](const Type *iv_type) noexcept {
            Module m;
            auto f = make_lsr_loop(
                m, iv_type, 8u, 0u,
                [iv_type](LSRFixture &fixture, XIRBuilder &b) noexcept {
                    auto *base = fixture.kernel->create_value_argument(iv_type);
                    auto *sixteen = make_integer_constant(
                        *fixture.module, iv_type, 16u);
                    auto *four = make_integer_constant(
                        *fixture.module, iv_type, 4u);
                    auto *eight = make_integer_constant(
                        *fixture.module, iv_type, 8u);
                    auto *twelve = make_integer_constant(
                        *fixture.module, iv_type, 12u);
                    auto *scaled = b.call(iv_type, ArithmeticOp::BINARY_MUL,
                                          {fixture.iv, sixteen});
                    auto *p0 = b.call(iv_type, ArithmeticOp::BINARY_ADD,
                                      {base, scaled});
                    auto *p1 = b.call(iv_type, ArithmeticOp::BINARY_ADD,
                                      {p0, four});
                    auto *p2 = b.call(iv_type, ArithmeticOp::BINARY_ADD,
                                      {p0, eight});
                    auto *p3 = b.call(iv_type, ArithmeticOp::BINARY_ADD,
                                      {p0, twelve});
                    Value *sum = nullptr;
                    for (auto *index : {p0, p1, p2, p3}) {
                        auto *read = b.call(
                            iv_type, ResourceReadOp::BYTE_BUFFER_READ,
                            {fixture.buffer, index});
                        if (sum == nullptr) {
                            sum = read;
                        } else {
                            sum = b.call(iv_type, ArithmeticOp::BINARY_ADD,
                                         {sum, read});
                        }
                    }
                    static_cast<void>(sum);
                });
            expect_valid(m);
            auto info = loop_strength_reduce_pass_run_on_function(f.kernel);
            expect(info.changed());
            expect(info.created_iv_phi_count == 1u);
            expect(info.reduced_user_count == 4u);
            expect_valid(m);

            // No 64-bit integer type anywhere in the module.
            auto has_64bit_int = [](const Type *type) noexcept {
                return type != nullptr &&
                       (type->is_int64() || type->is_uint64());
            };
            auto saw_64bit = false;
            for (auto *c : m.constant_list()) {
                if (c != nullptr && has_64bit_int(c->type())) {
                    saw_64bit = true;
                }
            }
            for (auto *function : m.function_list()) {
                auto *def = function == nullptr ? nullptr : function->definition();
                if (def == nullptr) { continue; }
                for (auto *block : def->basic_blocks()) {
                    for (auto *inst : block->instructions()) {
                        if (has_64bit_int(inst->type())) { saw_64bit = true; }
                        for (auto i = 0u; i < inst->operand_count(); ++i) {
                            auto *operand = inst->operand(i);
                            if (operand != nullptr &&
                                has_64bit_int(operand->type())) {
                                saw_64bit = true;
                            }
                        }
                    }
                }
            }
            expect(!saw_64bit) << "32-bit recurrences must never widen to 64-bit";
        };
        run(Type::of<uint32_t>());
        run(Type::of<int32_t>());
    };

    "lsr_non_profitable_single_add_not_rewritten"_test = [] {
        Module m;
        auto f = make_lsr_loop(
            m, Type::of<uint32_t>(), 8u, 0u,
            [](LSRFixture &fixture, XIRBuilder &b) noexcept {
                auto *one = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 1u);
                auto *index = b.call(Type::of<uint32_t>(),
                                     ArithmeticOp::BINARY_ADD,
                                     {fixture.iv, one});
                static_cast<void>(b.call(
                    Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                    {fixture.buffer, index}));
            });
        expect_valid(m);
        auto info = loop_strength_reduce_pass_run_on_function(f.kernel);
        expect(!info.changed());
        expect(info.created_iv_phi_count == 0u);
        expect(header_phi_count(f.header) == 1u);
        expect_valid(m);
    };

    "lsr_resource_writes_and_module_report"_test = [] {
        Module m;
        auto f = make_lsr_loop(
            m, Type::of<uint32_t>(), 8u, 0u,
            [](LSRFixture &fixture, XIRBuilder &b) noexcept {
                auto *base = fixture.kernel->create_value_argument(Type::of<uint32_t>());
                auto *sixteen = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 16u);
                auto *four = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 4u);
                auto *eight = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 8u);
                auto *twelve = make_integer_constant(
                    *fixture.module, Type::of<uint32_t>(), 12u);
                auto *value = make_integer_constant(
                    *fixture.module, Type::of<float>(), 1u);
                auto *scaled = b.call(Type::of<uint32_t>(),
                                      ArithmeticOp::BINARY_MUL,
                                      {fixture.iv, sixteen});
                auto *p0 = b.call(Type::of<uint32_t>(),
                                  ArithmeticOp::BINARY_ADD, {base, scaled});
                auto *p1 = b.call(Type::of<uint32_t>(),
                                  ArithmeticOp::BINARY_ADD, {p0, four});
                auto *p2 = b.call(Type::of<uint32_t>(),
                                  ArithmeticOp::BINARY_ADD, {p0, eight});
                auto *p3 = b.call(Type::of<uint32_t>(),
                                  ArithmeticOp::BINARY_ADD, {p0, twelve});
                for (auto *index : {p0, p1, p2, p3}) {
                    static_cast<void>(b.call(
                        ResourceWriteOp::BYTE_BUFFER_WRITE,
                        {fixture.buffer, index, value}));
                }
            });
        expect_valid(m);

        PassReport report;
        auto info = loop_strength_reduce_pass_run_on_module(
            &m, {}, &report);
        expect(info.changed());
        expect(info.created_iv_phi_count == 1u);
        expect(info.reduced_user_count == 4u);
        expect_valid(m);
        auto saw_reduced = false;
        auto saw_created = false;
        for (auto &entry : report.entries()) {
            if (entry.key == "reduced_user_count") {
                saw_reduced = entry.value == 4u;
            }
            if (entry.key == "created_iv_phi_count") {
                saw_created = entry.value == 1u;
            }
        }
        expect(saw_reduced);
        expect(saw_created);
    };

    "lsr_skips_local_alloca_gep_indices"_test = [] {
        Module m;
        auto f = make_lsr_loop(
            m, Type::of<uint32_t>(), 8u, 0u,
            [](LSRFixture &, XIRBuilder &) noexcept {});
        XIRBuilder b;
        b.set_insertion_point(f.entry->instructions().head_sentinel());
        auto *array_type = Type::array(Type::of<float>(), 4u);
        auto *arr = b.alloca_local(array_type);
        expect(arr->is_local());
        b.set_insertion_point(f.body->terminator()->prev());
        auto *four = make_integer_constant(
            *f.module, Type::of<uint32_t>(), 4u);
        auto *scaled = b.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_MUL,
                              {f.iv, four});
        auto *index = b.call(Type::of<uint32_t>(),
                             ArithmeticOp::BINARY_ADD,
                             {scaled, four});
        auto *slot = b.gep(Type::of<float>(), arr, {index});
        auto *loaded = b.load(Type::of<float>(), slot);
        static_cast<void>(loaded);
        expect_valid(m);
        expect(header_phi_count(f.header) == 1u);

        auto info = loop_strength_reduce_pass_run_on_function(f.kernel);
        expect(!info.changed());
        expect(info.created_iv_phi_count == 0u);
        expect(info.reduced_user_count == 0u);
        expect(header_phi_count(f.header) == 1u);
        expect(slot->index(0u) == index);
        expect_valid(m);
    };

    "lsr_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *body = kernel->create_body_block();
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

        auto function_info =
            loop_strength_reduce_pass_run_on_function(kernel);
        expect(!function_info.changed());
        auto module_info = loop_strength_reduce_pass_run_on_module(&m);
        expect(!module_info.changed());
        expect_valid(m);
    };

    "lsr_materializes_module_owned_constants_across_loops"_test = [] {
        Module m;
        auto f = make_synthetic_stride_loops(m);
        expect_valid(m);
        expect(header_phi_count(f.headers[0]) == 1u);
        expect(header_phi_count(f.headers[1]) == 1u);

        // The synthesized stride (1 << 4 == 16) must be absent from the module
        // so SCEV synthesis has to allocate a detached analysis-owned constant.
        auto module_has_16 = false;
        for (auto *c : m.constant_list()) {
            uint64_t bits = 0u;
            if (constant_bits(c, bits) && bits == 16u) { module_has_16 = true; }
        }
        expect(!module_has_16);

        auto info = loop_strength_reduce_pass_run_on_function(f.kernel);
        expect(info.changed());
        expect(info.created_iv_phi_count == 2u);
        expect(info.reduced_user_count == 2u);
        expect_valid(m);

        // Every materialized stride operand must be a module-owned constant,
        // never a detached SCEV constant that dies with the SCEVAnalysis.
        auto checked_steps = 0u;
        for (auto i = 0u; i < 2u; ++i) {
            expect(header_phi_count(f.headers[i]) == 2u);
            auto *iv_phi = static_cast<PhiInst *>(
                f.headers[i]->instructions().front()->next());
            expect(iv_phi->isa<PhiInst>());
            expect(iv_phi->type() == Type::of<uint32_t>());
            for (auto k = 0u; k < iv_phi->incoming_count(); ++k) {
                auto incoming = iv_phi->incoming(k);
                if (incoming.block != f.bodies[i]) { continue; }
                expect(incoming.value->isa<ArithmeticInst>());
                auto *step = static_cast<ArithmeticInst *>(incoming.value);
                expect(step->op() == ArithmeticOp::BINARY_ADD);
                expect(step->operand(0u) == iv_phi ||
                       step->operand(1u) == iv_phi);
                auto *stride_value = step->operand(0u) == iv_phi ?
                                         step->operand(1u) :
                                         step->operand(0u);
                uint64_t bits = 0u;
                expect(constant_bits(stride_value, bits));
                expect(bits == 16u);
                auto in_module = false;
                for (auto *c : m.constant_list()) {
                    if (c == stride_value) { in_module = true; break; }
                }
                expect(in_module)
                    << "materialized stride must be a module-owned constant";
                ++checked_steps;
            }
        }
        expect(checked_steps == 2u);

        // A second analysis/run over both loops must not dereference a freed
        // operand and must be idempotent.
        auto second = loop_strength_reduce_pass_run_on_function(f.kernel);
        expect(!second.changed());
        expect_valid(m);
    };

    return 0;
}
