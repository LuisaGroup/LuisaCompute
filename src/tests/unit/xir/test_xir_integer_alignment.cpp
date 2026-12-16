#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/passes/integer_alignment.h>
#include <luisa/xir/verifier.h>

#include <limits>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

template<typename T>
[[nodiscard]] Constant *make_constant(Module &module, T value) noexcept {
    return module.create_constant(Type::of<T>(), &value);
}

void expect_module_valid(Module &m) noexcept {
    auto verification = xir_verify_module(&m);
    expect(verification.succeeded())
        << (verification.errors.empty() ? "unknown XIR verification error" :
                                          verification.errors.front().message.c_str());
}

}// namespace

int main() {

    "integer_alignment_proves_runtime_soa_linear_form"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *capacity = kernel->create_value_argument(Type::of<uint>());
        auto *frame = kernel->create_value_argument(Type::of<uint>());
        auto *body = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *capacity_term = builder.call(
            Type::of<uint>(), ArithmeticOp::BINARY_MUL,
            {capacity, make_constant(module, 12u)});
        auto *frame_term = builder.call(
            Type::of<uint>(), ArithmeticOp::BINARY_MUL,
            {frame, make_constant(module, 4u)});
        auto *offset = builder.call(
            Type::of<uint>(), ArithmeticOp::BINARY_ADD,
            {capacity_term, frame_term});
        builder.return_void();

        expect(integer_value_guaranteed_alignment(offset, 16u) == 4u)
            << "capacity * 12 + frame * 4 is divisible by four for all inputs";
        expect(integer_value_guaranteed_alignment(capacity, 16u) == 1u)
            << "an unconstrained value argument has no fabricated alignment";
    };

    "integer_alignment_obeys_modular_transfer_rules"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *value = kernel->create_value_argument(Type::of<uint>());
        auto *condition = kernel->create_value_argument(Type::of<bool>());
        auto *body = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *times_six = builder.call(
            Type::of<uint>(), ArithmeticOp::BINARY_MUL,
            {value, make_constant(module, 6u)});
        auto *plus_eight = builder.call(
            Type::of<uint>(), ArithmeticOp::BINARY_ADD,
            {times_six, make_constant(module, 8u)});
        auto *masked = builder.call(
            Type::of<uint>(), ArithmeticOp::BINARY_BIT_AND,
            {value, make_constant(module, ~uint{7u})});
        auto *selected = builder.call(
            Type::of<uint>(), ArithmeticOp::SELECT,
            {masked, make_constant(module, 16u), condition});
        auto *shifted = builder.call(
            Type::of<uint>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {value, make_constant(module, 3u)});
        builder.return_void();

        expect(integer_value_guaranteed_alignment(times_six, 16u) == 2u);
        expect(integer_value_guaranteed_alignment(plus_eight, 16u) == 2u);
        expect(integer_value_guaranteed_alignment(masked, 16u) == 8u);
        expect(integer_value_guaranteed_alignment(selected, 16u) == 8u);
        expect(integer_value_guaranteed_alignment(shifted, 16u) == 8u);
    };

    "integer_alignment_handles_zero_negative_casts_and_caps"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *body = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *zero = make_constant(module, uint64_t{0u});
        auto *negative_eight = make_constant(module, int32_t{-8});
        auto *cast = builder.cast_(
            Type::of<uint64_t>(), CastOp::STATIC_CAST,
            negative_eight);
        builder.return_void();

        expect(integer_value_guaranteed_alignment(zero, 12u) == 8u)
            << "a non-power-of-two cap is rounded down before analysis";
        expect(integer_value_guaranteed_alignment(negative_eight, 16u) == 8u);
        expect(integer_value_guaranteed_alignment(cast, 16u) == 8u)
            << "integer extension preserves low zero bits";
        expect(integer_value_guaranteed_alignment(cast, 0u) == 1u);
    };

    "integer_alignment_does_not_self_prove_cyclic_phi"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *entry = kernel->create_body_block();
        auto *loop = kernel->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.br(loop);
        builder.set_insertion_point(loop);
        auto *phi = builder.phi(
            Type::of<uint>(), {{make_constant(module, 0u), entry}});
        auto *next = builder.call(
            Type::of<uint>(), ArithmeticOp::BINARY_ADD,
            {phi, make_constant(module, 4u)});
        phi->add_incoming(next, loop);
        builder.br(loop);

        expect(integer_value_guaranteed_alignment(phi, 16u) == 1u)
            << "recursive facts require a dedicated fixed-point proof";
    };

    "alignment_analysis_assume_mask_propagates_through_expressions"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *base = kernel->create_value_argument(Type::of<uint32_t>());
        auto *body = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {base, make_constant(module, uint32_t{15u})});
        auto *before_assume = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {base, make_constant(module, uint32_t{12u})});
        auto *condition = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
            {masked, make_constant(module, uint32_t{0u})});
        expect(masked->type() == Type::of<uint32_t>());
        builder.assume_(condition);
        auto *plus_four = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {base, make_constant(module, uint32_t{4u})});
        auto *times_two = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_MUL,
            {base, make_constant(module, uint32_t{2u})});
        auto *plus_sixteen = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {base, make_constant(module, uint32_t{16u})});
        auto *context = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {base, make_constant(module, uint32_t{1u})});
        builder.return_void();

        AlignmentAnalysis analysis;
        analysis.analyze(kernel, 64u);
        expect(analysis.is_analyzed());
        expect(analysis.guaranteed_alignment(base, context, 16u) == 16u)
            << "dominating (base & 15) == 0 proves 16-byte alignment";
        expect(analysis.guaranteed_alignment(base, context, 64u) == 16u);
        expect(analysis.guaranteed_alignment(plus_four, context, 16u) == 4u);
        expect(analysis.guaranteed_alignment(times_two, context, 64u) == 32u);
        expect(analysis.guaranteed_alignment(plus_sixteen, context, 64u) == 16u);
        expect(analysis.guaranteed_alignment(base, before_assume, 16u) == 1u)
            << "an assume after the context does not dominate it";
        expect_module_valid(module);
    };

    "alignment_analysis_assume_mod_and_nonzero_mask_patterns"_test = [] {
        {
            Module module;
            auto *kernel = module.create_kernel();
            auto *base = kernel->create_value_argument(Type::of<uint32_t>());
            auto *body = kernel->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *mod = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_MOD,
                {base, make_constant(module, uint32_t{16u})});
            auto *condition = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                {mod, make_constant(module, uint32_t{0u})});
            builder.assume_(condition);
            auto *context = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {base, make_constant(module, uint32_t{1u})});
            builder.return_void();

            AlignmentAnalysis analysis;
            analysis.analyze(kernel, 64u);
            expect(analysis.guaranteed_alignment(base, context, 16u) == 16u)
                << "(base % 16) == 0 proves 16-byte alignment";
            expect_module_valid(module);
        }
        {
            Module module;
            auto *kernel = module.create_kernel();
            auto *base = kernel->create_value_argument(Type::of<uint32_t>());
            auto *body = kernel->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *masked = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                {base, make_constant(module, uint32_t{15u})});
            auto *condition = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                {masked, make_constant(module, uint32_t{8u})});
            builder.assume_(condition);
            auto *context = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {base, make_constant(module, uint32_t{1u})});
            builder.return_void();

            AlignmentAnalysis analysis;
            analysis.analyze(kernel, 64u);
            expect(analysis.guaranteed_alignment(base, context, 16u) == 1u)
                << "a non-zero low-bit result does not prove divisibility";
            expect_module_valid(module);
        }
    };

    "alignment_analysis_non_dominating_branch_assume_is_rejected"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *base = kernel->create_value_argument(Type::of<uint32_t>());
        auto *condition = kernel->create_value_argument(Type::of<bool>());
        auto *entry = kernel->create_body_block();
        auto *true_block = kernel->create_basic_block();
        auto *false_block = kernel->create_basic_block();
        auto *merge = kernel->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.cond_br(condition, true_block, false_block);
        builder.set_insertion_point(true_block);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {base, make_constant(module, uint32_t{15u})});
        auto *assume_condition = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
            {masked, make_constant(module, uint32_t{0u})});
        builder.assume_(assume_condition);
        auto *true_context = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {base, make_constant(module, uint32_t{1u})});
        builder.br(merge);
        builder.set_insertion_point(false_block);
        auto *false_context = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {base, make_constant(module, uint32_t{2u})});
        builder.br(merge);
        builder.set_insertion_point(merge);
        auto *merge_context = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {base, make_constant(module, uint32_t{3u})});
        builder.return_void();

        auto dom_tree = compute_dom_tree(kernel);
        AlignmentAnalysis analysis;
        analysis.analyze(kernel, &dom_tree, 64u);
        expect(analysis.guaranteed_alignment(base, true_context, 16u) == 16u)
            << "the same-block assume dominates the true arm";
        expect(analysis.guaranteed_alignment(base, false_context, 16u) == 1u)
            << "a sibling branch assume does not dominate the false arm";
        expect(analysis.guaranteed_alignment(base, merge_context, 16u) == 1u)
            << "a conditional assume does not dominate the merge block";
        expect_module_valid(module);
    };

    "alignment_analysis_fixed_point_phi_recurrences"_test = [] {
        auto check_loop = [](uint32_t start, uint32_t stride,
                             size_t expected) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *entry = kernel->create_body_block();
            auto *loop = kernel->create_basic_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            builder.br(loop);
            builder.set_insertion_point(loop);
            auto *phi = builder.phi(
                Type::of<uint32_t>(),
                {{make_constant(module, start), entry}});
            auto *next = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {phi, make_constant(module, stride)});
            phi->add_incoming(next, loop);
            builder.br(loop);
            expect_module_valid(module);

            AlignmentAnalysis analysis;
            analysis.analyze(kernel, 64u);
            expect(analysis.guaranteed_alignment(phi, nullptr, 64u) == expected);
        };
        check_loop(0u, 4u, 4u);
        check_loop(8u, 16u, 8u);
        check_loop(0u, 3u, 1u);
        check_loop(16u, 16u, 16u);
        {
            Module module;
            auto *kernel = module.create_kernel();
            auto *value = kernel->create_value_argument(Type::of<uint32_t>());
            auto *entry = kernel->create_body_block();
            auto *loop = kernel->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *start = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {value, make_constant(module, uint32_t{4u})});
        builder.br(loop);
        builder.set_insertion_point(loop);
        auto *phi = builder.phi(
            Type::of<uint32_t>(), {{start, entry}});
            auto *next = builder.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {phi, make_constant(module, uint32_t{16u})});
            phi->add_incoming(next, loop);
            builder.br(loop);
            expect_module_valid(module);

            AlignmentAnalysis analysis;
            analysis.analyze(kernel, 64u);
            expect(analysis.guaranteed_alignment(phi, nullptr, 64u) == 16u);
        }
        {
            // Degenerate self-cycle with no non-cyclic incoming value.
            Module module;
            auto *kernel = module.create_kernel();
            auto *entry = kernel->create_body_block();
            auto *loop = kernel->create_basic_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            builder.br(loop);
            builder.set_insertion_point(loop);
            auto *phi = builder.phi(Type::of<uint32_t>());
            phi->add_incoming(phi, loop);
            builder.br(loop);

            AlignmentAnalysis analysis;
            analysis.analyze(kernel, 64u);
            expect(analysis.guaranteed_alignment(phi, nullptr, 64u) == 1u)
                << "a pure self-cycle has no inductive base case";
        }
        {
            // Degenerate mutual cycle with no entry value.
            Module module;
            auto *kernel = module.create_kernel();
            auto *entry = kernel->create_body_block();
            auto *loop = kernel->create_basic_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            builder.br(loop);
            builder.set_insertion_point(loop);
            auto *first = builder.phi(Type::of<uint32_t>());
            auto *second = builder.phi(Type::of<uint32_t>());
            first->add_incoming(second, loop);
            second->add_incoming(first, loop);
            builder.br(loop);

            AlignmentAnalysis analysis;
            analysis.analyze(kernel, 64u);
            expect(analysis.guaranteed_alignment(first, nullptr, 64u) == 1u);
            expect(analysis.guaranteed_alignment(second, nullptr, 64u) == 1u);
        }
    };

    "alignment_analysis_assume_seeds_loop_recurrence"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *base = kernel->create_value_argument(Type::of<uint32_t>());
        auto *entry = kernel->create_body_block();
        auto *loop = kernel->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {base, make_constant(module, uint32_t{15u})});
        auto *condition = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
            {masked, make_constant(module, uint32_t{0u})});
        builder.assume_(condition);
        builder.br(loop);
        builder.set_insertion_point(loop);
        auto *phi = builder.phi(
            Type::of<uint32_t>(), {{base, entry}});
        auto *next = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {phi, make_constant(module, uint32_t{16u})});
        phi->add_incoming(next, loop);
        builder.br(loop);
        expect_module_valid(module);

        AlignmentAnalysis analysis;
        analysis.analyze(kernel, 64u);
        expect(analysis.guaranteed_alignment(phi, next, 64u) == 16u)
            << "an assumed entry value keeps the loop recurrence aligned";
    };

    "alignment_analysis_nowrap_span_proofs"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *base = kernel->create_value_argument(Type::of<uint32_t>());
        auto *raw = kernel->create_value_argument(Type::of<uint32_t>());
        auto *body = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *masked = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
            {base, make_constant(module, uint32_t{15u})});
        auto *condition = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
            {masked, make_constant(module, uint32_t{0u})});
        builder.assume_(condition);
        auto *shifted = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SHIFT_LEFT,
            {raw, make_constant(module, uint32_t{4u})});
        auto *context = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {base, make_constant(module, uint32_t{1u})});
        builder.return_void();

        AlignmentAnalysis analysis;
        analysis.analyze(kernel, 64u);
        auto *uint32_type = Type::of<uint32_t>();
        expect(analysis.is_aligned_and_nowrap_span(
            nullptr, 16, 16, 16, uint32_type, context));
        expect(!analysis.is_aligned_and_nowrap_span(
            nullptr, 4, 8, 8, uint32_type, context));
        expect(!analysis.is_aligned_and_nowrap_span(
            nullptr, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) - 3,
            8, 4, uint32_type, context));
        expect(analysis.is_aligned_and_nowrap_span(
            base, 0, 16, 16, uint32_type, context));
        expect(analysis.is_aligned_and_nowrap_span(
            base, 16, 16, 16, uint32_type, context))
            << "base + 16 is still 16-aligned modulo 2^32";
        expect(!analysis.is_aligned_and_nowrap_span(
            base, 4, 16, 16, uint32_type, context));
        expect(analysis.is_aligned_and_nowrap_span(
            base, 8, 8, 8, uint32_type, context));
        expect(!analysis.is_aligned_and_nowrap_span(
            base, 4, 8, 8, uint32_type, context));
        expect(analysis.is_aligned_and_nowrap_span(
            shifted, 0, 16, 16, uint32_type, context));
        expect(!analysis.is_aligned_and_nowrap_span(
            shifted, 4, 16, 16, uint32_type, context));
        expect(!analysis.is_aligned_and_nowrap_span(
            raw, 0, 16, 16, uint32_type, context))
            << "an unconstrained argument has no non-wrap proof";
        expect_module_valid(module);
    };

    return 0;
}
