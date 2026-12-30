#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <limits>

#if __has_include(<unistd.h>) && __has_include(<sys/wait.h>)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <luisa/luisa-compute.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/metadata/curve_basis.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/mem2reg.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2ast.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/verifier.h>

#include "../../../backends/common/xir_autodiff.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

using AstBuilder = compute::detail::FunctionBuilder;
using AstValue = const Expression *;

template<typename T, typename Record>
[[nodiscard]] auto output_kernel(Record &&record) {
    auto function = AstBuilder::define_kernel([&] {
        auto b = AstBuilder::current();
        b->set_block_size(make_uint3(32u, 1u, 1u));
        auto out = b->buffer(Type::of<Buffer<T>>());
        auto index = dispatch_id().x.expression();
        record(b, index, [&](AstValue offset, AstValue value) {
            b->call(CallOp::BUFFER_WRITE, {out, offset, value});
        });
    });
    return luisa::compute::Kernel<1u, Buffer<T>>{static_cast<luisa::shared_ptr<const AstBuilder>>(function)};
}

[[nodiscard]] auto empty_closure_callable() {
    return AstBuilder::define_callable([] {
        auto b = AstBuilder::current();
        auto empty = Type::structure(4u, {});
        auto u = Type::of<uint>();
        static_cast<void>(b->reference(empty));
        auto acc = b->reference(u);
        static_cast<void>(b->argument(empty));
        auto delta = b->argument(u);
        b->assign(acc, b->binary(u, BinaryOp::ADD, acc, delta));
    });
}

[[nodiscard]] AstValue call_empty_closure(const AstBuilder *callable, AstValue x) {
    auto b = AstBuilder::current();
    auto empty = Type::structure(4u, {});
    auto u = Type::of<uint>();
    auto self = b->local(empty);
    auto by_value = b->local(empty);
    auto acc = b->local(u);
    b->assign(acc, x);
    auto odd = b->binary(u, BinaryOp::BIT_AND, x, b->literal(u, 1u));
    auto cond = b->binary(Type::of<bool>(), BinaryOp::NOT_EQUAL, odd, b->literal(u, 0u));
    auto call = [&](AstValue delta) { b->call(callable->function(), {self, acc, by_value, delta}); };
    auto branch = b->if_(cond);
    b->with(branch->true_branch(), [&] { call(b->literal(u, 17u)); });
    b->with(branch->false_branch(), [&] { call(b->literal(u, 5u)); });
    call(b->binary(u, BinaryOp::ADD, x, b->literal(u, 3u)));
    return acc;
}

[[nodiscard]] auto empty_closure_kernel() {
    auto closure = empty_closure_callable();
    return output_kernel<uint>([&](auto, auto x, auto write) { write(x, call_empty_closure(closure.get(), x)); });
}

[[nodiscard]] auto mixed_arithmetic_kernel() {
    return output_kernel<float4>([](auto b, auto raw_x, auto write) {
        auto x = Expr<uint>{raw_x};
        auto f = Type::of<float>();
        auto f3 = Type::of<float3>();
        auto i = Type::of<int>();
        auto n = cast<int>(x);
        auto predicate = (x & 1u) != 0u;
        auto lanes = make_bool3(predicate, !predicate, predicate);
        auto v = make_float3(1.f, 5.f, -2.f) + cast<float>(x);
        auto narrowed = b->binary(i, BinaryOp::MUL, n.expression(), b->literal(f, 1.5f));
        auto scalar_select = b->call(f3, CallOp::SELECT, {n.expression(), v.expression(), predicate.expression()});
        auto vector_select = b->call(f3, CallOp::SELECT, {v.expression(), b->literal(f, 7.f), lanes.expression()});
        auto clamped = b->call(f3, CallOp::CLAMP, {v.expression(), b->literal(i, 1), b->literal(f3, make_float3(3.f, 4.f, 5.f))});
        auto base = n + 2;
        auto exp = select(0.f, 1.f, predicate);
        auto binary_base = 2 << n;
        auto power = b->call(f, CallOp::POW, {binary_base.expression(), exp.expression()});
        auto ps = b->call(f, CallOp::POW, {base.expression(), b->literal(i, 2)});
        auto pu = b->call(f, CallOp::POW, {base.expression(), b->literal(Type::of<uint>(), 3u)});
        write((4u * x).expression(), make_float4(Expr<float3>{scalar_select}, cast<float>(Expr<int>{narrowed})).expression());
        write((4u * x + 1u).expression(), make_float4(Expr<float3>{vector_select}, Expr<float>{power}).expression());
        write((4u * x + 2u).expression(), make_float4(Expr<float3>{clamped}, Expr<float>{ps}).expression());
        write((4u * x + 3u).expression(), make_float4(Expr<float>{pu}).expression());
    });
}

[[nodiscard]] auto swizzle_reference_kernel() {
    auto mutate = AstBuilder::define_callable([] {
        auto b = AstBuilder::current();
        auto p = Expr<float2>{b->reference(Type::of<float2>())};
        auto first = def(p.x);
        auto sum = def(first + p.y * 10.f);
        b->assign(p.x.expression(), (p.y + 5.f).expression());
        b->assign(p.y.expression(), (first + 9.f).expression());
        b->return_(sum.expression());
    });
    auto read = AstBuilder::define_callable([] {
        auto b = AstBuilder::current();
        auto p = Expr<float2>{b->reference(Type::of<float2>())};
        auto scale = Expr<float>{b->argument(Type::of<float>())};
        b->return_(cast<int>(p.x + scale * p.y).expression());
    });
    return output_kernel<float4>([&](auto b, auto raw_x, auto write) {
        auto x = Expr<uint>{raw_x};
        auto f = Type::of<float>();
        auto f2 = Type::of<float2>();
        Float4 v = make_float4(1.f, 2.f, 3.f, 4.f) + cast<float>(x);
        Float4 u = v;
        auto f4 = Type::of<float4>();
        auto reversed = b->swizzle(f4, v.expression(), 4u, 0x0123u);
        auto nested = b->swizzle(f2, reversed, 2u, 0x20u);
        auto call = [&](AstValue p) { return b->call(f, mutate->function(), {p}); };
        auto old = def(Expr<float>{call(nested)});
        u.z = Expr<float>{call(b->swizzle(f2, u.expression(), 2u, 0x12u))};
        ArrayFloat4<2u> array;
        array[0u] = make_float4(10.f, 20.f, 30.f, 40.f);
        array[1u] = make_float4(11.f, 21.f, 31.f, 41.f);
        auto index = x & 1u;
        auto element = b->access(f4, array.expression(), index.expression());
        auto arr_old = def(Expr<float>{call(b->swizzle(f2, element, 2u, 0x01u))});
        auto sum = b->binary(f4, BinaryOp::ADD, v.expression(), u.expression());
        auto rvalue = b->swizzle(f2, sum, 2u, 0x32u);
        auto converted = b->call(f, read->function(), {rvalue, b->literal(Type::of<int>(), 2)});
        auto temporary = b->call(f2, CallOp::MAKE_FLOAT2, {cast<float>(x).expression(), b->literal(f, 6.f)});
        auto read_temporary = b->call(f, read->function(), {temporary, b->literal(Type::of<int>(), 2)});
        write((5u * x).expression(), v.expression());
        write((5u * x + 1u).expression(), u.expression());
        write((5u * x + 2u).expression(), array[0u].expression());
        write((5u * x + 3u).expression(), array[1u].expression());
        write((5u * x + 4u).expression(), make_float4(old, arr_old, Expr<float>{converted}, Expr<float>{read_temporary}).expression());
    });
}

[[nodiscard]] auto matrices_and_indices_kernel() {
    auto choose = AstBuilder::define_callable([] {
        auto b = AstBuilder::current();
        auto u = Type::of<uint>();
        auto x = Expr<uint>{b->argument(u)};
        auto scratch = b->local(u);
        b->assign(scratch, x.expression());
        b->call(CallOp::FLATTEN, {});
        auto condition = (x & 1u) != 0u;
        auto branch = b->if_(condition.expression());
        b->with(branch->true_branch(), [&] { b->return_((x + 13u).expression()); });
        b->with(branch->false_branch(), [&] { b->return_((x + 29u).expression()); });
        b->assign(scratch, (Expr<uint>{scratch} + 99u).expression());
        b->return_(scratch);
    });
    return output_kernel<float4>([&](auto b, auto raw_x, auto write) {
        auto x = Expr<uint>{raw_x};
        auto f = Type::of<float>();
        auto u = Type::of<uint>();
        auto f3 = Type::of<float3>();
        auto m2 = Type::of<float2x2>();
        auto m3 = Type::of<float3x3>();
        auto m4 = Type::of<float4x4>();
        std::array<AstValue, 16u> elements{};
        for (auto i = 0u; i < elements.size(); ++i) {
            elements[i] = (cast<float>(x) + static_cast<float>(i + 1u)).expression();
        }
        auto a = b->call(m2, CallOp::MAKE_FLOAT2X2, luisa::span{elements}.first(4u));
        auto c = b->call(m3, CallOp::MAKE_FLOAT3X3, luisa::span{elements}.first(9u));
        auto e = b->call(m4, CallOp::MAKE_FLOAT4X4, luisa::span{elements});
        auto grow3 = b->call(m3, CallOp::MAKE_FLOAT3X3, {a});
        auto grow4 = b->call(m4, CallOp::MAKE_FLOAT4X4, {grow3});
        auto shrink3 = b->call(m3, CallOp::MAKE_FLOAT3X3, {e});
        auto shrink2 = b->call(m2, CallOp::MAKE_FLOAT2X2, {shrink3});
        auto emit = [&](uint position, const auto &value) { write((17u * x + position).expression(), value.expression()); };
        emit(0u, make_float4(Expr<float2x2>{a} * make_float2(1.f, 10.f), 0.f, 0.f));
        emit(1u, make_float4(Expr<float3x3>{c} * make_float3(1.f, 10.f, 100.f), 0.f));
        emit(2u, Expr<float4x4>{e} * make_float4(1.f, 10.f, 100.f, 1000.f));
        for (auto i = 0u; i < 4u; ++i) { emit(3u + i, Expr<float4x4>{grow4}[i]); }
        for (auto i = 0u; i < 3u; ++i) { emit(7u + i, make_float4(Expr<float3x3>{shrink3}[i], 0.f)); }
        for (auto i = 0u; i < 2u; ++i) { emit(10u + i, make_float4(Expr<float2x2>{shrink2}[i], 0.f, 0.f)); }
        auto type = Type::structure(16u, {f3, u});
        auto array = b->local(Type::array(type, 3u));
        auto scalar = b->local(Type::array(f, 3u));
        for (auto i = 0u; i < 3u; ++i) {
            b->assign(b->access(f, scalar, b->literal(u, i)), elements[i]);
            auto element = b->access(type, array, b->literal(u, i));
            b->assign(b->member(f3, element, 0u), b->literal(f3, make_float3(static_cast<float>(i + 11u))));
        }
        auto index = cast<uint64_t>(x % 3u);
        auto element = b->access(type, array, index.expression());
        auto field = b->member(f3, element, 0u);
        auto selected = b->access(f, scalar, index.expression());
        b->call(CallOp::BRANCH, {});
        auto branch = b->if_((x < 3u).expression());
        b->with(branch->true_branch(), [&] { b->assign(selected, (Expr<float>{selected} + 7.f).expression()); });
        b->with(branch->false_branch(), [&] { b->assign(selected, (Expr<float>{selected} - 3.f).expression()); });
        b->assign(field, make_float3(Expr<float>{selected} + 21.f).expression());
        b->call(CallOp::FORCE_CASE, {});
        auto sw = b->switch_((x % 3u).expression());
        b->with(sw->body(), [&] {
            b->with(b->case_(b->literal(u, 1u))->body(), [&] {
                b->assign(selected, (Expr<float>{selected} + 11.f).expression());
                b->break_();
            });
            b->with(b->default_()->body(), [&] { b->break_(); });
        });
        auto vector = b->call(f3, CallOp::MAKE_FLOAT3, {scalar});
        auto result = b->call(u, choose->function(), {raw_x});
        emit(12u, make_float4(Expr<float3>{vector}, cast<float>(Expr<uint>{result})));
        emit(13u, make_float4(Expr<float3>{b->member(f3, b->access(type, array, index.expression()), 0u)}, Expr<float>{selected}));
        for (auto i = 0u; i < 3u; ++i) { emit(14u + i, make_float4(Expr<float3x3>{grow3}[i], 0.f)); }
    });
}

struct StatementCounter final : StmtVisitor {
    uint stores = 0u;
    uint returns = 0u;
    uint breaks = 0u;
    uint continues = 0u;
    uint ifs = 0u;
    uint loops = 0u;
    uint fors = 0u;
    uint switches = 0u;
    uint exprs = 0u;
    uint prints = 0u;

    void visit(const BreakStmt *) override { breaks++; }
    void visit(const ContinueStmt *) override { continues++; }
    void visit(const ReturnStmt *) override { returns++; }
    void visit(const ScopeStmt *stmt) override {
        for (auto s : stmt->statements()) { s->accept(*this); }
    }
    void visit(const IfStmt *stmt) override {
        ifs++;
        stmt->true_branch()->accept(*this);
        stmt->false_branch()->accept(*this);
    }
    void visit(const LoopStmt *stmt) override {
        loops++;
        stmt->body()->accept(*this);
    }
    void visit(const ExprStmt *) override { exprs++; }
    void visit(const SwitchStmt *stmt) override {
        switches++;
        stmt->body()->accept(*this);
    }
    void visit(const SwitchCaseStmt *stmt) override { stmt->body()->accept(*this); }
    void visit(const SwitchDefaultStmt *stmt) override { stmt->body()->accept(*this); }
    void visit(const AssignStmt *) override { stores++; }
    void visit(const ForStmt *stmt) override {
        fors++;
        stmt->body()->accept(*this);
    }
    void visit(const CommentStmt *) override {}
    void visit(const RayQueryStmt *stmt) override {
        stmt->on_triangle_candidate()->accept(*this);
        stmt->on_procedural_candidate()->accept(*this);
    }
    void visit(const SuspendStmt *) override {}
    void visit(const AutoDiffStmt *stmt) override { stmt->body()->accept(*this); }
    void visit(const PrintStmt *) override { prints++; }
    void visit(const DebugBreakStmt *) override {}
};

[[nodiscard]] auto first_definition(Module *module) noexcept {
    for (auto *f : module->function_list()) {
        if (f->is_definition()) { return static_cast<FunctionDefinition *>(f); }
    }
    return static_cast<FunctionDefinition *>(nullptr);
}

[[nodiscard]] auto first_kernel_definition(Module *module) noexcept {
    for (auto *f : module->function_list()) {
        if (f->derived_function_tag() == DerivedFunctionTag::KERNEL) { return static_cast<FunctionDefinition *>(f); }
    }
    return static_cast<FunctionDefinition *>(nullptr);
}

#if __has_include(<unistd.h>) && __has_include(<sys/wait.h>)
template<typename F>
[[nodiscard]] bool terminates_with_abort(F &&f) noexcept {
    auto pid = fork();
    if (pid < 0) { return false; }
    if (pid == 0) {
        f();
        _exit(0);
    }
    auto status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) { return false; }
    }
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}
#endif

}// namespace

void reg_xir2ast_direct() {

    "clangcxx_precise_ast_regressions_verify"_test = [] {
        for (auto ast : {mixed_arithmetic_kernel(), swizzle_reference_kernel(), matrices_and_indices_kernel()}) {
            auto module = ast_to_xir_translate(ast.function()->function(), {});
            expect(module && xir_verify_module(module.get()).succeeded());
        }
        auto ast = empty_closure_kernel();
        auto module = ast_to_xir_translate(ast.function()->function(), {});
        expect(module && xir_verify_module(module.get()).succeeded());
    };

    "clangcxx_ast_constructs_verify_after_xir_translation"_test = [] {
        using FB = compute::detail::FunctionBuilder;
        const auto f32 = Type::of<float>();
        const auto f2 = Type::of<float2>();
        const auto f4 = Type::of<float4>();
        const auto u64 = Type::of<uint64_t>();
        auto read = FB::define_callable([&] {
            auto b = FB::current();
            auto v = b->reference(f2);
            auto index = b->argument(u64);
            b->return_(b->access(f32, v, index));
        });
        auto callable = FB::define_callable([&] {
            auto b = FB::current();
            auto condition = b->argument(Type::of<bool>());
            auto values = b->argument(Type::array(f32, 2u));
            auto one = b->literal(f32, 1.f);
            auto zero = b->literal(f32, 0.f);
            auto m2 = b->call(Type::of<float2x2>(), CallOp::MAKE_FLOAT2X2, {one, zero, zero, one});
            auto m3 = b->local(Type::of<float3x3>());
            b->assign(m3, b->call(m3->type(), CallOp::MAKE_FLOAT3X3, {m2}));
            auto vector = b->call(f2, CallOp::MAKE_FLOAT2, {values});
            auto wide = b->call(f4, CallOp::MAKE_FLOAT4, {one});
            auto swizzle = b->swizzle(f2, wide, 2u, 0x10u);
            auto index = b->literal(Type::of<uint>(), 1u);
            b->call(CallOp::FLATTEN, {});
            auto branch = b->if_(condition);
            b->with(branch->true_branch(), [&] { b->return_(b->call(f32, read->function(), {vector, index})); });
            b->with(branch->false_branch(), [&] { b->return_(b->call(f32, read->function(), {swizzle, index})); });
        });
        auto module = ast_to_xir_translate(callable->function(), {});
        expect(module != nullptr);
        expect(xir_verify_module(module.get()).succeeded());
    };

    "xir_to_ast_roundtrip_preserves_undefined_aggregate"_test = [] {
        using Bank = std::array<float4, 3u>;
        Module module;
        auto *callable = module.create_callable(Type::of<Bank>());
        XIRBuilder builder;
        builder.set_insertion_point(callable->create_body_block());
        builder.return_(module.create_undefined(Type::of<Bank>()));
        expect(xir_verify_module(&module).succeeded());

        auto ast = xir_to_ast_translate(*callable, {});
        expect(ast != nullptr);
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        expect(rebuilt != nullptr);
        expect(xir_verify_module(rebuilt.get()).succeeded());

        auto undefined_operand_count = 0u;
        for (auto *function : rebuilt->function_list()) {
            auto *definition = function->definition();
            if (definition == nullptr) { continue; }
            definition->traverse_instructions(
                [&](const Instruction *instruction) noexcept {
                    for (auto i = 0u;
                         i < instruction->operand_count(); ++i) {
                        auto *operand = instruction->operand(i);
                        if (operand != nullptr &&
                            operand->derived_value_tag() ==
                            DerivedValueTag::UNDEFINED) {
                            expect(operand->type() == Type::of<Bank>());
                            undefined_operand_count++;
                        }
                    }
                });
        }
        expect(undefined_operand_count == 1u)
            << "XIR-to-AST must not refine undefined to zero";
    };

    "xir_to_ast_roundtrips_canonical_low_level_ray_query_state"_test = [] {
        Module module;
        auto *callable = module.create_callable(nullptr);
        auto *query = callable->create_reference_argument(
            Type::of<RayQueryAll>());
        auto *distance = callable->create_value_argument(Type::of<float>());
        auto *body = callable->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);

        static_cast<void>(b.call(
            Type::of<Ray>(),
            RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY,
            {query}));
        static_cast<void>(b.call(
            Type::of<Ray>(),
            RayQueryObjectReadOp::
                RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY,
            {query}));
        static_cast<void>(b.call(
            Type::of<ProceduralHit>(),
            RayQueryObjectReadOp::
                RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT,
            {query}));
        static_cast<void>(b.call(
            Type::of<TriangleHit>(),
            RayQueryObjectReadOp::
                RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT,
            {query}));
        static_cast<void>(b.call(
            Type::of<CommittedHit>(),
            RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT,
            {query}));
        static_cast<void>(b.call(
            Type::of<bool>(),
            RayQueryObjectReadOp::
                RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE,
            {query}));
        static_cast<void>(b.call(
            Type::of<bool>(),
            RayQueryObjectReadOp::
                RAY_QUERY_OBJECT_IS_PROCEDURAL_CANDIDATE,
            {query}));
        b.call(
            RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_TRIANGLE,
            {query});
        b.call(
            RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_PROCEDURAL,
            {query, distance});
        b.call(
            RayQueryObjectWriteOp::RAY_QUERY_OBJECT_TERMINATE,
            {query});

        // XIR splits AST proceed() into an adjacent state transition and a
        // read of the complementary termination bit. This exact pair is the
        // representable inverse boundary for XIR-to-AST.
        b.call(RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
               {query});
        auto *terminated = b.call(
            Type::of<bool>(),
            RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED,
            {query});
        auto *active = b.call(
            Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT,
            {terminated});
        b.assume_(active, "canonical proceed pair remains active");
        b.return_void();

        auto ast = xir_to_ast_translate(*callable, {});
        expect(ast != nullptr);
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        expect(rebuilt != nullptr);
        expect(xir_verify_module(rebuilt.get()).succeeded());
        // XIR-to-AST materializes stateful calls into AST locals. Promote those
        // transport-only temporaries so the semantic polarity can be inspected
        // on the rebuilt SSA value rather than through incidental loads/stores.
        static_cast<void>(mem2reg_pass_run_on_module(rebuilt.get()));

        std::array<
            size_t,
            luisa::to_underlying(
                RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED) +
                1u>
            read_counts{};
        std::array<size_t, 4u> write_counts{};
        const AssumeInst *rebuilt_assume = nullptr;
        for (auto *function : rebuilt->function_list()) {
            auto *definition = function->definition();
            if (definition == nullptr) { continue; }
            definition->traverse_instructions(
                [&](Instruction *instruction) noexcept {
                    if (instruction->isa<RayQueryObjectReadInst>()) {
                        auto op = static_cast<RayQueryObjectReadInst *>(
                                      instruction)
                                      ->op();
                        read_counts[luisa::to_underlying(op)]++;
                    } else if (instruction
                                   ->isa<RayQueryObjectWriteInst>()) {
                        auto op = static_cast<RayQueryObjectWriteInst *>(
                                      instruction)
                                      ->op();
                        write_counts[luisa::to_underlying(op)]++;
                    } else if (instruction->isa<AssumeInst>()) {
                        rebuilt_assume = static_cast<const AssumeInst *>(
                            instruction);
                    }
                });
        }
        for (auto count : read_counts) { expect(count == 1u); }
        for (auto count : write_counts) { expect(count == 1u); }
        // The assumed value was `active = !terminated`. Follow the rebuilt
        // unary chain back to the termination read and verify odd parity. This
        // catches the tempting but incorrect mapping of AST proceed() directly
        // to XIR is_terminated, even though both shapes contain the same number
        // of ray-query reads and writes.
        expect(rebuilt_assume != nullptr);
        auto *value = rebuilt_assume->condition();
        auto negation_count = 0u;
        while (value->isa<ArithmeticInst>()) {
            auto *arithmetic = static_cast<const ArithmeticInst *>(value);
            if (arithmetic->op() != ArithmeticOp::UNARY_BIT_NOT) { break; }
            negation_count++;
            value = arithmetic->operand(0u);
        }
        expect((negation_count & 1u) == 1u);
        expect(value->isa<RayQueryObjectReadInst>());
        if (value->isa<RayQueryObjectReadInst>()) {
            expect(static_cast<const RayQueryObjectReadInst *>(value)->op() ==
                   RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED);
        }
    };

    "xir_to_ast_direct_memory_and_resource_kernel"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        kernel->set_block_size(make_uint3(64u, 1u, 1u));
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<float>());
        auto *idx = module.create_dispatch_id();
        auto *zero = module.create_constant_zero(Type::of<uint>());
        auto *x = b.call(Type::of<uint>(), ArithmeticOp::EXTRACT, {idx, zero});
        auto *read = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ, {buffer, x});
        float two = 2.0f;
        auto *scale = module.create_constant(Type::of<float>(), &two);
        auto *mul = b.call(Type::of<float>(), ArithmeticOp::BINARY_MUL, {read, scale});
        b.store(local, mul);
        auto *load = b.load(Type::of<float>(), local);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, x, load});
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        auto block_size = ast->block_size();
        expect(block_size.x == 64u);
        expect(block_size.y == 1u);
        expect(block_size.z == 1u);
        expect(ast->arguments().size() == 1u);
        // `local` + materialized `read`; the directly consumed `load` elides its temp local.
        expect(ast->local_variables().size() == 2u);
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.stores >= 1u);
        expect(counter.exprs >= 1u);
        expect(counter.returns == 1u);

        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        auto text = xir_to_text_translate(roundtrip.get(), false);
        expect(text.find("resource_write buffer_write") != string::npos);
    };

    "xir_to_ast_load_temp_materializes_across_intervening_store"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        kernel->set_block_size(make_uint3(64u, 1u, 1u));
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<float>());
        auto *zero = module.create_constant_zero(Type::of<uint>());
        float one_val = 1.0f;
        float two_val = 2.0f;
        auto *one = module.create_constant(Type::of<float>(), &one_val);
        auto *two = module.create_constant(Type::of<float>(), &two_val);
        b.store(local, one);
        auto *snap = b.load(Type::of<float>(), local);
        // Overwrite `local` before `snap` is consumed: `snap` must materialize into a temp.
        b.store(local, two);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, snap});
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        expect(ast->local_variables().size() == 2u);
    };

    "xir_to_ast_direct_preserves_unused_atomic"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        uint32_t index_value = 0u;
        int increment_value = 1;
        auto *index = module.create_constant(Type::of<uint32_t>(), &index_value);
        auto *increment = module.create_constant(Type::of<int>(), &increment_value);
        std::array<Value *, 1u> indices{index};
        b.atomic_fetch_add(Type::of<int>(), buffer, luisa::span<Value *const>{indices}, increment);
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        expect(ast->arguments().size() == 1u);
        expect(ast->variable_usage(ast->arguments().front().uid()) != Usage::NONE);
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.stores == 1u);

        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(roundtrip.get()).succeeded());
        auto *roundtrip_kernel = first_kernel_definition(roundtrip.get());
        expect(roundtrip_kernel != nullptr);
        auto atomic_count = 0u;
        for (auto *block : roundtrip_kernel->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                atomic_count += inst->isa<AtomicInst>() && static_cast<AtomicInst *>(inst)->op() == AtomicOp::FETCH_ADD;
            }
        }
        expect(atomic_count == 1u);
    };

    "xir_to_ast_preserves_bindless_byte_size_units"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *bindless =
            kernel->create_resource_argument(Type::of<BindlessArray>());
        auto *output = kernel->create_resource_argument(
            Type::buffer(Type::of<uint64_t>()));
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        uint32_t slot_value = 7u;
        uint32_t output_index_value = 0u;
        auto *slot = module.create_constant(
            Type::of<uint32_t>(), &slot_value);
        auto *output_index = module.create_constant(
            Type::of<uint32_t>(), &output_index_value);
        auto *size = b.call(
            Type::of<uint64_t>(),
            ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE,
            {bindless, slot});
        b.call(ResourceWriteOp::BUFFER_WRITE,
               {output, output_index, size});
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        auto *roundtrip_kernel = first_kernel_definition(roundtrip.get());
        expect(roundtrip_kernel != nullptr);

        auto size_query_count = 0u;
        for (auto *block : roundtrip_kernel->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<ResourceQueryInst>()) { continue; }
                auto *query = static_cast<ResourceQueryInst *>(inst);
                if (query->op() != ResourceQueryOp::BINDLESS_BUFFER_SIZE) {
                    continue;
                }
                size_query_count++;
                expect(query->operand_count() == 3u);
                if (query->operand_count() == 3u) {
                    auto *stride = query->operand(2u);
                    expect(stride->isa<xir::Constant>());
                    if (stride->isa<xir::Constant>()) {
                        auto *constant =
                            static_cast<xir::Constant *>(stride);
                        expect(constant->type()->is_uint32());
                        expect(constant->as<uint32_t>() == 1u)
                            << "bindless byte size must round-trip with a one-byte stride";
                    }
                }
            }
        }
        expect(size_query_count == 1u);
    };

    "xir_to_ast_preserves_bindless_access_axes"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *bindless =
            kernel->create_resource_argument(Type::of<BindlessArray>());
        auto *output = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *body = kernel->create_body_block();
        auto *slot = module.create_constant_zero(Type::of<uint32_t>());
        auto *stride = module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder b;
        b.set_insertion_point(body);
        std::array accesses{
            BindlessResourceAccess{.typed = true, .uniform = true},
            BindlessResourceAccess{.typed = true, .uniform = false},
            BindlessResourceAccess{.typed = false, .uniform = true}};
        for (auto i = 0u; i < accesses.size(); ++i) {
            auto *size = b.call(
                Type::of<uint32_t>(),
                ResourceQueryOp::BINDLESS_BUFFER_SIZE,
                {bindless, slot, stride}, accesses[i]);
            auto *index = module.create_constant(
                Type::of<uint32_t>(), &i);
            b.call(ResourceWriteOp::BUFFER_WRITE,
                   {output, index, size});
        }
        b.return_void();

        expect(xir_verify_module(&module).succeeded());
        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(roundtrip.get()).succeeded());

        std::array found{false, false, false};
        auto *roundtrip_kernel = first_kernel_definition(roundtrip.get());
        expect(roundtrip_kernel != nullptr);
        roundtrip_kernel->traverse_instructions(
            [&](const Instruction *instruction) noexcept {
                if (!instruction->isa<ResourceQueryInst>()) { return; }
                auto *query = static_cast<const ResourceQueryInst *>(
                    instruction);
                if (query->op() !=
                    ResourceQueryOp::BINDLESS_BUFFER_SIZE) {
                    return;
                }
                for (auto i = 0u; i < accesses.size(); ++i) {
                    found[i] = found[i] ||
                               query->bindless_access() == accesses[i];
                }
            });
        expect(found[0] && found[1] && found[2]);
    };

#if __has_include(<unistd.h>) && __has_include(<sys/wait.h>)
    "xir_to_ast_rejects_unrepresentable_bindless_byte_write"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *bindless =
            kernel->create_resource_argument(Type::of<BindlessArray>());
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        uint32_t slot_value = 2u;
        uint64_t byte_offset_value = 3u;
        uint32_t payload_value = 0x12345678u;
        auto *slot = module.create_constant(
            Type::of<uint32_t>(), &slot_value);
        auto *byte_offset = module.create_constant(
            Type::of<uint64_t>(), &byte_offset_value);
        auto *payload = module.create_constant(
            Type::of<uint32_t>(), &payload_value);
        b.call(ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE,
               {bindless, slot, byte_offset, payload});
        b.return_void();

        expect(terminates_with_abort([&] {
            static_cast<void>(xir_to_ast_translate(*kernel, {}));
        })) << "XIR-to-AST must reject byte-addressed bindless writes "
               "instead of reinterpreting byte offsets as element indices";
    };
#endif

    "xir_to_ast_direct_materializes_dynamic_values_once"_test = [] {
        Module module;
        auto *int_type = Type::of<int>();
        auto *uint_type = Type::of<uint32_t>();
        auto *ulong_type = Type::of<uint64_t>();
        uint32_t index_value = 0u;
        int one_value = 1;
        uint64_t zero_ulong_value = 0u;
        auto *index = module.create_constant(uint_type, &index_value);
        auto *one = module.create_constant(int_type, &one_value);
        auto *zero_ulong = module.create_constant(ulong_type, &zero_ulong_value);

        auto *callee = module.create_callable(int_type);
        auto *callee_buffer = callee->create_resource_argument(Type::buffer(int_type));
        auto *callee_body = callee->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(callee_body);
        b.call(ResourceWriteOp::BUFFER_WRITE, {callee_buffer, index, one});
        b.return_(one);

        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(Type::buffer(int_type));
        auto *clock_buffer = kernel->create_resource_argument(Type::buffer(ulong_type));
        auto *body = kernel->create_body_block();
        b.set_insertion_point(body);
        auto *read = b.call(int_type, ResourceReadOp::BUFFER_READ, {buffer, index});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, index, one});
        auto *read_twice = b.call(int_type, ArithmeticOp::BINARY_ADD, {read, read});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, index, read_twice});
        static_cast<void>(b.call(int_type, ResourceReadOp::BUFFER_VOLATILE_READ, {buffer, index}));
        std::array<Value *, 1u> indices{index};
        auto *atomic = b.atomic_fetch_add(int_type, buffer, luisa::span<Value *const>{indices}, one);
        auto *atomic_twice = b.call(int_type, ArithmeticOp::BINARY_ADD, {atomic, atomic});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, index, atomic_twice});
        auto *warp = b.call(int_type, ThreadGroupOp::WARP_ACTIVE_SUM, {one});
        auto *warp_twice = b.call(int_type, ArithmeticOp::BINARY_ADD, {warp, warp});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, index, warp_twice});
        static_cast<void>(b.call(int_type, ThreadGroupOp::WARP_ACTIVE_MAX, {one}));
        auto *clock = b.clock();
        b.call(ResourceWriteOp::BUFFER_VOLATILE_WRITE, {clock_buffer, index, zero_ulong});
        auto *clock_twice = b.call(ulong_type, ArithmeticOp::BINARY_ADD, {clock, clock});
        b.call(ResourceWriteOp::BUFFER_WRITE, {clock_buffer, index, clock_twice});
        auto *call = b.call(int_type, callee, {buffer});
        auto *call_twice = b.call(int_type, ArithmeticOp::BINARY_ADD, {call, call});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, index, call_twice});
        static_cast<void>(b.call(int_type, callee, {buffer}));
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(roundtrip.get()).succeeded());
        auto *roundtrip_kernel = first_kernel_definition(roundtrip.get());
        expect(roundtrip_kernel != nullptr);
        auto buffer_read_count = 0u;
        auto volatile_read_count = 0u;
        auto atomic_count = 0u;
        auto warp_sum_count = 0u;
        auto warp_max_count = 0u;
        auto clock_count = 0u;
        auto call_count = 0u;
        size_t instruction_index = 0u;
        auto first_buffer_read_index = std::numeric_limits<size_t>::max();
        auto first_buffer_write_index = std::numeric_limits<size_t>::max();
        auto clock_index = std::numeric_limits<size_t>::max();
        auto volatile_write_index = std::numeric_limits<size_t>::max();
        for (auto *block : roundtrip_kernel->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (inst->isa<ResourceReadInst>()) {
                    auto op = static_cast<ResourceReadInst *>(inst)->op();
                    if (op == ResourceReadOp::BUFFER_READ) {
                        buffer_read_count++;
                        first_buffer_read_index = std::min(first_buffer_read_index, instruction_index);
                    } else if (op == ResourceReadOp::BUFFER_VOLATILE_READ) {
                        volatile_read_count++;
                    }
                } else if (inst->isa<ResourceWriteInst>()) {
                    if (static_cast<ResourceWriteInst *>(inst)->op() == ResourceWriteOp::BUFFER_VOLATILE_WRITE) {
                        volatile_write_index = std::min(volatile_write_index, instruction_index);
                    }
                    first_buffer_write_index = std::min(first_buffer_write_index, instruction_index);
                } else if (inst->isa<AtomicInst>()) {
                    atomic_count += static_cast<AtomicInst *>(inst)->op() == AtomicOp::FETCH_ADD;
                } else if (inst->isa<ThreadGroupInst>()) {
                    auto op = static_cast<ThreadGroupInst *>(inst)->op();
                    warp_sum_count += op == ThreadGroupOp::WARP_ACTIVE_SUM;
                    warp_max_count += op == ThreadGroupOp::WARP_ACTIVE_MAX;
                } else if (inst->isa<ClockInst>()) {
                    clock_count++;
                    clock_index = std::min(clock_index, instruction_index);
                } else if (inst->isa<CallInst>()) {
                    call_count++;
                }
                instruction_index++;
            }
        }
        expect(buffer_read_count == 1u);
        expect(volatile_read_count == 1u);
        expect(atomic_count == 1u);
        expect(warp_sum_count == 1u);
        expect(warp_max_count == 1u);
        expect(clock_count == 1u);
        expect(call_count == 2u);
        expect(first_buffer_read_index < first_buffer_write_index);
        expect(clock_index < volatile_write_index);
    };

    "xir_to_ast_direct_emits_void_effects_once"_test = [] {
        Module module;
        auto *void_callable = module.create_callable(nullptr);
        auto *callable_body = void_callable->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(callable_body);
        b.return_void();

        auto *kernel = module.create_kernel();
        auto *body = kernel->create_body_block();
        bool condition_value = true;
        auto *condition = module.create_constant(Type::of<bool>(), &condition_value);
        b.set_insertion_point(body);
        b.assert_(condition, "assert");
        b.assume_(condition, "assume");
        b.synchronize_block();
        b.call(nullptr, void_callable, {});
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(roundtrip.get()).succeeded());
        auto *roundtrip_kernel = first_kernel_definition(roundtrip.get());
        expect(roundtrip_kernel != nullptr);
        auto assert_count = 0u;
        auto assume_count = 0u;
        auto sync_count = 0u;
        auto call_count = 0u;
        for (auto *block : roundtrip_kernel->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                assert_count += inst->isa<AssertInst>();
                assume_count += inst->isa<AssumeInst>();
                sync_count += inst->isa<ThreadGroupInst>() && static_cast<ThreadGroupInst *>(inst)->op() == ThreadGroupOp::SYNCHRONIZE_BLOCK;
                call_count += inst->isa<CallInst>();
            }
        }
        expect(assert_count == 1u);
        expect(assume_count == 1u);
        expect(sync_count == 1u);
        expect(call_count == 1u);
    };

    "xir_to_ast_roundtrips_split_barrier_operations"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        b.synchronize_block();
        b.split_barrier_arrive();
        b.split_barrier_wait();
        b.return_void();
        expect(xir_verify_module(&module).succeeded());

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(roundtrip.get()).succeeded());
        auto *roundtrip_kernel = first_kernel_definition(roundtrip.get());
        expect(roundtrip_kernel != nullptr);
        auto sync_count = 0u;
        auto arrive_count = 0u;
        auto wait_count = 0u;
        for (auto *block : roundtrip_kernel->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (!inst->isa<ThreadGroupInst>()) { continue; }
                auto op = static_cast<ThreadGroupInst *>(inst)->op();
                sync_count += op == ThreadGroupOp::SYNCHRONIZE_BLOCK;
                arrive_count += op == ThreadGroupOp::SPLIT_BARRIER_ARRIVE;
                wait_count += op == ThreadGroupOp::SPLIT_BARRIER_WAIT;
                if (op == ThreadGroupOp::SPLIT_BARRIER_ARRIVE ||
                    op == ThreadGroupOp::SPLIT_BARRIER_WAIT) {
                    expect(inst->operand_count() == 0u);
                    expect(inst->type() == nullptr);
                }
            }
        }
        expect(sync_count == 1u);
        expect(arrive_count == 1u);
        expect(wait_count == 1u);
    };

    "xir_to_ast_roundtrips_fragment_depth_operations"_test = [] {
        Module module;
        auto *callable = module.create_callable(nullptr);
        auto *depth = callable->create_value_argument(Type::of<float>());
        auto *body = callable->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.call(nullptr, ThreadGroupOp::RASTER_SET_Z_DEPTH, {depth});
        builder.call(
            nullptr, ThreadGroupOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL,
            {depth});
        builder.call(
            nullptr, ThreadGroupOp::RASTER_SET_Z_DEPTH_LESS_EQUAL,
            {depth});
        builder.return_void();

        auto ast = xir_to_ast_translate(*callable, {});
        expect(ast != nullptr);
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(roundtrip.get()).succeeded());

        std::array<size_t, 3u> counts{};
        for (auto *function : roundtrip->function_list()) {
            if (auto *definition = function->definition()) {
                definition->traverse_instructions(
                    [&](Instruction *instruction) noexcept {
                        if (!instruction->isa<ThreadGroupInst>()) { return; }
                        switch (static_cast<ThreadGroupInst *>(instruction)->op()) {
                            case ThreadGroupOp::RASTER_SET_Z_DEPTH:
                                counts[0u]++;
                                break;
                            case ThreadGroupOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL:
                                counts[1u]++;
                                break;
                            case ThreadGroupOp::RASTER_SET_Z_DEPTH_LESS_EQUAL:
                                counts[2u]++;
                                break;
                            default: break;
                        }
                    });
            }
        }
        for (auto count : counts) { expect(count == 1u); }
    };

    "xir_to_ast_direct_continue_executes_loop_update"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition = kernel->create_value_argument(Type::of<bool>());
        auto *body = kernel->create_body_block();
        auto *uint_type = Type::of<uint32_t>();
        auto *zero = module.create_constant_zero(uint_type);
        auto *one = module.create_constant_one(uint_type);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *counter = b.alloca_local(uint_type);
        auto *mirror = b.alloca_local(uint_type);
        b.store(counter, zero);
        b.store(mirror, zero);
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *loop_body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(prepare);
        b.cond_br(condition, loop_body, merge);
        b.set_insertion_point(loop_body);
        auto *if_inst = b.if_(condition);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        b.set_insertion_point(true_block);
        b.continue_(update);
        b.set_insertion_point(false_block);
        b.break_(merge);
        b.set_insertion_point(update);
        auto *value = b.load(uint_type, counter);
        auto *next = b.call(uint_type, ArithmeticOp::BINARY_ADD, {value, one});
        b.store(counter, next);
        auto *mirror_value = b.load(uint_type, mirror);
        auto *mirror_next = b.call(uint_type, ArithmeticOp::BINARY_ADD, {mirror_value, one});
        b.store(mirror, mirror_next);
        b.br(prepare);
        b.set_insertion_point(merge);
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(roundtrip.get()).succeeded());
        auto *roundtrip_kernel = first_kernel_definition(roundtrip.get());
        expect(roundtrip_kernel != nullptr);
        auto continue_count = 0u;
        auto updated_continue_count = 0u;
        auto simple_loop_count = 0u;
        for (auto *block : roundtrip_kernel->basic_blocks()) {
            auto saw_add = false;
            auto saw_store = false;
            for (auto *inst : block->instructions()) {
                simple_loop_count += inst->isa<SimpleLoopInst>();
                saw_add |= inst->isa<ArithmeticInst>() && static_cast<ArithmeticInst *>(inst)->op() == ArithmeticOp::BINARY_ADD;
                saw_store |= inst->isa<StoreInst>();
                if (inst->isa<ContinueInst>()) {
                    continue_count++;
                    auto *target = static_cast<ContinueInst *>(inst)->target_block();
                    expect(target != nullptr);
                    if (target == nullptr) { continue; }
                    auto target_has_add = false;
                    auto target_has_store = false;
                    for (auto *target_inst : target->instructions()) {
                        target_has_add |= target_inst->isa<ArithmeticInst>() && static_cast<ArithmeticInst *>(target_inst)->op() == ArithmeticOp::BINARY_ADD;
                        target_has_store |= target_inst->isa<StoreInst>();
                    }
                    updated_continue_count += (saw_add && saw_store) || (target_has_add && target_has_store);
                }
            }
        }
        expect(simple_loop_count == 1u);
        expect(continue_count == 1u);
        expect(updated_continue_count == 1u);
    };

    "xir_to_ast_direct_preserves_nearest_break_continue_scopes"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition = kernel->create_value_argument(Type::of<bool>());
        auto *selector = kernel->create_value_argument(Type::of<int32_t>());
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prepare = loop->create_prepare_block();
        auto *loop_body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *loop_merge = loop->create_merge_block();
        b.set_insertion_point(prepare);
        b.cond_br(condition, loop_body, loop_merge);
        b.set_insertion_point(loop_body);
        auto *switch_inst = b.switch_(selector);
        auto *case_block = switch_inst->create_case_block(0);
        auto *default_block = switch_inst->create_default_block();
        auto *switch_merge = switch_inst->create_merge_block();
        b.set_insertion_point(case_block);
        b.break_(switch_merge);
        b.set_insertion_point(default_block);
        b.continue_(update);
        b.set_insertion_point(switch_merge);
        b.break_(loop_merge);
        b.set_insertion_point(update);
        b.br(prepare);
        b.set_insertion_point(loop_merge);
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.loops == 1u);
        expect(counter.switches == 1u);
        expect(counter.breaks == 3u);
        expect(counter.continues == 1u);

        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(
                   roundtrip.get(),
                   {.require_canonical_break_continue_targets = true})
                   .succeeded());
    };

    "xir_to_ast_roundtrip_preserves_shared_switch_body"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *selector = kernel->create_value_argument(Type::of<uint>());
        auto *output = kernel->create_resource_argument(Type::buffer(Type::of<uint>()));
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *sw = builder.switch_(selector);
        auto *shared = sw->create_case_block(12u);
        sw->add_case(21u, shared);
        sw->add_case(25u, shared);
        auto *fallback = sw->create_default_block();
        auto *merge = sw->create_merge_block();
        builder.set_insertion_point(shared);
        builder.call(ResourceWriteOp::BUFFER_WRITE,
                     {output, module.create_constant_zero(Type::of<uint>()), selector});
        builder.br(merge);
        builder.set_insertion_point(fallback);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(&module).succeeded());

        auto ast = xir_to_ast_translate(*kernel, {});
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        expect(xir_verify_module(rebuilt.get()).succeeded());
        auto *definition = first_kernel_definition(rebuilt.get());
        auto switches = 0u;
        auto writes = 0u;
        definition->traverse_instructions([&](Instruction *instruction) noexcept {
            if (instruction->isa<ResourceWriteInst>()) { writes++; }
            if (!instruction->isa<SwitchInst>()) { return; }
            switches++;
            auto *result = static_cast<SwitchInst *>(instruction);
            expect(result->case_count() == 3u);
            expect(result->case_value(0u) == 12u);
            expect(result->case_value(1u) == 21u);
            expect(result->case_value(2u) == 25u);
            expect(result->case_block(0u) == result->case_block(1u));
            expect(result->case_block(0u) == result->case_block(2u));
            expect(result->default_block() != result->case_block(0u));
        });
        expect(switches == 1u);
        expect(writes == 1u) << "A shared case body must be materialized once";
    };

    "xir_to_ast_roundtrip_preserves_u64_switch_case_bits"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *selector = kernel->create_value_argument(Type::of<uint64_t>());
        auto *body = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *switch_inst = builder.switch_(selector);
        constexpr auto low_word_ones = uint64_t{0x00000000ffffffffull};
        constexpr auto all_ones = uint64_t{0xffffffffffffffffull};
        auto *low_word_block = switch_inst->create_case_block(low_word_ones);
        auto *all_ones_block = switch_inst->create_case_block(all_ones);
        auto *default_block = switch_inst->create_default_block();
        auto *merge_block = switch_inst->create_merge_block();
        for (auto *block : {low_word_block, all_ones_block, default_block}) {
            builder.set_insertion_point(block);
            builder.br(merge_block);
        }
        builder.set_insertion_point(merge_block);
        builder.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        if (ast == nullptr) { return; }
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        auto *definition = first_kernel_definition(roundtrip.get());
        expect(definition != nullptr);
        if (definition == nullptr) { return; }
        auto found = false;
        definition->traverse_instructions([&](Instruction *instruction) noexcept {
            if (!instruction->isa<SwitchInst>()) { return; }
            auto *value = static_cast<SwitchInst *>(instruction);
            expect(value->value()->type() == Type::of<uint64_t>());
            expect(value->case_count() == 2u);
            expect(value->case_value(0u) == low_word_ones);
            expect(value->case_value(1u) == all_ones);
            found = true;
        });
        expect(found);
    };

    "xir_to_ast_roundtrip_preserves_rint_semantics"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<float>()));
        auto *vector_buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<float4>()));
        auto *body = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());
        auto *input = builder.call(
            Type::of<float>(), ResourceReadOp::BUFFER_READ,
            {buffer, zero});
        auto *rounded = builder.call(
            Type::of<float>(), ArithmeticOp::RINT, {input});
        builder.call(
            ResourceWriteOp::BUFFER_WRITE,
            {buffer, zero, rounded});
        auto *vector_input = builder.call(
            Type::of<float4>(), ResourceReadOp::BUFFER_READ,
            {vector_buffer, zero});
        auto *vector_rounded = builder.call(
            Type::of<float4>(), ArithmeticOp::RINT, {vector_input});
        builder.call(
            ResourceWriteOp::BUFFER_WRITE,
            {vector_buffer, zero, vector_rounded});
        builder.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        if (ast == nullptr) { return; }
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        expect(xir_verify_module(roundtrip.get()).succeeded());
        auto *definition = first_kernel_definition(roundtrip.get());
        expect(definition != nullptr);
        if (definition == nullptr) { return; }
        auto rint_count = 0u;
        auto round_count = 0u;
        definition->traverse_instructions(
            [&](Instruction *instruction) noexcept {
                if (!instruction->isa<ArithmeticInst>()) { return; }
                auto op =
                    static_cast<ArithmeticInst *>(instruction)->op();
                rint_count += op == ArithmeticOp::RINT;
                round_count += op == ArithmeticOp::ROUND;
            });
        expect(rint_count == 2u);
        expect(round_count == 0u);
    };

    "xir_to_ast_roundtrip_preserves_matrix_arithmetic_partition"_test = [] {
        Module module;
        auto *callable = module.create_callable(nullptr);
        auto *matrix = callable->create_value_argument(
            Type::of<float4x4>());
        auto *other_matrix = callable->create_value_argument(
            Type::of<float4x4>());
        auto *vector = callable->create_value_argument(
            Type::of<float4>());
        // Pure, unused AST expressions are intentionally not statements. Make
        // every operation externally observable so the round trip checks the
        // opcode partition rather than dead-expression retention.
        auto *neg_output = callable->create_reference_argument(
            Type::of<float4x4>());
        auto *add_output = callable->create_reference_argument(
            Type::of<float4x4>());
        auto *sub_output = callable->create_reference_argument(
            Type::of<float4x4>());
        auto *component_mul_output = callable->create_reference_argument(
            Type::of<float4x4>());
        auto *div_output = callable->create_reference_argument(
            Type::of<float4x4>());
        auto *matrix_vector_output = callable->create_reference_argument(
            Type::of<float4>());
        auto *vector_matrix_output = callable->create_reference_argument(
            Type::of<float4>());
        auto *matrix_matrix_output = callable->create_reference_argument(
            Type::of<float4x4>());
        auto *body = callable->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        builder.store(neg_output, builder.call(
                                      Type::of<float4x4>(),
                                      ArithmeticOp::MATRIX_COMP_NEG, {matrix}));
        builder.store(add_output, builder.call(
                                      Type::of<float4x4>(),
                                      ArithmeticOp::MATRIX_COMP_ADD,
                                      {matrix, other_matrix}));
        builder.store(sub_output, builder.call(
                                      Type::of<float4x4>(),
                                      ArithmeticOp::MATRIX_COMP_SUB,
                                      {matrix, other_matrix}));
        builder.store(component_mul_output, builder.call(
                                                Type::of<float4x4>(),
                                                ArithmeticOp::MATRIX_COMP_MUL,
                                                {matrix, other_matrix}));
        builder.store(div_output, builder.call(
                                      Type::of<float4x4>(),
                                      ArithmeticOp::MATRIX_COMP_DIV,
                                      {matrix, other_matrix}));
        builder.store(matrix_vector_output, builder.call(
                                                Type::of<float4>(),
                                                ArithmeticOp::MATRIX_LINALG_MUL,
                                                {matrix, vector}));
        builder.store(vector_matrix_output, builder.call(
                                                Type::of<float4>(),
                                                ArithmeticOp::MATRIX_LINALG_MUL,
                                                {vector, matrix}));
        builder.store(matrix_matrix_output, builder.call(
                                                Type::of<float4x4>(),
                                                ArithmeticOp::MATRIX_LINALG_MUL,
                                                {matrix, other_matrix}));
        builder.return_void();

        auto ast = xir_to_ast_translate(*callable, {});
        expect(ast != nullptr);
        if (ast == nullptr) { return; }
        auto rebuilt = ast_to_xir_translate(
            ast->function(), {});
        expect(rebuilt != nullptr);
        expect(xir_verify_module(rebuilt.get()).succeeded());

        std::array<size_t, 6u> counts{};
        for (auto *function : rebuilt->function_list()) {
            auto *definition = function->definition();
            if (definition == nullptr) { continue; }
            definition->traverse_instructions(
                [&](Instruction *instruction) noexcept {
                    if (!instruction->isa<ArithmeticInst>()) {
                        return;
                    }
                    switch (static_cast<ArithmeticInst *>(
                                instruction)
                                ->op()) {
                        case ArithmeticOp::MATRIX_COMP_NEG:
                            ++counts[0u];
                            break;
                        case ArithmeticOp::MATRIX_COMP_ADD:
                            ++counts[1u];
                            break;
                        case ArithmeticOp::MATRIX_COMP_SUB:
                            ++counts[2u];
                            break;
                        case ArithmeticOp::MATRIX_COMP_MUL:
                            ++counts[3u];
                            break;
                        case ArithmeticOp::MATRIX_COMP_DIV:
                            ++counts[4u];
                            break;
                        case ArithmeticOp::MATRIX_LINALG_MUL:
                            ++counts[5u];
                            break;
                        default: break;
                    }
                });
        }
        expect(counts[0u] == 1u);
        expect(counts[1u] == 1u);
        expect(counts[2u] == 1u);
        expect(counts[3u] == 1u);
        expect(counts[4u] == 1u);
        expect(counts[5u] == 3u);
    };

    "xir_to_ast_emits_loop_update_for_boundary_selection_arm"_test = [] {
        Module module;
        auto *callable = module.create_callable(nullptr);
        auto *loop_condition = callable->create_value_argument(
            Type::of<bool>());
        auto *take_body = callable->create_value_argument(
            Type::of<bool>());
        auto *entry = callable->create_body_block();
        auto *prepare = callable->create_basic_block();
        auto *body = callable->create_basic_block();
        auto *work = callable->create_basic_block();
        auto *update = callable->create_basic_block();
        auto *merge = callable->create_basic_block();
        XIRBuilder builder;

        builder.set_insertion_point(entry);
        auto *state = builder.alloca_local(Type::of<uint32_t>());
        builder.store(
            state,
            module.create_constant_zero(Type::of<uint32_t>()));
        auto *loop = builder.loop();
        loop->set_prepare_block(prepare);
        loop->set_body_block(body);
        loop->set_update_block(update);
        loop->set_merge_block(merge);

        builder.set_insertion_point(prepare);
        builder.cond_br(loop_condition, body, merge);

        // Canonical physical loop-boundary selection:
        //   true  -> normal fallthrough/selection merge
        //   false -> loop update
        // The update arm is not an ordinary recursive CFG region.
        builder.set_insertion_point(body);
        auto *guard = builder.if_(take_body);
        guard->set_true_target(work);
        guard->set_false_target(update);
        guard->set_merge_block(work);

        builder.set_insertion_point(work);
        builder.store(
            state,
            module.create_constant_one(Type::of<uint32_t>()));
        builder.continue_(update);

        builder.set_insertion_point(update);
        auto *value = builder.load(Type::of<uint32_t>(), state);
        auto *next = builder.call(
            // Keep this as a generic LoopInst rather than allowing the
            // translator's canonical induction-variable matcher to turn it
            // into a ForStmt. The regression specifically exercises a
            // selection arm that targets the physical update boundary of an
            // enclosing generic loop.
            Type::of<uint32_t>(), ArithmeticOp::BINARY_SUB,
            {value,
             module.create_constant_one(Type::of<uint32_t>())});
        builder.store(state, next);
        builder.br(prepare);

        builder.set_insertion_point(merge);
        builder.return_void();

        auto verification = xir_verify_function(
            callable,
            {.require_no_phi = true,
             .require_canonical_break_continue_targets = true});
        expect(verification.succeeded());
        auto ast = xir_to_ast_translate(*callable, {});
        expect(ast != nullptr);
        if (ast == nullptr) { return; }
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.loops == 1u)
            << "expected one generic loop, got " << counter.loops;
        // The canonical ContinueInst targeting the loop update is represented
        // by normal loop-tail fallthrough. Only the boundary-selection arm
        // needs an explicit AST ContinueStmt.
        expect(counter.continues == 1u)
            << "the direct update arm must terminate with one synthesized "
               "continue; got "
            << counter.continues;
        auto rebuilt = ast_to_xir_translate(
            ast->function(), {});
        expect(rebuilt != nullptr);
        if (rebuilt == nullptr) { return; }
        expect(xir_verify_module(rebuilt.get()).succeeded());
        auto update_count = size_t{0u};
        for (auto *function : rebuilt->function_list()) {
            auto *definition = function->definition();
            if (definition == nullptr) { continue; }
            definition->traverse_instructions(
                [&](Instruction *instruction) noexcept {
                    if (instruction->isa<ArithmeticInst>() &&
                        static_cast<ArithmeticInst *>(instruction)->op() ==
                            ArithmeticOp::BINARY_SUB) {
                        ++update_count;
                    }
                });
        }
        expect(update_count == 2u)
            << "both the normal loop tail and the boundary-selection arm "
               "must execute the update slice exactly once; got "
            << update_count << " copies";
    };

    "xir_to_ast_for_boundary_continue_uses_header_step_once"_test = [] {
        Module module;
        auto *callable = module.create_callable(nullptr);
        auto *loop_condition = callable->create_value_argument(
            Type::of<bool>());
        auto *take_body = callable->create_value_argument(
            Type::of<bool>());
        auto *entry = callable->create_body_block();
        auto *prepare = callable->create_basic_block();
        auto *body = callable->create_basic_block();
        auto *work = callable->create_basic_block();
        auto *update = callable->create_basic_block();
        auto *merge = callable->create_basic_block();
        XIRBuilder builder;

        builder.set_insertion_point(entry);
        auto *induction = builder.alloca_local(
            Type::of<uint32_t>());
        auto *work_state = builder.alloca_local(
            Type::of<uint32_t>());
        builder.store(
            induction,
            module.create_constant_zero(Type::of<uint32_t>()));
        builder.store(
            work_state,
            module.create_constant_zero(Type::of<uint32_t>()));
        auto *loop = builder.loop();
        loop->set_prepare_block(prepare);
        loop->set_body_block(body);
        loop->set_update_block(update);
        loop->set_merge_block(merge);

        builder.set_insertion_point(prepare);
        builder.cond_br(loop_condition, body, merge);
        builder.set_insertion_point(body);
        auto *guard = builder.if_(take_body);
        guard->set_true_target(work);
        guard->set_false_target(update);
        guard->set_merge_block(work);
        builder.set_insertion_point(work);
        builder.store(
            work_state,
            module.create_constant_one(Type::of<uint32_t>()));
        builder.continue_(update);
        builder.set_insertion_point(update);
        auto *value = builder.load(
            Type::of<uint32_t>(), induction);
        auto *next = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {value,
             module.create_constant_one(Type::of<uint32_t>())});
        builder.store(induction, next);
        builder.br(prepare);
        builder.set_insertion_point(merge);
        builder.return_void();

        expect(xir_verify_function(
                   callable,
                   {.require_no_phi = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        auto ast = xir_to_ast_translate(*callable, {});
        expect(ast != nullptr);
        if (ast == nullptr) { return; }
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.fors == 1u);
        expect(counter.continues == 1u)
            << "the direct update arm must become a for-loop continue";

        auto rebuilt = ast_to_xir_translate(
            ast->function(), {});
        expect(rebuilt != nullptr);
        if (rebuilt == nullptr) { return; }
        expect(xir_verify_module(rebuilt.get()).succeeded());
        auto step_count = size_t{0u};
        for (auto *function : rebuilt->function_list()) {
            auto *definition = function->definition();
            if (definition == nullptr) { continue; }
            definition->traverse_instructions(
                [&](Instruction *instruction) noexcept {
                    if (instruction->isa<ArithmeticInst>() &&
                        static_cast<ArithmeticInst *>(instruction)->op() ==
                            ArithmeticOp::BINARY_ADD) {
                        ++step_count;
                    }
                });
        }
        expect(step_count == 1u)
            << "ForStmt continue executes its header step implicitly; the "
               "physical update slice must not be duplicated";
    };

#if __has_include(<unistd.h>) && __has_include(<sys/wait.h>)
    "xir_to_ast_direct_rejects_break_without_structured_scope"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *body = kernel->create_body_block();
        auto *exit = kernel->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *break_inst = b.break_(exit);
        b.set_insertion_point(exit);
        b.return_void();

        expect(xir_verify_module(&module).succeeded());
        auto strict = xir_verify_module(
            &module, {.require_canonical_break_continue_targets = true});
        expect(!strict.succeeded());
        auto has_expected_error = std::any_of(
            strict.errors.cbegin(), strict.errors.cend(),
            [&](auto &&error) noexcept {
                return error.block == body &&
                       error.instruction == break_inst &&
                       error.message.find(
                           "Break target is not the nearest enclosing structured break target.") !=
                           luisa::string::npos;
            });
        expect(has_expected_error);
        expect(terminates_with_abort([&] {
            static_cast<void>(xir_to_ast_translate(*kernel, {}));
        }));
    };
#endif

    "xir_to_ast_direct_structured_if"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *idx = module.create_thread_id();
        auto *zero = module.create_constant_zero(Type::of<uint>());
        auto *x = b.call(Type::of<uint>(), ArithmeticOp::EXTRACT, {idx, zero});
        auto *value = b.call(Type::of<float>(), ResourceReadOp::BUFFER_READ, {buffer, x});
        float threshold = 0.0f;
        auto *c = module.create_constant(Type::of<float>(), &threshold);
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_GREATER, {value, c});
        auto *if_inst = b.if_(cond);
        auto *merge = if_inst->create_merge_block();
        b.set_insertion_point(if_inst->create_true_block());
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, x, value});
        b.br(merge);
        b.set_insertion_point(if_inst->create_false_block());
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, x, c});
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.ifs == 1u);
        expect(counter.exprs == 2u);
        expect(counter.returns == 1u);
    };

    "xir_to_ast_value_checkpoint_work_is_branch_local"_test = [] {
        auto translate = [](size_t dominating_binding_count) noexcept {
            Module module;
            auto *kernel = module.create_kernel();
            auto *condition = kernel->create_value_argument(
                Type::of<bool>());
            luisa::vector<Value *> dominating_values;
            dominating_values.reserve(dominating_binding_count);
            for (auto i = 0u; i < dominating_binding_count; ++i) {
                dominating_values.emplace_back(
                    kernel->create_value_argument(Type::of<uint>()));
            }
            auto *body = kernel->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *if_inst = b.if_(condition);
            auto *merge = if_inst->create_merge_block();
            auto *one = module.create_constant_one(Type::of<uint>());
            b.set_insertion_point(if_inst->create_true_block());
            static_cast<void>(b.call(
                Type::of<uint>(), ArithmeticOp::BINARY_ADD,
                {dominating_values.front(), one}));
            b.br(merge);
            b.set_insertion_point(if_inst->create_false_block());
            static_cast<void>(b.call(
                Type::of<uint>(), ArithmeticOp::BINARY_ADD,
                {dominating_values.back(), one}));
            b.br(merge);
            b.set_insertion_point(merge);
            b.return_void();

            XIR2ASTTranslationStatistics statistics;
            auto ast = xir_to_ast_translate(
                *kernel,
                {.statistics = &statistics,
                 .verify_value_map_checkpoints = true});
            expect(ast != nullptr);
            return statistics;
        };

        auto small = translate(4u);
        auto large = translate(256u);
        expect(large.peak_value_map_size >
               small.peak_value_map_size);
        expect(small.value_map_checkpoint_count == 2u);
        expect(large.value_map_checkpoint_count == 2u);
        expect(small.value_map_rollback_work > 0u);
        expect(large.value_map_rollback_work ==
               small.value_map_rollback_work)
            << "checkpoint work must depend on branch-local insertions, not the retained map prefix";
    };

    "xir_to_ast_direct_terminal_null_merge_selections"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition = kernel->create_value_argument(Type::of<bool>());
        auto *selector = kernel->create_value_argument(Type::of<int>());
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *if_inst = b.if_(condition);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        b.set_insertion_point(true_block);
        b.return_void();
        b.set_insertion_point(false_block);
        auto *switch_inst = b.switch_(selector);
        auto *case_block = switch_inst->create_case_block(1);
        auto *default_block = switch_inst->create_default_block();
        auto *switch_merge = switch_inst->create_merge_block();
        b.set_insertion_point(case_block);
        b.return_void();
        b.set_insertion_point(default_block);
        b.return_void();
        b.set_insertion_point(switch_merge);
        b.unreachable_();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.ifs == 1u);
        expect(counter.switches == 1u);
        expect(counter.returns == 3u);
    };

    "xir_to_ast_normalize_repairs_unterminated_disconnected_block"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        b.return_void();
        static_cast<void>(kernel->create_basic_block());

        xir_to_ast_normalize_module(&module);
        for (auto *block : kernel->basic_blocks()) {
            expect(block->is_terminated());
        }
        expect(xir_verify_module(
                   &module, {.require_no_phi = true})
                   .succeeded());
        expect(xir_to_ast_translate(*kernel, {}) != nullptr);
    };

    "xir_to_ast_direct_cond_br_with_nested_reconvergence"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<uint32_t>());
        bool cond_value = true;
        auto *cond = module.create_constant(Type::of<bool>(), &cond_value);
        bool nested_cond_value = false;
        auto *nested_cond = module.create_constant(Type::of<bool>(), &nested_cond_value);
        uint32_t one = 1u;
        uint32_t two = 2u;
        uint32_t three = 3u;
        auto *one_c = module.create_constant(Type::of<uint32_t>(), &one);
        auto *two_c = module.create_constant(Type::of<uint32_t>(), &two);
        auto *three_c = module.create_constant(Type::of<uint32_t>(), &three);
        auto *true_block = kernel->create_basic_block();
        auto *false_block = kernel->create_basic_block();
        auto *true_true_block = kernel->create_basic_block();
        auto *true_false_block = kernel->create_basic_block();
        auto *true_join = kernel->create_basic_block();
        auto *merge = kernel->create_basic_block();
        b.cond_br(cond, true_block, false_block);

        b.set_insertion_point(true_block);
        b.cond_br(nested_cond, true_true_block, true_false_block);
        b.set_insertion_point(true_true_block);
        b.store(local, one_c);
        b.br(true_join);
        b.set_insertion_point(true_false_block);
        b.store(local, two_c);
        b.br(true_join);
        b.set_insertion_point(true_join);
        b.br(merge);

        b.set_insertion_point(false_block);
        b.store(local, three_c);
        b.br(merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.ifs == 2u);
        expect(counter.stores == 3u);
        expect(counter.returns == 1u);
    };

    "xir_to_ast_nonlocal_switch_break_exits_enclosing_loop_and_preserves_outer_continue"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<uint>()));
        auto *entry = kernel->create_body_block();
        auto *outer_loop_block = kernel->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *tid = b.call(Type::of<uint32_t>(), ArithmeticOp::EXTRACT,
                           {module.create_thread_id(),
                            module.create_constant_zero(Type::of<uint32_t>())});
        auto *outer_idx = b.alloca_local(Type::of<uint32_t>());
        auto *inner_idx = b.alloca_local(Type::of<uint32_t>());
        auto *acc = b.alloca_local(Type::of<uint32_t>());
        b.store(outer_idx, module.create_constant_zero(Type::of<uint32_t>()));
        b.store(acc, module.create_constant_zero(Type::of<uint32_t>()));
        auto *outer_loop = b.simple_loop();
        outer_loop->set_body_block(outer_loop_block);
        auto *outer_merge = outer_loop->create_merge_block();

        uint32_t three_v = 3u;
        uint32_t two_v = 2u;
        uint32_t four_v = 4u;
        uint32_t twenty_v = 20u;
        uint32_t thirty_v = 30u;
        uint32_t forty_v = 40u;
        uint32_t hundred_v = 100u;
        uint32_t sentinel_v = 0x1357u;
        auto *three_c = module.create_constant(Type::of<uint32_t>(), &three_v);
        auto *two_c = module.create_constant(Type::of<uint32_t>(), &two_v);
        auto *four_c = module.create_constant(Type::of<uint32_t>(), &four_v);
        auto *twenty_c = module.create_constant(Type::of<uint32_t>(), &twenty_v);
        auto *thirty_c = module.create_constant(Type::of<uint32_t>(), &thirty_v);
        auto *forty_c = module.create_constant(Type::of<uint32_t>(), &forty_v);
        auto *hundred_c = module.create_constant(Type::of<uint32_t>(), &hundred_v);
        auto *sentinel_c = module.create_constant(Type::of<uint32_t>(), &sentinel_v);
        auto *one_c = module.create_constant_one(Type::of<uint32_t>());

        b.set_insertion_point(outer_loop_block);
        b.store(inner_idx, module.create_constant_zero(Type::of<uint32_t>()));
        auto *inner_loop = b.loop();
        auto *inner_prepare = inner_loop->create_prepare_block();
        auto *inner_body = inner_loop->create_body_block();
        auto *inner_update = inner_loop->create_update_block();
        auto *inner_merge = inner_loop->create_merge_block();

        b.set_insertion_point(inner_prepare);
        auto *inner_cond = b.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS,
            {b.load(Type::of<uint32_t>(), inner_idx), four_c});
        b.cond_br(inner_cond, inner_body, inner_merge);

        b.set_insertion_point(inner_body);
        auto *sum_idx = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                               {tid, b.load(Type::of<uint32_t>(), outer_idx)});
        auto *sum2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {sum_idx, b.load(Type::of<uint32_t>(), inner_idx)});

        auto *sel = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_MOD, {sum2, three_c});
        auto *sw = b.switch_(sel);
        auto *case0 = sw->create_case_block(0);
        auto *case1 = sw->create_case_block(1);
        auto *sw_default = sw->create_default_block();
        auto *sw_merge = sw->create_merge_block();

        // case 0: conditionally break out of inner_loop via non-local BranchInst(inner_merge)
        // or continue inner_loop update.
        b.set_insertion_point(case0);
        auto *cur_in = b.load(Type::of<uint32_t>(), inner_idx);
        auto *done_in = b.call(Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL, {cur_in, two_c});
        auto *if_in = b.if_(done_in);
        auto *if_in_t = if_in->create_true_block();
        auto *if_in_f = if_in->create_false_block();
        auto *if_in_m = if_in->create_merge_block();
        b.set_insertion_point(if_in_t);
        b.store(acc, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {b.load(Type::of<uint32_t>(), acc), hundred_c}));
        b.br(inner_merge);
        b.set_insertion_point(if_in_f);
        b.store(acc, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {b.load(Type::of<uint32_t>(), acc), one_c}));
        b.continue_(inner_update);
        b.set_insertion_point(if_in_m);
        b.unreachable_();

        // case 1: direct non-local switch break to inner_merge (canonical representation
        // emitted by restructure_cfg::canonicalize_nonlocal_switch_breaks).
        b.set_insertion_point(case1);
        b.store(acc, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {b.load(Type::of<uint32_t>(), acc), twenty_c}));
        b.br(inner_merge);

        // default: nested switch whose arms also non-locally break to inner_merge.
        b.set_insertion_point(sw_default);
        auto *nested_sel = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_AND,
                                  {b.load(Type::of<uint32_t>(), outer_idx), one_c});
        auto *sw2 = b.switch_(nested_sel);
        auto *sw2_c0 = sw2->create_case_block(0);
        auto *sw2_def = sw2->create_default_block();
        auto *sw2_merge = sw2->create_merge_block();
        b.set_insertion_point(sw2_c0);
        b.store(acc, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {b.load(Type::of<uint32_t>(), acc), thirty_c}));
        b.br(inner_merge);
        b.set_insertion_point(sw2_def);
        b.store(acc, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {b.load(Type::of<uint32_t>(), acc), forty_c}));
        b.br(inner_merge);
        b.set_insertion_point(sw2_merge);
        b.unreachable_();

        b.set_insertion_point(sw_merge);
        b.unreachable_();

        b.set_insertion_point(inner_update);
        b.store(inner_idx, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                                  {b.load(Type::of<uint32_t>(), inner_idx), one_c}));
        b.br(inner_prepare);

        // Post-inner-loop work inside outer_loop (must NOT be inlined inside switch or dropped!).
        b.set_insertion_point(inner_merge);
        b.store(acc, b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_BIT_XOR,
                            {b.load(Type::of<uint32_t>(), acc), sentinel_c}));
        auto *next_outer = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                                  {b.load(Type::of<uint32_t>(), outer_idx), one_c});
        b.store(outer_idx, next_outer);
        auto *done_outer = b.call(Type::of<bool>(), ArithmeticOp::BINARY_GREATER_EQUAL,
                                  {next_outer, four_c});
        auto *if_outer = b.if_(done_outer);
        auto *if_out_t = if_outer->create_true_block();
        auto *if_out_f = if_outer->create_false_block();
        auto *if_out_m = if_outer->create_merge_block();
        b.set_insertion_point(if_out_t);
        b.break_(outer_merge);
        b.set_insertion_point(if_out_f);
        b.continue_(outer_loop_block);
        b.set_insertion_point(if_out_m);
        b.unreachable_();

        b.set_insertion_point(outer_merge);
        b.call(ResourceWriteOp::BUFFER_WRITE,
               {buffer, tid, b.load(Type::of<uint32_t>(), acc)});
        b.return_void();

        expect(xir_verify_function(
                   kernel,
                   {.require_no_phi = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr) << fatal;
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        expect(rebuilt != nullptr) << fatal;
        expect(xir_verify_module(
                   rebuilt.get(),
                   {.require_canonical_break_continue_targets = true})
                   .succeeded());
        auto *rebuilt_kernel = first_kernel_definition(rebuilt.get());
        expect(rebuilt_kernel != nullptr) << fatal;
        uint xor_count = 0u;
        uint write_count = 0u;
        rebuilt_kernel->traverse_instructions([&](const Instruction *inst) noexcept {
            if (inst->isa<ArithmeticInst>() &&
                static_cast<const ArithmeticInst *>(inst)->op() == ArithmeticOp::BINARY_BIT_XOR) {
                ++xor_count;
            } else if (inst->isa<ResourceWriteInst>() &&
                       static_cast<const ResourceWriteInst *>(inst)->op() == ResourceWriteOp::BUFFER_WRITE) {
                ++write_count;
            }
        });
        expect(xor_count == 1u)
            << "post-inner-loop XOR in inner_merge must survive xir2ast->ast2xir";
        expect(write_count == 1u)
            << "outer_merge buffer write must survive xir2ast->ast2xir";
    };

    "xir_to_ast_cond_br_non_branch_arms_find_merge_and_enclosing_exits"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *cond0 = kernel->create_value_argument(Type::of<bool>());
        auto *cond1 = kernel->create_value_argument(Type::of<bool>());
        auto *cond2 = kernel->create_value_argument(Type::of<bool>());
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<uint>()));
        auto *entry = kernel->create_body_block();
        auto *arm_t = kernel->create_basic_block();
        auto *arm_f = kernel->create_basic_block();
        auto *join = kernel->create_basic_block();
        XIRBuilder b;

        b.set_insertion_point(entry);
        auto *local = b.alloca_local(Type::of<uint32_t>());
        b.store(local, module.create_constant_zero(Type::of<uint32_t>()));
        b.cond_br(cond0, arm_t, arm_f);

        // Both arms begin with structured IfInst rather than bare BranchInst, so
        // _find_conditional_branch_merge must not equate nullptr == nullptr.
        uint32_t ten = 10u, twenty = 20u, forty2 = 42u;
        auto *c10 = module.create_constant(Type::of<uint32_t>(), &ten);
        auto *c20 = module.create_constant(Type::of<uint32_t>(), &twenty);
        auto *c42 = module.create_constant(Type::of<uint32_t>(), &forty2);
        auto *one = module.create_constant_one(Type::of<uint32_t>());
        auto *zero = module.create_constant_zero(Type::of<uint32_t>());

        b.set_insertion_point(arm_t);
        auto *if1 = b.if_(cond1);
        auto *if1_m = if1->create_merge_block();
        b.set_insertion_point(if1->create_true_block());
        b.store(local, one);
        b.br(if1_m);
        b.set_insertion_point(if1->create_false_block());
        b.store(local, c10);
        b.br(if1_m);
        b.set_insertion_point(if1_m);
        b.br(join);

        b.set_insertion_point(arm_f);
        auto *if2 = b.if_(cond2);
        auto *if2_m = if2->create_merge_block();
        b.set_insertion_point(if2->create_true_block());
        b.store(local, c20);
        b.br(if2_m);
        b.set_insertion_point(if2->create_false_block());
        b.store(local, c42);
        b.br(if2_m);
        b.set_insertion_point(if2_m);
        b.br(join);

        // In join, verify a ConditionalBranchInst whose true arm jumps to switch_merge
        // and false arm returns cleanly is structured inside SwitchInst.
        b.set_insertion_point(join);
        auto *alloca_in_join = b.alloca_local(Type::of<uint32_t>());
        b.store(alloca_in_join, b.load(Type::of<uint32_t>(), local));
        auto *sw = b.switch_(b.load(Type::of<uint32_t>(), alloca_in_join));
        auto *sw_c0 = sw->create_case_block(0);
        auto *sw_def = sw->create_default_block();
        auto *sw_merge = sw->create_merge_block();
        auto *early_ret = kernel->create_basic_block();
        auto *emit_join = kernel->create_basic_block();
        b.set_insertion_point(sw_c0);
        b.cond_br(cond1, emit_join, early_ret);
        b.set_insertion_point(emit_join);
        b.store(local, c42);
        b.br(sw_merge);
        b.set_insertion_point(early_ret);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, c10});
        b.return_void();
        b.set_insertion_point(sw_def);
        b.br(sw_merge);

        b.set_insertion_point(sw_merge);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, b.load(Type::of<uint32_t>(), local)});
        b.return_void();

        expect(xir_verify_function(
                   kernel,
                   {.require_no_phi = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr) << fatal;
        StatementCounter counter;
        ast->body()->accept(counter);
        expect(counter.switches == 1u);
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        expect(rebuilt != nullptr && xir_verify_module(rebuilt.get()).succeeded());
    };
}

void reg_xir2ast_ast_roundtrip() {
    "xir_to_ast_preserves_trace_curve_bases"_test = [] {
        Kernel1D kernel = [](AccelVar accel, BufferUInt output) {
            auto ray = make_ray(make_float3(0.f), make_float3(0.f, 0.f, 1.f));
            auto closest = accel->intersect(ray, {.curve_bases = {CurveBasis::CUBIC_BSPLINE}});
            auto any_hit = accel->intersect_any(ray, {.curve_bases = {CurveBasis::PIECEWISE_LINEAR}});
            output->write(0u, closest.inst);
            output->write(1u, cast<uint>(any_hit));
        };

        auto original = ast_to_xir_translate(kernel.function()->function(), {});
        auto ast = xir_to_ast_translate(*first_kernel_definition(original.get()), {});
        const auto required = CurveBasisSet::make(CurveBasis::CUBIC_BSPLINE, CurveBasis::PIECEWISE_LINEAR);
        expect(ast->function().required_curve_bases() == required);

        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        uint traces = 0u;
        for (auto block : first_kernel_definition(rebuilt.get())->basic_blocks()) {
            for (auto inst : block->instructions()) {
                if (auto metadata = inst->find_metadata<CurveBasisMD>()) {
                    auto query = static_cast<const ResourceQueryInst *>(inst);
                    const auto closest = query->op() == ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST;
                    const auto expected = CurveBasisSet::make(closest ? CurveBasis::CUBIC_BSPLINE :
                                                                        CurveBasis::PIECEWISE_LINEAR);
                    expect(metadata->curve_basis_set() == expected);
                    traces++;
                }
            }
        }
        expect(traces == 2u);
    };

    "xir_to_ast_ast_xir_arithmetic_roundtrip"_test = [] {
        Kernel1D kernel = [](BufferFloat buffer) {
            auto idx = dispatch_id().x;
            auto value = buffer->read(idx);
            auto y = value * 2.0f + 1.0f;
            buffer->write(idx, y);
        };
        auto original = ast_to_xir_translate(kernel.function()->function(), {});
        xir_to_ast_normalize_module(original.get());
        auto *def = first_kernel_definition(original.get());
        expect(def != nullptr);
        auto ast = xir_to_ast_translate(*def, {});
        expect(ast != nullptr);
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        expect(rebuilt != nullptr);
        auto text = xir_to_text_translate(rebuilt.get(), false);
        expect(text.find("arithmetic binary_mul") != string::npos);
        expect(text.find("resource_write buffer_write") != string::npos);
    };

    "xir_to_ast_ast_xir_dot2add_roundtrip"_test = [] {
        // The exact public signature (half2, half2, float) -> float must
        // survive AST -> XIR -> AST -> XIR as one DOT2ADD instruction.
        Kernel1D kernel = [](BufferHalf2 a, BufferHalf2 b, BufferFloat acc,
                             BufferFloat out) noexcept {
            auto i = dispatch_x();
            out.write(i, dot2add(a.read(i), b.read(i), acc.read(i)));
        };
        auto original = ast_to_xir_translate(kernel.function()->function(), {});
        expect(original != nullptr);
        if (original == nullptr) { return; }
        expect(xir_verify_module(original.get()).succeeded());
        xir_to_ast_normalize_module(original.get());
        auto *def = first_kernel_definition(original.get());
        expect(def != nullptr);
        if (def == nullptr) { return; }
        auto count_dot2add = [](FunctionDefinition *definition) noexcept {
            auto count = 0u;
            definition->traverse_instructions([&](Instruction *instruction) noexcept {
                if (!instruction->isa<ArithmeticInst>()) { return; }
                auto *arithmetic = static_cast<ArithmeticInst *>(instruction);
                if (arithmetic->op() != ArithmeticOp::DOT2ADD) { return; }
                count++;
                expect(arithmetic->operand_count() == 3u);
                expect(arithmetic->type() == Type::of<float>());
                expect(arithmetic->operand(0)->type() == Type::of<half2>());
                expect(arithmetic->operand(1)->type() == Type::of<half2>());
                expect(arithmetic->operand(2)->type() == Type::of<float>());
            });
            return count;
        };
        expect(count_dot2add(def) == 1u);
        auto ast = xir_to_ast_translate(*def, {});
        expect(ast != nullptr);
        if (ast == nullptr) { return; }
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        expect(rebuilt != nullptr);
        if (rebuilt == nullptr) { return; }
        expect(xir_verify_module(rebuilt.get()).succeeded());
        auto *rebuilt_def = first_kernel_definition(rebuilt.get());
        expect(rebuilt_def != nullptr);
        if (rebuilt_def == nullptr) { return; }
        expect(count_dot2add(rebuilt_def) == 1u);
    };
    "xir_to_ast_ast_xir_control_flow_roundtrip"_test = [] {
        Kernel1D kernel = [](BufferFloat buffer) {
            auto idx = dispatch_id().x;
            auto value = buffer->read(idx);
            $if (value > 0.0f) {
                buffer->write(idx, value);
            }
            $else {
                buffer->write(idx + 1u, 0.0f);
            };
        };
        auto original = ast_to_xir_translate(kernel.function()->function(), {});
        xir_to_ast_normalize_module(original.get());
        auto *def = first_kernel_definition(original.get());
        auto ast = xir_to_ast_translate(*def, {});
        expect(ast != nullptr);
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        expect(rebuilt != nullptr);
        auto text = xir_to_text_translate(rebuilt.get(), false);
        expect(text.find("if") != string::npos);
        expect(text.find("resource_write buffer_write") != string::npos);
    };

    "xir_to_ast_preserves_bound_resource_arguments"_test = [] {
        Kernel1D kernel = [](BufferFloat captured, BufferFloat runtime) {
            auto idx = dispatch_id().x;
            runtime->write(idx, captured->read(idx));
        };
        compute::Function function = kernel.function()->function();
        auto binding = compute::Function::Binding{compute::Function::BufferBinding{0x1234u, 16u, 64u}};
        auto config = XIR2ASTConfig{.bound_arguments = luisa::span{&binding, 1u}};
        auto original = ast_to_xir_translate(function, {});
        auto *def = first_kernel_definition(original.get());
        auto ast = xir_to_ast_translate(*def, config);
        expect(ast != nullptr);
        expect(ast->bound_arguments().size() == 1u);
        expect(ast->unbound_arguments().size() == 1u);
        expect(luisa::holds_alternative<compute::Function::BufferBinding>(ast->bound_arguments().front()));
    };

    "xir_to_ast_roundtrips_lowered_autodiff"_test = [] {
        Kernel1D kernel = [](BufferFloat output) {
            auto index = dispatch_id().x;
            auto x = def(2.0f);
            $autodiff {
                requires_grad(x);
                auto y = x * x;
                backward(y);
                output->write(index, grad(x));
            };
        };
        auto ast = backend_detail::lower_autodiff_to_ast(
            kernel.function()->function());
        expect(ast != nullptr);
        expect(!ast->function().requires_autodiff());
        auto rebuilt = ast_to_xir_translate(ast->function(), {});
        auto text = xir_to_text_translate(rebuilt.get(), false);
        expect(text.find("autodiff") == string::npos);
        expect(text.find("resource_write buffer_write") != string::npos);
    };

    "xir_to_ast_materializes_resource_query_and_multi_use_arithmetic"_test = [] {
        struct CallOpCounter final : ExprVisitor, StmtVisitor {
            CallOp target;
            uint count = 0u;
            explicit CallOpCounter(CallOp op) noexcept : target{op} {}

            void visit(const UnaryExpr *expr) override { expr->operand()->accept(*this); }
            void visit(const BinaryExpr *expr) override {
                expr->lhs()->accept(*this);
                expr->rhs()->accept(*this);
            }
            void visit(const MemberExpr *expr) override { expr->self()->accept(*this); }
            void visit(const AccessExpr *expr) override {
                expr->range()->accept(*this);
                expr->index()->accept(*this);
            }
            void visit(const LiteralExpr *) override {}
            void visit(const RefExpr *) override {}
            void visit(const ConstantExpr *) override {}
            void visit(const CallExpr *expr) override {
                if (expr->op() == target) { ++count; }
                for (auto arg : expr->arguments()) { arg->accept(*this); }
            }
            void visit(const CastExpr *expr) override { expr->expression()->accept(*this); }
            void visit(const TypeIDExpr *) override {}
            void visit(const StringIDExpr *) override {}
            void visit(const CpuCustomOpExpr *) override {}
            void visit(const GpuCustomOpExpr *) override {}

            void visit(const BreakStmt *) override {}
            void visit(const ContinueStmt *) override {}
            void visit(const ReturnStmt *stmt) override {
                if (stmt->expression() != nullptr) { stmt->expression()->accept(*this); }
            }
            void visit(const ScopeStmt *stmt) override {
                for (auto s : stmt->statements()) { s->accept(*this); }
            }
            void visit(const IfStmt *stmt) override {
                stmt->condition()->accept(*this);
                stmt->true_branch()->accept(*this);
                stmt->false_branch()->accept(*this);
            }
            void visit(const LoopStmt *stmt) override { stmt->body()->accept(*this); }
            void visit(const ExprStmt *stmt) override { stmt->expression()->accept(*this); }
            void visit(const SwitchStmt *stmt) override {
                stmt->expression()->accept(*this);
                stmt->body()->accept(*this);
            }
            void visit(const SwitchCaseStmt *stmt) override {
                stmt->expression()->accept(*this);
                stmt->body()->accept(*this);
            }
            void visit(const SwitchDefaultStmt *stmt) override { stmt->body()->accept(*this); }
            void visit(const AssignStmt *stmt) override {
                stmt->lhs()->accept(*this);
                stmt->rhs()->accept(*this);
            }
            void visit(const ForStmt *stmt) override {
                stmt->variable()->accept(*this);
                stmt->condition()->accept(*this);
                stmt->step()->accept(*this);
                stmt->body()->accept(*this);
            }
            void visit(const CommentStmt *) override {}
            void visit(const RayQueryStmt *stmt) override {
                stmt->query()->accept(*this);
                stmt->on_triangle_candidate()->accept(*this);
                stmt->on_procedural_candidate()->accept(*this);
            }
            void visit(const AutoDiffStmt *stmt) override { stmt->body()->accept(*this); }
            void visit(const PrintStmt *stmt) override {
                for (auto arg : stmt->arguments()) { arg->accept(*this); }
            }
            void visit(const DebugBreakStmt *) override {}
            void visit(const SuspendStmt *) override {}
        };

        // 1. RAY_TRACING_TRACE_CLOSEST extracting all 4 fields must emit 1 trace call.
        {
            Kernel1D kernel = [](AccelVar accel, BindlessVar bindless, BufferFloat inputs, BufferFloat4 out) {
                auto i = dispatch_x();
                auto x = inputs->read(i);
                auto s = sin(x);
                auto ray = make_ray(make_float3(0.0f, 0.0f, s + s * 2.0f),
                                    make_float3(0.0f, 0.0f, -1.0f),
                                    0.0f, 100.0f);
                auto hit = accel.intersect(ray, {});
                auto tex = bindless.tex2d(0u).sample(make_float2(hit.bary.x, hit.bary.y));
                auto sum = tex.x + tex.y + tex.z + tex.w;
                out.write(i, make_float4(cast<float>(hit.inst),
                                         cast<float>(hit.prim),
                                         hit.committed_ray_t,
                                         sum));
            };
            auto original = ast_to_xir_translate(kernel.function()->function(), {});
            expect(original != nullptr);
            xir_to_ast_normalize_module(original.get());
            auto *def = first_kernel_definition(original.get());
            expect(def != nullptr);
            auto ast = xir_to_ast_translate(*def, {});
            expect(ast != nullptr);
            if (ast == nullptr) { return; }

            auto count_op = [&](CallOp op) noexcept {
                CallOpCounter counter{op};
                ast->function().body()->accept(counter);
                return counter.count;
            };
            expect(eq(count_op(CallOp::RAY_TRACING_TRACE_CLOSEST), 1u));
            expect(eq(count_op(CallOp::BINDLESS_TEXTURE2D_SAMPLE), 1u));
            expect(eq(count_op(CallOp::SIN), 1u));

            auto rebuilt = ast_to_xir_translate(ast->function(), {});
            expect(rebuilt != nullptr);
            if (rebuilt != nullptr) {
                expect(xir_verify_module(rebuilt.get()).succeeded());
            }
        }

        // 2. RAY_TRACING_QUERY_ALL pipeline handle must remain directly bound (unwrapped).
        {
            Kernel1D rq_kernel = [](AccelVar accel, BufferUInt out) {
                auto i = dispatch_x();
                auto ray = make_ray(make_float3(0.0f), make_float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
                auto hit_prim = def(~0u);
                auto committed = accel.traverse(ray, {})
                                     .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
                                         auto h = c.hit();
                                         hit_prim = h->prim;
                                         c.commit();
                                     })
                                     .trace();
                out.write(i, committed->inst ^ hit_prim);
            };
            auto original = ast_to_xir_translate(rq_kernel.function()->function(), {});
            expect(original != nullptr);
            xir_to_ast_normalize_module(original.get());
            auto *def = first_kernel_definition(original.get());
            expect(def != nullptr);
            auto ast = xir_to_ast_translate(*def, {});
            expect(ast != nullptr);
            if (ast != nullptr) {
                StatementCounter sc;
                ast->function().body()->accept(sc);
                expect(sc.ifs > 0u || sc.stores > 0u);
                auto rebuilt = ast_to_xir_translate(ast->function(), {});
                expect(rebuilt != nullptr);
                if (rebuilt != nullptr) {
                    expect(xir_verify_module(rebuilt.get()).succeeded());
                }
            }
        }
    };
}

void reg_cuda_hardware_ops_roundtrip() {
    "xir_to_ast_roundtrips_cuda_135_hardware_ops"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
        auto *x = kernel->create_value_argument(Type::of<float>());
        auto *addr = kernel->create_value_argument(Type::of<uint64_t>());
        uint32_t count = 64u;
        bool increase = true;
        uint32_t zero_index = 0u;
        uint32_t one_index = 1u;
        uint32_t two_index = 2u;
        auto *count_const = module.create_constant(Type::of<uint32_t>(), &count);
        auto *increase_const = module.create_constant(Type::of<bool>(), &increase);
        auto *zero_const = module.create_constant(Type::of<uint32_t>(), &zero_index);
        auto *one_const = module.create_constant(Type::of<uint32_t>(), &one_index);
        auto *two_const = module.create_constant(Type::of<uint32_t>(), &two_index);
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *sin_value = b.call(Type::of<float>(), ArithmeticOp::SIN_2PI, {x});
        auto *cos_value = b.call(Type::of<float>(), ArithmeticOp::COS_2PI, {x});
        auto *sincos_value = b.call(Type::of<float2>(), ArithmeticOp::SINCOS_2PI, {x});
        auto *sincos_sin = b.call(Type::of<float>(), ArithmeticOp::EXTRACT, {sincos_value, zero_const});
        // Keep the arithmetic results observable so XIR normalization in
        // xir_to_ast_translate cannot DCE them.
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero_const, sin_value});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_const, cos_value});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, two_const, sincos_sin});
        b.call(nullptr, ThreadGroupOp::PREFETCH_L2, {addr});
        b.call(nullptr, ThreadGroupOp::SET_MAX_NREG, {count_const, increase_const});
        b.return_void();
        expect(xir_verify_module(&module).succeeded());
        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
        if (ast == nullptr) { return; }
        auto roundtrip = ast_to_xir_translate(ast->function(), {});
        expect(roundtrip != nullptr);
        if (roundtrip == nullptr) { return; }
        expect(xir_verify_module(roundtrip.get()).succeeded());
        auto *roundtrip_kernel = first_kernel_definition(roundtrip.get());
        expect(roundtrip_kernel != nullptr);
        if (roundtrip_kernel == nullptr) { return; }
        auto sin_count = 0u, cos_count = 0u, sincos_count = 0u;
        auto prefetch_count = 0u, setmaxnreg_count = 0u;
        for (auto *block : roundtrip_kernel->basic_blocks()) {
            for (auto *inst : block->instructions()) {
                if (inst->isa<ArithmeticInst>()) {
                    auto op = static_cast<ArithmeticInst *>(inst)->op();
                    sin_count += op == ArithmeticOp::SIN_2PI;
                    cos_count += op == ArithmeticOp::COS_2PI;
                    sincos_count += op == ArithmeticOp::SINCOS_2PI;
                } else if (inst->isa<ThreadGroupInst>()) {
                    auto op = static_cast<ThreadGroupInst *>(inst)->op();
                    prefetch_count += op == ThreadGroupOp::PREFETCH_L2;
                    setmaxnreg_count += op == ThreadGroupOp::SET_MAX_NREG;
                }
            }
        }
        expect(sin_count == 1u);
        expect(cos_count == 1u);
        expect(sincos_count == 1u);
        expect(prefetch_count == 1u);
        expect(setmaxnreg_count == 1u);
    };

    "xir_to_ast_nested_switch_merge_nonlocal_loop_break"_test = [] {
        // Loop -> outer switch -> case 0 -> inner switch -> inner merge -> loop merge.
        // _loop_needs_nonlocal_switch_break must traverse the inner switch merge at outer
        // switch depth so the loop allocates a non-local break flag instead of asserting.
        Module module;
        auto *kernel = module.create_kernel();
        auto *sel_outer = kernel->create_value_argument(Type::of<int32_t>());
        auto *sel_inner = kernel->create_value_argument(Type::of<int32_t>());
        auto *body = kernel->create_body_block();
        auto *loop_body = kernel->create_basic_block();
        auto *loop_merge = kernel->create_basic_block();
        auto *outer_case0 = kernel->create_basic_block();
        auto *outer_default = kernel->create_basic_block();
        auto *outer_merge = kernel->create_basic_block();
        auto *inner_case0 = kernel->create_basic_block();
        auto *inner_default = kernel->create_basic_block();
        auto *inner_merge = kernel->create_basic_block();

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *loop = b.simple_loop();
        loop->set_body_block(loop_body);
        loop->set_merge_block(loop_merge);

        b.set_insertion_point(loop_body);
        auto *sw_outer = b.switch_(sel_outer);
        sw_outer->add_case(0, outer_case0);
        sw_outer->set_default_block(outer_default);
        sw_outer->set_merge_block(outer_merge);

        b.set_insertion_point(outer_case0);
        auto *sw_inner = b.switch_(sel_inner);
        sw_inner->add_case(0, inner_case0);
        sw_inner->set_default_block(inner_default);
        sw_inner->set_merge_block(inner_merge);

        b.set_insertion_point(inner_case0);
        b.br(inner_merge);
        b.set_insertion_point(inner_default);
        b.br(inner_merge);
        b.set_insertion_point(inner_merge);
        b.br(loop_merge);

        b.set_insertion_point(outer_default);
        b.br(outer_merge);
        b.set_insertion_point(outer_merge);
        b.br(loop_merge);

        b.set_insertion_point(loop_merge);
        b.return_void();

        auto ast = xir_to_ast_translate(*kernel, {});
        expect(ast != nullptr);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_xir2ast_direct();
    reg_xir2ast_ast_roundtrip();
    reg_cuda_hardware_ops_roundtrip();
    return 0;
}
