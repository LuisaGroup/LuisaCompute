#include "ut/ut.hpp"
#if defined(_WIN32) && defined(LUISA_ENABLE_XIR)
#include <luisa/backends/ext/dx_config_ext.h>
#endif
#include "native_xir_raster.h"
#include <luisa/backends/ext/command_reorder_ext.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/metadata/reg2mem_spill.h>
#include <luisa/xir/module.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2ast.h>

struct StreamPayload {
    float4 position;
    float4 attribute;
    float4 basis;
    uint4 ids;
    LUISA_RASTER_VARYING_INTERPOLATION(FLAT, FLAT, FLAT)
};
LUISA_STRUCT(StreamPayload, position, attribute, basis, ids) {};

struct StreamColors {
    float4 attribute;
    float4 basis;
    float4 ids;
};
LUISA_STRUCT(StreamColors, attribute, basis, ids) {};

struct CompactColors {
    float4 first;
    float4 second;
};
LUISA_STRUCT(CompactColors, first, second) {};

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
    return Kernel<1u, Buffer<T>>{static_cast<luisa::shared_ptr<const AstBuilder>>(function)};
}

constexpr auto switch_inputs = 41u;
constexpr std::array small_cases{0u, 2u, 3u, 5u, 6u};
constexpr std::array medium_cases{0u, 1u, 3u, 4u, 6u, 7u, 9u, 10u, 11u, 13u, 14u};
constexpr std::array wide_cases{0u, 1u, 2u, 4u, 5u, 6u, 7u, 9u, 10u, 11u, 12u, 14u,
                                       15u, 16u, 18u, 19u, 20u, 22u, 23u, 24u, 25u, 27u, 28u, 30u};
const std::array<luisa::span<const uint>, 3u> switch_cases{small_cases, medium_cases, wide_cases};

[[nodiscard]] uint switch_value(uint x) { return (x * 13u + 3u) & 31u; }

[[nodiscard]] auto dense_switch_kernel() {
    return output_kernel<uint>([](auto b, auto x, auto write) {
        auto u = Type::of<uint>();
        auto boolean = Type::of<bool>();
        for (auto table = 0u; table < switch_cases.size(); ++table) {
            // The DXIL target only converts lookup tables that fit in a register.
            // Distinct tuples of i1 values retain separate case results and fit
            // in-register even for the 31-entry table.
            std::array<AstValue, 7u> bits{};
            for (auto &bit : bits) { bit = b->local(boolean); }
            auto stmt = b->switch_(x);
            b->with(stmt->body(), [&] {
                for (auto key : switch_cases[table]) {
                    b->with(b->case_(b->literal(u, key))->body(), [&] {
                        for (auto bit = 0u; bit < bits.size(); ++bit) {
                            b->assign(bits[bit], b->literal(boolean, ((switch_value(key) >> bit) & 1u) != 0u));
                        }
                        b->break_();
                    });
                }
                b->with(b->default_()->body(), [&] {
                    // A nonconstant default forces SimplifyCFG to guard the holes.
                    for (auto bit = 0u; bit < bits.size() - 1u; ++bit) {
                        auto masked = b->binary(u, BinaryOp::BIT_AND, x, b->literal(u, 1u << bit));
                        b->assign(bits[bit], b->binary(boolean, BinaryOp::NOT_EQUAL, masked, b->literal(u, 0u)));
                    }
                    b->assign(bits.back(), b->literal(boolean, true));
                    b->break_();
                });
            });
            auto offset = b->binary(u, BinaryOp::ADD, x, b->literal(u, switch_inputs * table));
            AstValue result = b->literal(u, 0u);
            for (auto bit = 0u; bit < bits.size(); ++bit) {
                auto shift = bit == bits.size() - 1u ? 10u : bit;
                auto part = b->binary(u, BinaryOp::SHL, b->cast(u, CastOp::STATIC, bits[bit]), b->literal(u, shift));
                result = b->binary(u, BinaryOp::BIT_OR, result, part);
            }
            write(offset, result);
        }
    });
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

[[nodiscard]] uint empty_closure_value(uint x) { return 2u * x + ((x & 1u) ? 17u : 5u) + 3u; }

[[nodiscard]] auto empty_closure_kernel() {
    auto closure = empty_closure_callable();
    return output_kernel<uint>([&](auto, auto x, auto write) { write(x, call_empty_closure(closure.get(), x)); });
}

[[nodiscard]] auto aggregate_loop_kernel() {
    return output_kernel<uint>([](auto b, auto x, auto write) {
        auto u = Type::of<uint>();
        auto f = Type::of<float>();
        auto v = Type::of<float3>();
        auto inner = Type::structure(16u, {v, u});
        auto outer = Type::structure(16u, {inner, inner, u});
        auto state = b->local(outer);
        auto left_y = [&](AstValue s) { return b->swizzle(f, b->member(v, b->member(inner, s, 0u), 0u), 1u, 1u); };
        auto right_step = [&](AstValue s) { return b->member(u, b->member(inner, s, 1u), 1u); };
        auto tag = [&](AstValue s) { return b->member(u, s, 2u); };
        auto uint_value = [](AstValue e) { return Expr<uint>{e}; };
        auto float_value = [](AstValue e) { return Expr<float>{e}; };
        auto make_state = [&](AstValue y, AstValue step, AstValue t) {
            auto s = b->local(outer);
            b->assign(left_y(s), y);
            b->assign(right_step(s), step);
            b->assign(tag(s), t);
            return s;
        };
        b->assign(state, make_state((cast<float>(uint_value(x)) + 1.f).expression(),
                                    (uint_value(x) + 2u).expression(), b->literal(u, 3u)));
        UInt sum = 0u;
        $for (i, 16u) {
            auto y = def(float_value(left_y(state)));
            auto step = def(uint_value(right_step(state)));
            auto t = def(uint_value(tag(state)));
            $if (((i + uint_value(x)) & 2u) != 0u) {
                auto a = make_state((y + 3.f).expression(), (step + i + 1u).expression(), (t + 5u).expression());
                auto c = make_state((y + 7.f).expression(), (step + 2u).expression(), (t + i).expression());
                auto pred = (step & 1u) != 0u;
                auto next = b->call(outer, CallOp::SELECT, {a, c, pred.expression()});
                auto hold = ((i + step) & 3u) == 0u;
                b->assign(state, b->call(outer, CallOp::SELECT, {next, state, hold.expression()}));
            } $else {
                auto a = make_state((y + 2.f).expression(), (step + 3u).expression(), (t + 1u).expression());
                auto c = make_state((y + 5.f).expression(), (step + i).expression(), (t + 9u).expression());
                auto pred = ((t + i) & 1u) != 0u;
                b->assign(state, b->call(outer, CallOp::SELECT, {a, c, pred.expression()}));
            };
            sum += cast<uint>(float_value(left_y(state))) * 3u + uint_value(right_step(state));
            $if ((i & 1u) == 0u) { sum += uint_value(right_step(state)) + cast<uint>(float_value(left_y(state))); };
        };
        write(x, (sum + 7u * cast<uint>(float_value(left_y(state))) +
                  11u * uint_value(right_step(state)) + uint_value(tag(state))).expression());
    });
}

[[nodiscard]] uint aggregate_loop_value(uint x) {
    uint y = x + 1u, step = x + 2u, tag = 3u, sum = 0u;
    for (auto i = 0u; i < 16u; ++i) {
        if ((i + x) & 2u) {
            if (((i + step) & 3u) != 0u) {
                if (step & 1u) { y += 7u; step += 2u; tag += i; }
                else { y += 3u; step += i + 1u; tag += 5u; }
            }
        } else {
            if ((tag + i) & 1u) { y += 5u; step += i; tag += 9u; }
            else { y += 2u; step += 3u; tag += 1u; }
        }
        sum += 3u * y + step;
        if (!(i & 1u)) { sum += step + y; }
    }
    return sum + 7u * y + 11u * step + tag;
}

[[nodiscard]] auto loop_exits_kernel() {
    return Kernel1D{[](BufferUInt out) noexcept {
        auto x = dispatch_id().x;
        UInt sum = 0u;
        $for (i, 8u) {
            $if (i < (x & 7u)) { sum += i + 1u; $continue; }
            $else { sum += 2u * i; $break; };
        };
        out.write(2u * x, sum * 7u + x);
        $for (outer, 4u) {
            $for (inner, 5u) {
                $switch ((x + outer + inner) % 3u) {
                    $case (0u) { sum += inner + 1u; $continue; };
                    $case (1u) { sum += 2u * outer + inner; $continue; };
                    $default { $break; };
                };
                // A switch break exits the selection. Continue arms skip this loop break.
                $break;
            };
            sum += outer + 3u;
        };
        out.write(2u * x + 1u, sum);
    }};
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

[[nodiscard]] xir::KernelFunction *build_aggregate_spill(xir::Module &module) {
    using namespace xir;
    auto kernel = module.create_kernel();
    kernel->set_block_size(make_uint3(32u, 1u, 1u));
    auto f = Type::of<float>();
    auto v = Type::of<float4>();
    auto u = Type::of<uint>();
    auto aggregate = Type::structure(16u, {v, u});
    auto out = kernel->create_resource_argument(Type::of<Buffer<float>>());
    auto zero = module.create_constant_zero(u);
    auto one = module.create_constant_one(u);
    auto constant_uint = [&](uint n) { return module.create_constant(u, &n); };
    XIRBuilder b;
    b.set_insertion_point(kernel->create_body_block());
    auto x = b.call(u, ArithmeticOp::EXTRACT, {module.create_dispatch_id(), zero});
    auto parity = b.call(u, ArithmeticOp::BINARY_BIT_AND, {x, one});
    auto condition = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {parity, zero});
    auto slot = b.alloca_local(aggregate);
    slot->create_metadata<Reg2MemSpillMD>()->set_kind(Reg2MemSpillKind::PHI);
    auto branch = b.if_(condition);
    auto merge = branch->create_merge_block();
    for (auto even : {true, false}) {
        b.set_insertion_point(even ? branch->create_true_block() : branch->create_false_block());
        auto elements = make_float4(1.f, 2.f, even ? 16.f : 32.f, 4.f);
        auto xf = b.static_cast_(f, x);
        auto splat = b.call(v, ArithmeticOp::AGGREGATE, {xf, xf, xf, xf});
        auto vec = b.call(v, ArithmeticOp::BINARY_ADD, {splat, module.create_constant(v, &elements)});
        auto tag = b.call(u, ArithmeticOp::BINARY_ADD, {x, constant_uint(even ? 3u : 7u)});
        b.store(slot, b.call(aggregate, ArithmeticOp::AGGREGATE, {vec, tag}));
        b.br(merge);
    }
    b.set_insertion_point(merge);
    auto vector_address = b.gep(v, slot, {zero});
    auto lane_address = b.gep(f, vector_address, {constant_uint(2u)});
    auto lane = b.load(f, lane_address);
    auto tag = b.load(u, b.gep(u, slot, {one}));
    auto sum = b.call(f, ArithmeticOp::BINARY_ADD, {lane, b.static_cast_(f, tag)});
    b.call(ResourceWriteOp::BUFFER_WRITE, {out, x, sum});
    b.return_void();
    return kernel;
}

[[nodiscard]] xir::CallableFunction *build_guarded_gep(xir::Module &module, uint mode) {
    using namespace xir;
    auto u = Type::of<uint>();
    auto vec = Type::of<uint4>();
    auto item = Type::structure(16u, {u, vec});
    auto c = [&](uint n) { return module.create_constant(u, &n); };
    XIRBuilder b;
    auto modify = module.create_callable(nullptr);
    auto ref = modify->create_reference_argument(u);
    b.set_insertion_point(modify->create_body_block());
    b.store(ref, b.call(u, ArithmeticOp::BINARY_ADD, {b.load(u, ref), c(19u)}));
    b.return_void();

    auto fn = module.create_callable(u);
    auto x = fn->create_value_argument(u);
    b.set_insertion_point(fn->create_body_block());
    auto early_bit = b.call(u, ArithmeticOp::BINARY_BIT_AND, {x, c(4u)});
    auto early = b.call(Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL, {early_bit, c(0u)});
    auto first = b.if_(early);
    auto first_merge = first->create_merge_block();
    b.set_insertion_point(first->create_true_block());
    b.return_(c(900u + mode));
    b.set_insertion_point(first->create_false_block());
    b.br(first_merge);
    b.set_insertion_point(first_merge);
    auto array = b.alloca_local(Type::array(item, 8u));
    auto clipped = b.call(u, ArithmeticOp::BINARY_BIT_AND, {x, c(3u)});
    auto twice = b.call(u, ArithmeticOp::BINARY_MUL, {clipped, c(2u)});
    auto dynamic = b.call(u, ArithmeticOp::BINARY_ADD, {twice, c(1u)});
    auto element = b.gep(item, array, {dynamic});
    auto lane = b.gep(u, element, {c(1u), c(2u)});
    auto replacement = b.call(u, ArithmeticOp::BINARY_MUL, {x, c(13u)});
    auto parity = b.call(u, ArithmeticOp::BINARY_BIT_AND, {x, c(1u)});
    auto cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {parity, c(0u)});
    auto second = b.if_(cond);
    auto merge = second->create_merge_block();
    b.set_insertion_point(second->create_true_block());
    b.store(lane, b.call(u, ArithmeticOp::BINARY_ADD, {x, c(58u)}));
    b.br(merge);
    b.set_insertion_point(second->create_false_block());
    b.store(lane, b.call(u, ArithmeticOp::BINARY_ADD, {x, c(62u)}));
    b.br(merge);
    b.set_insertion_point(merge);
    if (mode == 0u) { b.store(lane, replacement); }
    if (mode == 1u) { b.call(nullptr, modify, {lane}); }
    b.return_(b.load(u, lane));
    return fn;
}

template<typename T, size_t N, typename Kernel>
void check_compute(Device &device, const Kernel &kernel, uint count, const std::array<T, N> &expected, bool optimize = true) {
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = false, .enable_driver_optimization = optimize});
    auto stream = device.create_stream(StreamTag::COMPUTE);
    auto buffer = device.create_buffer<T>(N);
    std::array<T, N> actual{};
    stream << shader(buffer).dispatch(count) << buffer.copy_to(luisa::span{actual}) << synchronize();
    for (auto i = 0u; i < N; ++i) {
        if constexpr (std::is_same_v<T, float4>) {
            expect(all(actual[i] == expected[i])) << i << actual[i].x << actual[i].y << actual[i].z << actual[i].w;
        } else {
            expect(actual[i] == expected[i]) << i << actual[i] << expected[i];
        }
    }
}

void run_mixed_arithmetic(Device &device) {
    std::array<float4, 32u> expected{};
    for (auto x = 0u; x < 8u; ++x) {
        auto n = static_cast<float>(x);
        auto v = make_float3(1.f + n, 5.f + n, -2.f + n);
        auto predicate = (x & 1u) != 0u;
        auto base = n + 2.f;
        expected[4u * x] = make_float4(predicate ? v : make_float3(n), static_cast<float>(3u * x / 2u));
        expected[4u * x + 1u] = make_float4(predicate ? 7.f : v.x, predicate ? v.y : 7.f, predicate ? 7.f : v.z,
                                           predicate ? static_cast<float>(2u << x) : 1.f);
        expected[4u * x + 2u] = make_float4(clamp(v, make_float3(1.f), make_float3(3.f, 4.f, 5.f)), base * base);
        expected[4u * x + 3u] = make_float4(base * base * base);
    }
    check_compute(device, mixed_arithmetic_kernel(), 8u, expected);
}

void run_swizzle_references(Device &device) {
    std::array<float4, 40u> expected{};
    for (auto x = 0u; x < 8u; ++x) {
        auto n = static_cast<float>(x);
        auto v = make_float4(1.f, 2.f, 3.f, 4.f) + n;
        auto u = v;
        auto mutate = [](float &a, float &b) {
            auto sum = a + 10.f * b;
            auto old = a;
            a = b + 5.f;
            b = old + 9.f;
            return sum;
        };
        auto old = mutate(v.w, v.y);
        u.z = mutate(u.z, u.y);
        std::array array{make_float4(10.f, 20.f, 30.f, 40.f), make_float4(11.f, 21.f, 31.f, 41.f)};
        auto &p = array[x & 1u];
        auto arr_old = mutate(p.y, p.x);
        expected[5u * x] = v;
        expected[5u * x + 1u] = u;
        expected[5u * x + 2u] = array[0u];
        expected[5u * x + 3u] = array[1u];
        expected[5u * x + 4u] = make_float4(old, arr_old, v.z + u.z + 2.f * (v.w + u.w), n + 12.f);
    }
    check_compute(device, swizzle_reference_kernel(), 8u, expected);
}

void run_matrices_and_indices(Device &device) {
    std::array<float4, 102u> expected{};
    for (auto x = 0u; x < 6u; ++x) {
        auto n = static_cast<float>(x);
        auto base = expected.data() + 17u * x;
        for (auto dim = 2u; dim <= 4u; ++dim) {
            for (auto row = 0u; row < dim; ++row) {
                auto scale = 1.f;
                for (auto col = 0u; col < dim; ++col) {
                    base[dim - 2u][row] += (n + static_cast<float>(1u + row + dim * col)) * scale;
                    scale *= 10.f;
                }
            }
        }
        for (auto col = 0u; col < 4u; ++col) {
            for (auto row = 0u; row < 4u; ++row) {
                if (row < 2u && col < 2u) {
                    base[3u + col][row] = n + static_cast<float>(1u + 2u * col + row);
                    base[10u + col][row] = n + static_cast<float>(1u + 4u * col + row);
                    base[14u + col][row] = n + static_cast<float>(1u + 2u * col + row);
                }
                if (row < 3u && col < 3u) {
                    base[7u + col][row] = n + static_cast<float>(1u + 4u * col + row);
                }
            }
        }
        auto index = x % 3u;
        auto vector = make_float3(n + 1.f, n + 2.f, n + 3.f);
        vector[index] += x < 3u ? 7.f : -3.f;
        auto field = vector[index] + 21.f;
        if (index == 1u) { vector[index] += 11.f; }
        base[12] = make_float4(vector, n + ((x & 1u) ? 13.f : 29.f));
        base[13] = make_float4(field, field, field, vector[index]);
    }
    check_compute(device, matrices_and_indices_kernel(), 6u, expected);
}

void run_deferred_vertex_inputs(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    using luisa::compute::detail::FunctionBuilder;
    auto f32 = Type::of<float>();
    auto f3 = Type::of<float3>();
    auto f4 = Type::of<float4>();
    auto u32 = Type::of<uint>();
    auto input_type = Type::structure(16u, {f4, u32, f3},
                                      std::array{Attribute{"color", ""}, Attribute{"instance_id", ""},
                                                 Attribute{"position", ""}});
    auto payload_type = Type::structure(16u, {f4, f4}, std::array{Attribute{"position", ""}, Attribute{}});
    auto vertex = FunctionBuilder::define_raster_stage([&] {
        auto b = FunctionBuilder::current();
        auto input = b->argument(input_type);
        auto p = b->member(f3, input, 2u);
        auto color = b->member(f4, input, 0u);
        auto instance = b->cast(f32, CastOp::STATIC, b->member(u32, input, 1u));
        auto rgba = b->call(f4, CallOp::MAKE_FLOAT4, {instance});
        auto result = b->local(payload_type);
        b->assign(b->member(f4, result, 0u), b->call(f4, CallOp::MAKE_FLOAT4, {p, b->literal(f32, 1.f)}));
        b->assign(b->member(f4, result, 1u), b->binary(f4, BinaryOp::ADD, color, rgba));
        b->return_(result);
    });
    auto fragment = FunctionBuilder::define_raster_stage([&] {
        auto b = FunctionBuilder::current();
        b->return_(b->member(f4, b->argument(payload_type), 1u));
    });
    auto ext = device.extension<RasterExt>();
    constexpr auto name = "deferred_vertex_inputs.bin";
    ShaderOption option{.enable_cache = false, .compile_only = true, .name = name};
    static_cast<void>(ext->create_raster_shader({}, Function{vertex.get()}, Function{fragment.get()}, option));
    expect(io.read_shader_bytecode(name) != nullptr);
    auto shader = device.load_raster_shader<>(name);
    expect(static_cast<bool>(shader));
    if (!shader) { return; }

    struct Vertex {
        float4 first;
        float4 second;
    };
    auto positions = screen_triangle(backend);
    auto color = make_float4(.25f, .5f, .75f, 1.f);
    std::array<Vertex, 3u> position_first{}, color_first{};
    for (auto i = 0u; i < positions.size(); ++i) {
        position_first[i] = {positions[i], color};
        color_first[i] = {color, positions[i]};
    }
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto interleaved_a = device.create_buffer<Vertex>(3u);
    auto interleaved_b = device.create_buffer<Vertex>(3u);
    auto vertices = device.create_buffer<float4>(3u);
    stream << interleaved_a.copy_from(luisa::span{position_first}) << interleaved_b.copy_from(luisa::span{color_first})
           << vertices.copy_from(luisa::span{positions});
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto expected = color + make_float4(static_cast<float>(base_instance));
    auto draw = [&](const MeshFormat &format, luisa::span<const VertexBufferView> views) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(views, 3u, 1u, object_id, 0, base_instance);
        RasterState state{.cull_mode = CullMode::None};
        Colors output{};
        stream << ext->clear_render_target(target.view(), make_float4(0.f))
               << shader().draw(std::move(scene), format, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << target.copy_to(luisa::span{output}) << synchronize();
        expect(std::ranges::all_of(output, [&](auto pixel) { return all(pixel == expected); }));
    };
    constexpr VertexAttribute position{VertexAttributeType::Position, PixelFormat::RGBA32F};
    constexpr VertexAttribute tint{VertexAttributeType::Color, PixelFormat::RGBA32F};
    MeshFormat format_a, format_b, split;
    format_a.emplace_vertex_stream(std::array{position, tint});
    format_b.emplace_vertex_stream(std::array{tint, position});
    split.emplace_vertex_stream(std::array{
        tint, VertexAttribute{VertexAttributeType::Normal, PixelFormat::RGBA32F}});
    split.emplace_vertex_stream(std::array{position});
    draw(format_a, std::array{VertexBufferView{interleaved_a}});
    draw(format_b, std::array{VertexBufferView{interleaved_b}});
    draw(split, std::array{VertexBufferView{interleaved_b}, VertexBufferView{vertices}});
    draw(format_a, std::array{VertexBufferView{interleaved_a}});
}

template<typename Draw>
void with_raster_jit_and_aot(Device &device, MemoryBinaryIO &io, Function vs, Function fs, const char *name, Draw &&draw) {
    auto ext = device.extension<RasterExt>();
    auto jit = ext->create_raster_shader({}, vs, fs, {.enable_cache = false});
    expect(jit.valid());
    if (jit.valid()) {
        draw([&] { return luisa::compute::detail::RasterShaderInvoke{0u, 0u, jit.handle, {}}; });
        ext->destroy_raster_shader(jit.handle);
    }
    static_cast<void>(ext->create_raster_shader({}, vs, fs, {.enable_cache = false, .compile_only = true, .name = name}));
    expect(io.read_shader_bytecode(name) != nullptr);
    auto aot = device.load_raster_shader<>(name);
    expect(static_cast<bool>(aot));
    if (aot) { draw([&] { return aot(); }); }
}

void run_deferred_numeric_formats(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    auto f4 = Type::of<float4>();
    auto i2 = Type::of<int2>();
    auto u2 = Type::of<uint2>();
    auto u = Type::of<uint>();
    auto input_type = Type::structure(16u, {i2, f4, f4, u2, u}, std::array{
        Attribute{"uv1", ""}, Attribute{"position", ""}, Attribute{"color", ""},
        Attribute{"uv2", ""}, Attribute{"vertex_id", ""}});
    auto payload = Type::structure(16u, {f4, f4}, std::array{Attribute{"position", ""}, raster_interpolation_attribute(RasterInterpolation::FLAT)});
    auto vs = AstBuilder::define_raster_stage([&] {
        auto b = AstBuilder::current();
        auto in = b->argument(input_type);
        auto signs = Expr<int2>{b->member(i2, in, 0u)};
        auto p = Expr<float4>{b->member(f4, in, 1u)};
        auto rgba = Expr<float4>{b->member(f4, in, 2u)};
        auto ids = Expr<uint2>{b->member(u2, in, 3u)};
        auto vid = Expr<uint>{b->member(u, in, 4u)};
        auto out = b->local(payload);
        b->assign(b->member(f4, out, 0u), p.expression());
        auto result = make_float4(cast<float>(signs.x + 2 * signs.y), cast<float>(ids.x + 2u * ids.y),
                                  p.z + 4.f * p.w, select(-1.f, dot(rgba, make_float4(1.f, 2.f, 4.f, 8.f)), vid < 3u));
        b->assign(b->member(f4, out, 1u), result.expression());
        b->return_(out);
    });
    auto ps = AstBuilder::define_raster_stage([&] {
        auto b = AstBuilder::current();
        b->return_(b->member(f4, b->argument(payload), 1u));
    });
    struct Narrow {
        float2 position;
        uint signs, ids, color;
    };
    struct Extra {
        std::array<uint, 2u> normal;
        uint packed_tangent;
        uint signs, ids, color;
    };
    static_assert(offsetof(Narrow, color) == 16u && sizeof(Extra) == 24u);
    using A = VertexAttributeType;
    using F = PixelFormat;
    constexpr VertexAttribute signs{A::UV1, F::RG16SInt}, ids{A::UV2, F::RG16UInt}, color{A::Color, F::RGBA8UNorm};
    MeshFormat narrow_format, split;
    narrow_format.emplace_vertex_stream(std::array{VertexAttribute{A::Position, F::RG32F}, signs, ids, color});
    split.emplace_vertex_stream(std::array{VertexAttribute{A::Position, F::RGBA32F}});
    split.emplace_vertex_stream(std::array{VertexAttribute{A::Normal, F::RGBA16F}, VertexAttribute{A::Tangent, F::R10G10B10A2UNorm}, signs, ids, color});
    auto points = screen_triangle(backend);
    std::array<Narrow, 3u> narrow{};
    std::array<Extra, 3u> extra{};
    auto pack16 = [](uint16_t x, uint16_t y) { return uint{x} | (uint{y} << 16u); };
    for (auto i = 0u; i < 3u; ++i) {
        narrow[i] = {points[i].xy(), pack16(static_cast<uint16_t>(-7), 13u), pack16(40001u, 23u), 0xffff00ffu};
        points[i].z = .25f;
        extra[i] = {{}, 0xdeadbeefu, pack16(9u, static_cast<uint16_t>(-11)), pack16(1025u, 34567u), 0xff00ff00u};
    }
    auto a = device.create_buffer<Narrow>(3u);
    auto p = device.create_buffer<float4>(3u);
    auto b = device.create_buffer<Extra>(3u);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    stream << a.copy_from(luisa::span{narrow}) << p.copy_from(luisa::span{points}) << b.copy_from(luisa::span{extra});
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto ext = device.extension<RasterExt>();
    with_raster_jit_and_aot(device, io, vs->function(), ps->function(), "deferred_numeric_formats.bin", [&](auto invoke) {
        auto draw = [&](const MeshFormat &mesh, luisa::span<const VertexBufferView> views, float4 expected) {
            luisa::vector<RasterMesh> scene;
            scene.emplace_back(views, 3u, 1u, object_id);
            Colors output{};
            stream << ext->clear_render_target(target.view(), make_float4(-1.f))
                   << invoke().draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, RasterState{.cull_mode = CullMode::None}, nullptr, target)
                   << target.copy_to(luisa::span{output}) << synchronize();
            expect(std::ranges::all_of(output, [&](auto value) { return all(value == expected); }))
                << output.front().x << output.front().y << output.front().z << output.front().w;
        };
        draw(narrow_format, std::array{VertexBufferView{a}}, make_float4(19.f, 40047.f, 4.f, 13.f));
        draw(split, std::array{VertexBufferView{p}, VertexBufferView{b}}, make_float4(-13.f, 70159.f, 4.25f, 10.f));
    });
}

void run_deferred_stride_and_vertex_id(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    auto f4 = Type::of<float4>();
    auto u = Type::of<uint>();
    auto input_type = Type::structure(16u, {f4}, std::array{Attribute{"position", ""}});
    auto id_type = Type::structure(4u, {u}, std::array{Attribute{"vertex_id", ""}});
    auto vs_position = AstBuilder::define_raster_stage([&] {
        auto b = AstBuilder::current();
        b->return_(b->member(f4, b->argument(input_type), 0u));
    });
    auto vs_id = AstBuilder::define_raster_stage([&] {
        auto b = AstBuilder::current();
        auto id = Expr<uint>{b->member(u, b->argument(id_type), 0u)};
        auto y = select(-1.f, 3.f, id == 2u) * (backend == "vk" ? -1.f : 1.f);
        b->return_(make_float4(select(-1.f, 3.f, id == 1u), y, .25f, 1.f).expression());
    });
    auto ps = AstBuilder::define_raster_stage([&] {
        auto b = AstBuilder::current();
        auto p = Expr<float4>{b->argument(f4)};
        b->return_(make_float4(p.z, .5f, .75f, 1.f).expression());
    });
    auto mesh = position_mesh();
    auto points = screen_triangle(backend);
    using Padded = std::array<float4, 3u>;
    static_assert(sizeof(Padded) == 48u);
    std::array<Padded, 3u> padded{};
    for (auto i = 0u; i < points.size(); ++i) {
        padded[i] = {points[i], make_float4(-99.f), make_float4(77.f)};
        padded[i][0].z = .75f;
    }
    auto tight = device.create_buffer<float4>(3u);
    auto wide = device.create_buffer<Padded>(3u);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    stream << tight.copy_from(luisa::span{points}) << wide.copy_from(luisa::span{padded});
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto ext = device.extension<RasterExt>();
    auto draw = [&](auto invoke, const MeshFormat &format, luisa::span<const VertexBufferView> views, float z) {
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(views, 3u, 1u, object_id);
        Colors output{};
        stream << ext->clear_render_target(target.view(), make_float4(-1.f))
               << invoke().draw(std::move(scene), format, Viewport{0u, 0u, extent, extent}, RasterState{.cull_mode = CullMode::None}, nullptr, target)
               << target.copy_to(luisa::span{output}) << synchronize();
        expect(std::ranges::all_of(output, [&](auto value) { return all(value == make_float4(z, .5f, .75f, 1.f)); })) << z;
    };
    with_raster_jit_and_aot(device, io, vs_position->function(), ps->function(), "deferred_stride.bin", [&](auto invoke) {
        draw(invoke, mesh, std::array{VertexBufferView{tight}}, 0.f);
        draw(invoke, mesh, std::array{VertexBufferView{wide}}, .75f);
        draw(invoke, mesh, std::array{VertexBufferView{tight}}, 0.f);
    });
    with_raster_jit_and_aot(device, io, vs_id->function(), ps->function(), "deferred_vertex_id.bin", [&](auto invoke) {
        draw(invoke, MeshFormat{}, {}, .25f);
    });
}

void run_empty_closure_raster(Device &device) {
    auto closure = empty_closure_callable();
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    // The same empty-reference and by-value ABI is exercised per fragment.
    RasterStageKernel ps = [&](Float4 p) noexcept {
        auto x = cast<uint>(p.x);
        auto value = Expr<uint>{call_empty_closure(closure.get(), x.expression())};
        return make_float4(cast<float>(value), .25f, .5f, 1.f);
    };
    auto mesh = position_mesh();
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh,
                                 {.enable_cache = false, .enable_driver_optimization = false});
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    Colors result{};
    stream << vertices.copy_from(luisa::span{fullscreen})
           << shader().draw(triangle(vertices), mesh, {0u, 0u, extent, extent}, RasterState{.cull_mode = CullMode::None}, nullptr, target)
           << target.copy_to(luisa::span{result}) << synchronize();
    uint errors = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto expected = make_float4(static_cast<float>(empty_closure_value(i % extent)), .25f, .5f, 1.f);
        errors += !all(result[i] == expected);
    }
    expect(errors == 0u) << errors;
}

void check_pixels(const Colors &output, const Depths &depth, float threshold, bool front, bool visible) {
    auto mismatches = 0u;
    auto first = pixels;
    for (auto i = 0u; i < pixels; ++i) {
        // The three clip vertices map exactly to (0,H), (2W,H), (0,-H).
        auto b = (static_cast<float>(i % extent) + 0.5f) / (2.f * extent);
        auto c = (extent - static_cast<float>(i / extent) - 0.5f) / (2.f * extent);
        auto a = 1.f - b - c;
        auto covered = visible && a <= threshold;
        auto expected = covered ? make_float4(a, b, .25f + 4.f / extent + .05f, front ? 1.f : .5f) :
                                  make_float4(0.f);
        if (!all(abs(output[i] - expected) < 0.0001f) ||
            std::abs(depth[i] - (covered ? .375f : 1.f)) > 0.00001f) {
            first = std::min(first, i);
            ++mismatches;
        }
    }
    if (mismatches) {
        LUISA_WARNING("Raster mismatches {}. First pixel ({}, {}) color {} depth {}. Center {} depth {}.",
                      mismatches, first % extent, first / extent, output[first], depth[first],
                      output[pixels / 2u + extent / 2u], depth[pixels / 2u + extent / 2u]);
    }
    expect(mismatches == 0u) << mismatches << " incorrect color/depth pixels";
}

void run_pair(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    auto ext = device.extension<RasterExt>();
    LUISA_ASSERT(ext, "Native XIR raster extension unavailable.");
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> input, Float scale, BufferUInt gate) noexcept {
        Var<NativeVaryings> v;
        auto factor = select(0.f, scale, raster_object_id() == gate.read(0u));
        v.position = make_float4(input.position.xy() * factor, 0.f, 1.f);
        v.uv = input.position.xy();
        v.instance = input.instance_id + raster_base_instance();
        return v;
    };
    RasterStageKernel fragment = [](Var<NativeVaryings> input, Float threshold,
                                    ImageFloat source, ArrayFloat<1024u> values) noexcept {
        auto bary = raster_barycentrics();
        auto gradient = abs(ddx(input.uv.x)) + abs(ddy(input.uv.y));
        $if ((bary.x > threshold) | (input.instance != 2u * base_instance) |
             (raster_object_id() != object_id) | (kernel_id() != 0u)) {
            raster_discard();
        };
        raster_set_z_depth_greater_equal(.375f);
        return make_float4(bary.xy(), source.read(make_uint2(0u)).x + gradient + (values[1023u] + values[input.instance + 1008u]) * .05f,
                           select(.5f, 1.f, raster_is_front_face()));
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    auto shader = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
    auto vertices = device.create_buffer<float4>(3u);
    auto indices = device.create_buffer<uint>(3u);
    auto gate = device.create_buffer<uint>(1u);
    auto source = device.create_depth_buffer(DepthFormat::D32, make_uint2(1u));
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(extent));
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto samples = device.create_buffer<float>(pixels);
    Kernel2D copy_depth = [](ImageFloat image, BufferFloat buffer) noexcept {
        auto xy = dispatch_id().xy();
        buffer.write(xy.y * extent + xy.x, image.read(xy).x);
    };
    auto read = device.compile(copy_depth);
    auto points = screen_triangle(backend);
    std::array order{0u, 1u, 2u};
    std::array ids{object_id};
    Constants values{};
    values[1022u] = values[1023u] = .5f;
    Colors output{};
    Depths depths{};
    stream << vertices.copy_from(luisa::span{points}) << indices.copy_from(luisa::span{order})
           << gate.copy_from(luisa::span{ids}) << source.clear(.25f);
    std::array views{VertexBufferView{vertices}};
    auto draw = [&](auto &program, bool indexed, bool ccw, uint instance) {
        auto state = depth_state();
        state.front_counter_clockwise = ccw;
        luisa::vector<RasterMesh> scene;
        if (indexed) {
            scene.emplace_back(views, indices.view(), 1u, object_id, 0, instance);
        } else {
            scene.emplace_back(views, 3u, 1u, object_id, 0, instance);
        }
        stream << depth.clear(1.f) << ext->clear_render_target(target.view(), make_float4(0.f))
               << program(1.f, gate, .72f, source.to_img(), values)
                      .draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, state, &depth, target)
               << target.copy_to(luisa::span{output})
               << read(depth.to_img(), samples).dispatch(extent, extent)
               << samples.copy_to(luisa::span{depths}) << synchronize();
        check_pixels(output, depths, .72f, ccw, instance == base_instance);
    };
    draw(shader, true, true, base_instance);
    auto reference = output;
    draw(shader, false, false, base_instance);
    draw(shader, true, true, base_instance + 1u);
    auto cached = checked_compile(backend, io, false, [&] { return device.compile(kernel, mesh); });
    draw(cached, true, true, base_instance);
    auto hit = checked_compile(backend, io, true, [&] { return device.compile(kernel, mesh); });
    draw(hit, true, true, base_instance);
    constexpr auto name = "raster_pair.bin";
    device.compile_to(kernel, mesh, name);
    auto loaded = device.load_raster_shader<float, Buffer<uint>, float, Image<float>, Constants>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) {
        draw(loaded, true, true, base_instance);
        expect(std::memcmp(output.data(), reference.data(), sizeof(output)) == 0);
    }
    auto rejects = [&](auto types) {
        auto mismatch = ext->load_raster_shader(types, name);
        expect(!mismatch.valid());
        if (mismatch.valid()) { ext->destroy_raster_shader(mismatch.handle); }
    };
    rejects(std::array{Type::of<float>()});
    std::array types{Type::of<float>(), Type::of<Buffer<uint>>(), Type::of<float>(),
                     Type::of<Image<float>>(), Type::of<Constants>()};
    auto wrong = types;
    wrong[1] = Type::of<Buffer<int>>();
    rejects(wrong);

    auto artifact = io.read_shader_bytecode(name);
    expect(artifact && artifact->length() > 512u);
    if (!artifact || artifact->length() <= 512u) { return; }
    luisa::vector<std::byte> bytes(artifact->length());
    artifact->read(luisa::span<std::byte>{bytes});
    auto corrupt = [&](size_t size) {
        static_cast<void>(io.write_shader_bytecode(name, {bytes.data(), size}));
        rejects(types);
    };
    corrupt(5u);
    corrupt(bytes.size() - 1u);
    bytes.push_back(std::byte{});
    corrupt(bytes.size());
    bytes.pop_back();
    for (auto index : {size_t{0u}, bytes.size() / 2u, bytes.size() - 1u}) {
        bytes[index] ^= std::byte{1u};
        corrupt(bytes.size());
        bytes[index] ^= std::byte{1u};
    }
    ShaderOption repair{};
    repair.enable_cache = true;
    repair.name = name;
    auto rebuilt = device.compile(kernel, mesh, repair);
    draw(rebuilt, true, true, base_instance);
    auto repaired = device.load_raster_shader<float, Buffer<uint>, float, Image<float>, Constants>(name);
    expect(static_cast<bool>(repaired));
    if (repaired) {
        draw(repaired, true, true, base_instance);
        expect(std::memcmp(output.data(), reference.data(), sizeof(output)) == 0);
    }
}

void run_reordered_uniforms(Device &device) {
    auto reorder = device.extension<CommandReorderExt>();
    auto initial = reorder->command_reorder_enabled();
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto uploaded = device.create_buffer<float4>(3u);
    auto resident = device.create_buffer<float4>(3u);
    auto first = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto second = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel wide = [](Float4 p, Float4 a, Float4 b) noexcept { return a + b; };
    RasterStageKernel scalar = [](Float4, Float a) noexcept { return make_float4(a); };
    RasterStageKernel tail = [](Float4 p, Var<uint8_t> x) noexcept { return make_float4(cast<float>(x)); };
    auto a = device.compile(RasterKernel<decltype(vs), decltype(wide)>{vs, wide}, mesh);
    auto b = device.compile(RasterKernel<decltype(vs), decltype(scalar)>{vs, scalar}, mesh);
    auto c = device.compile(RasterKernel<decltype(vs), decltype(tail)>{vs, tail}, mesh);
    RasterState state{};
    state.cull_mode = CullMode::None;
    Viewport vp{0u, 0u, extent, extent};
    std::array<float4, 3u> positions{};
    Colors x{}, y{};
    stream << resident.copy_from(luisa::span{fullscreen}) << synchronize();
    for (bool enabled : {false, true, false, true}) {
        reorder->set_command_reorder_enabled(enabled);
        auto forced_off = std::getenv("LUISA_DISABLE_COMMAND_REORDER");
        expect(reorder->command_reorder_enabled() == (enabled && !(forced_off && std::strcmp(forced_off, "1") == 0)));
        // The independent four-byte draw can move before the dependent
        // 32-byte draw. The vertex upload follows the uniforms in the heap.
        stream << device.extension<RasterExt>()->clear_render_target(first.view(), make_float4(0.f)) << synchronize();
        stream << uploaded.copy_from(luisa::span{fullscreen})
               << a(make_float4(1.f), make_float4(7.f)).draw(triangle(uploaded), mesh, vp, state, nullptr, first)
               << b(2.f).draw(triangle(resident), mesh, vp, state, nullptr, second)
               << uploaded.copy_to(luisa::span{positions}) << first.copy_to(luisa::span{x})
               << second.copy_to(luisa::span{y}) << synchronize();
        for (auto i = 0u; i < 3u; ++i) { expect(all(positions[i] == fullscreen[i])); }
        expect(std::ranges::all_of(x, [](auto v) { return all(v == make_float4(8.f)); }));
        expect(std::ranges::all_of(y, [](auto v) { return all(v == make_float4(2.f)); }));
        stream << c(uint8_t{91u}).draw(triangle(resident), mesh, vp, state, nullptr, second)
               << second.copy_to(luisa::span{y}) << synchronize();
        expect(std::ranges::all_of(y, [](auto v) { return all(v == make_float4(91.f)); }));
    }
    reorder->set_command_reorder_enabled(initial);
}

void run_compaction(Device &device) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel single = [](Float4, Float value) noexcept { return make_float4(value); };
    RasterStageKernel pair = [](Float4, Float value) noexcept {
        Var<CompactColors> colors;
        colors.first = make_float4(value);
        colors.second = make_float4(value + 4.f);
        return colors;
    };
    auto before = device.compile(RasterKernel<decltype(vs), decltype(single)>{vs, single}, mesh);
    auto after = device.compile(RasterKernel<decltype(vs), decltype(pair)>{vs, pair}, mesh);
    auto vertices = device.create_buffer<float4>(3u);
    auto indices = device.create_buffer<Triangle>(1u);
    std::array faces{Triangle{0u, 1u, 2u}};
    stream << vertices.copy_from(luisa::span{fullscreen}) << indices.copy_from(luisa::span{faces}) << synchronize();
    auto blas = device.create_mesh(vertices, indices, AccelOption{.allow_compaction = true});
    auto first = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto second = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    RasterState state{};
    state.cull_mode = CullMode::None;
    Colors x{}, y{};
    // The BLAS size readback splits one submission into two native lists.
    // Reuse slot zero and introduce slot one only after the split.
    CommandList list;
    list << before(3.f).draw(triangle(vertices), mesh, {0u, 0u, extent, extent}, state, nullptr, first)
         << blas.build()
         << after(7.f).draw(triangle(vertices), mesh, {0u, 0u, extent / 2u, extent}, state, nullptr, first, second);
    stream << list.commit() << first.copy_to(luisa::span{x}) << second.copy_to(luisa::span{y}) << synchronize();
    expect(x.front().x == 7.f && x.back().x == 3.f && y.front().x == 11.f);
}

void run_streams(Device &device) {
    MeshFormat mesh;
    using A = VertexAttributeType;
    using F = PixelFormat;
    mesh.emplace_vertex_stream(std::array{VertexAttribute{A::Position, F::RG32F}});
    mesh.emplace_vertex_stream(std::array{
        VertexAttribute{A::UV2, F::RG16F}, VertexAttribute{A::Color, F::RGBA8UNorm},
        VertexAttribute{A::UV0, F::RG16SInt}, VertexAttribute{A::UV1, F::RG16UInt}});
    mesh.emplace_vertex_stream(std::array{VertexAttribute{A::Normal, F::RGBA8SInt},
                                          VertexAttribute{A::Tangent, F::R10G10B10A2UNorm}});
    mesh.emplace_vertex_stream(std::array{VertexAttribute{A::UV3, F::RG8UInt}});
    RasterStageKernel vertex = [](Var<AppData> v) noexcept {
        Var<StreamPayload> p;
        p.position = make_float4(v.position, 1.f);
        p.attribute = make_float4(v.uv[0].x + v.uv[0].y, v.uv[1].x + v.uv[1].y,
                                  v.uv[2].x + v.uv[2].y, v.uv[3].x + v.uv[3].y);
        p.basis = v.color + v.tangent + make_float4(v.normal, v.position.z);
        p.ids = make_uint4(v.vertex_id, v.instance_id, raster_base_instance(), raster_object_id());
        return p;
    };
    RasterStageKernel fragment = [](Var<StreamPayload> p) noexcept {
        auto side = select(0u, 1u, p.position.x >= 32.f);
        auto instance = select(0u, 1u, p.position.y >= 32.f);
        $if ((raster_object_id() != 10u + side) | (p.ids.y != p.ids.z + instance)) { raster_discard(); };
        Var<StreamColors> out;
        out.attribute = p.attribute;
        out.basis = p.basis;
        out.ids = cast<float4>(p.ids);
        return out;
    };
    auto shader = device.compile(RasterKernel<decltype(vertex), decltype(fragment)>{vertex, fragment}, mesh);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto narrow = device.create_buffer<float2>(5u);
    auto wide = device.create_buffer<float4>(4u);
    auto data = device.create_buffer<uint4>(4u);
    auto basis = device.create_buffer<uint2>(4u);
    auto uv = device.create_buffer<uint>(4u);
    auto index = device.create_buffer<uint>(4u);
    std::array xy{make_float2(0.f), make_float2(0.f), make_float2(-1.f, -1.f), make_float2(3.f, -1.f), make_float2(-1.f, 3.f)};
    std::array xyzw{make_float4(0.f), fullscreen[0], fullscreen[1], fullscreen[2]};
    std::array<uint4, 4u> packed{};
    packed.fill(make_uint4(0x38003400u, 0xff804000u, 0x0007fffeu, 0x0003fffdu));
    std::array<uint2, 4u> vectors{};
    vectors.fill(make_uint2(0x7f0403ffu, 0xc00003ffu));
    std::array coords{0u, 0x2145u, 0x2145u, 0x2145u};
    std::array order{0u, 2u, 3u, 4u};
    stream << narrow.copy_from(luisa::span{xy}) << wide.copy_from(luisa::span{xyzw})
           << data.copy_from(luisa::span{packed}) << basis.copy_from(luisa::span{vectors})
           << uv.copy_from(luisa::span{coords}) << index.copy_from(luisa::span{order});
    std::array views{VertexBufferView{narrow.view(1u, 4u)}, VertexBufferView{data},
                     VertexBufferView{basis}, VertexBufferView{uv}};
    luisa::vector<RasterMesh> scene;
    scene.emplace_back(views, 3u, 2u, 10u, 1, 23u);
    views.front() = VertexBufferView{wide};
    scene.emplace_back(views, index.view(1u, 3u), 2u, 11u, -1, 34u);
    auto make_target = [&] { return device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true); };
    auto a = make_target();
    auto b = make_target();
    auto c = make_target();
    auto state = depth_state();
    state.depth_state = {};
    Colors attributes{}, bases{}, ids{};
    stream << shader().draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, a, b, c)
           << a.copy_to(luisa::span{attributes}) << b.copy_to(luisa::span{bases})
           << c.copy_to(luisa::span{ids}) << synchronize();
    auto failures = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto right = i % extent >= 32u;
        auto base = right ? 34.f : 23.f;
        auto instance = base + (i / extent >= 32u ? 1.f : 0.f);
        auto expected = make_float4(1.f, instance, base, right ? 11.f : 10.f);
        if (!all(abs(attributes[i] - make_float4(5.f, 65536.f, .75f, 102.f)) < .00001f) ||
            !all(abs(bases[i] - make_float4(0.f, 3.f + 64.f / 255.f, 4.f + 128.f / 255.f, 2.f)) < .00001f) ||
            !all(abs(ids[i] - expected) < .00001f)) {
            if (!failures) {
                LUISA_WARNING("Vertex streams at pixel {}. UV {} basis {} IDs {}, expected {}.",
                              i, attributes[i], bases[i], ids[i], expected);
            }
            ++failures;
        }
    }
    expect(failures == 0u) << "multi-stream attributes and draw offsets" << failures;

    // Keep normal, color and both UV sets separate so conversion errors
    // cannot cancel in the sums checked by the first mesh.
    MeshFormat formats;
    formats.emplace_vertex_stream(std::array{VertexAttribute{A::Position, F::RGBA32F}});
    formats.emplace_vertex_stream(std::array{VertexAttribute{A::Normal, F::RGBA16F},
                                             VertexAttribute{A::Color, F::RGBA16UNorm}});
    formats.emplace_vertex_stream(std::array{VertexAttribute{A::UV0, F::R32UInt},
                                             VertexAttribute{A::UV1, F::R8UNorm}});
    RasterStageKernel unpack = [](Var<AppData> v) noexcept {
        Var<StreamPayload> p;
        p.position = make_float4(v.position, 1.f);
        p.attribute = make_float4(v.normal, v.uv[1].x);
        p.basis = v.color;
        p.ids = make_uint4(cast<uint2>(v.uv[0]), cast<uint>(v.uv[1].y), 0u);
        return p;
    };
    RasterStageKernel store = [](Var<StreamPayload> p) noexcept {
        Var<StreamColors> out;
        out.attribute = p.attribute;
        out.basis = p.basis;
        out.ids = cast<float4>(p.ids);
        return out;
    };
    auto check = device.compile(RasterKernel<decltype(unpack), decltype(store)>{unpack, store}, formats);
    packed.fill(make_uint4(0xb8003400u, 0x40003c00u, 0x55550000u, 0xffffaaaau));
    vectors.fill(make_uint2(65539u, 0x80u));
    luisa::vector<RasterMesh> converted;
    converted.emplace_back(std::array{VertexBufferView{wide.view(1u, 3u)}, VertexBufferView{data}, VertexBufferView{basis}},
                           3u, 1u, 0u);
    stream << data.copy_from(luisa::span{packed}) << basis.copy_from(luisa::span{vectors})
           << check().draw(std::move(converted), formats, Viewport{0u, 0u, extent, extent}, state, nullptr, a, b, c)
           << a.copy_to(luisa::span{attributes}) << b.copy_to(luisa::span{bases})
           << c.copy_to(luisa::span{ids}) << synchronize();
    failures = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        if (!all(abs(attributes[i] - make_float4(.25f, -.5f, 1.f, 128.f / 255.f)) < .00001f) ||
            !all(abs(bases[i] - make_float4(0.f, 1.f / 3.f, 2.f / 3.f, 1.f)) < .00001f) ||
            !all(ids[i] == make_float4(65539.f, 0.f, 0.f, 0.f))) {
            if (!failures) { LUISA_WARNING("Converted vertex attributes {} {} {}.", attributes[i], bases[i], ids[i]); }
            ++failures;
        }
    }
    expect(failures == 0u) << "RGBA16F, RGBA16UNorm, R32UInt and R8UNorm vertex formats" << failures;

    auto integer_mesh = position_mesh();
    integer_mesh.emplace_vertex_stream(std::array{VertexAttribute{A::Color, F::R10G10B10A2UInt}});
    RasterStageKernel color = [](Var<StreamPayload> p) noexcept { return p.basis; };
    auto integer = device.compile(RasterKernel<decltype(unpack), decltype(color)>{unpack, color}, integer_mesh);
    coords.fill(17u | (513u << 10u) | (1023u << 20u) | (2u << 30u));
    luisa::vector<RasterMesh> packed_scene;
    packed_scene.emplace_back(std::array{VertexBufferView{wide.view(1u, 3u)}, VertexBufferView{uv}}, 3u, 1u, 0u);
    stream << uv.copy_from(luisa::span{coords})
           << integer().draw(std::move(packed_scene), integer_mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, a)
           << a.copy_to(luisa::span{attributes}) << synchronize();
    expect(std::ranges::all_of(attributes, [](float4 v) { return all(v == make_float4(17.f, 513.f, 1023.f, 2.f)); }))
        << luisa::format("R10G10B10A2UInt vertex channels {}", attributes[0]);
}

void run_callables(Device &device, luisa::string_view backend) {
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    auto vertices = device.create_buffer<float4>(3u);
    auto depth = device.create_depth_buffer(DepthFormat::D32, make_uint2(extent));
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    auto ext = device.extension<RasterExt>();
    Callable identify = []() noexcept { return raster_base_instance() + raster_object_id() + kernel_id(); };
    Callable shade = [](Float2 xy, Float threshold) noexcept {
        auto slope = ddx(xy.x) + ddy(xy.y);
        $if (xy.x < threshold) { raster_discard(); };
        raster_set_z_depth(.25f);
        return make_float4(raster_barycentrics().yz(), slope, select(-1.f, 1.f, raster_is_front_face()));
    };
    Callable forward = [&](Float2 xy, Float threshold) noexcept {
        return shade(xy, threshold) + make_float4(0.f, 0.f, 0.f, cast<float>(kernel_id()));
    };
    RasterStageKernel vs = [&](Var<AppData> a) noexcept {
        Var<NativeVaryings> v;
        v.position = make_float4(a.position, 1.f);
        v.uv = a.position.xy();
        v.instance = identify();
        return v;
    };
    RasterStageKernel ps = [&](Var<NativeVaryings> v, Float threshold) noexcept {
        auto color = forward(v.position.xy(), threshold);
        $if (v.instance != object_id + base_instance) { raster_discard(); };
        return color;
    };
    auto shader = device.compile(RasterKernel<decltype(vs), decltype(ps)>{vs, ps}, mesh,
                                 ShaderOption{.enable_cache = false});
    auto read = device.compile(Kernel2D{[](ImageFloat image, BufferFloat out) noexcept {
        auto xy = dispatch_id().xy();
        out.write(xy.x + xy.y * extent, image.read(xy).x);
    }});
    auto samples = device.create_buffer<float>(pixels);
    Colors colors{};
    Depths depths{};
    luisa::vector<RasterMesh> scene;
    scene.emplace_back(std::array{VertexBufferView{vertices}}, 3u, 1u, object_id, 0, base_instance);
    auto points = screen_triangle(backend);
    stream << vertices.copy_from(luisa::span{points}) << depth.clear(1.f)
           << ext->clear_render_target(target.view(), make_float4(0.f))
           << shader(17.f).draw(std::move(scene), mesh, Viewport{0u, 0u, extent, extent}, depth_state(), &depth, target)
           << read(depth.to_img(), samples).dispatch(extent, extent)
           << target.copy_to(luisa::span{colors}) << samples.copy_to(luisa::span{depths}) << synchronize();
    auto errors = 0u;
    for (auto i = 0u; i < pixels; ++i) {
        auto x = (i % extent) + .5f;
        auto y = (i / extent) + .5f;
        auto expected = x < 17.f ? make_float4(0.f) : make_float4(x / (extent * 2u), .5f - y / (extent * 2u), 2.f, 1.f);
        if (!all(abs(colors[i] - expected) < .0001f) || std::abs(depths[i] - (x < 17.f ? 1.f : .25f)) > .00001f) {
            if (!errors) { LUISA_WARNING("Callable pixel {} got {} depth {}.", i, colors[i], depths[i]); }
            ++errors;
        }
    }
    expect(errors == 0u) << errors << "incorrect pixels after stage callable inlining";
}

void run_full_root(Device &device, MemoryBinaryIO &io) {
    using Table = std::array<float, 16384u>;
    static_assert(sizeof(Table) == 65536u);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
    RasterStageKernel fragment = [](Float4 p, ArrayFloat<16384u> table) noexcept {
        auto i = (cast<uint>(p.x) % 8u + cast<uint>(p.y) * 8u) * 32u;
        return make_float4(table[0u], table[i], table[i + 31u], table[16383u]);
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    stream << vertices.copy_from(luisa::span{fullscreen});
    Table table{};
    for (auto i = 0u; i < table.size(); ++i) { table[i] = static_cast<float>(i + 1u); }
    auto draw = [&](auto &shader) {
        // Adjacent pairs are identical. Other than the last word, even
        // distinct blocks compare equal all the way to the 64 KiB limit.
        constexpr std::array tails{1.f, 1.f, 2.f, 2.f, 1.f, 4.f, 4.f, 3.f};
        RasterState state{};
        state.cull_mode = CullMode::None;
        auto list = CommandList::create();
        list << device.extension<RasterExt>()->clear_render_target(target.view(), make_float4(0.f));
        for (auto i = 0u; i < tails.size(); ++i) {
            table.back() = tails[i];
            list << shader(table).draw(triangle(vertices), mesh, Viewport{i * 8u, 0u, 8u, extent},
                                       state, nullptr, target);
        }
        Colors result{};
        list << target.copy_to(luisa::span{result});
        stream << list.commit() << synchronize();
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto index = (i % 8u + i / extent * 8u) * 32u;
            auto tail = tails[i % extent / 8u];
            auto expected = make_float4(table.front(), table[index],
                                        index + 32u == table.size() ? tail : table[index + 31u], tail);
            if (!all(abs(result[i] - expected) < .00001f)) { ++errors; }
        }
        expect(errors == 0u) << errors << "incorrect 64 KiB uniform pixels";
    };
    auto shader = device.compile(kernel, mesh, ShaderOption{.enable_cache = false});
    draw(shader);
    constexpr auto name = "raster_full_root.bin";
    device.compile_to(kernel, mesh, name);
    // A handful of dynamic loads must not materialize a 16k-element array.
    auto bytecode = io.read_shader_bytecode(name);
    expect(bytecode && bytecode->length() < sizeof(Table));
    auto loaded = device.load_raster_shader<Table>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) { draw(loaded); }
}

void run_stage_constants(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    std::array<float, 257u> vs_table{}, ps_table{};
    std::array<uint, 64u> common{};
    for (auto i = 0u; i < vs_table.size(); ++i) {
        vs_table[i] = static_cast<float>(2u * i + 3u);
        ps_table[i] = static_cast<float>(4u * i + 5u);
    }
    for (auto i = 0u; i < common.size(); ++i) { common[i] = i * 7u + 2u; }
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto mesh = position_mesh();
    RasterStageKernel vertex = [&](Var<AppData> v) noexcept {
        Constant<float> values{vs_table};
        Constant<uint> offsets{common};
        Var<NativeVaryings> out;
        out.position = make_float4(v.position, 1.f);
        out.uv = make_float2(values[raster_object_id()], values[256u - raster_object_id()]);
        out.instance = offsets[raster_object_id()];
        return out;
    };
    RasterStageKernel fragment = [&](Var<NativeVaryings> p) noexcept {
        Constant<float> values{ps_table};
        Constant<uint> offsets{common};
        auto xy = make_uint2(p.position.xy());
        return make_float4(p.uv, values[(xy.x + xy.y * extent) % 257u],
                           cast<float>(p.instance + offsets[xy.x]));
    };
    RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, extent, extent, 1u, false, true);
    stream << vertices.copy_from(luisa::span{fullscreen});
    auto draw = [&](auto &shader) {
        RasterState state{};
        state.cull_mode = CullMode::None;
        Colors result{};
        stream << device.extension<RasterExt>()->clear_render_target(target.view(), make_float4(0.f))
               << shader().draw(triangle(vertices), mesh, Viewport{0u, 0u, extent, extent}, state, nullptr, target)
               << target.copy_to(luisa::span{result}) << synchronize();
        auto errors = 0u;
        for (auto i = 0u; i < pixels; ++i) {
            auto expected = make_float4(vs_table[object_id], vs_table[256u - object_id],
                                        ps_table[i % 257u], static_cast<float>(common[object_id] + common[i % extent]));
            if (!all(abs(result[i] - expected) < .001f)) { ++errors; }
        }
        expect(errors == 0u) << errors << "incorrect stage constant pixels";
    };
    ShaderOption option{.enable_debug_info = true};
    auto shader = checked_compile(backend, io, false, [&] { return device.compile(kernel, mesh, option); });
    draw(shader);
    auto hit = checked_compile(backend, io, true, [&] { return device.compile(kernel, mesh, option); });
    draw(hit);
    constexpr auto name = "raster_stage_constants.bin";
    device.compile_to(kernel, mesh, name, option);
    auto loaded = device.load_raster_shader<>(name);
    expect(static_cast<bool>(loaded));
    if (loaded) { draw(loaded); }
}

void run_control_flow(Device &device, MemoryBinaryIO &io, luisa::string_view backend) {
    auto mesh = position_mesh();
    RasterStageKernel vertex = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
    RasterStageKernel pixel = [](Float4 p, UInt n) noexcept {
        auto dx = ddx(p.x);
        auto key = cast<uint>(p.x) % 4u;
        Float value = 0.f;
        $switch (key) {
            $case (0u) {
                value = dx;
                raster_set_z_depth(.125f);
            };
            $case (1u) {
                value = 2.f;
                raster_set_z_depth(.25f);
            };
            $case (2u) { raster_discard(); };
            $default {
                value = 4.f;
                raster_set_z_depth(.5f);
            };
        };
        $for (i, n) { value += cast<float>(i); };
        return make_float4(value, .25f, .5f, 1.f);
    };
    RasterKernel<decltype(vertex), decltype(pixel)> kernel{vertex, pixel};
    auto cold = checked_compile(backend, io, false, [&] { return device.compile(kernel, mesh); });
    auto hot = checked_compile(backend, io, true, [&] { return device.compile(kernel, mesh); });
    if (!cold || !hot) { return; }
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto vertices = device.create_buffer<float4>(3u);
    auto depth_values = device.create_buffer<float>(pixels);
    auto read = device.compile(Kernel2D{[](ImageFloat image, BufferFloat out) noexcept {
        auto xy = dispatch_id().xy();
        out.write(xy.x + xy.y * extent, image.read(xy).x);
    }});
    stream << vertices.copy_from(luisa::span{fullscreen});
    // Reuse one compiled shader while independently varying the attachment formats.
    for (auto ds : {DepthFormat::D32, DepthFormat::D16}) {
        auto depth = device.create_depth_buffer(ds, make_uint2(extent));
        for (auto rt : {PixelStorage::FLOAT4, PixelStorage::HALF4}) {
            auto target = device.create_image<float>(rt, extent, extent, 1u, false, true);
            auto n = rt == PixelStorage::FLOAT4 ? 3u : 0u;
            std::array<half4, pixels> halves{};
            Colors colors{};
            Depths depths{};
            stream << depth.clear(1.f) << device.extension<RasterExt>()->clear_render_target(target.view(), make_float4(0.f))
                   << hot(n).draw(triangle(vertices), mesh, {0u, 0u, extent, extent}, depth_state(), &depth, target)
                   << read(depth.to_img(), depth_values).dispatch(extent, extent)
                   << depth_values.copy_to(luisa::span{depths});
            if (rt == PixelStorage::FLOAT4) {
                stream << target.copy_to(luisa::span{colors}) << synchronize();
            } else {
                stream << target.copy_to(luisa::span{halves}) << synchronize();
                for (auto i = 0u; i < pixels; ++i) { colors[i] = make_float4(halves[i]); }
            }
            auto failures = 0u;
            for (auto i = 0u; i < pixels; ++i) {
                auto k = i % 4u;
                auto value = static_cast<float>(k + 1u);
                auto rgba = k == 2u ? make_float4(0.f) : make_float4(value + (n ? 3.f : 0.f), .25f, .5f, 1.f);
                failures += !all(abs(colors[i] - rgba) < .00001f) ||
                            std::abs(depths[i] - (k == 2u ? 1.f : value * .125f)) > .00002f;
            }
            expect(failures == 0u) << failures << "switch, loop, discard and depth";
        }
    }
}

}// namespace

int main(int argc, char **argv) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    auto backend = luisa::test::backend_name_from_ut(argc, argv);
    if (!backend) { return 0; }
#if defined(_WIN32) && defined(LUISA_ENABLE_XIR)
    "dx_raster_blas_compaction_enhanced"_test = [&] {
        if (*backend != "dx") { return; }
        struct Enhanced final : DirectXDeviceConfigExt {
            [[nodiscard]] bool UseEnhancedBarrier() const noexcept override { return true; }
        };
        DeviceConfig config{.extension = luisa::make_unique<Enhanced>()};
        auto dc = luisa::test::create_device_from_ut(argc, argv, &config, validation_enabled());
        expect(dc.has_value());
        if (dc && supported(dc->device, "ray_query")) { run_compaction(dc->device); }
    };
#endif
    MemoryBinaryIO io;
    DeviceConfig config{.binary_io = &io};
    auto dc = luisa::test::create_device_from_ut(argc, argv, &config, validation_enabled());
    if (!dc) { return 1; }
    auto &device = dc->device;
    "dense_switch_gpu"_test = [&] {
        std::array<uint, switch_inputs * switch_cases.size()> expected{};
        for (auto table = 0u; table < switch_cases.size(); ++table) {
            for (auto x = 0u; x < switch_inputs; ++x) {
                auto &cases = switch_cases[table];
                expected[table * switch_inputs + x] = std::ranges::find(cases, x) != cases.end() ? switch_value(x) : x + 1024u;
            }
        }
        check_compute(device, dense_switch_kernel(), switch_inputs, expected);
    };
    "nested_aggregate_loop_gpu"_test = [&] {
        std::array<uint, 32u> expected{};
        for (auto i = 0u; i < expected.size(); ++i) { expected[i] = aggregate_loop_value(i); }
        for (auto optimize : {false, true}) { check_compute(device, aggregate_loop_kernel(), 32u, expected, optimize); }
    };
    "empty_closure_compute_gpu"_test = [&] {
        std::array<uint, 32u> expected{};
        for (auto i = 0u; i < expected.size(); ++i) { expected[i] = empty_closure_value(i); }
        for (auto optimize : {false, true}) { check_compute(device, empty_closure_kernel(), 32u, expected, optimize); }
    };
    "empty_closure_raster_gpu"_test = [&] { run_empty_closure_raster(device); };
    "aggregate_spill_gpu"_test = [&] {
        std::array<float, 32u> expected{};
        for (auto i = 0u; i < expected.size(); ++i) { expected[i] = static_cast<float>(2u * i + ((i & 1u) ? 39u : 19u)); }
        xir::Module module;
        auto kernel = build_aggregate_spill(module);
        auto retained = xir::xir_to_ast_translate(*kernel, {.cache_transformed_functions = true});
        xir::AST2XIRTranslationStatistics stats;
        static_cast<void>(xir::ast_to_xir_translate(retained->function(), {.statistics = &stats}));
        expect(stats.cached_function_imports == 1u);
        check_compute(device, Kernel1D<Buffer<float>>{retained}, 32u, expected, false);
    };
    "live_nested_loop_exits_gpu"_test = [&] {
        std::array<uint, 64u> expected{};
        for (auto x = 0u; x < 32u; ++x) {
            auto n = x & 7u;
            auto sum = n * (n + 1u) / 2u + 2u * n;
            expected[2u * x] = sum * 7u + x;
            for (auto outer = 0u; outer < 4u; ++outer) {
                for (auto inner = 0u; inner < 5u; ++inner) {
                    auto selector = (x + outer + inner) % 3u;
                    if (selector == 2u) { break; }
                    sum += selector == 0u ? inner + 1u : 2u * outer + inner;
                }
                sum += outer + 3u;
            }
            expected[2u * x + 1u] = sum;
        }
        check_compute(device, loop_exits_kernel(), 32u, expected, false);
    };
    "guarded_gep_gpu"_test = [&] {
        std::array<uint, 24u> expected{};
        for (auto x = 0u; x < 8u; ++x) {
            auto offset = (x & 1u) ? 11u : 7u;
            expected[3u * x] = (x & 4u) ? 900u : 13u * x;
            expected[3u * x + 1u] = (x & 4u) ? 901u : 70u + x + offset;
            expected[3u * x + 2u] = (x & 4u) ? 902u : 51u + x + offset;
        }
        xir::Module module;
        auto kernel = module.create_kernel();
        kernel->set_block_size(make_uint3(32u, 1u, 1u));
        auto out = kernel->create_resource_argument(Type::of<Buffer<uint>>());
        auto u = Type::of<uint>();
        xir::XIRBuilder b;
        b.set_insertion_point(kernel->create_body_block());
        auto x = b.call(u, xir::ArithmeticOp::EXTRACT, {module.create_dispatch_id(), module.create_constant_zero(u)});
        auto three = 3u;
        auto base = b.call(u, xir::ArithmeticOp::BINARY_MUL, {x, module.create_constant(u, &three)});
        for (auto mode = 0u; mode < 3u; ++mode) {
            auto value = b.call(u, build_guarded_gep(module, mode), {x});
            auto index = b.call(u, xir::ArithmeticOp::BINARY_ADD, {base, module.create_constant(u, &mode)});
            b.call(xir::ResourceWriteOp::BUFFER_WRITE, {out, index, value});
        }
        b.return_void();
        auto retained = xir::xir_to_ast_translate(*kernel, {.cache_transformed_functions = true});
        check_compute(device, Kernel1D<Buffer<uint>>{retained}, 8u, expected, false);
    };
    "mixed_ast_arithmetic_gpu"_test = [&] { run_mixed_arithmetic(device); };
    "swizzle_reference_gpu"_test = [&] { run_swizzle_references(device); };
    "matrices_and_indices_gpu"_test = [&] { run_matrices_and_indices(device); };
    "raster_control_flow_and_pipeline_formats"_test = [&] { run_control_flow(device, io, *backend); };
    "raster_stage_pair"_test = [&] {
        if (supported(device, "raster_barycentrics") && supported(device, "geometry_shader")) { run_pair(device, io, *backend); }
    };
    "raster_stage_constants"_test = [&] { run_stage_constants(device, io, *backend); };
    "raster_full_root"_test = [&] { run_full_root(device, io); };
    "raster_callables"_test = [&] {
        if (supported(device, "raster_barycentrics") && supported(device, "geometry_shader")) { run_callables(device, *backend); }
    };
    "vertex_streams"_test = [&] { run_streams(device); };
    "deferred_vertex_inputs"_test = [&] { run_deferred_vertex_inputs(device, io, *backend); };
    "deferred_numeric_formats"_test = [&] { run_deferred_numeric_formats(device, io, *backend); };
    "deferred_stride_and_vertex_id"_test = [&] { run_deferred_stride_and_vertex_id(device, io, *backend); };
    "raster_reordered_uniforms"_test = [&] { run_reordered_uniforms(device); };
    "dx_raster_blas_compaction"_test = [&] {
        if (*backend == "dx" && supported(device, "ray_query")) { run_compaction(device); }
    };
}
