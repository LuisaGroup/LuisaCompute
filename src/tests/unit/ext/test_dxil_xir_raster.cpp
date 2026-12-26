#include "ut/ut.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <luisa/core/logging.h>
#include <thread>
#include <luisa/luisa-compute.h>
#include <luisa/dsl/raster/raster_kernel.h>
#include <dxil_codegen/raster.h>
#include <dxil_codegen/normalize.h>
#include "raster_codegen_cases.h"
#include "dxil_test_utils.h"

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace lc::dxil;
using namespace lc::dxil::test;

struct GraphicsPayload {
    float4 position;
    float2 uv;
    uint id;
    LUISA_RASTER_VARYING_INTERPOLATION(CENTER_NO_PERSPECTIVE, FLAT)
};
LUISA_STRUCT(GraphicsPayload, position, uv, id) {};

struct UniformTable {
    float4 bias;
    std::array<float4, 256u> values;
};
LUISA_STRUCT(UniformTable, bias, values) {};

struct TerrainBindlessVertex {
    float4 pos_uv;
    uint4 offsets;
};
LUISA_STRUCT(TerrainBindlessVertex, pos_uv, offsets) {};

struct TerrainBindlessVarying {
    float4 position;
    uint slot;
    uint hash;
    LUISA_RASTER_VARYING_INTERPOLATION(FLAT, FLAT)
};
LUISA_STRUCT(TerrainBindlessVarying, position, slot, hash) {};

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

void check_uniform_alignment(const DxilResult &stage, bool vector_load) {
    auto text = disassemble_dxil_container(stage.dxil_container);
    auto lines = luisa::string_view{text};
    auto scalars = 0u;
    auto vectors = 0u;
    while (!lines.empty()) {
        auto end = lines.find('\n');
        auto line = lines.substr(0u, end);
        lines.remove_prefix(end == luisa::string_view::npos ? lines.size() : end + 1u);
        if (line.find("RawBufferLoad(") == luisa::string_view::npos) { continue; }
        if (is_dxil_dump_enabled()) { LUISA_INFO("Uniform load {}", line); }
        auto full = line.find("i8 15,") != luisa::string_view::npos;
        auto pos = line.rfind("i32 ");
        expect(pos != luisa::string_view::npos) << line;
        if (pos == luisa::string_view::npos) { continue; }
        uint32_t alignment{};
        auto parsed = std::from_chars(line.data() + pos + 4u, line.data() + line.size(), alignment);
        expect(parsed.ec == std::errc{} && parsed.ptr < line.data() + line.size() && *parsed.ptr == ')') << line;
        expect(alignment >= (full ? 16u : 4u)) << line;
        if (full) {
            ++vectors;
        } else {
            ++scalars;
        }
    }
    expect(scalars > 0u);
    if (vector_load) { expect(vectors > 0u); }
    expect(text.find("alloca [1024 x") == luisa::string::npos);
    expect(text.find("alloca [1028 x") == luisa::string::npos);
}

void check_pair(const DxilRasterResult &result, bool empty_fragment = false) {
    expect(result.vertex.succeeded()) << result.vertex.format_diagnostics();
    expect(result.fragment.succeeded()) << result.fragment.format_diagnostics();
    if (!result.succeeded()) { return; }
    expect(result.vertex.shader_model.kind == luisa::dxil::ShaderKind::Vertex);
    expect(result.fragment.shader_model.kind == luisa::dxil::ShaderKind::Pixel);
    for (auto stage : {&result.vertex, &result.fragment}) {
        luisa::string error;
        expect(validate_dxil_container(stage->dxil_container, &error)) << error;
        auto text = disassemble_dxil_container(stage->dxil_container, &error);
        expect(!text.empty()) << error;
        expect(text.find("dx.op.threadId") == luisa::string::npos);
        auto uses_io = stage == &result.vertex || !empty_fragment;
        expect((text.find("dx.op.loadInput") != luisa::string::npos) == uses_io);
        expect((text.find("dx.op.storeOutput") != luisa::string::npos) == uses_io);
    }
}

}// namespace

int main(int argc, char **argv) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    "dxil_dense_switch_hole_masks"_test = [] {
        auto ast = dense_switch_kernel();
        auto result = compile_dxil(ast.function()->function(), {.enable_driver_optimization = true}, make_default_test_target());
        expect(result.succeeded()) << result.format_diagnostics();
        if (!result) { return; }
        luisa::string error;
        expect(validate_dxil_container(result.dxil_container, &error)) << error;
        if (resolve_dxil_opt_level(true) != luisa::dxil::OptLevel::O0) {
            auto text = disassemble_dxil_container(result.dxil_container);
            for (auto cases : switch_cases) {
                auto mask = 0u;
                for (auto key : cases) { mask |= 1u << key; }
                expect(text.find(luisa::format("lshr i32 {},", mask)) != luisa::string::npos)
                    << "missing 32-bit switch hole mask" << mask;
            }
            expect(text.find("lshr i8 ") == luisa::string::npos);
            expect(text.find("lshr i16 ") == luisa::string::npos);
        }
    };
    "dxil_nested_aggregate_loop_and_empty_closure"_test = [] {
        for (auto ast : {aggregate_loop_kernel(), empty_closure_kernel()}) {
            for (auto optimize : {false, true}) {
                auto result = compile_dxil(ast.function()->function(), {.enable_driver_optimization = optimize}, make_default_test_target());
                expect(result.succeeded()) << result.format_diagnostics();
                if (!result) { continue; }
                luisa::string error;
                expect(validate_dxil_container(result.dxil_container, &error)) << error;
            }
        }
    };
    "dxil_raster_control_flow_and_exact_xir"_test = [] {
        luisa::test::check_raster_control_flow([](const lc::raster::Plan &plan) {
            auto target = make_default_test_target();
            for (auto optimize : {false, true}) {
                ShaderOption option{.enable_driver_optimization = optimize};
                auto vs = normalize_ast_to_dxil_xir(plan.vertex, option, target, xir::RasterStage::VERTEX);
                auto ps = normalize_ast_to_dxil_xir(plan.fragment, option, target, xir::RasterStage::FRAGMENT);
                expect(vs.succeeded() && ps.succeeded());
                if (!vs || !ps) { continue; }
                auto info = lc::raster::analyze_stage(plan, lc::raster::Stage::fragment, *ps.module);
                expect(info.protect_quad_operations) << info.diagnostic;
                lc::raster::StageModules exact{*vs.module, *ps.module};
                for (auto direct : {false, true}) {
                    auto pair = compile_dxil_raster(plan, option, target, direct ? &exact : nullptr);
                    check_pair(pair);
                    if (!pair.succeeded()) { continue; }
                    expect(pair.depth == lc::raster::Depth::any);
                    auto text = disassemble_dxil_container(pair.fragment.dxil_container);
                    auto derivative = text.find("DerivFineX");
                    auto branch = text.find("switch i32");
                    expect(branch != luisa::string::npos && derivative < branch);
                }
                lc::raster::StageModules swapped{*ps.module, *vs.module};
                expect(!compile_dxil_raster(plan, option, target, &swapped).succeeded());
            }
        });
    };
    "dxil_raster_interpolation_signature"_test = [] {
        luisa::test::check_raster_interpolation([](const lc::raster::Plan &plan) {
            auto pair = compile_dxil_raster(plan, {}, make_default_test_target());
            check_pair(pair);
            if (!pair.succeeded()) { return; }
            auto text = disassemble_dxil_container(pair.fragment.dxil_container);
            // Signature metadata has one TEXCOORD record per input. Its
            // third i8 field is the DXIL interpolation mode.
            using Mode = luisa::dxil::InterpolationMode;
            constexpr std::array modes{Mode::Linear, Mode::LinearNoperspective, Mode::LinearCentroid,
                                       Mode::LinearNoperspectiveCentroid, Mode::LinearSample,
                                       Mode::LinearNoperspectiveSample, Mode::Constant};
            auto count = 0u;
            for (auto line = luisa::string_view{text}; !line.empty();) {
                auto end = line.find('\n');
                auto row = line.substr(0u, end);
                line.remove_prefix(end == luisa::string_view::npos ? line.size() : end + 1u);
                auto pos = row.find("!\"TEXCOORD\"");
                if (pos == luisa::string_view::npos) { continue; }
                for (auto i = 0u; i < 3u; ++i) {
                    pos = row.find("i8 ", pos + 1u);
                    if (pos == luisa::string_view::npos) { break; }
                }
                expect(count < modes.size() && pos != luisa::string_view::npos &&
                       row.substr(pos).starts_with(luisa::format("i8 {},", luisa::to_underlying(modes[count]))))
                    << row;
                ++count;
            }
            expect(count == modes.size()) << count;
        });
    };
    "dxil_raster_primitive_bindless"_test = [] {
        luisa::test::check_primitive_bindless([](const lc::raster::Plan &plan) {
            auto pair = compile_dxil_raster(plan, {}, make_default_test_target(5u));
            check_pair(pair);
            if (!pair.succeeded()) { return; }
            auto text = disassemble_dxil_container(pair.fragment.dxil_container);
            auto start = text.find("@dx.op.createHandle(");
            bool divergent = false;
            while (start != luisa::string::npos) {
                auto end = text.find('\n', start);
                if (text.find("i1 true)", start) < end) { divergent = true; break; }
                start = text.find("@dx.op.createHandle(", start + 1u);
            }
            expect(divergent) << text;
        });
    };
    "dxil_raster_cooperative_accumulate_skips_helpers"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, ByteBufferVar sums) noexcept {
            CoopVectorRef offset{CoopRefVecType::FLOAT32, 4u};
            auto input = cooperative_vector_splat<float>(p.x, 4u);
            offset.set_byte_offset(0u);
            cooperative_vector_accumulate(sums, offset, Expr<CoopVector<float>>{input});
            return p;
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto pair = compile_dxil_raster(plan, {}, make_default_test_target(6u));
            check_pair(pair);
            if (!pair.succeeded()) { return; }
            auto text = disassemble_dxil_container(pair.fragment.dxil_container);
            auto cas = text.find("dx.op.atomicCompareExchange");
            expect(cas != luisa::string::npos && text.find("dx.op.isHelperLane") < cas);
        });
    };
    "dxil_raster_helper_loops"_test = [] {
        luisa::test::check_raster_helper_loops([](const lc::raster::Plan &plan, bool discard) {
            for (auto minor : {5u, 6u}) {
                auto pair = compile_dxil_raster(plan, {}, make_default_test_target(minor));
                check_pair(pair);
                if (!pair.succeeded()) { continue; }
                expect(pair.fragment.shader_model.minor == minor);
                auto text = disassemble_dxil_container(pair.fragment.dxil_container);
                expect(text.find(minor == 5u ? "dx.op.coverage" : "dx.op.isHelperLane") != luisa::string::npos);
                expect(text.find("dx.op.atomicCompareExchange") != luisa::string::npos);
                expect((text.find("dx.op.discard") != luisa::string::npos) == discard);
                if (discard && minor == 5u) {
                    expect(text.find("or i1") != luisa::string::npos) << text;
                }
            }
        });
    };
    "dxil_raster_bounded_print"_test = [] {
        RasterStageKernel vs = [](Var<AppData> a) noexcept {
            device_log("vertex {}", a.vertex_id);
            return make_float4(a.position, 1.f);
        };
        RasterStageKernel ps = [](Float4 p) noexcept {
            device_log("pixel {}", p.x);
            return p;
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            for (auto minor : {5u, 6u}) {
                auto pair = compile_dxil_raster(plan, {}, make_default_test_target(minor));
                check_pair(pair);
                if (!pair.succeeded()) { continue; }
                auto text = disassemble_dxil_container(pair.fragment.dxil_container);
                expect(text.find(minor == 5u ? "dx.op.coverage" : "dx.op.isHelperLane") != luisa::string::npos);
                expect(text.find("dx.op.atomicCompareExchange") != luisa::string::npos);
                expect(text.find("dx.op.atomicBinOp") == luisa::string::npos);
                // A 16-byte record fits up to offset 1 MiB - 16 (inclusive).
                expect(text.find("1048560") != luisa::string::npos || text.find("1048561") != luisa::string::npos);
            }
        });
    };
    "native_dxil_raster_diagnostics"_test = [] {
        auto target = make_default_test_target();
        MeshFormat mesh;
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p) noexcept { return p; };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto invalid = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto input = compile_dxil_raster(invalid, {}, target);
        expect(!input.succeeded() && input.vertex.has_errors());
        expect(input.vertex.format_diagnostics().find("vertex streams") != luisa::string::npos);
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto bad_target = target;
        bad_target.wave_lane_count_max = 0u;
        auto unsupported = compile_dxil_raster(plan, {}, bad_target);
        expect(!unsupported.succeeded() && unsupported.vertex.has_errors());
        expect(unsupported.vertex.format_diagnostics().find("target") != luisa::string::npos);
        ShaderOption options{};
        options.native_include = "invalid";
        auto mismatch = compile_dxil_raster(plan, options, target);
        expect(!mismatch.succeeded() && mismatch.vertex.has_errors());
        RasterStageKernel partial = [](Float4 p) noexcept {
            $if (p.x > 1.f) { raster_set_z_depth(.5f); };
            return p;
        };
        RasterKernel<decltype(vs), decltype(partial)> broken{vs, partial};
        auto depth = compile_dxil_raster(lc::raster::make_plan(mesh, broken.vert(), broken.pixel(), {}), {}, target);
        expect(!depth.succeeded() && depth.fragment.has_errors());
        expect(depth.fragment.format_diagnostics().find("must write depth") != luisa::string::npos);
        RasterStageKernel tint = [](Float4 p, Float4 color) noexcept { return p * color; };
        RasterKernel<decltype(vs), decltype(tint)> tinted{vs, tint};
        auto corrupt = lc::raster::make_plan(mesh, tinted.vert(), tinted.pixel(), {});
        corrupt.roots.front().index = ~0u;
        auto rejected = compile_dxil_raster(corrupt, {}, target);
        expect(!rejected.succeeded() && rejected.fragment.has_errors());
        expect(rejected.vertex.dxil_container.empty() && rejected.fragment.dxil_container.empty());
        if (!rejected.fragment.diagnostics.empty()) {
            auto &diag = rejected.fragment.diagnostics.front();
            expect(diag.stage == "input" && diag.message.find("root argument") != luisa::string::npos) << diag.message;
        }
        corrupt.roots.front().index = 1u;
        corrupt.colors.clear();
        auto missing = compile_dxil_raster(corrupt, {}, target);
        expect(!missing.succeeded() && missing.fragment.has_errors());
        expect(missing.fragment.format_diagnostics().find("color count") != luisa::string::npos);
        Callable helper = [](Float x) noexcept {
            pipeline_commit();
            return x;
        };
        RasterStageKernel unsupported_call = [&](Float4 p) noexcept { return make_float4(helper(p.x)); };
        RasterKernel<decltype(vs), decltype(unsupported_call)> nested{vs, unsupported_call};
        auto invalid_call = lc::raster::make_plan(mesh, nested.vert(), nested.pixel(), {});
        auto fail = compile_dxil_raster(invalid_call, {}, target);
        expect(!fail.succeeded() && fail.fragment.has_errors());
        expect(fail.fragment.format_diagnostics().find("PIPELINE_COMMIT") != luisa::string::npos)
            << fail.fragment.format_diagnostics();
        expect(fail.vertex.dxil_container.empty() && fail.fragment.dxil_container.empty());
        auto good = compile_dxil_raster(plan, {}, target);
        check_pair(good);
    };
    "native_dxil_stage_pair"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::UV2, PixelFormat::RG16UInt}});
        RasterStageKernel vertex = [](Var<AppData> a, Float scale, BufferUInt ids) noexcept {
            Var<GraphicsPayload> out;
            out.position = make_float4(a.position * scale, 1.f);
            out.uv = a.uv[2u];
            out.id = a.instance_id + raster_base_instance() + ids.read(a.vertex_id) + raster_object_id();
            return out;
        };
        RasterStageKernel fragment = [](Var<GraphicsPayload> a, Float threshold, ImageFloat image) noexcept {
            auto bary = raster_barycentrics();
            auto gradient = ddx(a.uv) + ddy(a.uv);
            $if (bary.x > threshold) { raster_discard(); };
            raster_set_z_depth_greater_equal(0.375f);
            return image.read(make_uint2(0u)) + make_float4(gradient, cast<float>(a.id + kernel_id()),
                                                            select(0.f, 1.f, raster_is_front_face()));
        };
        RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
        for (auto optimized : {false, true}) {
            ShaderOption option{.enable_driver_optimization = optimized};
            auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), option);
            expect(plan.mesh.matches(mesh));
            expect(plan.mesh.valid());
            auto result = compile_dxil_raster(plan, option, make_default_test_target());
            check_pair(result);
            if (!result.succeeded()) { continue; }
            expect(result.barycentrics);
            expect(result.depth == lc::raster::Depth::greater_equal);
            expect(result.vertex.argument_usages.size() == 4u);
            expect(result.vertex.properties.size() == 5u);
            auto text = disassemble_dxil_container(result.fragment.dxil_container);
            expect(text.find("dx.op.discard") != luisa::string::npos);
            auto branch = text.find("br i1");
            expect(branch != luisa::string::npos);
            for (auto op : {"DerivFineX(value)", "DerivFineY(value)"}) {
                auto derivative = text.find(op);
                expect(derivative != luisa::string::npos && derivative < branch);
            }
            expect(text.find("SV_Barycentrics") != luisa::string::npos);
            expect(text.find("SV_DepthGreaterEqual") != luisa::string::npos);
            auto second = compile_dxil_raster(plan, option, make_default_test_target());
            expect(std::ranges::equal(result.vertex.dxil_container, second.vertex.dxil_container));
            expect(std::ranges::equal(result.fragment.dxil_container, second.fragment.dxil_container));
            if (optimized) {
                std::array<bool, 16u> matches{};
                luisa::vector<std::thread> workers;
                workers.reserve(matches.size());
                for (auto i = 0u; i < matches.size(); ++i) {
                    workers.emplace_back([&, i] {
                        auto item = compile_dxil_raster(plan, option, make_default_test_target());
                        matches[i] = item.succeeded() &&
                                     std::ranges::equal(item.vertex.dxil_container, result.vertex.dxil_container) &&
                                     std::ranges::equal(item.fragment.dxil_container, result.fragment.dxil_container);
                    });
                }
                for (auto &t : workers) { t.join(); }
                for (auto match : matches) { expect(match) << "concurrent DXIL raster compilation"; }
            }
        }
    };
    "native_dxil_projected_uniform"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RG32F}});
        RasterStageKernel vertex = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel fragment = [](Float4 p, ArrayFloat<1024u> data) noexcept {
            return data[cast<uint>(p.x) & 1023u] + data[1023u];
        };
        RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
        for (auto optimized : {false, true}) {
            ShaderOption option{.enable_driver_optimization = optimized};
            auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), option);
            auto result = compile_dxil_raster(plan, option, make_default_test_target());
            check_pair(result);
            if (!result.succeeded()) { continue; }
            auto text = disassemble_dxil_container(result.fragment.dxil_container);
            auto calls = 0u;
            for (auto i = text.find("RawBufferLoad("); i != luisa::string::npos; i = text.find("RawBufferLoad(", i + 1u)) {
                ++calls;
            }
            expect(calls == 2u) << calls;
            check_uniform_alignment(result.fragment, false);
            expect(text.find("alloca [1024 x") == luisa::string::npos);
        }
    };
    "native_dxil_nested_uniform_alignment"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        RasterStageKernel vertex = [](Var<AppData> a, Float x, Float y, Var<UniformTable> t) noexcept {
            return make_float4(a.position, 1.f) * x + t.values[a.vertex_id & 255u] * y;
        };
        RasterStageKernel fragment = [](Float4 p, Float x, Float y, Var<UniformTable> t) noexcept {
            return t.bias * x + t.values[cast<uint>(p.x) & 255u] * y;
        };
        RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
        for (auto optimized : {false, true}) {
            ShaderOption option{.time_trace = true, .enable_driver_optimization = optimized};
            auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), option);
            auto result = compile_dxil_raster(plan, option, make_default_test_target());
            check_pair(result);
            if (!result.succeeded()) { continue; }
            for (auto stage : {&result.vertex, &result.fragment}) {
                expect(std::isfinite(stage->timings.analyze_ms) && stage->timings.analyze_ms >= 0.);
                expect(std::isfinite(stage->timings.normalize_ms) && stage->timings.normalize_ms >= 0.);
                check_uniform_alignment(*stage, true);
            }
        }
    };
    "dxil_raster_positional_vertex"_test = [] {
        luisa::test::check_raster_positional_input([](const lc::raster::Plan &plan) {
            auto pair = compile_dxil_raster(plan, {}, make_default_test_target());
            check_pair(pair);
            if (!pair.succeeded()) { return; }
            auto text = disassemble_dxil_container(pair.vertex.dxil_container);
            expect(text.find("dx.op.loadInput.i32") != luisa::string::npos);
            expect(text.find("uitofp") == luisa::string::npos);
        });
    };
    "native_dxil_depth_only"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RG32F}});
        RasterStageKernel vertex = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel fragment = [](Float4 p) noexcept { raster_set_z_depth_less_equal(p.z); };
        RasterKernel<decltype(vertex), decltype(fragment)> kernel{vertex, fragment};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto result = compile_dxil_raster(plan, {}, make_default_test_target());
        check_pair(result);
        expect(result.depth == lc::raster::Depth::less_equal);
        expect(plan.colors.empty());
        RasterStageKernel empty = [](Float4) noexcept {};
        RasterKernel<decltype(vertex), decltype(empty)> implicit{vertex, empty};
        auto no_color = lc::raster::make_plan(mesh, implicit.vert(), implicit.pixel(), {});
        auto depth = compile_dxil_raster(no_color, {}, make_default_test_target());
        check_pair(depth, true);
        expect(depth.depth == lc::raster::Depth::none && no_color.colors.empty());
    };
    "dxil_raster_bindless_terrain_alignment_cse_and_dominance"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{
            VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F},
            VertexAttribute{VertexAttributeType::Normal, PixelFormat::RGBA32UInt}});
        RasterStageKernel vs = [](Var<TerrainBindlessVertex> v, BindlessVar pages) noexcept {
            UInt slot = v.offsets.z;
            UInt base = v.offsets.x;
            auto buf = pages.buffer<uint4>(slot);
            auto a = buf.read(base);
            auto b = buf.read(base + 1u);
            auto c = buf.read(base + 2u);
            auto d = buf.read(base + 3u);
            UInt4 sum = (a ^ b) + (c ^ d);
            Var<TerrainBindlessVarying> out;
            out.position = make_float4(v.pos_uv.xy(), 0.5f, 1.f);
            out.slot = slot;
            out.hash = sum.x ^ sum.y ^ sum.z ^ sum.w;
            return out;
        };
        RasterStageKernel ps = [](Var<TerrainBindlessVarying> v, BindlessVar pages) noexcept {
            UInt slot = v.slot;
            UInt base = v.hash & 255u;
            UInt4 acc = make_uint4(0u);
            $if (v.position.x > 0.5f) {
                acc = pages.buffer<uint4>(slot).read(base);
            } $else {
                acc = pages.buffer<uint4>(slot).read(base + 1u);
            };
            auto tail = pages.buffer<uint4>(slot).read(base + 2u);
            UInt4 total = acc + tail;
            return make_float4(cast<float>(total.x), cast<float>(total.y),
                               cast<float>(total.z), cast<float>(total.w));
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto count_lines = [](luisa::string_view text, luisa::string_view needle,
                              luisa::string_view also = {}) noexcept -> size_t {
            size_t count = 0u;
            bool in_fn = false;
            size_t pos = 0u;
            while (pos < text.size()) {
                auto nl = text.find('\n', pos);
                auto end = nl == luisa::string_view::npos ? text.size() : nl;
                auto line = text.substr(pos, end - pos);
                if (!line.empty() && line.back() == '\r') { line.remove_suffix(1u); }
                pos = nl == luisa::string_view::npos ? text.size() : nl + 1u;
                if (line.starts_with("define ")) { in_fn = true; continue; }
                if (in_fn && line == "}") { in_fn = false; continue; }
                if (!in_fn) { continue; }
                if (line.find(needle) != luisa::string_view::npos &&
                    (also.empty() || line.find(also) != luisa::string_view::npos)) {
                    ++count;
                }
            }
            return count;
        };
        for (auto sm : {5u, 6u}) {
            for (auto optimize : {false, true}) {
                ShaderOption option{.enable_driver_optimization = optimize};
                auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), option);
                expect(plan.diagnostic.empty()) << plan.diagnostic;
                auto target = make_default_test_target(sm);
                target.enable_bindless = true;
                auto pair = compile_dxil_raster(plan, option, target);
                check_pair(pair);
                if (!pair.succeeded()) { continue; }
                auto vs_text = disassemble_dxil_container(pair.vertex.dxil_container);
                auto ps_text = disassemble_dxil_container(pair.fragment.dxil_container);
                expect(count_lines(vs_text, "@dx.op.rawBufferLoad", "i8 15, i32 16)") == 4u) << vs_text;
                expect(count_lines(vs_text, "@dx.op.rawBufferLoad", "i32 1)") == 0u) << vs_text;
                expect(count_lines(vs_text, "@dx.op.bufferLoad") == 1u) << vs_text;
                expect(count_lines(vs_text, "@dx.op.createHandle", "i1 true)") == 1u) << vs_text;
                expect(count_lines(ps_text, "@dx.op.rawBufferLoad", "i32 1)") == 0u) << ps_text;
            }
        }
    };
}
