#include "ut/ut.hpp"
#include <cstring>
#include <luisa/luisa-compute.h>
#include <luisa/backends/ext/raster_ext.hpp>
#include <luisa/dsl/raster/raster_kernel.h>

#include <luisa/xir/translators/ast2xir.h>
#include <shader_abi/raster_draw.h>
#include <xir/raster_stage.h>

using namespace boost::ut;
using namespace luisa;
using namespace luisa::compute;

struct PositionalVertex {
    float4 xyzw;
};
LUISA_STRUCT(PositionalVertex, xyzw) {};

struct NonFlatInteger {
    float4 position;
    uint tag;
    LUISA_RASTER_VARYING_INTERPOLATION(CENTER_PERSPECTIVE)
};
LUISA_STRUCT(NonFlatInteger, position, tag) {};

struct NineColors {
    float x0, x1, x2, x3, x4, x5, x6, x7, x8;
};
LUISA_STRUCT(NineColors, x0, x1, x2, x3, x4, x5, x6, x7, x8) {};

namespace {

luisa::string rejection(luisa::string_view test) {
    MeshFormat mesh;
    auto pos = VertexAttributeType::Position;
    auto format = PixelFormat::RGBA32F;
    if (test == "compressed") { format = PixelFormat::BC1UNorm; }
    if (test == "srgb") { format = PixelFormat::RGBA8SRGB; }
    if (test == "r11") { format = PixelFormat::R11G11B10F; }
    if (test != "empty" && test != "positional_absent") { mesh.emplace_vertex_stream(std::array{VertexAttribute{pos, format}}); }
    if (test == "positional_subset" || test == "positional_absent") { mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Color, format}}); }
    if (test == "empty_stream") { mesh.emplace_vertex_stream({}); }
    if (test == "duplicate") { mesh.emplace_vertex_stream(std::array{VertexAttribute{pos, format}}); }
    if (test == "five_streams") {
        for (auto attr : {VertexAttributeType::Normal, VertexAttributeType::Tangent,
                          VertexAttributeType::Color, VertexAttributeType::UV0}) {
            mesh.emplace_vertex_stream(std::array{VertexAttribute{attr, format}});
        }
    }
    ShaderOption option{.enable_cache = false};
    if (test == "native_include") { option.native_include = "unsupported"; }
    auto compile = [&](auto &v, auto &p) -> luisa::string {
        RasterKernel<std::decay_t<decltype(v)>, std::decay_t<decltype(p)>> kernel{v, p};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), option);
        if (!plan.diagnostic.empty()) { return plan.diagnostic; }
        for (auto role : {lc::raster::Stage::vertex, lc::raster::Stage::fragment}) {
            auto stage = role == lc::raster::Stage::vertex ? xir::RasterStage::VERTEX : xir::RasterStage::FRAGMENT;
            auto module = xir::ast_to_xir_translate(plan.function(role), {.raster_stage = stage});
            auto info = lc::raster::analyze_stage(plan, role, *module);
            if (!info.diagnostic.empty()) { return info.diagnostic; }
        }
        return {};
    };
    RasterStageKernel vertex = [test](Var<AppData> v) noexcept {
        Float w = 1.f;
        if (test == "vertex_front") { w = select(0.f, 1.f, raster_is_front_face()); }
        if (test == "vertex_bary") { w = raster_barycentrics().x; }
        if (test == "vertex_ddx") { w = ddx(v.position.x); }
        if (test == "vertex_discard") {
            $if (v.position.x < 0.f) { raster_discard(); };
        }
        return make_float4(v.position, w);
    };
    if (test == "positional" || test == "positional_subset" || test == "positional_absent" || test == "positional_wrong_type") {
        if (test == "positional_wrong_type") {
            mesh = MeshFormat{};
            mesh.emplace_vertex_stream(std::array{VertexAttribute{pos, PixelFormat::RGBA32UInt}});
        }
        RasterStageKernel v = [](Var<PositionalVertex> input) noexcept { return input.xyzw; };
        RasterStageKernel p = [](Float4 value) noexcept { return value; };
        return compile(v, p);
    }
    if (test == "no_output") {
        RasterStageKernel p = [](Float4) noexcept {};
        return compile(vertex, p);
    }
    if (test == "interpolation") {
        RasterStageKernel v = [](Var<AppData> input) noexcept {
            Var<NonFlatInteger> out;
            out.position = make_float4(input.position, 1.f);
            out.tag = input.vertex_id;
            return out;
        };
        RasterStageKernel p = [](Var<NonFlatInteger> v) noexcept { return cast<float>(v.tag); };
        return compile(v, p);
    }
    if (test == "too_many") {
        RasterStageKernel p = [](Float4 position) noexcept {
            Var<NineColors> value;
            value.x0 = position.x;
            return value;
        };
        return compile(vertex, p);
    }
    if (test == "root_limit") {
        RasterStageKernel p = [](Float4, ArrayUInt<16384u> table, UInt index) noexcept { return table[index]; };
        return compile(vertex, p);
    }
    if (test == "split_limit") {
        RasterStageKernel v = [](Var<AppData> input, Float w) noexcept {
            return make_float4(input.position, w);
        };
        RasterStageKernel p = [](Float4 pos, ArrayFloat<16384u> values) noexcept {
            return values[cast<uint>(pos.x)];
        };
        return compile(v, p);
    }
    if (test == "ray_query") {
        RasterStageKernel p = [](Float4 position, AccelVar scene) noexcept {
            auto ray = make_ray(position.xyz(), make_float3(0.f, 0.f, -1.f), 0.f, 10.f);
            auto query = scene.query(ray, {});
            UInt count = 0u;
            $while (query.proceed()) { count += 1u; };
            return count;
        };
        return compile(vertex, p);
    }
    RasterStageKernel fragment = [test](Float4 p) noexcept {
        if (test == "partial_depth") {
            $if (p.x < 4.f) { raster_set_z_depth(.4f); };
        }
        if (test == "partial_switch") {
            $switch (cast<uint>(p.x)) {
                $case (0u) { raster_set_z_depth(.1f); };
                $case (1u) { raster_discard(); };
            };
        }
        if (test == "zero_trip") {
            $for (i, cast<uint>(p.x)) { raster_set_z_depth(cast<float>(i)); };
        }
        if (test == "nested_depth") {
            $while (p.y > 1.f) { p.y -= 1.f; };
            $if (p.x < 2.f) {
                $if (p.y > .5f) { raster_discard(); };
                raster_set_z_depth(.2f);
            }
            $else { raster_set_z_depth(.4f); };
        }
        if (test == "mixed_depth") {
            $if (p.x < 4.f) { raster_set_z_depth(.4f); }
            $else { raster_set_z_depth_less_equal(.3f); };
        }
        if (test == "dispatch") { p.x = cast<float>(dispatch_x()); }
        if (test == "fragment_base") { p.y = cast<float>(raster_base_instance()); }
        return p;
    };
    return compile(vertex, fragment);
}

}// namespace

int main(int argc, char **argv) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    auto reject = [](const char *name, const char *reason) {
        boost::ut::test(name) = [=] {
            auto diagnostic = rejection(name);
            expect(diagnostic.find(reason) != luisa::string::npos) << name << diagnostic;
        };
    };
    "dead_switch_discard_prefers_inner_loop_exit"_test = [] {
        for (bool repeat : {false, true}) {
            xir::Module module;
            xir::XIRBuilder b;
            auto *f = module.create_raster_stage(nullptr, xir::RasterStage::FRAGMENT);
            auto *value = f->create_value_argument(Type::of<float>());
            auto *index = f->create_value_argument(Type::of<uint>());
            auto *cond = f->create_value_argument(Type::of<bool>());
            b.set_insertion_point(f->create_body_block());
            auto *loop = b.simple_loop();
            auto *done = loop->create_merge_block();
            auto *body = loop->create_body_block();
            b.set_insertion_point(body);
            auto *outer = b.if_(cond);
            auto *join = outer->create_merge_block();
            outer->set_false_target(join);
            b.set_insertion_point(outer->create_true_block());
            auto *inner = b.switch_(index);
            inner->create_merge_block();
            auto *kill = inner->create_case_block(0u);
            b.set_insertion_point(kill);
            b.raster_discard();
            b.set_insertion_point(inner->create_default_block());
            auto *exit = f->create_basic_block();
            b.br(exit);
            b.set_insertion_point(exit);
            if (repeat) { b.continue_(body); } else { b.break_(done); }
            b.set_insertion_point(join);
            b.break_(done);
            b.set_insertion_point(done);
            b.call(Type::of<float>(), xir::ThreadGroupOp::RASTER_QUAD_DDX, {value});
            b.return_void();
            auto quads = lc::raster::prepare_fragment_quads(module);
            expect(quads.protect && quads.discard && !quads.invalid_discard);
            auto *term = kill->terminator();
            if (repeat) {
                expect(term->isa<xir::ContinueInst>() && static_cast<xir::ContinueInst *>(term)->target_block() == body);
            } else {
                expect(term->isa<xir::BreakInst>() && static_cast<xir::BreakInst *>(term)->target_block() == done);
            }
        }
    };
    "discard_rejoins_enclosing_loop"_test = [] {
        for (auto mode : {0u, 1u, 2u}) {
            RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
            RasterStageKernel ps = [mode](Float4 p) noexcept {
                if (mode == 0u) {
                    $for (i, cast<uint>(p.x)) { raster_discard(); };
                } else {
                    $while (p.x < 4.f) {
                        if (mode == 1u) {
                            raster_discard();
                        } else {
                            $if (p.y < 4.f) { raster_discard(); }
                            $else { $return(p); };
                        }
                    };
                }
                return make_float4(ddx(p.x));
            };
            RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
            auto module = xir::ast_to_xir_translate(kernel.pixel(), {.raster_stage = xir::RasterStage::FRAGMENT});
            xir::BasicBlock *kill = nullptr;
            xir::BasicBlock *merge = nullptr;
            for (auto f : module->function_list()) {
                f->definition()->traverse_instructions([&](xir::Instruction *inst) noexcept {
                    if (inst->isa<xir::RasterDiscardInst>()) { kill = inst->parent_block(); }
                    if (inst->isa<xir::LoopInst>() || inst->isa<xir::SimpleLoopInst>()) {
                        merge = inst->control_flow_merge()->merge_block();
                    }
                });
            }
            auto quads = lc::raster::prepare_fragment_quads(*module);
            expect(quads.protect && quads.discard && !quads.invalid_discard) << mode;
            expect(kill && merge && kill->terminator()->isa<xir::BreakInst>() &&
                   static_cast<xir::BreakInst *>(kill->terminator())->target_block() == merge) << mode;
        }
    };
    "nonvoid_discard_without_quad_continuation"_test = [] {
        xir::Module module;
        xir::XIRBuilder b;
        auto *type = Type::of<float>();
        auto *callee = module.create_callable(type);
        b.set_insertion_point(callee->create_body_block());
        b.raster_discard();
        auto *f = module.create_raster_stage(nullptr, xir::RasterStage::FRAGMENT);
        b.set_insertion_point(f->create_body_block());
        auto *value = b.call(type, callee, {});
        b.call(type, xir::ThreadGroupOp::RASTER_QUAD_DDX, {value});
        b.return_void();
        expect(lc::raster::prepare_fragment_quads(module).invalid_discard);
    };
    "raster_packed_uint_color"_test = [] {
        expect(lc::raster::format_element(PixelFormat::R10G10B10A2UInt) == Type::of<uint32_t>());
        expect(lc::raster::format_element(PixelFormat::R10G10B10A2UNorm) == Type::of<float>());
    };
    "raster_blend_pipeline_key"_test = [] {
        RasterState state{};
        state.blend_state = {true, BlendOp::Max, BlendWeight::One, BlendWeight::Zero};
        expect(lc::raster::pipeline_state(state, 2u).blend_state.op == BlendOp::Max);
        expect(!lc::raster::pipeline_state(state, 0u).blend_state.enable_blend);
    };
    "positional_vertex_input"_test = [] {
        auto error = rejection("positional");
        expect(error.empty()) << error;
    };
    "positional_uint_semantics"_test = [] {
        lc::raster::MeshLayout mesh{};
        mesh.stream_count = mesh.attribute_count = 1u;
        mesh.attributes[0] = {VertexAttributeType::Position, static_cast<uint8_t>(PixelFormat::RGBA32F)};
        mesh.strides[0] = 16u;
        auto f = Type::of<float4>();
        auto u = Type::of<uint>();
        auto compact = Type::structure(16u, {f, u});
        auto pair = Type::structure(16u, {f, u, u});
        lc::raster::VertexInputs inputs;
        expect(inputs.map(mesh, compact).empty());
        expect(inputs.instance_id == 1u && inputs.vertex_id == UINT32_MAX);
        expect(inputs.map(mesh, pair).empty());
        expect(inputs.instance_id == 1u && inputs.vertex_id == 2u);
        expect(!inputs.map(mesh, Type::structure(16u, {f, u, u, u})).empty());
        mesh.attribute_count = 2u;
        mesh.attributes[1] = {VertexAttributeType::Normal, static_cast<uint8_t>(PixelFormat::R32UInt), 0u, 16u};
        mesh.strides[0] = 20u;
        expect(inputs.map(mesh, compact).empty());
        expect(inputs.fields[1] == 1u && inputs.instance_id == UINT32_MAX);
        expect(inputs.map(mesh, pair).empty());
        expect(inputs.fields[1] == 1u && inputs.instance_id == 2u);
        mesh.attributes[1].storage = static_cast<uint8_t>(PixelFormat::R32F);
        expect(!inputs.map(mesh, compact).empty());
    };
    reject("positional_wrong_type", "does not match the format's numeric type");
    "positional_mesh_superset"_test = [] { expect(rejection("positional_subset").empty()); };
    reject("positional_absent", "semantic is absent from MeshFormat");
    reject("empty", "Raster meshes require 1 to 4 vertex streams");
    reject("empty_stream", "Raster vertex streams cannot be empty");
    reject("five_streams", "Raster meshes require 1 to 4 vertex streams");
    reject("duplicate", "Invalid or duplicated raster vertex attribute semantic");
    reject("compressed", "Unsupported raster vertex format");
    reject("srgb", "Unsupported raster vertex format");
    reject("r11", "Unsupported raster vertex format");
    reject("interpolation", "Integer raster varyings require flat interpolation");
    "interpolated_depth_only"_test = [] { expect(rejection("no_output").empty()); };
    reject("too_many", "Raster output requires 1 to 8 color targets");
    reject("partial_depth", "Every non-discard fragment return must write depth");
    reject("partial_switch", "Every non-discard fragment return must write depth");
    reject("zero_trip", "Every non-discard fragment return must write depth");
    "nested_depth"_test = [] {
        auto diagnostic = rejection("nested_depth");
        expect(diagnostic.empty()) << diagnostic;
    };
    reject("mixed_depth", "Raster fragment depth qualifiers must match");
    reject("vertex_bary", "Raster barycentrics are fragment-only");
    reject("vertex_front", "Raster front facing is fragment-only");
    reject("vertex_ddx", "Invalid thread-group operation in raster stage");
    reject("vertex_discard", "Raster discard is fragment-only");
    reject("fragment_base", "Raster base instance is vertex-only");
    reject("dispatch", "Invalid raster special register");
    reject("ray_query", "Stateful ray queries are invalid in raster stages");
    reject("root_limit", "Raster root arguments exceed 64 KiB");
    reject("split_limit", "Raster root arguments exceed 64 KiB");
    reject("native_include", "Native XIR raster stages do not support native_include");
    "raster_rejects_invalid_captures"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        for (auto handle : {0ull, invalid_resource_handle}) {
            auto buffer = BufferView<float4>{nullptr, handle, 16u, 0u, 4u, 4u};
            auto image = ImageView<float>{nullptr, handle, PixelStorage::FLOAT4, 0u, make_uint2(4u)};
            RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
            RasterStageKernel ps = [](Float4 p) noexcept { return p; };
            RasterStageKernel bad_vs = [&](Var<AppData> a) noexcept { return buffer->read(0u); };
            RasterStageKernel bad_ps = [&](Float4 p) noexcept { return image->read(make_uint2(0u)); };
            auto check = [&](auto &v, auto &p, lc::raster::Stage stage) {
                RasterKernel<std::decay_t<decltype(v)>, std::decay_t<decltype(p)>> kernel{v, p};
                auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
                expect(plan.diagnostic_stage == stage && plan.diagnostic.starts_with("Invalid raster capture handle")) << plan.diagnostic;
                expect(plan.bindings.empty());
            };
            check(bad_vs, ps, lc::raster::Stage::vertex);
            check(vs, bad_ps, lc::raster::Stage::fragment);
        }
    };
    "raster_aot_rejects_implicit_bindings"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        auto capture = BufferView<float4>{nullptr, 1u, 16u, 0u, 4u, 4u};
        RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel ps = [&](Float4 p) noexcept { return p + capture->read(0u); };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto jit = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        expect(jit.diagnostic.empty() && jit.bindings.size() == 1u) << jit.diagnostic;
        ShaderOption aot{};
        aot.compile_only = true;
        aot.name = "captured.bin";
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), aot);
        expect(plan.diagnostic_stage == lc::raster::Stage::fragment);
        expect(plan.diagnostic == "Raster AOT cannot contain implicit bindings.") << plan.diagnostic;
        expect(jit.validate(aot).message == plan.diagnostic);
    };
    "raster_packed_attribute_alignment"_test = [] {
        RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel ps = [](Float4 p) noexcept { return p; };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        for (auto format : {PixelFormat::R8UInt, PixelFormat::R16UInt, PixelFormat::RGBA8UInt, PixelFormat::R10G10B10A2UInt}) {
            MeshFormat mesh;
            mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Color, format},
                                                  VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
            auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
            if (format == PixelFormat::R8UInt || format == PixelFormat::R16UInt) {
                expect(plan.diagnostic.find("Misaligned") != luisa::string::npos) << plan.diagnostic;
                continue;
            }
            expect(plan.diagnostic.empty()) << plan.diagnostic;
            expect(plan.mesh.valid() && plan.mesh.matches(mesh));
            expect(plan.mesh.attributes[0].channels() == 4u && plan.mesh.attributes[0].element() == Type::of<uint32_t>());
            expect(plan.mesh.attributes[1].offset == 4u && plan.mesh.strides[0] == 20u);
            plan.mesh.attributes[0].storage = static_cast<uint8_t>(PixelFormat::R8UInt);
            plan.mesh.attributes[1].offset = 1u;
            plan.mesh.strides[0] = 17u;
            expect(!plan.mesh.valid());
        }
    };
    "raster_deferred_vertex_contract"_test = [] {
        using lc::raster::MeshLayout;
        auto type = Type::structure(16u, {Type::of<uint>(), Type::of<float3>(), Type::of<int2>()},
                                    std::array{Attribute{"vertex_id", ""}, Attribute{"position", ""}, Attribute{"uv3", ""}});
        lc::raster::VertexInputs mapping;
        expect(mapping.map(MeshLayout{.stream_count = MeshLayout::kDeferredStreams}, type).empty());
        expect(mapping.vertex_id == 0u && mapping.instance_id == UINT32_MAX);
        auto signature = mapping.deferred_layout(type);
        expect(signature.valid() && signature.deferred());
        expect(signature.attribute_count == 2u);
        auto accepts = [&](PixelFormat uv, bool with_position) {
            MeshFormat format;
            format.emplace_vertex_stream(std::array{
                VertexAttribute{VertexAttributeType::UV3, uv},
                VertexAttribute{VertexAttributeType::Color, PixelFormat::RGBA8UNorm}});
            if (with_position) {
                format.emplace_vertex_stream(std::array{
                    VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
            }
            MeshLayout layout;
            expect(lc::raster::make_mesh_layout(format, layout).empty());
            return signature.accepts(layout);
        };
        expect(accepts(PixelFormat::RG16SInt, true));
        expect(!accepts(PixelFormat::RG16SInt, false));
        expect(!accepts(PixelFormat::RG16UInt, true));
    };
    "raster_attachment_and_mesh_boundaries"_test = [] {
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, ArrayFloat<16384u> values) noexcept { return values[cast<uint>(p.x)]; };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        expect(plan.diagnostic.empty() && plan.validate({}).message.empty()) << plan.diagnostic;
        lc::raster::Interface layout{plan.mesh, 1u, lc::raster::Depth::none};
        expect(layout.valid());
        if (!layout.valid()) { return; }
        auto view = VertexBufferView{BufferView<float4>{nullptr, 1u, 16u, 16u, 4u, 5u}};
        luisa::vector<RasterMesh> scene;
        scene.emplace_back(std::array{view}, 3u, 1u, 0u, 1);
        scene.emplace_back(std::array{view}, BufferView<uint>{nullptr, 2u, 4u, 4u, 3u, 4u}, 1u, 0u);
        auto direct = lc::raster::draw_range(scene[0]);
        auto wide = lc::raster::draw_range(scene[1]);
        expect(!direct.indexed() && direct.count == 3u);
        expect(wide.indexed() && wide.offset == 4u && wide.size_bytes() == 12u);
        auto visits = 0u;
        for (auto &item : scene) {
            lc::raster::validate_mesh(plan.mesh, item, [&](uint64_t handle) {
                ++visits;
                return handle == 1u ? 80u : (handle == 2u ? 16u : 8u);
            });
        }
        expect(visits == 3u);
        RasterState state{};
        state.depth_state.enable_depth = true;
        state.stencil_state.enable_stencil = true;
        DrawRasterSceneCommand draw{0u, {}, 0u, {}, 1u, {}, std::move(scene), {1u, 1u, 7u, 7u}, state, &mesh};
        lc::raster::Attachments attachments{.depth = DepthFormat::D24S8};
        attachments.add(8u, 8u);
        attachments.add(8u, 8u);
        attachments.validate(layout, draw);
        expect(lc::raster::has_primitives(draw));
    };
    "raster_control_flow_hint_callops_accepted"_test = [] {
        using luisa::compute::detail::FunctionBuilder;
        MeshFormat mesh;
        mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
        RasterStageKernel vs = [](Var<AppData> a) noexcept {
            auto b = FunctionBuilder::current();
            b->call(CallOp::FLATTEN, {});
            b->call(CallOp::BRANCH, {});
            return make_float4(a.position, 1.f);
        };
        RasterStageKernel ps = [](Float4 p) noexcept {
            auto b = FunctionBuilder::current();
            b->call(CallOp::FORCE_CASE, {});
            return p;
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        expect(plan.diagnostic.empty() && plan.validate({}).message.empty()) << plan.diagnostic;
    };
}
