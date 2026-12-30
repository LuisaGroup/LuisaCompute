#include "ut/ut.hpp"
#include <luisa/luisa-compute.h>
#include <luisa/dsl/raster/raster_kernel.h>
#include <spirv_codegen/raster.h>
#include "raster_codegen_cases.h"
#include <spirv_codegen/utils.h>
#include <spirv_codegen/optimizer.h>
#include <array>
#include <cstring>
#include <thread>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace lc::spirv;

struct VulkanVaryings {
    float4 position;
    float2 uv;
    uint instance;
    LUISA_RASTER_VARYING_INTERPOLATION(CENTER_NO_PERSPECTIVE, FLAT)
};
LUISA_STRUCT(VulkanVaryings, position, uv, instance) {};

struct SpirvTerrainVertex {
    float4 pos_uv;
    uint4 offsets;
};
LUISA_STRUCT(SpirvTerrainVertex, pos_uv, offsets) {};

struct SpirvTerrainVarying {
    float4 position;
    uint slot;
    uint hash;
    LUISA_RASTER_VARYING_INTERPOLATION(FLAT, FLAT)
};
LUISA_STRUCT(SpirvTerrainVarying, position, slot, hash) {};

namespace {

struct Program {
    const std::vector<uint32_t> &words;
    [[nodiscard]] size_t count(spv::Op op, size_t index = 0u, uint32_t literal = 0u) const noexcept {
        size_t count{};
        for (size_t i = 5u; i < words.size();) {
            auto length = words[i] >> 16u;
            LUISA_ASSERT(length && length <= words.size() - i, "Invalid SPIR-V instruction length.");
            if ((words[i] & 65535u) == static_cast<uint32_t>(op) &&
                (!index || (index < length && words[i + index] == literal))) { ++count; }
            i += length;
        }
        return count;
    }
    [[nodiscard]] size_t first(spv::Op op) const noexcept {
        for (size_t i = 5u; i < words.size(); i += words[i] >> 16u) {
            if (static_cast<spv::Op>(words[i] & 65535u) == op) { return i; }
        }
        return words.size();
    }
    bool check(spv::ExecutionModel model) const {
        auto checked = validate_spirv(words.data(), words.size());
        expect(checked.valid) << checked.diagnostics;
        if (!checked.valid) { return false; }
        expect(count(spv::Op::OpEntryPoint) == 1u);
        expect(count(spv::Op::OpEntryPoint, 1u, static_cast<uint32_t>(model)) == 1u);
        expect(count(spv::Op::OpExecutionMode, 2u, static_cast<uint32_t>(spv::ExecutionMode::LocalSize)) == 0u);
        expect(count(spv::Op::OpDecorate, 3u, static_cast<uint32_t>(spv::BuiltIn::GlobalInvocationId)) == 0u);
        return true;
    }
};

bool check_pair(const SpirvRasterResult &pair) {
    for (auto &d : pair.diagnostics()) { expect(false) << d.message; }
    expect(pair.succeeded());
    if (!pair.succeeded()) { return false; }
    expect(pair.vertex().push_constant_size == 16u && pair.fragment().push_constant_size == 16u);
    auto vertex = Program{pair.vertex().spv_bin}.check(spv::ExecutionModel::Vertex);
    auto fragment = Program{pair.fragment().spv_bin}.check(spv::ExecutionModel::Fragment);
    return vertex && fragment;
}

}// namespace

int main(int argc, char **argv) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    MeshFormat mesh;
    mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F}});
    mesh.emplace_vertex_stream(std::array{VertexAttribute{VertexAttributeType::UV2, PixelFormat::RG16UInt}});
    "spirv_read_only_vertex_storage"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v, BufferFloat b) noexcept { return make_float4(v.position, b.read(v.vertex_id)); };
        RasterStageKernel ps = [](Float4 p, BufferFloat b) noexcept {
            b.write(cast<uint>(p.x), p.y);
            return p;
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, {.fragment_stores_and_atomics = true});
            if (!check_pair(pair)) return;
            expect(pair.required_raster_features() == raster_feature::kFragmentStoresAndAtomics);
            // Set zero contains the shared draw argument SSBO and the PS output.
            expect(pair.fragment_storage_resources() == 2u) << pair.fragment_storage_resources();
            auto vertex = Program{pair.vertex().spv_bin};
            expect(vertex.count(spv::Op::OpDecorate, 2u, static_cast<uint32_t>(spv::Decoration::NonWritable)) >= 1u);
        });
    };
    "spirv_raster_readonly_accel"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, AccelVar accel) noexcept {
            return p + cast<float>(accel.size());
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto target = SpirvTargetFeatures::from_enabled_mask(target_feature::known_mask, 0u);
            check_pair(SpirvCodegenEntry::compile_raster(plan, {}, target));
        });
    };
    "spirv_raster_aliasing_buffer_writes"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, BufferUInt src, BindlessVar heap) noexcept {
            auto i = cast<uint>(p.x);
            heap.buffer<uint>(0u).write(i, src.read(i));
            return p;
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto target = SpirvTargetFeatures::from_enabled_mask(target_feature::known_mask, raster_feature::kFragmentStoresAndAtomics);
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, target);
            if (!check_pair(pair)) { return; }
            auto &words = pair.fragment().spv_bin;
            luisa::unordered_set<uint32_t> aliases, immutable;
            for (size_t i = 5u; i < words.size(); i += words[i] >> 16u) {
                if (static_cast<spv::Op>(words[i] & 65535u) != spv::Op::OpDecorate) { continue; }
                auto decoration = static_cast<spv::Decoration>(words[i + 2u]);
                if (decoration == spv::Decoration::Aliased) { aliases.emplace(words[i + 1u]); }
                if (decoration == spv::Decoration::NonWritable) { immutable.emplace(words[i + 1u]); }
            }
            expect(aliases.size() >= 2u);
            for (auto id : aliases) { expect(!immutable.contains(id)); }
        });
    };
    "spirv_raster_primitive_bindless"_test = [] {
        luisa::test::check_primitive_bindless([](const lc::raster::Plan &plan) {
            constexpr SpirvTargetFeatures target{.descriptor_indexing = true,
                                                 .runtime_descriptor_array = true,
                                                 .descriptor_binding_partially_bound = true,
                                                 .storage_buffer_array_non_uniform_indexing = true,
                                                 .descriptor_binding_storage_buffer_update_after_bind = true,
                                                 .storage_buffer_array_dynamic_indexing = true,
                                                 .geometry_shader = true};
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, target);
            if (!check_pair(pair)) { return; }
            Program pixel{pair.fragment().spv_bin};
            expect(pixel.count(spv::Op::OpDecorate, 2u, static_cast<uint32_t>(spv::Decoration::NonUniform)) > 0u);
        });
    };
    "spirv_nonuniform_implicit_sample_uses_grad"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, BindlessVar heap) noexcept {
            return heap.tex2d(cast<uint>(p.x) & 1u).sample(p.xy());
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto target = SpirvTargetFeatures::from_enabled_mask(target_feature::known_mask, raster_feature::kKnownMask);
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, target);
            if (!check_pair(pair)) { return; }
            Program pixel{pair.fragment().spv_bin};
            expect(pixel.count(spv::Op::OpImageSampleImplicitLod) == 0u);
            expect(pixel.count(spv::Op::OpImageSampleExplicitLod) == 1u);
            expect(pixel.count(spv::Op::OpDPdx) && pixel.count(spv::Op::OpDPdy));
        });
    };
    "spirv_conditional_discard_call_rejoins_quad"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        Callable kill = []() noexcept { raster_discard(); };
        Callable choose = [&](UInt i) noexcept {
            $switch (i) {
                $case (1u) { kill(); };
                $default {};
            };
        };
        RasterStageKernel ps = [&](Float4 p) noexcept {
            $if (p.y > 1.f) { choose(cast<uint>(p.x) & 1u); };
            return make_float4(ddx(p.x), ddy(p.y), p.zw());
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, {.shader_demote_to_helper_invocation = true});
            if (!check_pair(pair)) { return; }
            Program pixel{pair.fragment().spv_bin};
            expect(pixel.count(spv::Op::OpDemoteToHelperInvocation) != 0u);
            expect(pixel.count(spv::Op::OpDPdxFine) && pixel.count(spv::Op::OpDPdyFine));
            expect(pixel.count(spv::Op::OpKill) == 0u);
        });
    };
    "spirv_loop_discard_rejoins_break"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p) noexcept {
            $loop {
                $if (p.y > 1.f) { raster_discard(); } $else { $break; };
            };
            return make_float4(ddx(p.x));
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, {.shader_demote_to_helper_invocation = true});
            if (!check_pair(pair)) { return; }
            Program pixel{pair.fragment().spv_bin};
            expect(pixel.count(spv::Op::OpDemoteToHelperInvocation) && pixel.count(spv::Op::OpDPdxFine));
        });
    };
    "spirv_nested_loop_discard_rejoins_break"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p) noexcept {
            $loop {
                $if (p.x > 0.f) {
                    $if (p.y > 1.f) { raster_discard(); } $else {
                        $if (p.z > 1.f) { p.x += p.z; };
                        $break;
                    };
                };
                $break;
            };
            return make_float4(ddx(p.x));
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, {.shader_demote_to_helper_invocation = true});
            if (!check_pair(pair)) { return; }
            Program pixel{pair.fragment().spv_bin};
            expect(pixel.count(spv::Op::OpDemoteToHelperInvocation) && pixel.count(spv::Op::OpDPdxFine));
        });
    };
    "spirv_raster_control_flow_and_exact_xir"_test = [] {
        luisa::test::check_raster_control_flow([](const lc::raster::Plan &plan) {
            auto vs = luisa::compute::spirv::luisa_spirv_backend_translate_ast_to_xir(
                plan.vertex, {}, false, nullptr, lc::cost::TargetArchProfile::GenericGPU, nullptr, xir::RasterStage::VERTEX);
            auto ps = luisa::compute::spirv::luisa_spirv_backend_translate_ast_to_xir(
                plan.fragment, {}, false, nullptr, lc::cost::TargetArchProfile::GenericGPU, nullptr, xir::RasterStage::FRAGMENT);
            expect(vs && ps);
            if (!vs || !ps) { return; }
            auto info = lc::raster::analyze_stage(plan, lc::raster::Stage::fragment, *ps);
            expect(info.protect_quad_operations) << info.diagnostic;
            lc::raster::StageModules exact{*vs, *ps};
            for (auto direct : {false, true}) {
                auto result = SpirvCodegenEntry::compile_raster(plan, {}, {.shader_demote_to_helper_invocation = true}, direct ? &exact : nullptr);
                if (!check_pair(result)) { continue; }
                Program pixel{result.fragment().spv_bin};
                expect(result.depth() == lc::raster::Depth::any);
                expect(pixel.count(spv::Op::OpDPdxFine) == 1u);
                expect(pixel.count(spv::Op::OpSwitch) != 0u);
                expect(pixel.first(spv::Op::OpDPdxFine) < pixel.first(spv::Op::OpSwitch));
                expect(pixel.first(spv::Op::OpDPdxFine) < pixel.first(spv::Op::OpSelectionMerge));
                expect(pixel.count(spv::Op::OpDemoteToHelperInvocation) != 0u);
            }
            lc::raster::StageModules swapped{*ps, *vs};
            expect(!SpirvCodegenEntry::compile_raster(plan, {}, {}, &swapped).succeeded());
        });
    };
    "spirv_raster_helper_loops"_test = [] {
        luisa::test::check_raster_helper_loops([](const lc::raster::Plan &plan, bool discard) {
            using namespace raster_feature;
            for (bool demote : {false, true}) {
                auto mask = kFragmentStoresAndAtomics | (demote ? kShaderDemoteToHelperInvocation : 0u);
                auto target = SpirvTargetFeatures::from_enabled_mask(target_feature::shader_int8 | target_feature::storage_buffer_8bit_access, mask);
                auto pair = SpirvCodegenEntry::compile_raster(plan, {}, target);
                if (discard && !demote) { expect(!pair.succeeded()); continue; }
                if (!check_pair(pair)) { continue; }
                Program pixel{pair.fragment().spv_bin};
                expect(pixel.count(spv::Op::OpAtomicCompareExchange) >= 2u);
                expect((pixel.count(spv::Op::OpIsHelperInvocationEXT) != 0u) == (discard && demote));
                expect((pixel.count(spv::Op::OpDecorate, 3u, static_cast<uint32_t>(spv::BuiltIn::HelperInvocation)) != 0u) ==
                       !(discard && demote));
            }
        });
    };
    "spirv_raster_discard_feature_and_continuation"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, BufferUInt output) noexcept {
            $if ((cast<uint>(p.x) & 1u) == 0u) { raster_discard(); };
            auto dx = ddx(p.x);
            output.write(cast<uint>(p.x), 1u);
            raster_set_z_depth(.25f);
            return make_float4(dx);
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            using namespace raster_feature;
            for (auto demote : {false, true}) {
                auto mask = kFragmentStoresAndAtomics | (demote ? kShaderDemoteToHelperInvocation : 0u);
                auto target = SpirvTargetFeatures::from_enabled_mask(0u, mask);
                expect(target.enabled_raster_mask() == mask);
                auto pair = SpirvCodegenEntry::compile_raster(plan, {}, target);
                if (!demote) {
                    expect(!pair.succeeded() && !pair.diagnostics().empty());
                    if (!pair.diagnostics().empty()) { expect(pair.diagnostics().front().message.find("shaderDemoteToHelperInvocation") != luisa::string::npos); }
                    continue;
                }
                if (!check_pair(pair)) { continue; }
                expect(pair.required_raster_features() == mask);
                Program pixel{pair.fragment().spv_bin};
                expect(pixel.count(spv::Op::OpKill) == (demote ? 0u : 1u));
                expect(pixel.count(spv::Op::OpDemoteToHelperInvocation) == (demote ? 1u : 0u));
                expect(pixel.count(spv::Op::OpCapability, 1u, static_cast<uint32_t>(
                           spv::Capability::DemoteToHelperInvocation)) == (demote ? 1u : 0u));
                expect(pixel.count(spv::Op::OpDPdxFine) == 1u);
                auto &words = pixel.words;
                bool extension = false;
                uint32_t merge = 0u;
                uint32_t block = 0u;
                for (auto i = 5u; i < words.size(); i += words[i] >> 16u) {
                    auto op = static_cast<spv::Op>(words[i] & 65535u);
                    if (op == spv::Op::OpExtension) {
                        extension |= std::strcmp(reinterpret_cast<const char *>(&words[i + 1u]),
                                                 "SPV_EXT_demote_to_helper_invocation") == 0;
                    }
                    if (op == spv::Op::OpSelectionMerge) { merge = words[i + 1u]; }
                    if (op == spv::Op::OpLabel) { block = words[i + 1u]; }
                    // At O0 a merge may be an unconditional trampoline.
                    if (op == spv::Op::OpBranch && block == merge) { merge = words[i + 1u]; }
                    if (op == spv::Op::OpDPdxFine && demote) { expect(merge != 0u && block == merge); }
                }
                expect(extension == demote);
                if (demote) { expect(pixel.count(spv::Op::OpIsHelperInvocationEXT) != 0u); }
            }
        });
    };
    "spirv_raster_interpolation_decorations_by_location"_test = [] {
        luisa::test::check_raster_interpolation([](const lc::raster::Plan &plan) {
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, {.sample_rate_shading = true});
            if (!check_pair(pair)) { return; }
            Program pixel{pair.fragment().spv_bin};
            auto &words = pixel.words;
            luisa::vector<uint32_t> flags(words[3u]);
            std::array<uint32_t, 7u> inputs{};
            luisa::vector<uint32_t> locations(words[3u], ~0u);
            for (auto i = 5u; i < words.size(); i += words[i] >> 16u) {
                auto op = static_cast<spv::Op>(words[i] & 65535u);
                if (op == spv::Op::OpDecorate) {
                    auto id = words[i + 1u];
                    switch (static_cast<spv::Decoration>(words[i + 2u])) {
                        case spv::Decoration::Location: locations[id] = words[i + 3u]; break;
                        case spv::Decoration::NoPerspective: flags[id] |= 1u; break;
                        case spv::Decoration::Centroid: flags[id] |= 2u; break;
                        case spv::Decoration::Sample: flags[id] |= 4u; break;
                        case spv::Decoration::Flat: flags[id] |= 8u; break;
                        default: break;
                    }
                } else if (op == spv::Op::OpVariable && words[i + 3u] == static_cast<uint32_t>(spv::StorageClass::Input)) {
                    auto id = words[i + 2u];
                    if (locations[id] < inputs.size()) { inputs[locations[id]] = id; }
                }
            }
            constexpr std::array expected{0u, 1u, 2u, 3u, 4u, 5u, 8u};
            for (auto i = 0u; i < inputs.size(); ++i) {
                expect(inputs[i] != 0u && flags[inputs[i]] == expected[i]) << i;
            }
        });
    };
    "spirv_raster_implicit_lod_convergence"_test = [&] {
        Callable adjust = [](Float x) noexcept {
            $if ((cast<uint>(x) & 1u) == 0u) { $return(x); };
            return x + .125f;
        };
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [&](Float4 p, BindlessVar heap) noexcept {
            auto uv = make_float2(adjust(p.x), p.y) * .0625f;
            return heap.tex2d(0u).sample(uv);
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto module = luisa::compute::spirv::luisa_spirv_backend_translate_ast_to_xir(
            kernel.pixel(), {}, true, nullptr, lc::cost::TargetArchProfile::GenericGPU, nullptr, xir::RasterStage::FRAGMENT);
        expect(module != nullptr);
        if (!module) { return; }
        auto calls = 0u;
        auto samples = 0u;
        for (auto f : module->function_list()) {
            if (!f->isa<xir::RasterStageFunction>()) { continue; }
            f->definition()->traverse_instructions([&](const xir::Instruction *inst) noexcept {
                if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::CALL) { ++calls; }
                if (inst->isa<xir::ResourceQueryInst>() &&
                    static_cast<const xir::ResourceQueryInst *>(inst)->op() == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE) {
                    ++samples;
                }
            });
        }
        expect(calls == 1u && samples == 1u) << "implicit derivatives require a reconverged continuation";
    };
    "spirv_raster_quad_placement_before_divergent_exit"_test = [] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p, BindlessVar heap) noexcept {
            auto slope = make_float2(ddx(p.x), ddy(p.y));
            auto color = heap.tex2d(0u).sample(p.xy() * .0625f);
            $if ((cast<uint>(p.x) & 1u) != 0u) { raster_discard(); };
            return color + make_float4(slope, 0.f, 0.f);
        };
        luisa::test::check_raster_plan(vs, ps, [](const lc::raster::Plan &plan) {
            auto target = SpirvTargetFeatures::from_enabled_mask(
                target_feature::known_mask, raster_feature::kShaderDemoteToHelperInvocation);
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, target);
            if (!check_pair(pair)) { return; }
            Program pixel{pair.fragment().spv_bin};
            auto split = pixel.first(spv::Op::OpSelectionMerge);
            expect(split < pixel.words.size());
            for (auto op : {spv::Op::OpDPdxFine, spv::Op::OpDPdyFine, spv::Op::OpImageSampleImplicitLod}) {
                expect(pixel.count(op) == 1u && pixel.first(op) < split) << static_cast<uint32_t>(op);
            }
        });
    };
    "spirv_raster_diagnostics"_test = [&] {
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel ps = [](Float4 p) noexcept { return p; };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto invalid = lc::raster::make_plan(MeshFormat{}, kernel.vert(), kernel.pixel(), {});
        auto reject = [](const SpirvRasterResult &pair, lc::raster::Stage stage, luisa::string_view reason) {
            expect(!pair.succeeded() && !pair.diagnostics().empty());
            expect(pair.vertex().spv_bin.empty() && pair.fragment().spv_bin.empty());
            if (!pair.diagnostics().empty()) {
                auto &diag = pair.diagnostics().front();
                expect(diag.stage == stage && !diag.phase.empty()) << diag.phase;
                expect(diag.message.find(reason) != luisa::string::npos) << diag.message;
            }
        };
        using Stage = lc::raster::Stage;
        reject(SpirvCodegenEntry::compile_raster(invalid, {}), Stage::vertex, "vertex streams");
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        ShaderOption options{};
        options.native_include = "invalid";
        reject(SpirvCodegenEntry::compile_raster(plan, options), Stage::vertex, "native_include");
        RasterStageKernel partial = [](Float4 p) noexcept {
            $if (p.x > 1.f) { raster_set_z_depth(.5f); };
            return p;
        };
        RasterKernel<decltype(vs), decltype(partial)> broken{vs, partial};
        auto bad = lc::raster::make_plan(mesh, broken.vert(), broken.pixel(), {});
        reject(SpirvCodegenEntry::compile_raster(bad, {}), Stage::fragment, "must write depth");
        RasterStageKernel illegal = [](Var<AppData> v) noexcept {
            return make_float4(v.position, ddx(v.position.x));
        };
        RasterKernel<decltype(illegal), decltype(ps)> malformed{illegal, ps};
        auto derivative = lc::raster::make_plan(mesh, malformed.vert(), malformed.pixel(), {});
        reject(SpirvCodegenEntry::compile_raster(derivative, {}), Stage::vertex, "thread-group");
        RasterStageKernel tint = [](Float4 p, Float4 color) noexcept { return p * color; };
        RasterKernel<decltype(vs), decltype(tint)> tinted{vs, tint};
        auto corrupt = lc::raster::make_plan(mesh, tinted.vert(), tinted.pixel(), {});
        corrupt.roots.front().index = ~0u;
        reject(SpirvCodegenEntry::compile_raster(corrupt, {}), Stage::fragment, "root argument");
        corrupt.roots.front().index = 1u;
        corrupt.roots.front().type = nullptr;
        reject(SpirvCodegenEntry::compile_raster(corrupt, {}), Stage::fragment, "root argument");
        corrupt.roots.front().type = Type::of<float4>();
        corrupt.colors.clear();
        reject(SpirvCodegenEntry::compile_raster(corrupt, {}), Stage::fragment, "color count");
        plan.mesh.attribute_count = 255u;
        reject(SpirvCodegenEntry::compile_raster(plan, {}), Stage::vertex, "mesh layout");
        RasterStageKernel host = [](Float4 p) noexcept {
            CpuCallable<float4> adjust{[](float4 &v) noexcept { v.x += 1.f; }};
            return adjust(p);
        };
        RasterKernel<decltype(vs), decltype(host)> host_call{vs, host};
        auto invalid_call = lc::raster::make_plan(mesh, host_call.vert(), host_call.pixel(), {});
        reject(SpirvCodegenEntry::compile_raster(invalid_call, {}), Stage::fragment, "CpuCallable");
        plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        check_pair(SpirvCodegenEntry::compile_raster(plan, {}));
    };
    "spirv_raster_reports_pointer_convergence_failure"_test = [&] {
        // Two buffer origins can now be specialized per binding tuple without
        // inlining, preserving invocation convergence before a quad derivative.
        Callable read = [](BufferVar<float> data, Float x) noexcept {
            $if (x < 1.f) { $return(x); };
            return data.read(0u);
        };
        RasterStageKernel vs = [](Var<AppData> v) noexcept { return make_float4(v.position, 1.f); };
        RasterStageKernel specialized_ps = [&](Float4 p, BufferVar<float> a, BufferVar<float> b) noexcept {
            auto x = read(a, p.x) + read(b, p.y);
            return make_float4(ddx(x));
        };
        RasterKernel<decltype(vs), decltype(specialized_ps)> specialized_kernel{vs, specialized_ps};
        auto specialized_plan = lc::raster::make_plan(mesh, specialized_kernel.vert(), specialized_kernel.pixel(), {});
        auto specialized = SpirvCodegenEntry::compile_raster(specialized_plan, {});
        if (check_pair(specialized)) {
            Program pixel{specialized.fragment().spv_bin};
            expect(pixel.count(spv::Op::OpFunctionCall) >= 2u);
        }

        // A GEP-derived reference parameter still requires inlining. Early
        // returns prevent safe inlining before a quad derivative.
        Callable update_ref = [](Float &slot, Float x) noexcept {
            $if (x < 1.f) {
                slot = x;
                $return();
            };
            $if (x < 2.f) {
                slot += x;
                $return();
            };
            slot += 3.f;
        };
        RasterStageKernel ps = [&](Float4 p) noexcept {
            ArrayFloat<2> values;
            values[0u] = p.x;
            values[1u] = p.y;
            update_ref(values[1u], p.w);
            return make_float4(ddx(values[1u]));
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto result = SpirvCodegenEntry::compile_raster(plan, {});
        expect(!result.succeeded() && result.diagnostics().size() == 1u);
        expect(result.vertex().spv_bin.empty() && result.fragment().spv_bin.empty());
        if (!result.diagnostics().empty()) {
            auto &diag = result.diagnostics().front();
            expect(diag.stage == lc::raster::Stage::fragment && diag.phase == "normalize") << diag.phase;
            expect(diag.message.find("invocation convergence") != luisa::string::npos) << diag.message;
        }
        RasterStageKernel single = [&](Float4 p, BufferVar<float> a) noexcept {
            return make_float4(ddx(read(a, p.x)));
        };
        RasterKernel<decltype(vs), decltype(single)> valid{vs, single};
        auto retry = lc::raster::make_plan(mesh, valid.vert(), valid.pixel(), {});
        check_pair(SpirvCodegenEntry::compile_raster(retry, {}));
    };
    "spirv_raster_bounded_print"_test = [&] {
        RasterStageKernel vs = [](Var<AppData> a) noexcept {
            device_log("v {}", a.vertex_id);
            return make_float4(a.position, 1.f);
        };
        RasterStageKernel ps = [](Float4 p) noexcept {
            device_log("f {}", cast<uint>(p.x));
            return p;
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto pair = SpirvCodegenEntry::compile_raster(plan, {}, {.vertex_pipeline_stores_and_atomics = true, .fragment_stores_and_atomics = true});
        if (!check_pair(pair)) { return; }
        for (auto program : {Program{pair.vertex().spv_bin}, Program{pair.fragment().spv_bin}}) {
            expect(program.count(spv::Op::OpAtomicCompareExchange) == 1u);
            expect(program.count(spv::Op::OpAtomicIAdd) == 0u);
            expect(program.count(spv::Op::OpAtomicUMax) == 0u);
        }
        Program pixel{pair.fragment().spv_bin};
        expect(pixel.count(spv::Op::OpDecorate, 3u, static_cast<uint32_t>(spv::BuiltIn::HelperInvocation)) == 1u);
    };
    "spirv_raster_half_derivatives"_test = [&] {
        RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel ps = [](Float4 p) noexcept {
            auto dx = ddx(cast<half2>(p.xy()));
            auto dy = ddy(cast<half>(p.y));
            return make_float4(cast<float2>(dx), cast<float>(dy), 1.f);
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto unavailable = SpirvCodegenEntry::compile_raster(plan, {});
        expect(!unavailable.succeeded() && !unavailable.diagnostics().empty());
        if (!unavailable.diagnostics().empty()) {
            auto &diag = unavailable.diagnostics().front();
            expect(diag.stage == lc::raster::Stage::fragment && diag.phase == "target") << diag.message;
        }
        auto pair = SpirvCodegenEntry::compile_raster(plan, {}, {.shader_float16 = true});
        if (!check_pair(pair)) { return; }
        Program pixel{pair.fragment().spv_bin};
        auto &words = pixel.words;
        expect(pixel.count(spv::Op::OpDPdxFine) == 1u);
        expect(pixel.count(spv::Op::OpDPdyFine) == 1u);
        luisa::vector<uint32_t> widths(words[3u], 0u);
        for (auto i = 5u; i < words.size(); i += words[i] >> 16u) {
            auto op = static_cast<spv::Op>(words[i] & 65535u);
            if (op == spv::Op::OpTypeFloat) { widths[words[i + 1u]] = words[i + 2u]; }
            if (op == spv::Op::OpTypeVector) { widths[words[i + 1u]] = widths[words[i + 2u]]; }
            if (op == spv::Op::OpDPdxFine || op == spv::Op::OpDPdyFine) { expect(widths[words[i + 1u]] == 32u); }
        }
    };
    "spirv_raster_stage_pair"_test = [&] {
        RasterStageKernel vs = [](Var<AppData> a, Float scale, BufferUInt ids) noexcept {
            Var<VulkanVaryings> v;
            v.position = make_float4(a.position * scale, 1.f);
            v.uv = a.uv[2u];
            v.instance = a.vertex_id + a.instance_id + ids.read(0u) + raster_base_instance();
            return v;
        };
        RasterStageKernel ps = [](Var<VulkanVaryings> a, Float threshold, ImageFloat tex, ArrayFloat<1024u> data) noexcept {
            auto slope = ddx(a.uv) + ddy(a.uv);
            $if (raster_barycentrics().x > threshold) { raster_discard(); };
            raster_set_z_depth_greater_equal(.25f);
            auto id = (a.instance + kernel_id() + raster_object_id()) & 1023u;
            return tex.read(make_uint2(0u)) + make_float4(slope, data[id], select(.5f, 1.f, raster_is_front_face()));
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        constexpr SpirvTargetFeatures target{.fragment_shader_barycentric = true, .geometry_shader = true, .shader_demote_to_helper_invocation = true};
        auto missing = SpirvCodegenEntry::compile_raster(plan, {});
        expect(!missing.succeeded() && !missing.diagnostics().empty());
        expect(missing.vertex().spv_bin.empty() && missing.fragment().spv_bin.empty());
        expect(missing.vertex().properties.empty() && missing.vertex().argument_usages.empty());
        expect(missing.vertex().argument_roles.empty() && missing.required_raster_features() == 0u);
        if (!missing.diagnostics().empty()) {
            auto &diag = missing.diagnostics().front();
            expect(diag.stage == lc::raster::Stage::fragment && diag.phase == "target") << diag.message;
            expect(diag.message.find("fragmentShaderBarycentric") != luisa::string::npos) << diag.message;
            expect(diag.message.find("geometryShader") != luisa::string::npos) << diag.message;
        }
        auto pair = SpirvCodegenEntry::compile_raster(plan, {}, target);
        if (!check_pair(pair)) { return; }
        Program vertex{pair.vertex().spv_bin};
        Program pixel{pair.fragment().spv_bin};
        expect(pair.vertex().properties.size() == 4u);
        expect(pair.vertex().argument_usages.size() == 5u);
        expect(pair.vertex().argument_roles.size() == 5u);
        expect(pair.required_raster_features() == target.enabled_raster_mask());
        expect(pair.depth() == lc::raster::Depth::greater_equal);
        expect(pixel.count(spv::Op::OpDemoteToHelperInvocation) == 1u);
        expect(pixel.count(spv::Op::OpKill) == 0u);
        expect(pixel.count(spv::Op::OpDPdxFine) == 1u);
        expect(pixel.count(spv::Op::OpDPdyFine) == 1u);
        expect(pixel.count(spv::Op::OpLoad) < 32u);
        expect(pixel.count(spv::Op::OpExecutionMode, 2u, static_cast<uint32_t>(spv::ExecutionMode::DepthGreater)) == 1u);
        auto again = SpirvCodegenEntry::compile_raster(plan, {}, target);
        expect(pair.vertex().spv_bin == again.vertex().spv_bin);
        expect(pair.fragment().spv_bin == again.fragment().spv_bin);
        std::array<bool, 16u> matches{};
        luisa::vector<std::thread> workers;
        workers.reserve(matches.size());
        for (auto i = 0u; i < matches.size(); ++i) {
            workers.emplace_back([&, i] {
                auto item = SpirvCodegenEntry::compile_raster(plan, {}, target);
                matches[i] = pair.vertex().spv_bin == item.vertex().spv_bin &&
                             pair.fragment().spv_bin == item.fragment().spv_bin;
            });
        }
        for (auto &t : workers) { t.join(); }
        for (auto match : matches) { expect(match) << "concurrent SPIR-V raster compilation"; }
    };
    "spirv_raster_shared_constant"_test = [&] {
        std::array<float, 1024u> table{};
        for (auto i = 0u; i < table.size(); ++i) { table[i] = static_cast<float>(i + 1u); }
        RasterStageKernel vs = [&](Var<AppData> a) noexcept {
            Constant<float> data{table};
            return make_float4(a.position, data[a.vertex_id]);
        };
        RasterStageKernel ps = [&](Float4 p) noexcept {
            Constant<float> data{table};
            return data[cast<uint>(p.x)];
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto pair = SpirvCodegenEntry::compile_raster(plan, {});
        if (!check_pair(pair)) { return; }
        auto &bytes = pair.vertex().constant_ubo_data;
        expect(bytes.size() == sizeof(table));
        if (bytes.size() == sizeof(table)) {
            expect(std::memcmp(bytes.data(), table.data(), sizeof(table)) == 0);
        }
        expect(pair.vertex().properties.size() == 2u);
        expect(pair.fragment().constant_ubo_data.empty());
    };
    "spirv_raster_positional_vertex"_test = [] {
        luisa::test::check_raster_positional_input([](const lc::raster::Plan &plan) {
            auto pair = SpirvCodegenEntry::compile_raster(plan, {});
            if (!check_pair(pair)) { return; }
            Program vertex{pair.vertex().spv_bin};
            expect(vertex.count(spv::Op::OpConvertUToF) == 0u);
            expect(vertex.count(spv::Op::OpIEqual) > 0u);
        });
    };
    "spirv_raster_depth_only"_test = [&] {
        RasterStageKernel vs = [](Var<AppData> a) noexcept { return make_float4(a.position, 1.f); };
        RasterStageKernel ps = [](Float4 p) noexcept { raster_set_z_depth_less_equal(p.z); };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(mesh, kernel.vert(), kernel.pixel(), {});
        auto pair = SpirvCodegenEntry::compile_raster(plan, {});
        if (!check_pair(pair)) { return; }
        Program program{pair.fragment().spv_bin};
        expect(pair.vertex().properties.size() == 1u);
        expect(pair.succeeded() && pair.required_raster_features() == 0u);
        expect(pair.depth() == lc::raster::Depth::less_equal);
        expect(program.count(spv::Op::OpExecutionMode, 2u, static_cast<uint32_t>(spv::ExecutionMode::DepthLess)) == 1u);
        expect(program.count(spv::Op::OpStore) == 1u);
        RasterStageKernel empty = [](Float4) noexcept {};
        luisa::test::check_raster_plan(vs, empty, [](const lc::raster::Plan &plan) {
            auto implicit = SpirvCodegenEntry::compile_raster(plan, {});
            if (!check_pair(implicit)) { return; }
            Program pixel{implicit.fragment().spv_bin};
            expect(implicit.depth() == lc::raster::Depth::none && plan.colors.empty());
            expect(pixel.count(spv::Op::OpExecutionMode, 2u, static_cast<uint32_t>(spv::ExecutionMode::DepthReplacing)) == 0u);
        });
    };
    "spirv_raster_bindless_uint4_alignment_cse_and_dominance"_test = [] {
        MeshFormat terrain_mesh;
        terrain_mesh.emplace_vertex_stream(std::array{
            VertexAttribute{VertexAttributeType::Position, PixelFormat::RGBA32F},
            VertexAttribute{VertexAttributeType::Normal, PixelFormat::RGBA32UInt}});
        RasterStageKernel vs = [](Var<SpirvTerrainVertex> v, BindlessVar pages) noexcept {
            UInt slot = v.offsets.z;
            UInt base = v.offsets.x;
            auto buf = pages.buffer<uint4>(slot);
            auto a = buf.read(base);
            auto b = buf.read(base + 1u);
            auto c = buf.read(base + 2u);
            auto d = buf.read(base + 3u);
            UInt4 sum = a + b + c + d;
            Var<SpirvTerrainVarying> out;
            out.position = make_float4(v.pos_uv.xy(), 0.5f, 1.f);
            out.slot = slot;
            out.hash = sum.x + sum.y + sum.z + sum.w;
            return out;
        };
        RasterStageKernel ps = [](Var<SpirvTerrainVarying> v, BindlessVar pages) noexcept {
            UInt slot = v.slot;
            UInt base = v.hash & 255u;
            UInt4 acc = make_uint4(0u);
            $if (v.position.x > 0.5f) {
                acc = pages.buffer<uint4>(slot).read(base);
            } $else {
                acc = pages.buffer<uint4>(slot).read(base + 1u);
            };
            $if (v.position.y > 0.5f) {
                acc = acc + pages.buffer<uint4>(slot).read(base + 2u);
            };
            auto tail = pages.buffer<uint4>(slot).read(base + 3u);
            UInt4 total = acc + tail;
            return make_float4(cast<float>(total.x), cast<float>(total.y),
                               cast<float>(total.z), cast<float>(total.w));
        };
        RasterKernel<decltype(vs), decltype(ps)> kernel{vs, ps};
        auto plan = lc::raster::make_plan(terrain_mesh, kernel.vert(), kernel.pixel(), {});
        expect(plan.diagnostic.empty()) << plan.diagnostic;
        auto target = SpirvTargetFeatures::from_enabled_mask(
            target_feature::known_mask, raster_feature::kKnownMask);
        struct ScopedOptLevel {
            std::string saved;
            bool had_saved{false};
            explicit ScopedOptLevel(const char *level) {
                if (auto *cur = std::getenv("LUISA_SPIRV_OPT_LEVEL")) {
                    had_saved = true;
                    saved = cur;
                }
#ifdef _WIN32
                _putenv_s("LUISA_SPIRV_OPT_LEVEL", level);
#else
                setenv("LUISA_SPIRV_OPT_LEVEL", level, 1);
#endif
            }
            ~ScopedOptLevel() {
#ifdef _WIN32
                _putenv_s("LUISA_SPIRV_OPT_LEVEL", had_saved ? saved.c_str() : "");
#else
                if (had_saved) {
                    setenv("LUISA_SPIRV_OPT_LEVEL", saved.c_str(), 1);
                } else {
                    unsetenv("LUISA_SPIRV_OPT_LEVEL");
                }
#endif
            }
        };

        for (const char *opt_level : {"0", "2"}) {
            ScopedOptLevel set_opt{opt_level};
            auto pair = SpirvCodegenEntry::compile_raster(plan, {}, target);
            if (!check_pair(pair)) { return; }
            expect((pair.required_raster_features() &
                    (raster_feature::kVertexPipelineStoresAndAtomics |
                     raster_feature::kFragmentStoresAndAtomics)) == 0u)
                << "read-only companion bdls_u4 heaps must preserve NonWritable";
            size_t srv_buffer_heaps = 0u;
            for (const auto &prop : pair.vertex().properties) {
                if (prop.type == lc::spirv::ShaderVariableType::SRVBufferHeap) { ++srv_buffer_heaps; }
            }
            expect(srv_buffer_heaps == 1u) << srv_buffer_heaps;

            const auto &words = pair.vertex().spv_bin;
            Program vertex{words};
            expect(vertex.count(spv::Op::OpSelectionMerge) > 0u);
            expect(vertex.count(spv::Op::OpBitwiseOr) > 0u);
            expect(vertex.count(spv::Op::OpAtomicCompareExchange) == 0u);

            luisa::unordered_set<uint32_t> bdmeta_vars, bdmeta_ptrs, heap_vars, heap_ptrs, const_ids;
            uint32_t u32_type = 0u, v4u32_type = 0u;
            size_t aligned_16_loads = 0u, heap_loads = 0u, v4uint_loads = 0u,
                   bdmeta_loads = 0u, dynamic_shift_left = 0u;
            auto decode_name = [](const uint32_t *w, uint32_t n) noexcept {
                std::string out;
                for (uint32_t i = 0u; i < n; ++i) {
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        auto ch = static_cast<char>((w[i] >> (b * 8u)) & 0xffu);
                        if (ch == '\0') { return out; }
                        out.push_back(ch);
                    }
                }
                return out;
            };
            for (size_t i = 5u; i < words.size(); i += words[i] >> 16u) {
                auto op = static_cast<spv::Op>(words[i] & 0xffffu);
                auto wc = words[i] >> 16u;
                if (op == spv::Op::OpName && wc >= 3u) {
                    if (decode_name(&words[i + 2u], wc - 2u).starts_with("_bdmeta_")) {
                        bdmeta_vars.insert(words[i + 1u]);
                    }
                } else if (op == spv::Op::OpDecorate && wc >= 4u &&
                           static_cast<spv::Decoration>(words[i + 2u]) == spv::Decoration::DescriptorSet &&
                           words[i + 3u] >= 2u) {
                    heap_vars.insert(words[i + 1u]);
                } else if (op == spv::Op::OpTypeInt && wc == 4u && words[i + 2u] == 32u && words[i + 3u] == 0u) {
                    u32_type = words[i + 1u];
                } else if (op == spv::Op::OpTypeVector && wc == 4u && words[i + 2u] == u32_type && words[i + 3u] == 4u) {
                    v4u32_type = words[i + 1u];
                } else if (op == spv::Op::OpConstant && wc >= 3u) {
                    const_ids.insert(words[i + 2u]);
                }
            }
            for (size_t i = 5u; i < words.size(); i += words[i] >> 16u) {
                auto op = static_cast<spv::Op>(words[i] & 0xffffu);
                auto wc = words[i] >> 16u;
                if ((op == spv::Op::OpAccessChain || op == spv::Op::OpInBoundsAccessChain) && wc >= 4u) {
                    if (bdmeta_vars.contains(words[i + 3u]) || bdmeta_ptrs.contains(words[i + 3u])) {
                        bdmeta_ptrs.insert(words[i + 2u]);
                    }
                    if (heap_vars.contains(words[i + 3u]) || heap_ptrs.contains(words[i + 3u])) {
                        heap_ptrs.insert(words[i + 2u]);
                    }
                } else if (op == spv::Op::OpShiftLeftLogical && wc >= 5u) {
                    if (!const_ids.contains(words[i + 4u])) { ++dynamic_shift_left; }
                } else if (op == spv::Op::OpLoad) {
                    if (wc >= 4u && bdmeta_ptrs.contains(words[i + 3u])) { ++bdmeta_loads; }
                    if (wc >= 4u && heap_ptrs.contains(words[i + 3u])) {
                        ++heap_loads;
                        if (words[i + 1u] == v4u32_type && v4u32_type != 0u) { ++v4uint_loads; }
                        if (wc >= 6u && (words[i + 4u] & static_cast<uint32_t>(spv::MemoryAccessMask::Aligned)) != 0u &&
                            words[i + 5u] == 16u) {
                            ++aligned_16_loads;
                        }
                    }
                }
            }
            expect(dynamic_shift_left > 0u) << "unaligned raster reads must stitch words";
            expect(v4uint_loads == 4u) << v4uint_loads;
            expect(aligned_16_loads == 4u) << aligned_16_loads;
            expect(heap_loads > v4uint_loads) << "unaligned raster reads need the scalar heap";
            expect(bdmeta_loads == 2u) << bdmeta_loads;
        }
    };
}
