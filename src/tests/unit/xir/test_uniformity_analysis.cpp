// Test for the upgraded XIR UniformityAnalysis (Plan 10 Part A).
// This test covers:
// - workgroup vs subgroup seeds (constants, kernel arguments, special
//   registers, resource queries, shared allocas)
// - always-divergent seeds (thread/dispatch/warp-lane/raster registers,
//   atomics, clock, undefined values, local allocas)
// - subgroup-only warp collectives and broadcasts, WARP_READ_LANE index rule
// - uniform loop induction variables vs divergent loop bounds
// - sync-divergent PHIs at divergent merges with constant incoming values
// - uniform merge PHIs
// - transitive nested divergent -> uniform -> PHI control dependence
// - uniform loads from local allocas (reaching stores, divergent stores,
//   divergent store control flow, divergent indices, escaping allocas)
// - uniform resource reads from read-only vs written resources and bindless
// - resource queries, texture samples and ray-tracing conservative rejection
// - interprocedural analyze_module callable/return summaries
// - is_uniform backward-compatible WORKGROUP alias
// - structured-CFG conservative fallback and smoke coverage

#include "ut/ut.hpp"

#include <array>
#include <cstdint>
#include <initializer_list>
#include <tuple>

#include <luisa/core/basic_types.h>
#include <luisa/ast/type_registry.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/uniformity_analysis.h>
#include <luisa/xir/special_register.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] Constant *uint_const(Module &m, uint32_t value) noexcept {
    return m.create_constant(Type::of<uint32_t>(), &value);
}

[[nodiscard]] Constant *int_const(Module &m, int32_t value) noexcept {
    return m.create_constant(Type::of<int32_t>(), &value);
}

void expect_uniform_at(const UniformityAnalysis &analysis,
                       const Value *value,
                       UniformityScope scope,
                       bool expected) noexcept {
    expect(analysis.is_uniform(value, scope) == expected);
    expect(analysis.is_divergent(value, scope) == !expected);
}

void expect_uniform_both(const UniformityAnalysis &analysis,
                         const Value *value,
                         bool expected) noexcept {
    expect_uniform_at(analysis, value, UniformityScope::WORKGROUP, expected);
    expect_uniform_at(analysis, value, UniformityScope::SUBGROUP, expected);
}

}// namespace

// ---------------------------------------------------------------------------
// Seeds and special registers
// ---------------------------------------------------------------------------

static void reg_seeds() {
    "uniformity_kernel_id_in_callable_without_direct_use"_test = [] {
        Module m;
        auto id = m.create_special_register(DerivedSpecialRegisterTag::KERNEL_ID);
        auto f = m.create_callable(nullptr);
        XIRBuilder b;
        b.set_insertion_point(f->create_body_block());
        b.return_void();
        b.set_insertion_point(m.create_kernel()->create_body_block());
        b.call(nullptr, f, {});
        b.return_void();
        UniformityAnalysis analysis;
        analysis.analyze(f);
        expect_uniform_both(analysis, id, true);
        analysis.analyze_module(&m);
        expect(analysis.is_uniform_in(f, id));
    };
    "uniformity_address_taken_callback_does_not_seed_entry_summaries"_test = [] {
        Module m;
        XIRBuilder b;
        auto *type = Type::of<uint32_t>();
        auto *query_type = Type::custom("LC_RayQueryAll");
        auto *id = m.create_special_register(DerivedSpecialRegisterTag::KERNEL_ID);
        auto *child = m.create_callable(nullptr);
        auto *arg = child->create_value_argument(type);
        b.set_insertion_point(child->create_body_block());
        b.return_void();
        auto handler = [&] {
            auto *callback = m.create_callable(nullptr);
            callback->create_reference_argument(query_type);
            b.set_insertion_point(callback->create_body_block());
            b.call(nullptr, child, {uint_const(m, 1u)});
            b.return_void();
            return callback;
        };
        auto *surface = handler();
        auto *procedural = handler();
        auto *entry = m.create_raster_stage(nullptr, RasterStage::FRAGMENT);
        auto *query = entry->create_reference_argument(query_type);
        b.set_insertion_point(entry->create_body_block());
        b.ray_query_pipeline(query, surface, procedural);
        b.return_void();
        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        expect(!analysis.is_uniform_in(child, id));
        expect_uniform_both(analysis, arg, false);
    };
    "uniformity_kernel_id_depends_on_entry_stage"_test = [] {
        Module m;
        auto type = Type::of<uint32_t>();
        auto *id = m.create_special_register(DerivedSpecialRegisterTag::KERNEL_ID);
        auto *one = uint_const(m, 1u);
        XIRBuilder b;
        auto helper = [&] {
            auto *f = m.create_callable(type);
            auto *arg = f->create_value_argument(type);
            b.set_insertion_point(f->create_body_block());
            auto *local = b.call(type, ArithmeticOp::BINARY_ADD, {id, one});
            b.return_(b.call(type, ArithmeticOp::BINARY_ADD, {local, arg}));
            return std::tuple{f, arg, local};
        };
        auto [compute_fn, compute_arg, compute_id] = helper();
        auto [pixel_fn, pixel_arg, pixel_id] = helper();
        auto *kernel = m.create_kernel();
        auto *vertex = m.create_raster_stage(nullptr, RasterStage::VERTEX);
        auto *fragment = m.create_raster_stage(nullptr, RasterStage::FRAGMENT);
        auto *payload = fragment->create_value_argument(type);
        auto *uniform = fragment->create_value_argument(type);
        auto *resource = fragment->create_resource_argument(Type::buffer(type));
        auto entry = [&](FunctionDefinition *f, CallableFunction *callee) {
            b.set_insertion_point(f->create_body_block());
            auto *derived = b.call(type, ArithmeticOp::BINARY_ADD, {id, one});
            auto *result = b.call(type, callee, {derived});
            b.return_void();
            return std::pair{derived, result};
        };
        auto [compute_value, compute_call] = entry(kernel, compute_fn);
        auto [vertex_value, vertex_call] = entry(vertex, compute_fn);
        auto [pixel_value, pixel_call] = entry(fragment, pixel_fn);
        UniformityAnalysis analysis;
        for (auto *f : std::array<const Function *, 5>{kernel, vertex, compute_fn, fragment, pixel_fn}) {
            analysis.analyze(f);
            expect_uniform_both(analysis, id, f != fragment && f != pixel_fn);
        }
        analysis.analyze(fragment);
        expect_uniform_both(analysis, payload, false);
        expect_uniform_both(analysis, uniform, true);
        expect_uniform_both(analysis, resource, true);
        analysis.analyze_module(&m);
        expect(analysis.is_uniform_in(kernel, id));
        expect(analysis.is_uniform_in(vertex, id));
        expect(!analysis.is_uniform_in(fragment, id));
        expect(!analysis.is_uniform_in(pixel_fn, id));
        expect_uniform_both(analysis, payload, false);
        expect_uniform_both(analysis, uniform, true);
        expect_uniform_both(analysis, resource, true);
        for (auto *value : std::array<const Value *, 6>{compute_value, compute_call, vertex_value, vertex_call, compute_arg, compute_id}) {
            expect_uniform_both(analysis, value, true);
        }
        for (auto *value : std::array<const Value *, 5>{pixel_value, pixel_call, pixel_arg, pixel_id, id}) {
            expect_uniform_both(analysis, value, false);
        }
        analysis.clear();
        expect_uniform_both(analysis, id, true);
    };
    "uniformity_workgroup_and_subgroup_seeds"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *value_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *buffer_arg =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *texture_arg = kernel->create_resource_argument(
            Type::texture(Type::of<float>(), 2u));
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *block_id =
            m.create_special_register(DerivedSpecialRegisterTag::BLOCK_ID);
        auto *block_size =
            m.create_special_register(DerivedSpecialRegisterTag::BLOCK_SIZE);
        auto *dispatch_size =
            m.create_special_register(DerivedSpecialRegisterTag::DISPATCH_SIZE);
        auto *kernel_id =
            m.create_special_register(DerivedSpecialRegisterTag::KERNEL_ID);
        auto *warp_size =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_SIZE);

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *shared = b.alloca_shared(Type::of<uint32_t>());
        auto *local = b.alloca_local(Type::of<uint32_t>());
        auto *shared_gep = b.gep(Type::of<uint32_t>(), shared, {zero});
        auto *local_gep = b.gep(Type::of<uint32_t>(), local, {zero});
        auto *buffer_size = b.call(Type::of<uint32_t>(),
                                   ResourceQueryOp::BUFFER_SIZE, {buffer_arg});
        auto *texture_size = b.call(Type::of<uint2>(),
                                    ResourceQueryOp::TEXTURE2D_SIZE,
                                    {texture_arg});
        auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {value_arg, one});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);

        expect_uniform_both(analysis, zero, true);
        expect_uniform_both(analysis, one, true);
        expect_uniform_both(analysis, value_arg, true);
        expect_uniform_both(analysis, buffer_arg, true);
        expect_uniform_both(analysis, texture_arg, true);
        expect_uniform_both(analysis, block_id, true);
        expect_uniform_both(analysis, block_size, true);
        expect_uniform_both(analysis, dispatch_size, true);
        expect_uniform_both(analysis, kernel_id, true);
        expect_uniform_both(analysis, warp_size, true);
        expect_uniform_both(analysis, shared, true);
        expect_uniform_both(analysis, shared_gep, true);
        expect_uniform_both(analysis, buffer_size, true);
        expect_uniform_both(analysis, texture_size, true);
        expect_uniform_both(analysis, sum, true);
        expect_uniform_both(analysis, local, false);
        expect_uniform_both(analysis, local_gep, false);

        // Backward-compatible is_uniform(v) must equal WORKGROUP scope.
        expect(analysis.is_uniform(value_arg) ==
               analysis.is_uniform(value_arg, UniformityScope::WORKGROUP));
        expect(analysis.is_uniform(local) ==
               analysis.is_uniform(local, UniformityScope::WORKGROUP));
        expect(analysis.is_uniform(sum) ==
               analysis.is_uniform(sum, UniformityScope::WORKGROUP));
    };

    "uniformity_always_divergent_seeds"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *buffer_arg =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *thread_id =
            m.create_special_register(DerivedSpecialRegisterTag::THREAD_ID);
        auto *warp_lane_id =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
        auto *dispatch_id =
            m.create_special_register(DerivedSpecialRegisterTag::DISPATCH_ID);
        auto *object_id =
            m.create_special_register(DerivedSpecialRegisterTag::RASTER_OBJECT_ID);
        auto *barycentrics = m.create_special_register(
            DerivedSpecialRegisterTag::RASTER_BARYCENTRICS);
        auto *front_facing =
            m.create_special_register(DerivedSpecialRegisterTag::RASTER_FRONT_FACING);
        auto *base_instance = m.create_special_register(
            DerivedSpecialRegisterTag::RASTER_BASE_INSTANCE);

        XIRBuilder b;
        b.set_insertion_point(body);
        std::array<Value *, 1u> indices{zero};
        auto *atomic = b.atomic_fetch_add(
            Type::of<uint32_t>(), buffer_arg,
            luisa::span<Value *const>{indices.data(), indices.size()}, zero);
        auto *clock = b.clock();
        b.return_void();

        auto *undefined = m.create_undefined(Type::of<uint32_t>());

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, thread_id, false);
        expect_uniform_both(analysis, warp_lane_id, false);
        expect_uniform_both(analysis, dispatch_id, false);
        expect_uniform_both(analysis, object_id, false);
        expect_uniform_both(analysis, barycentrics, false);
        expect_uniform_both(analysis, front_facing, false);
        expect_uniform_both(analysis, base_instance, false);
        expect_uniform_both(analysis, atomic, false);
        expect_uniform_both(analysis, clock, false);
        expect_uniform_both(analysis, undefined, false);
    };

    "uniformity_subgroup_only_warp_ops"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *value_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *bool_false = m.create_constant_zero(Type::of<bool>());
        auto *warp_lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *warp_sum = b.call(Type::of<uint32_t>(),
                                ThreadGroupOp::WARP_ACTIVE_SUM, {value_arg});
        auto *warp_all = b.call(Type::of<bool>(), ThreadGroupOp::WARP_ACTIVE_ALL,
                                {bool_false});
        auto *warp_any = b.call(Type::of<bool>(), ThreadGroupOp::WARP_ACTIVE_ANY,
                                {bool_false});
        auto *first_active = b.call(Type::of<uint32_t>(),
                                    ThreadGroupOp::WARP_FIRST_ACTIVE_LANE, {});
        auto *read_first = b.call(Type::of<uint32_t>(),
                                  ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE,
                                  {value_arg});
        auto *read_lane_uniform =
            b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_READ_LANE,
                   {value_arg, zero});
        auto *read_lane_divergent =
            b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_READ_LANE,
                   {value_arg, warp_lane});
        auto *prefix_sum = b.call(Type::of<uint32_t>(),
                                  ThreadGroupOp::WARP_PREFIX_SUM, {value_arg});
        auto *prefix_count =
            b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_PREFIX_COUNT_BITS,
                   {bool_false});
        auto *is_first = b.call(Type::of<bool>(),
                                ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE, {});
        auto *barrier = b.synchronize_block();
        auto *sum_plus_one = b.call(Type::of<uint32_t>(),
                                    ArithmeticOp::BINARY_ADD,
                                    {warp_sum, one});
        auto *sum_plus_lane = b.call(Type::of<uint32_t>(),
                                     ArithmeticOp::BINARY_ADD,
                                     {warp_sum, warp_lane});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);

        // Subgroup-uniform broadcasts/reductions are NOT workgroup-uniform.
        for (const Value *value :
             std::initializer_list<const Value *>{
                 warp_sum, warp_all, warp_any, first_active,
                 read_first, read_lane_uniform, sum_plus_one}) {
            expect_uniform_at(analysis, value, UniformityScope::WORKGROUP,
                              false);
            expect_uniform_at(analysis, value, UniformityScope::SUBGROUP,
                              true);
        }
        // Per-lane values stay divergent at both scopes.
        for (const Value *value :
             std::initializer_list<const Value *>{
                 read_lane_divergent, prefix_sum, prefix_count,
                 is_first, barrier, sum_plus_lane}) {
            expect_uniform_both(analysis, value, false);
        }
    };

    "uniformity_warp_control_divergence_and_ballot_helpers"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *then_bb = definition->create_basic_block();
        auto *merge_bb = definition->create_basic_block();
        auto *value_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *mask_arg = kernel->create_value_argument(Type::of<uint4>());
        auto *zero = uint_const(m, 0u);
        auto *lane = m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_LESS, {lane, uint_const(m, 16u)});
        b.cond_br(cond, then_bb, merge_bb);

        b.set_insertion_point(then_bb);
        auto *div_sum = b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_ACTIVE_SUM, {value_arg});
        auto *div_match = b.call(Type::of<uint4>(), ThreadGroupOp::WARP_MATCH_ANY, {value_arg});
        auto *div_bcast = b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_BROADCAST, {value_arg, zero});
        auto *div_msb = b.call(Type::of<uint32_t>(), ThreadGroupOp::WARP_BALLOT_FIND_MSB, {mask_arg});
        auto *div_ext = b.call(Type::of<bool>(), ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT, {mask_arg, zero});
        b.br(merge_bb);

        b.set_insertion_point(merge_bb);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);

        expect_uniform_at(analysis, div_sum, UniformityScope::SUBGROUP, false);
        expect_uniform_at(analysis, div_match, UniformityScope::SUBGROUP, false);
        expect_uniform_at(analysis, div_bcast, UniformityScope::SUBGROUP, false);
        expect_uniform_at(analysis, div_msb, UniformityScope::SUBGROUP, true);
        expect_uniform_at(analysis, div_ext, UniformityScope::SUBGROUP, true);
    };
}

// ---------------------------------------------------------------------------
// Control dependence and PHIs
// ---------------------------------------------------------------------------

static void reg_control_dependence() {
    "uniformity_loop_induction_variable_uniform_bound"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = definition->create_basic_block();
        auto *body = definition->create_basic_block();
        auto *latch = definition->create_basic_block();
        auto *exit = definition->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *bound = uint_const(m, 10u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>());
        auto *condition = b.call(Type::of<bool>(),
                                 ArithmeticOp::BINARY_LESS, {iv, bound});
        b.cond_br(condition, body, exit);
        b.set_insertion_point(body);
        b.br(latch);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(),
                            ArithmeticOp::BINARY_ADD, {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        iv->add_incoming(zero, entry);
        iv->add_incoming(next, latch);

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, iv, true);
        expect_uniform_both(analysis, condition, true);
        expect_uniform_both(analysis, next, true);
    };

    "uniformity_loop_induction_variable_divergent_bound"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = definition->create_basic_block();
        auto *body = definition->create_basic_block();
        auto *latch = definition->create_basic_block();
        auto *exit = definition->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *bound =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>());
        auto *condition = b.call(Type::of<bool>(),
                                 ArithmeticOp::BINARY_LESS, {iv, bound});
        b.cond_br(condition, body, exit);
        b.set_insertion_point(body);
        b.br(latch);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(),
                            ArithmeticOp::BINARY_ADD, {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        iv->add_incoming(zero, entry);
        iv->add_incoming(next, latch);

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, iv, false);
        expect_uniform_both(analysis, condition, false);
        expect_uniform_both(analysis, next, false);
    };

    "uniformity_sync_divergent_phi_with_constant_incoming_values"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *true_block = definition->create_basic_block();
        auto *false_block = definition->create_basic_block();
        auto *merge = definition->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *condition = b.call(Type::of<bool>(),
                                 ArithmeticOp::BINARY_EQUAL, {lane, zero});
        b.cond_br(condition, true_block, false_block);
        b.set_insertion_point(true_block);
        b.br(merge);
        b.set_insertion_point(false_block);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *phi = b.phi(Type::of<uint32_t>());
        phi->add_incoming(zero, true_block);
        phi->add_incoming(one, false_block);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, condition, false);
        // Both incoming values are constants, but the merge selects per lane.
        expect_uniform_both(analysis, phi, false);
    };

    "uniformity_uniform_if_merge_phi"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *uniform_cond = kernel->create_value_argument(Type::of<bool>());
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *true_block = definition->create_basic_block();
        auto *false_block = definition->create_basic_block();
        auto *merge = definition->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);

        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(uniform_cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.br(merge);
        b.set_insertion_point(false_block);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *phi = b.phi(Type::of<uint32_t>());
        phi->add_incoming(zero, true_block);
        phi->add_incoming(one, false_block);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, uniform_cond, true);
        expect_uniform_both(analysis, phi, true);
    };

    "uniformity_transitive_nested_control_dependence"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *uniform_cond = kernel->create_value_argument(Type::of<bool>());
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *outer_true = definition->create_basic_block();
        auto *outer_false = definition->create_basic_block();
        auto *inner_true = definition->create_basic_block();
        auto *inner_false = definition->create_basic_block();
        auto *merge = definition->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *two = uint_const(m, 2u);
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *divergent_cond = b.call(Type::of<bool>(),
                                      ArithmeticOp::BINARY_EQUAL, {lane, zero});
        b.cond_br(divergent_cond, outer_true, outer_false);
        b.set_insertion_point(outer_true);
        b.cond_br(uniform_cond, inner_true, inner_false);
        b.set_insertion_point(inner_true);
        b.br(merge);
        b.set_insertion_point(inner_false);
        b.br(merge);
        b.set_insertion_point(outer_false);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *phi = b.phi(Type::of<uint32_t>());
        phi->add_incoming(zero, inner_true);
        phi->add_incoming(one, inner_false);
        phi->add_incoming(two, outer_false);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, divergent_cond, false);
        expect_uniform_both(analysis, uniform_cond, true);
        // inner_true/inner_false are transitively control-dependent on the
        // outer divergent branch even though their immediate branch is uniform.
        expect_uniform_both(analysis, phi, false);
    };

    "uniformity_explicit_block_span_matches_function_analysis"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *header = definition->create_basic_block();
        auto *body = definition->create_basic_block();
        auto *latch = definition->create_basic_block();
        auto *exit = definition->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *bound = uint_const(m, 8u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>());
        auto *condition = b.call(Type::of<bool>(),
                                 ArithmeticOp::BINARY_LESS, {iv, bound});
        b.cond_br(condition, body, exit);
        b.set_insertion_point(body);
        b.br(latch);
        b.set_insertion_point(latch);
        auto *next = b.call(Type::of<uint32_t>(),
                            ArithmeticOp::BINARY_ADD, {iv, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();
        iv->add_incoming(zero, entry);
        iv->add_incoming(next, latch);

        luisa::vector<const BasicBlock *> blocks;
        definition->traverse_basic_blocks(
            [&](const BasicBlock *block) noexcept {
                if (block != nullptr) { blocks.emplace_back(block); }
            });
        UniformityAnalysis analysis;
        analysis.analyze(kernel, luisa::span<const BasicBlock *const>{
                                     blocks.data(), blocks.size()});
        expect_uniform_both(analysis, iv, true);
        expect_uniform_both(analysis, condition, true);
        expect_uniform_both(analysis, next, true);
    };
}

// ---------------------------------------------------------------------------
// Uniform memory loads
// ---------------------------------------------------------------------------

static void reg_local_loads() {
    "uniformity_local_alloca_load_uniform_store"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *value_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *body = kernel->create_body_block();
        auto *one = uint_const(m, 1u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<uint32_t>());
        b.store(local, value_arg);
        auto *loaded = b.load(Type::of<uint32_t>(), local);
        auto *constant_store = b.alloca_local(Type::of<uint32_t>());
        b.store(constant_store, one);
        auto *constant_loaded = b.load(Type::of<uint32_t>(), constant_store);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, loaded, true);
        expect_uniform_both(analysis, constant_loaded, true);
    };

    "uniformity_local_alloca_load_divergent_value"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *body = kernel->create_body_block();
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<uint32_t>());
        b.store(local, lane);
        auto *loaded = b.load(Type::of<uint32_t>(), local);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, loaded, false);
    };

    "uniformity_local_alloca_load_divergent_store_control"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *then_block = definition->create_basic_block();
        auto *merge = definition->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *local = b.alloca_local(Type::of<uint32_t>());
        b.store(local, zero);
        auto *condition =
            b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {lane, zero});
        b.cond_br(condition, then_block, merge);
        b.set_insertion_point(then_block);
        b.store(local, one);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *loaded = b.load(Type::of<uint32_t>(), local);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        // The conditional store makes the load lane-dependent even though the
        // stored values and the entry store are uniform.
        expect_uniform_both(analysis, loaded, false);
    };

    "uniformity_local_alloca_load_divergent_index"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *value_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<uint32_t>());
        auto *gep_uniform = b.gep(Type::of<uint32_t>(), local, {zero});
        auto *gep_divergent = b.gep(Type::of<uint32_t>(), local, {lane});
        b.store(gep_uniform, value_arg);
        auto *loaded_divergent =
            b.load(Type::of<uint32_t>(), gep_divergent);
        auto *loaded_uniform = b.load(Type::of<uint32_t>(), gep_uniform);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, loaded_divergent, false);
        expect_uniform_both(analysis, loaded_uniform, true);
    };

    "uniformity_local_alloca_load_rejects_escaping_alloca"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *value_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<uint32_t>());
        b.store(local, value_arg);
        // Any non load/store/gep use of the local alloca escapes it, so
        // uniformity of loads through it cannot be proven.
        auto *escape = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {local, value_arg});
        auto *loaded = b.load(Type::of<uint32_t>(), local);
        b.return_void();
        static_cast<void>(escape);

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, loaded, false);
    };

    "uniformity_local_alloca_load_requires_a_reaching_store"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<uint32_t>());
        auto *loaded = b.load(Type::of<uint32_t>(), local);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        // Uninitialized local storage is not a uniform proof.
        expect_uniform_both(analysis, loaded, false);
    };
}

// ---------------------------------------------------------------------------
// Resource reads and queries
// ---------------------------------------------------------------------------

static void reg_resource_accesses() {
    "uniformity_resource_read_read_only_buffer"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *in_buf =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *out_buf =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *bindless =
            kernel->create_resource_argument(Type::from("bindless_array"));
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *read = b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                            {in_buf, zero});
        auto *byte_read = b.call(Type::of<uint32_t>(),
                                 ResourceReadOp::BYTE_BUFFER_READ,
                                 {in_buf, zero});
        auto *bindless_read =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BINDLESS_BUFFER_READ,
                   {bindless, zero, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out_buf, lane, one});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, read, true);
        expect_uniform_both(analysis, byte_read, true);
        expect_uniform_both(analysis, bindless_read, true);
        // is_uniform(v) must match WORKGROUP for new precision facts.
        expect(analysis.is_uniform(read));
    };

    "uniformity_resource_read_written_buffer_is_divergent"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
        XIRBuilder b;
        b.set_insertion_point(body);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, lane, one});
        auto *read_after_write =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                   {buffer, zero});
        auto *volatile_read =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_VOLATILE_READ,
                   {buffer, zero});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, read_after_write, false);
        expect_uniform_both(analysis, volatile_read, false);
    };

    "uniformity_resource_read_divergent_index_and_volatile"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *divergent_index_read =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                   {buffer, lane});
        auto *volatile_read =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_VOLATILE_READ,
                   {buffer, zero});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, divergent_index_read, false);
        expect_uniform_both(analysis, volatile_read, false);
    };

    "uniformity_resource_read_rejects_device_address_write"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        XIRBuilder b;
        b.set_insertion_point(body);
        b.call(ResourceWriteOp::DEVICE_ADDRESS_WRITE, {zero, one});
        auto *read = b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                            {buffer, zero});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, read, false);
    };

    "uniformity_resource_read_rejects_call_escape"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *callee = m.create_callable(nullptr);
        callee->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *callee_body = callee->create_body_block();
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(callee_body);
        b.return_void();
        b.set_insertion_point(body);
        b.call(nullptr, callee, {buffer});
        auto *read = b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                            {buffer, zero});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, read, false);
    };

    "uniformity_resource_read_bindless_written_is_divergent"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *bindless =
            kernel->create_resource_argument(Type::from("bindless_array"));
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *read = b.call(Type::of<uint32_t>(),
                            ResourceReadOp::BINDLESS_BUFFER_READ,
                            {bindless, zero, zero});
        b.call(ResourceWriteOp::BINDLESS_BUFFER_WRITE,
               {bindless, zero, zero, one});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, read, false);
    };

    "uniformity_resource_query_and_texture_samples"_test = [] {
        Module m;
        auto *kernel = m.create_kernel();
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *texture = kernel->create_resource_argument(
            Type::texture(Type::of<float>(), 2u));
        auto *bindless =
            kernel->create_resource_argument(Type::from("bindless_array"));
        auto *body = kernel->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);
        auto uv_value = make_float2(0.25f, 0.5f);
        auto *uv = m.create_constant(Type::of<float2>(), &uv_value);

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *buffer_size = b.call(Type::of<uint32_t>(),
                                   ResourceQueryOp::BUFFER_SIZE, {buffer});
        auto *byte_size = b.call(Type::of<uint32_t>(),
                                 ResourceQueryOp::BYTE_BUFFER_SIZE, {buffer});
        auto *texture_size = b.call(Type::of<uint2>(),
                                    ResourceQueryOp::TEXTURE2D_SIZE,
                                    {texture});
        auto *bindless_size_uniform =
            b.call(Type::of<uint32_t>(), ResourceQueryOp::BINDLESS_BUFFER_SIZE,
                   {bindless, zero, one});
        auto *bindless_size_divergent =
            b.call(Type::of<uint32_t>(), ResourceQueryOp::BINDLESS_BUFFER_SIZE,
                   {bindless, lane, one});
        auto *sample_uniform =
            b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                   {texture, uv, zero, zero});
        auto *uv_divergent = b.call(Type::of<float2>(),
                                    ArithmeticOp::AGGREGATE, {lane, lane});
        auto *sample_divergent =
            b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                   {texture, uv_divergent, zero, zero});
        auto *trace = b.call(Type::of<bool>(),
                             ResourceQueryOp::RAY_TRACING_TRACE_ANY,
                             {buffer, zero, zero});
        auto *ray_query =
            b.call(Type::of<uint32_t>(), ResourceQueryOp::RAY_TRACING_QUERY_ALL,
                   {buffer, zero, zero});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, buffer_size, true);
        expect_uniform_both(analysis, byte_size, true);
        expect_uniform_both(analysis, texture_size, true);
        expect_uniform_both(analysis, bindless_size_uniform, true);
        expect_uniform_both(analysis, bindless_size_divergent, false);
        expect_uniform_both(analysis, sample_uniform, true);
        expect_uniform_both(analysis, uv_divergent, false);
        expect_uniform_both(analysis, sample_divergent, false);
          expect_uniform_both(analysis, trace, false);
          expect_uniform_both(analysis, ray_query, false);
      };

      "uniformity_gep_atomic_and_call_clobber_resource"_test = [] {
          // A GEP-derived atomic on the resource makes a later direct read
          // potentially observe the write.
          {
              Module m;
              auto *kernel = m.create_kernel();
              auto *buffer = kernel->create_resource_argument(
                  Type::buffer(Type::of<uint32_t>()));
              auto *body = kernel->create_body_block();
              auto *zero = uint_const(m, 0u);
              auto *one = uint_const(m, 1u);
              XIRBuilder b;
              b.set_insertion_point(body);
              auto *gep = b.gep(Type::of<uint32_t>(), buffer, {zero});
              b.atomic_fetch_add(Type::of<uint32_t>(), gep, {}, one);
              auto *read = b.call(Type::of<uint32_t>(),
                                  ResourceReadOp::BUFFER_READ,
                                  {buffer, zero});
              b.return_void();
              UniformityAnalysis analysis;
              analysis.analyze(kernel);
              expect_uniform_both(analysis, read, false);
          }
          // An opaque call may write the resource without taking it as an
          // explicit argument, so surrounding reads become divergent.
          {
              Module m;
              auto *callee = m.create_callable(Type::of<uint32_t>());
              auto *callee_arg =
                  callee->create_value_argument(Type::of<uint32_t>());
              auto *callee_body = callee->create_body_block();
              auto *kernel = m.create_kernel();
              auto *buffer = kernel->create_resource_argument(
                  Type::buffer(Type::of<uint32_t>()));
              auto *body = kernel->create_body_block();
              auto *zero = uint_const(m, 0u);
              auto *one = uint_const(m, 1u);
              XIRBuilder b;
              b.set_insertion_point(callee_body);
              b.return_(callee_arg);
              b.set_insertion_point(body);
              auto *before = b.call(Type::of<uint32_t>(),
                                    ResourceReadOp::BUFFER_READ,
                                    {buffer, zero});
              auto *call = b.call(Type::of<uint32_t>(), callee, {one});
              auto *after = b.call(Type::of<uint32_t>(),
                                   ResourceReadOp::BUFFER_READ,
                                   {buffer, zero});
              b.return_void();
              UniformityAnalysis analysis;
              analysis.analyze(kernel);
              expect_uniform_both(analysis, before, false);
              expect_uniform_both(analysis, call, false);
              expect_uniform_both(analysis, after, false);
          }
      };
  }

// ---------------------------------------------------------------------------
// Interprocedural module summaries
// ---------------------------------------------------------------------------

static void reg_module_summaries() {
    "uniformity_module_all_call_sites_uniform"_test = [] {
        Module m;
        auto *one = int_const(m, 1);
        auto *callee = m.create_callable(Type::of<int32_t>());
        auto *arg = callee->create_value_argument(Type::of<int32_t>());
        auto *callee_body = callee->create_body_block();
        auto *kernel = m.create_kernel();
        auto *kernel_arg = kernel->create_value_argument(Type::of<int32_t>());
        auto *kernel_body = kernel->create_body_block();

        XIRBuilder b;
        b.set_insertion_point(callee_body);
        auto *sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                           {arg, one});
        b.return_(sum);
        b.set_insertion_point(kernel_body);
        auto *first = b.call(Type::of<int32_t>(), callee, {kernel_arg});
        auto *second = b.call(Type::of<int32_t>(), callee, {one});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        expect_uniform_both(analysis, arg, true);
        expect_uniform_both(analysis, sum, true);
        expect_uniform_both(analysis, first, true);
        expect_uniform_both(analysis, second, true);
        expect_uniform_both(analysis, kernel_arg, true);
    };

    "uniformity_module_any_divergent_call_site_taints_summary"_test = [] {
        Module m;
        auto *one = uint_const(m, 1u);
        auto *callee = m.create_callable(Type::of<uint32_t>());
        auto *arg = callee->create_value_argument(Type::of<uint32_t>());
        auto *callee_body = callee->create_body_block();
        auto *kernel = m.create_kernel();
        auto *kernel_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *kernel_body = kernel->create_body_block();
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(callee_body);
        auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {arg, one});
        b.return_(sum);
        b.set_insertion_point(kernel_body);
        auto *from_uniform = b.call(Type::of<uint32_t>(), callee, {kernel_arg});
        auto *from_divergent = b.call(Type::of<uint32_t>(), callee, {lane});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        expect_uniform_both(analysis, arg, false);
        expect_uniform_both(analysis, sum, false);
        expect_uniform_both(analysis, from_uniform, false);
        expect_uniform_both(analysis, from_divergent, false);
        expect_uniform_both(analysis, kernel_arg, true);
        expect_uniform_both(analysis, lane, false);
    };

    "uniformity_module_call_in_divergent_branch_is_divergent"_test = [] {
        Module m;
        auto *one = uint_const(m, 1u);
        auto *zero = uint_const(m, 0u);
        auto *callee = m.create_callable(Type::of<uint32_t>());
        auto *arg = callee->create_value_argument(Type::of<uint32_t>());
        auto *callee_body = callee->create_body_block();
        auto *kernel = m.create_kernel();
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *then_block = definition->create_basic_block();
        auto *else_block = definition->create_basic_block();
        auto *merge = definition->create_basic_block();
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(callee_body);
        auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {arg, one});
        b.return_(sum);
        b.set_insertion_point(entry);
        auto *condition =
            b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {lane, zero});
        b.cond_br(condition, then_block, else_block);
        b.set_insertion_point(then_block);
        auto *call = b.call(Type::of<uint32_t>(), callee, {zero});
        b.br(merge);
        b.set_insertion_point(else_block);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        // The call-site block is control-divergent, so even a constant argument
        // does not make the callee parameter, return or call result uniform.
        expect_uniform_both(analysis, arg, false);
        expect_uniform_both(analysis, sum, false);
        expect_uniform_both(analysis, call, false);
    };

    "uniformity_module_call_in_uniform_branch_is_uniform"_test = [] {
        Module m;
        auto *one = uint_const(m, 1u);
        auto *zero = uint_const(m, 0u);
        auto *callee = m.create_callable(Type::of<uint32_t>());
        auto *arg = callee->create_value_argument(Type::of<uint32_t>());
        auto *callee_body = callee->create_body_block();
        auto *kernel = m.create_kernel();
        auto *uniform_condition = kernel->create_value_argument(Type::of<bool>());
        auto *definition = kernel->definition();
        auto *entry = kernel->create_body_block();
        auto *then_block = definition->create_basic_block();
        auto *else_block = definition->create_basic_block();
        auto *merge = definition->create_basic_block();

        XIRBuilder b;
        b.set_insertion_point(callee_body);
        auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {arg, one});
        b.return_(sum);
        b.set_insertion_point(entry);
        b.cond_br(uniform_condition, then_block, else_block);
        b.set_insertion_point(then_block);
        auto *call = b.call(Type::of<uint32_t>(), callee, {zero});
        b.br(merge);
        b.set_insertion_point(else_block);
        b.br(merge);
        b.set_insertion_point(merge);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        expect_uniform_both(analysis, arg, true);
        expect_uniform_both(analysis, sum, true);
        expect_uniform_both(analysis, call, true);
    };

    "uniformity_module_unused_callable_stays_divergent"_test = [] {
        Module m;
        auto *one = uint_const(m, 1u);
        auto *unused = m.create_callable(Type::of<uint32_t>());
        auto *arg = unused->create_value_argument(Type::of<uint32_t>());
        auto *unused_body = unused->create_body_block();
        auto *kernel = m.create_kernel();
        auto *kernel_body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(unused_body);
        auto *sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                           {arg, one});
        b.return_(sum);
        b.set_insertion_point(kernel_body);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        // No reachable call site means no argument-uniformity proof.
        expect_uniform_both(analysis, arg, false);
        expect_uniform_both(analysis, sum, false);
    };

    "uniformity_module_nested_callable_chain"_test = [] {
        Module m;
        auto *one = uint_const(m, 1u);
        auto *leaf = m.create_callable(Type::of<uint32_t>());
        auto *leaf_arg = leaf->create_value_argument(Type::of<uint32_t>());
        auto *leaf_body = leaf->create_body_block();
        auto *mid = m.create_callable(Type::of<uint32_t>());
        auto *mid_arg = mid->create_value_argument(Type::of<uint32_t>());
        auto *mid_body = mid->create_body_block();
        auto *kernel = m.create_kernel();
        auto *kernel_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *kernel_body = kernel->create_body_block();

        XIRBuilder b;
        b.set_insertion_point(leaf_body);
        auto *leaf_sum = b.call(Type::of<uint32_t>(),
                                ArithmeticOp::BINARY_ADD, {leaf_arg, one});
        b.return_(leaf_sum);
        b.set_insertion_point(mid_body);
        auto *mid_call = b.call(Type::of<uint32_t>(), leaf, {mid_arg});
        b.return_(mid_call);
        b.set_insertion_point(kernel_body);
        auto *top_call = b.call(Type::of<uint32_t>(), mid, {kernel_arg});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        expect_uniform_both(analysis, leaf_arg, true);
        expect_uniform_both(analysis, leaf_sum, true);
        expect_uniform_both(analysis, mid_arg, true);
        expect_uniform_both(analysis, mid_call, true);
        expect_uniform_both(analysis, top_call, true);
    };

    "uniformity_module_reanalysis_clears_module_facts"_test = [] {
        Module m;
        auto *one = int_const(m, 1);
        auto *callee = m.create_callable(Type::of<int32_t>());
        auto *arg = callee->create_value_argument(Type::of<int32_t>());
        auto *callee_body = callee->create_body_block();
        auto *kernel = m.create_kernel();
        auto *kernel_arg = kernel->create_value_argument(Type::of<int32_t>());
        auto *kernel_body = kernel->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(callee_body);
        auto *sum = b.call(Type::of<int32_t>(), ArithmeticOp::BINARY_ADD,
                           {arg, one});
        b.return_(sum);
        b.set_insertion_point(kernel_body);
        auto *call = b.call(Type::of<int32_t>(), callee, {kernel_arg});
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        expect_uniform_both(analysis, arg, true);
        expect_uniform_both(analysis, sum, true);
        expect_uniform_both(analysis, call, true);

        analysis.analyze(callee);
        expect_uniform_both(analysis, kernel_arg, false);
        expect_uniform_both(analysis, arg, false);
        expect_uniform_both(analysis, sum, false);
        expect_uniform_both(analysis, call, false);
        expect_uniform_both(analysis, one, true);
    };
}

// ---------------------------------------------------------------------------
// Structured CFG fallback
// ---------------------------------------------------------------------------

static void reg_structured_fallback() {
    "uniformity_structured_divergent_if_is_conservative"_test = [] {
        Module m;
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *callee = m.create_callable(Type::of<uint32_t>());
        auto *callee_arg = callee->create_value_argument(Type::of<uint32_t>());
        auto *callee_body = callee->create_body_block();
        auto *kernel = m.create_kernel();
        auto *kernel_arg = kernel->create_value_argument(Type::of<uint32_t>());
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *body = kernel->create_body_block();
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(callee_body);
        auto *callee_sum = b.call(Type::of<uint32_t>(),
                                  ArithmeticOp::BINARY_ADD,
                                  {callee_arg, one});
        b.return_(callee_sum);

        b.set_insertion_point(body);
        auto *entry_read =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                   {buffer, zero});
        auto *condition =
            b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {lane, zero});
        auto *if_inst = b.if_(condition);
        auto *then_block = if_inst->create_true_block();
        auto *else_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();

        b.set_insertion_point(then_block);
        auto *arm_sum = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                               {kernel_arg, one});
        auto *arm_read =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                   {buffer, zero});
        auto *arm_call =
            b.call(Type::of<uint32_t>(), callee, {one});
        auto *shared = b.alloca_shared(Type::of<uint32_t>());
        auto *local = b.alloca_local(Type::of<uint32_t>());
        b.store(local, one);
        auto *local_load = b.load(Type::of<uint32_t>(), local);
        b.br(merge);

        b.set_insertion_point(else_block);
        b.br(merge);

        b.set_insertion_point(merge);
        auto *merge_phi = b.phi(Type::of<uint32_t>());
        merge_phi->add_incoming(arm_sum, then_block);
        merge_phi->add_incoming(zero, else_block);
        b.return_void();

    UniformityAnalysis analysis;
    analysis.analyze(kernel);
    // The opaque call in the then-arm may write any resource (C15), so the
    // buffer read is not provably uniform here.
    expect_uniform_both(analysis, entry_read, false);
    expect_uniform_both(analysis, kernel_arg, true);
    expect_uniform_both(analysis, arm_sum, true);
    expect_uniform_both(analysis, shared, true);
    // Structured fallback: no MemorySSA/PHI optimism, and a divergent
    // structured branch makes arm blocks conservatively control-divergent.
    expect_uniform_both(analysis, arm_read, false);
    expect_uniform_both(analysis, local_load, false);
    expect_uniform_both(analysis, merge_phi, false);

    analysis.analyze_module(&m);
    // In module mode, FunctionAttrsAnalysis proves `callee` is pure, so
    // `entry_read` in the uniform entry block remains provably uniform.
    expect_uniform_both(analysis, entry_read, true);
    expect_uniform_both(analysis, arm_sum, true);
        expect_uniform_both(analysis, callee_arg, false);
        expect_uniform_both(analysis, callee_sum, false);
        expect_uniform_both(analysis, arm_call, false);
    };

    "uniformity_structured_multihop_divergent_chain"_test = [] {
        // Regression guard for structured-CFG worklist propagation: multi-hop
        // arithmetic chains rooted at a divergent value must all converge to
        // divergent regardless of LIFO/reverse evaluation order.
        Module m;
        auto *one = uint_const(m, 1u);
        auto *two = uint_const(m, 2u);
        auto *kernel = m.create_kernel();
        auto *uniform_cond = kernel->create_value_argument(Type::of<bool>());
        auto *body = kernel->create_body_block();
        auto *tid = m.create_dispatch_id();

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *tid_x = b.call(Type::of<uint32_t>(), ArithmeticOp::EXTRACT,
                             {tid, uint_const(m, 0u)});
        auto *hop1 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {tid_x, one});
        auto *hop2 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                            {hop1, one});
        auto *hop3 = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_MUL,
                            {hop2, two});
        auto *if_inst = b.if_(uniform_cond);
        auto *then_block = if_inst->create_true_block();
        auto *else_block = if_inst->create_false_block();
        auto *merge_block = if_inst->create_merge_block();
        b.set_insertion_point(then_block);
        auto *in_arm = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {hop3, one});
        b.br(merge_block);
        b.set_insertion_point(else_block);
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, tid_x, false);
        expect_uniform_both(analysis, hop1, false);
        expect_uniform_both(analysis, hop2, false);
        expect_uniform_both(analysis, hop3, false);
        expect_uniform_both(analysis, in_arm, false);
    };

    "uniformity_structured_uniform_if_keeps_uniform_calls"_test = [] {
        Module m;
        auto *zero = uint_const(m, 0u);
        auto *one = uint_const(m, 1u);
        auto *callee = m.create_callable(Type::of<uint32_t>());
        auto *callee_arg = callee->create_value_argument(Type::of<uint32_t>());
        auto *callee_body = callee->create_body_block();
        auto *kernel = m.create_kernel();
        auto *uniform_condition = kernel->create_value_argument(Type::of<bool>());
        auto *body = kernel->create_body_block();

        XIRBuilder b;
        b.set_insertion_point(callee_body);
        auto *callee_sum = b.call(Type::of<uint32_t>(),
                                  ArithmeticOp::BINARY_ADD,
                                  {callee_arg, one});
        b.return_(callee_sum);

        b.set_insertion_point(body);
        auto *if_inst = b.if_(uniform_condition);
        auto *then_block = if_inst->create_true_block();
        auto *else_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        b.set_insertion_point(then_block);
        auto *call = b.call(Type::of<uint32_t>(), callee, {one});
        auto *local = b.alloca_local(Type::of<uint32_t>());
        b.store(local, one);
        auto *local_load = b.load(Type::of<uint32_t>(), local);
        b.br(merge);
        b.set_insertion_point(else_block);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *merge_phi = b.phi(Type::of<uint32_t>());
        merge_phi->add_incoming(call, then_block);
        merge_phi->add_incoming(zero, else_block);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze_module(&m);
        // A uniform structured branch does not poison control-uniformity.
        expect_uniform_both(analysis, callee_arg, true);
        expect_uniform_both(analysis, callee_sum, true);
        expect_uniform_both(analysis, call, true);
        // Structured PHI/load optimism remains disabled conservatively.
        expect_uniform_both(analysis, local_load, false);
        expect_uniform_both(analysis, merge_phi, false);
    };

    "uniformity_structured_loop_smoke"_test = [] {
        Module m;
        auto *zero = uint_const(m, 0u);
        auto *kernel = m.create_kernel();
        auto *buffer =
            kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *body = kernel->create_body_block();
        auto *lane =
            m.create_special_register(DerivedSpecialRegisterTag::WARP_LANE_ID);

        XIRBuilder b;
        b.set_insertion_point(body);
        auto *entry_read =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                   {buffer, zero});
        auto *loop = b.simple_loop();
        auto *loop_body = loop->create_body_block();
        auto *loop_merge = loop->create_merge_block();

        b.set_insertion_point(loop_body);
        auto *condition =
            b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {lane, zero});
        auto *if_inst = b.if_(condition);
        auto *then_block = if_inst->create_true_block();
        auto *else_block = if_inst->create_false_block();
        auto *if_merge = if_inst->create_merge_block();
        b.set_insertion_point(then_block);
        b.br(if_merge);
        b.set_insertion_point(else_block);
        b.br(if_merge);
        b.set_insertion_point(if_merge);
        auto *loop_read =
            b.call(Type::of<uint32_t>(), ResourceReadOp::BUFFER_READ,
                   {buffer, zero});
        b.break_(loop_merge);

        b.set_insertion_point(loop_merge);
        b.return_void();

        UniformityAnalysis analysis;
        analysis.analyze(kernel);
        expect_uniform_both(analysis, entry_read, true);
        expect_uniform_both(analysis, loop_read, false);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_seeds();
    reg_control_dependence();
    reg_local_loads();
    reg_resource_accesses();
    reg_module_summaries();
    reg_structured_fallback();
    return 0;
}
