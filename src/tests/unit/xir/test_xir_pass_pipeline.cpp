// Test for XIR pass-pipeline ordering, nesting, fixed points, and failure propagation.

#include "ut/ut.hpp"
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/module.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/verifier.h>
#include <luisa/core/stl/vector.h>

using luisa::compute::Type;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void collect_leaf_names(const PassPipeline::Stats::Record &record,
                        luisa::vector<luisa::string> &out) {
    if (record.children.empty()) {
        out.emplace_back(record.name);
    } else {
        for (auto &&child : record.children) {
            collect_leaf_names(child, out);
        }
    }
}

[[nodiscard]] luisa::vector<luisa::string> collect_leaf_names(
    const PassPipeline::Stats &stats) {
    luisa::vector<luisa::string> names;
    for (auto &&record : stats.records) {
        collect_leaf_names(record, names);
    }
    return names;
}

[[nodiscard]] bool has_leaf(const PassPipeline::Stats &stats,
                            luisa::string_view name) {
    auto names = collect_leaf_names(stats);
    for (auto &&candidate : names) {
        if (luisa::string_view{candidate} == name) { return true; }
    }
    return false;
}

[[nodiscard]] bool record_changed(const PassPipeline::Stats::Record &record) {
    if (record.changed) { return true; }
    for (auto &&child : record.children) {
        if (record_changed(child)) { return true; }
    }
    return false;
}

[[nodiscard]] bool any_changed(const PassPipeline::Stats &stats) {
    for (auto &&record : stats.records) {
        if (record_changed(record)) { return true; }
    }
    return false;
}

[[nodiscard]] const PassPipeline::Stats::Record *find_leaf_record(
    const PassPipeline::Stats::Record &record, luisa::string_view name) {
    if (record.children.empty()) {
        return luisa::string_view{record.name} == name ? &record : nullptr;
    }
    for (auto &&child : record.children) {
        if (auto *found = find_leaf_record(child, name)) { return found; }
    }
    return nullptr;
}

[[nodiscard]] const PassPipeline::Stats::Record *find_leaf_record(
    const PassPipeline::Stats &stats, luisa::string_view name) {
    for (auto &&record : stats.records) {
        if (auto *found = find_leaf_record(record, name)) { return found; }
    }
    return nullptr;
}

[[nodiscard]] uint64_t report_value(const PassReport &report,
                                    luisa::string_view key) {
    for (auto &&entry : report.entries()) {
        if (luisa::string_view{entry.key} == key) { return entry.value; }
    }
    return 0u;
}

[[nodiscard]] luisa::unique_ptr<Module> make_representative_plain_cfg_module() {
    auto module = luisa::make_unique<Module>();
    auto *kernel = module->create_kernel();
    auto *def = kernel->definition();
    auto *entry = kernel->create_body_block();
    auto *header = def->create_basic_block();
    auto *body = def->create_basic_block();
    auto *exit = def->create_basic_block();
    auto *a = kernel->create_value_argument(Type::of<int>());
    auto *b = kernel->create_value_argument(Type::of<int>());
    auto *divisor = kernel->create_value_argument(Type::of<int>());
    auto *zero_u = module->create_constant_zero(Type::of<uint32_t>());
    auto *one_u = module->create_constant_one(Type::of<uint32_t>());
    uint32_t bound_value = 16u;
    auto *bound = module->create_constant(Type::of<uint32_t>(), &bound_value);
    auto *zero_i = module->create_constant_zero(Type::of<int>());
    XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *iv = builder.phi(Type::of<uint32_t>());
    auto *condition = builder.call(Type::of<bool>(),
                                   ArithmeticOp::BINARY_LESS, {iv, bound});
    builder.cond_br(condition, body, exit);
    builder.set_insertion_point(body);
    auto *invariant = builder.call(Type::of<int>(),
                                   ArithmeticOp::BINARY_MUL, {a, b});
    auto *duplicate = builder.call(Type::of<int>(),
                                   ArithmeticOp::BINARY_MUL, {a, b});
    auto *identity = builder.call(Type::of<int>(),
                                  ArithmeticOp::BINARY_ADD, {invariant, zero_i});
    auto *quotient = builder.call(Type::of<int>(),
                                  ArithmeticOp::BINARY_DIV, {a, divisor});
    auto *remainder = builder.call(Type::of<int>(),
                                   ArithmeticOp::BINARY_MOD, {a, divisor});
    auto *bump = builder.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD, {iv, one_u});
    builder.br(header);
    builder.set_insertion_point(exit);
    builder.return_void();
    iv->add_incoming(zero_u, entry);
    iv->add_incoming(bump, body);
    static_cast<void>(duplicate);
    static_cast<void>(identity);
    static_cast<void>(quotient);
    static_cast<void>(remainder);
    return module;
}

[[nodiscard]] luisa::unique_ptr<Module> make_counted_write_loop_module(
    uint32_t trip_count) {
    auto module = luisa::make_unique<Module>();
    auto *kernel = module->create_kernel();
    auto *def = kernel->definition();
    auto *buffer = kernel->create_resource_argument(Type::buffer(nullptr));
    auto *entry = kernel->create_body_block();
    auto *header = def->create_basic_block();
    auto *body = def->create_basic_block();
    auto *exit = def->create_basic_block();
    auto *zero = module->create_constant_zero(Type::of<uint32_t>());
    auto *one = module->create_constant_one(Type::of<uint32_t>());
    uint32_t bound_value = trip_count;
    auto *bound = module->create_constant(Type::of<uint32_t>(), &bound_value);
    XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *iv = builder.phi(Type::of<uint32_t>());
    auto *condition = builder.call(Type::of<bool>(),
                                   ArithmeticOp::BINARY_LESS, {iv, bound});
    builder.cond_br(condition, body, exit);
    builder.set_insertion_point(body);
    // A side-effecting buffer write keeps the loop alive through loop-deletion.
    static_cast<void>(builder.call(ResourceWriteOp::BYTE_BUFFER_WRITE,
                                   {buffer, iv, iv}));
    auto *bump = builder.call(Type::of<uint32_t>(),
                              ArithmeticOp::BINARY_ADD, {iv, one});
    builder.br(header);
    builder.set_insertion_point(exit);
    builder.return_void();
    iv->add_incoming(zero, entry);
    iv->add_incoming(bump, body);
    return module;
}

[[nodiscard]] luisa::unique_ptr<Module> make_iv_local_array_loop_module(
    uint32_t trip_count) {
    auto module = luisa::make_unique<Module>();
    auto *kernel = module->create_kernel();
    auto *def = kernel->definition();
    auto *entry = kernel->create_body_block();
    auto *header = def->create_basic_block();
    auto *body = def->create_basic_block();
    auto *exit = def->create_basic_block();
    auto *zero = module->create_constant_zero(Type::of<uint32_t>());
    auto *one = module->create_constant_one(Type::of<uint32_t>());
    uint32_t bound_value = trip_count;
    auto *bound = module->create_constant(Type::of<uint32_t>(), &bound_value);
    auto *array_type = Type::array(Type::of<uint32_t>(), trip_count);
    XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *alloca = builder.alloca_local(array_type);
    builder.br(header);
    builder.set_insertion_point(header);
    auto *iv = builder.phi(Type::of<uint32_t>());
    auto *condition = builder.call(Type::of<bool>(),
                                   ArithmeticOp::BINARY_LESS, {iv, bound});
    builder.cond_br(condition, body, exit);
    builder.set_insertion_point(body);
    auto *gep = builder.gep(Type::of<uint32_t>(), alloca, {iv});
    auto *loaded = builder.load(Type::of<uint32_t>(), gep);
    auto *next_value = builder.call(Type::of<uint32_t>(),
                                    ArithmeticOp::BINARY_ADD,
                                    {loaded, iv});
    builder.store(gep, next_value);
    auto *bump = builder.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {iv, one});
    builder.br(header);
    builder.set_insertion_point(exit);
    builder.return_void();
    iv->add_incoming(zero, entry);
    iv->add_incoming(bump, body);
    return module;
}

[[nodiscard]] luisa::unique_ptr<Module> make_representative_structured_module() {
    auto module = luisa::make_unique<Module>();
    auto *kernel = module->create_kernel();
    auto *a = kernel->create_value_argument(Type::of<int>());
    auto *b = kernel->create_value_argument(Type::of<int>());
    auto *body = kernel->create_body_block();
    auto *true_const = module->create_constant_one(Type::of<bool>());
    auto *zero_i = module->create_constant_zero(Type::of<int>());
    XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *loop = builder.loop();
    auto *prep = loop->create_prepare_block();
    auto *lbody = loop->create_body_block();
    auto *upd = loop->create_update_block();
    auto *merge = loop->create_merge_block();
    builder.set_insertion_point(prep);
    builder.cond_br(true_const, lbody, merge);
    builder.set_insertion_point(lbody);
    auto *invariant = builder.call(Type::of<int>(),
                                   ArithmeticOp::BINARY_ADD, {a, b});
    auto *duplicate = builder.call(Type::of<int>(),
                                   ArithmeticOp::BINARY_ADD, {a, b});
    auto *identity = builder.call(Type::of<int>(),
                                  ArithmeticOp::BINARY_ADD, {invariant, zero_i});
    builder.br(upd);
    builder.set_insertion_point(upd);
    builder.cond_br(true_const, prep, merge);
    builder.set_insertion_point(merge);
    builder.return_void();
    static_cast<void>(duplicate);
    static_cast<void>(identity);
    return module;
}

}// namespace

int main() {

    "empty_pipeline"_test = [] {
        PassPipeline p;
        expect(p.empty());
        expect(p.size() == 0u);
        Module m;
        auto stats = p.run(&m);
        expect(stats.records.empty());
    };

    "single_pass"_test = [] {
        PassPipeline p;
        p.add("noop", [](Module *, PassReport &) { return false; });
        expect(!p.empty());
        expect(p.size() == 1u);
        Module m;
        auto stats = p.run(&m);
        expect(stats.records.size() == 1u);
        expect(stats.records[0].name == "noop");
        expect(stats.records[0].invocations == 1u);
        expect(!stats.records[0].changed);
        expect(stats.records[0].children.empty());
    };

    "pass_reports_changed"_test = [] {
        PassPipeline p;
        p.add("always_changes", [](Module *, PassReport &) { return true; });
        Module m;
        auto stats = p.run(&m);
        expect(stats.records[0].changed);
    };

    "multiple_passes_ordered"_test = [] {
        luisa::vector<int> order;
        PassPipeline p;
        p.add("first", [&](Module *, PassReport &) { order.push_back(1); return false; });
        p.add("second", [&](Module *, PassReport &) { order.push_back(2); return false; });
        p.add("third", [&](Module *, PassReport &) { order.push_back(3); return false; });
        Module m;
        auto stats = p.run(&m);
        expect(stats.records.size() == 3u);
        expect(order.size() == 3u);
        expect(order[0] == 1);
        expect(order[1] == 2);
        expect(order[2] == 3);
    };

    "fixed_point_converges"_test = [] {
        int counter = 0;
        PassPipeline sub;
        sub.add("countdown", [&](Module *, PassReport &) {
            counter++;
            return counter < 3;
        });
        PassPipeline p;
        p.add_fixed_point("converge", std::move(sub), 64u);
        Module m;
        auto stats = p.run(&m);
        expect(counter == 3);
        expect(stats.records.size() == 1u);
        expect(stats.records[0].name == "converge");
        expect(stats.records[0].invocations == 3u);
        expect(stats.records[0].changed);
        expect(stats.records[0].converged);
        expect(!stats.records[0].iteration_limit_reached);
        expect(stats.succeeded());
        expect(stats.records[0].children.size() == 1u);
        expect(stats.records[0].children[0].name == "countdown");
        expect(stats.records[0].children[0].invocations == 3u);
    };

    "fixed_point_respects_max_iterations"_test = [] {
        int counter = 0;
        PassPipeline sub;
        sub.add("infinite", [&](Module *, PassReport &) {
            counter++;
            return true;
        });
        PassPipeline p;
        p.add_fixed_point("bounded", std::move(sub), 5u);
        Module m;
        auto stats = p.run(&m);
        expect(counter == 5);
        expect(stats.records.size() == 1u);
        expect(stats.records[0].invocations == 5u);
        expect(!stats.records[0].converged);
        expect(stats.records[0].iteration_limit_reached);
        expect(!stats.records[0].succeeded());
        expect(!stats.succeeded());
    };

    "fixed_point_zero_budget_is_reported_not_silently_converged"_test = [] {
        auto invoked = false;
        PassPipeline sub;
        sub.add("unreachable", [&](Module *, PassReport &) {
            invoked = true;
            return false;
        });
        PassPipeline p;
        p.add_fixed_point("zero-budget", std::move(sub), 0u);
        Module m;
        auto stats = p.run(&m);
        expect(!invoked);
        expect(stats.records.size() == 1u);
        expect(stats.records[0].invocations == 0u);
        expect(!stats.records[0].converged);
        expect(stats.records[0].iteration_limit_reached);
        expect(!stats.succeeded());
    };

    "one_shot_sequence_can_change_without_false_nonconvergence"_test = [] {
        auto invocations = 0u;
        PassPipeline sub;
        sub.add("change-once", [&](Module *, PassReport &) {
            ++invocations;
            return true;
        });
        PassPipeline p;
        p.add_sequence("one-shot", std::move(sub));
        Module m;
        auto stats = p.run(&m);
        expect(invocations == 1u);
        expect(stats.records.size() == 1u);
        expect(stats.records[0].changed);
        expect(stats.records[0].converged);
        expect(!stats.records[0].iteration_limit_reached);
        expect(stats.succeeded());
    };

    "real_dce_pass_wrapper"_test = [] {
        PassPipeline p;
        p.add("dce", [](Module *m, PassReport &r) {
            auto info = dce_pass_run_on_module(m);
            r.set("removed_inst", info.removed_inst_count);
            r.set("removed_block", info.removed_block_count);
            return info.removed_inst_count > 0 || info.removed_block_count > 0;
        });
        Module m;
        auto stats = p.run(&m);
        expect(stats.records.size() == 1u);
        expect(stats.records[0].name == "dce");
        expect(!stats.records[0].changed);
    };

    "stats_timing"_test = [] {
        PassPipeline p;
        p.add("sleep_pass", [](Module *, PassReport &) {
            volatile int x = 0;
            for (int i = 0; i < 100000; ++i) x += i;
            (void)x;
            return false;
        });
        Module m;
        auto stats = p.run(&m);
        expect(stats.total_ms > 0.0);
        expect(stats.records[0].elapsed_ms > 0.0);
    };

    "stats_log"_test = [] {
        int counter = 0;
        PassPipeline sub;
        sub.add("inner_a", [&](Module *, PassReport &) { counter++; return counter < 2; });
        sub.add("inner_b", [&](Module *, PassReport &) { return false; });
        PassPipeline p;
        p.add("outer_pass", [](Module *, PassReport &r) {
            r.set("foo_count", 42u);
            r.set("bar_count", 7u);
            return true;
        });
        p.add_fixed_point("group", std::move(sub), 10u);
        Module m;
        auto stats = p.run(&m);
        stats.log("test_pipeline");
        expect(stats.records.size() == 2u);
        expect(stats.records[1].children.size() == 2u);
        expect(stats.records[0].report.entries().size() == 2u);
    };

    "stats_own_pass_names"_test = [] {
        Module m;
        auto stats = [&] {
            PassPipeline pipeline;
            pipeline.add("owned-name", [](Module *, PassReport &) { return false; });
            return pipeline.run(&m);
        }();
        expect(stats.records.size() == 1u);
        expect(stats.records[0].name == "owned-name");
    };

    "nested_fixed_point_groups"_test = [] {
        Module m;
        uint32_t invocations = 0u;
        PassPipeline leaf;
        leaf.add("leaf", [&](Module *, PassReport &) {
            invocations++;
            return invocations < 2u;
        });
        PassPipeline middle;
        middle.add_fixed_point("inner", std::move(leaf), 4u);
        PassPipeline pipeline;
        pipeline.add_fixed_point("outer", std::move(middle), 4u);
        auto stats = pipeline.run(&m);
        expect(invocations == 3u);
        expect(stats.records.size() == 1u);
        expect(stats.records[0].children.size() == 1u);
        expect(stats.records[0].children[0].children.size() == 1u);
        expect(stats.records[0].children[0].children[0].name == "leaf");
        expect(stats.records[0].children[0].children[0].invocations == 3u);
    };

    "factory_basic_optimization"_test = [] {
        auto p = create_basic_optimization_pipeline({.enable_fast_math = false});
        expect(!p.empty());
        Module m;
        auto stats = p.run(&m);
        expect(stats.records.size() == p.size());
        for (auto &&record : stats.records) {
            expect(record.name != "loop-fusion");
        }
        expect(has_leaf(stats, "promote-ref-arg"));
        expect(has_leaf(stats, "arg-promotion"));
        auto names = collect_leaf_names(stats);
        auto promote_index = SIZE_MAX;
        auto arg_promotion_index = SIZE_MAX;
        for (size_t i = 0u; i < names.size(); ++i) {
            if (names[i] == "promote-ref-arg") { promote_index = i; }
            if (names[i] == "arg-promotion") { arg_promotion_index = i; }
        }
        expect(promote_index != SIZE_MAX);
        expect(arg_promotion_index != SIZE_MAX);
        if (promote_index != SIZE_MAX && arg_promotion_index != SIZE_MAX) {
            expect(promote_index < arg_promotion_index);
        }
    };

    "factory_ssa_optimization_excludes_unsafe_loop_transforms"_test = [] {
        auto p = create_ssa_optimization_pipeline({.enable_fast_math = false});
        expect(!p.empty());
        Module m;
        auto stats = p.run(&m);
        expect(stats.records.size() == p.size());
        expect(stats.succeeded());
        // Structured-CFG-only loop transforms stay opt-in, but plain-CFG
        // induction simplification and block-local SLP vectorization are wired.
        expect(!has_leaf(stats, "loop-fusion"));
        expect(!has_leaf(stats, "loop-vectorization"));
        expect(has_leaf(stats, "indvar-simplify"));
        expect(has_leaf(stats, "slp-vectorization"));
        expect(has_leaf(stats, "licm"));
        expect(has_leaf(stats, "early-cse"));
        expect(has_leaf(stats, "separate-const-offset-from-gep"));
        expect(has_leaf(stats, "slsr"));
        expect(has_leaf(stats, "nary-reassociate"));
        expect(has_leaf(stats, "adce"));
        expect(has_leaf(stats, "speculative-execution"));
        expect(has_leaf(stats, "jump-threading"));
        expect(has_leaf(stats, "ipsccp"));
        expect(has_leaf(stats, "func-specialization"));
    };

    "factory_ssa_optimization_interprocedural_toggles_and_order"_test = [] {
        Module m;
        auto default_pipeline = create_ssa_optimization_pipeline({.enable_fast_math = false});
        auto default_stats = default_pipeline.run(&m);
        expect(default_stats.succeeded());
        expect(has_leaf(default_stats, "ipsccp"));
        expect(has_leaf(default_stats, "func-specialization"));
        expect(has_leaf(default_stats, "assume-simplify"));
        // The interprocedural passes and assume-simplify run directly before
        // the `ssa-simplify` fixed-point group, in declaration order.
        auto ipsccp_index = SIZE_MAX;
        auto func_spec_index = SIZE_MAX;
        auto assume_simplify_index = SIZE_MAX;
        auto simplify_index = SIZE_MAX;
        for (size_t i = 0u; i < default_stats.records.size(); ++i) {
            auto &&record = default_stats.records[i];
            if (record.name == "ipsccp") { ipsccp_index = i; }
            if (record.name == "func-specialization") { func_spec_index = i; }
            if (record.name == "assume-simplify") { assume_simplify_index = i; }
            if (record.name == "ssa-simplify") { simplify_index = i; }
        }
        expect(ipsccp_index != SIZE_MAX);
        expect(func_spec_index != SIZE_MAX);
        expect(assume_simplify_index != SIZE_MAX);
        expect(simplify_index != SIZE_MAX);
        if (ipsccp_index != SIZE_MAX && func_spec_index != SIZE_MAX &&
            assume_simplify_index != SIZE_MAX && simplify_index != SIZE_MAX) {
            expect(ipsccp_index < func_spec_index);
            expect(func_spec_index < assume_simplify_index);
            expect(assume_simplify_index + 1u == simplify_index);
        }

        auto disabled_pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .enable_ipsccp = false,
             .enable_func_specialization = false,
             .enable_assume_simplify = false});
        auto disabled_stats = disabled_pipeline.run(&m);
        expect(disabled_stats.succeeded());
        expect(!has_leaf(disabled_stats, "ipsccp"));
        expect(!has_leaf(disabled_stats, "func-specialization"));
        expect(!has_leaf(disabled_stats, "assume-simplify"));
        expect(!has_leaf(disabled_stats, "assume-simplify-strip"));
    };

    "factory_ssa_optimization_wave_atomic_optimizer_option"_test = [] {
        Module m;
        auto disabled = create_ssa_optimization_pipeline(
            {.enable_fast_math = false});
        auto disabled_stats = disabled.run(&m);
        expect(disabled_stats.succeeded());
        expect(!has_leaf(disabled_stats, "wave-atomic-optimizer"));

        auto enabled = create_ssa_optimization_pipeline(
            {.enable_fast_math = true,
             .enable_wave_atomic_optimizer = true});
        auto enabled_stats = enabled.run(&m);
        expect(enabled_stats.succeeded());
        expect(has_leaf(enabled_stats, "wave-atomic-optimizer"));
        // The wave atomic pass runs inside `ssa-finalize`, right before the
        // final DCE leaf.
        auto check_finalize_order = [](auto &&self,
                                       const PassPipeline::Stats::Record &record) -> void {
            for (auto &&child : record.children) {
                if (child.name == "ssa-finalize") {
                    auto wave_index = SIZE_MAX;
                    auto strip_index = SIZE_MAX;
                    auto final_dce_index = SIZE_MAX;
                    for (size_t i = 0u; i < child.children.size(); ++i) {
                        if (child.children[i].name == "wave-atomic-optimizer" &&
                            wave_index == SIZE_MAX) {
                            wave_index = i;
                        }
                        if (child.children[i].name == "assume-simplify-strip" &&
                            strip_index == SIZE_MAX) {
                            strip_index = i;
                        }
                        if (child.children[i].name == "dce") {
                            final_dce_index = i;
                        }
                    }
                    expect(wave_index != SIZE_MAX);
                    expect(strip_index != SIZE_MAX);
                    expect(final_dce_index != SIZE_MAX);
                    expect(wave_index + 1u == strip_index);
                    expect(strip_index + 1u == final_dce_index);
                }
                self(self, child);
            }
        };
        for (auto &&record : enabled_stats.records) {
            check_finalize_order(check_finalize_order, record);
        }
    };

    "factory_ssa_optimization_respects_options"_test = [] {
        Module m;
        auto p = create_ssa_optimization_pipeline(
            {.enable_fast_math = true,
             .enable_loop_rotation = false,
             .enable_if_conversion = false,
             .enable_vector_fusion = false});
        auto stats = p.run(&m);
        expect(stats.succeeded());
        expect(has_leaf(stats, "licm"));
        expect(has_leaf(stats, "early-cse"));
        expect(has_leaf(stats, "cvp"));
        expect(has_leaf(stats, "reassociate"));
        expect(has_leaf(stats, "separate-const-offset-from-gep"));
        expect(has_leaf(stats, "slsr"));
        expect(has_leaf(stats, "nary-reassociate"));
        expect(has_leaf(stats, "select-factor"));
        expect(has_leaf(stats, "speculative-execution"));
        expect(has_leaf(stats, "jump-threading"));
        expect(!has_leaf(stats, "loop-rotation"));
        expect(!has_leaf(stats, "if-conversion"));
        expect(!has_leaf(stats, "slp-vectorization"));
        expect(!has_leaf(stats, "fuse-consecutive-buffer-reads"));

        auto disabled = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .enable_speculative_execution = false,
             .enable_if_conversion = false,
             .enable_jump_threading = false});
        auto disabled_stats = disabled.run(&m);
        expect(disabled_stats.succeeded());
        expect(!has_leaf(disabled_stats, "speculative-execution"));
        expect(!has_leaf(disabled_stats, "if-conversion"));
        expect(!has_leaf(disabled_stats, "jump-threading"));

        auto threaded = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .enable_jump_threading = true});
        auto threaded_stats = threaded.run(&m);
        expect(threaded_stats.succeeded());
        expect(has_leaf(threaded_stats, "jump-threading"));
        expect(has_leaf(threaded_stats, "adce"));

        auto downstream = create_ssa_optimization_pipeline(
            {.enable_fast_math = true,
             .target_has_downstream_llvm_opt = true});
        auto downstream_stats = downstream.run(&m);
        expect(downstream_stats.succeeded());
        expect(has_leaf(downstream_stats, "licm"));
        expect(has_leaf(downstream_stats, "early-cse"));
        expect(has_leaf(downstream_stats, "cvp"));
        expect(has_leaf(downstream_stats, "reassociate"));
        expect(has_leaf(downstream_stats, "select-factor"));
        expect(has_leaf(downstream_stats, "fuse-consecutive-buffer-reads"));
        expect(!has_leaf(downstream_stats, "loop-rotation"));
        expect(!has_leaf(downstream_stats, "indvar-simplify"));
    };

    "factory_ssa_optimization_loop_unroll_gating"_test = [] {
        // Default factory: loop-unroll is enabled on the plain-CFG path
        // (partial mode only), running inside ssa-finalize after loop-rotation
        // and loop-simplify/lcssa, immediately before the unconditional cleanup
        // sequence.
        Module default_module;
        auto default_pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false});
        auto default_stats = default_pipeline.run(&default_module);
        expect(default_stats.succeeded());
        expect(has_leaf(default_stats, "loop-unroll"));
        auto check_enabled_finalize =
            [](auto &&self,
               const PassPipeline::Stats::Record &record) -> void {
            if (record.name == "ssa-finalize") {
                auto rotation_index = SIZE_MAX;
                auto unroll_index = SIZE_MAX;
                auto sroa_index = SIZE_MAX;
                for (size_t i = 0u; i < record.children.size(); ++i) {
                    auto &&name = record.children[i].name;
                    if (name == "loop-rotation" && rotation_index == SIZE_MAX) {
                        rotation_index = i;
                    }
                    if (name == "loop-unroll" && unroll_index == SIZE_MAX) {
                        unroll_index = i;
                    }
                    if (name == "sroa" && sroa_index == SIZE_MAX) {
                        sroa_index = i;
                    }
                }
                expect(rotation_index != SIZE_MAX);
                expect(unroll_index != SIZE_MAX);
                expect(sroa_index != SIZE_MAX);
                if (rotation_index != SIZE_MAX && unroll_index != SIZE_MAX &&
                    sroa_index != SIZE_MAX) {
                    expect(rotation_index < unroll_index);
                    expect(unroll_index >= 2u);
                    if (unroll_index >= 2u) {
                        expect(record.children[unroll_index - 2u].name == "loop-simplify");
                        expect(record.children[unroll_index - 1u].name == "lcssa");
                    }
                    expect(unroll_index + 1u == sroa_index);
                    auto cleanup_ok = sroa_index + 5u < record.children.size();
                    expect(cleanup_ok);
                    if (cleanup_ok) {
                        expect(record.children[sroa_index + 0u].name == "sroa");
                        expect(record.children[sroa_index + 1u].name == "mem2reg");
                        expect(record.children[sroa_index + 2u].name == "const-fold");
                        expect(record.children[sroa_index + 3u].name == "inst-combine");
                        expect(record.children[sroa_index + 4u].name == "sccp");
                        expect(record.children[sroa_index + 5u].name == "dce");
                    }
                }
            }
            for (auto &&child : record.children) { self(self, child); }
        };
        for (auto &&record : default_stats.records) {
            check_enabled_finalize(check_enabled_finalize, record);
        }

        // Opt-out: disabling loop-unroll omits only the unroll leaf while
        // preserving shared loop canonicalization, the unconditional post-loop
        // cleanup sequence, and all other default loop passes.
        Module disabled_module;
        auto disabled_pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false, .enable_loop_unroll = false});
        auto disabled_stats = disabled_pipeline.run(&disabled_module);
        expect(disabled_stats.succeeded());
        expect(!has_leaf(disabled_stats, "loop-unroll"));
        expect(has_leaf(disabled_stats, "loop-simplify"));
        expect(has_leaf(disabled_stats, "lcssa"));
        expect(has_leaf(disabled_stats, "sroa"));
        expect(has_leaf(disabled_stats, "mem2reg"));
        expect(has_leaf(disabled_stats, "const-fold"));
        expect(has_leaf(disabled_stats, "inst-combine"));
        expect(has_leaf(disabled_stats, "sccp"));
        expect(has_leaf(disabled_stats, "dce"));
        expect(has_leaf(disabled_stats, "indvar-simplify"));
        expect(has_leaf(disabled_stats, "loop-idiom"));
        expect(has_leaf(disabled_stats, "loop-predication"));
        expect(has_leaf(disabled_stats, "loop-unswitch"));
        expect(has_leaf(disabled_stats, "loop-nest-opts"));
        expect(has_leaf(disabled_stats, "loop-rotation"));
        expect(has_leaf(disabled_stats, "loop-sink"));
        expect(has_leaf(disabled_stats, "loop-strength-reduce"));

        auto check_disabled_finalize =
            [](auto &&self,
               const PassPipeline::Stats::Record &record) -> void {
            if (record.name == "ssa-finalize") {
                auto rotation_index = SIZE_MAX;
                auto sroa_index = SIZE_MAX;
                for (size_t i = 0u; i < record.children.size(); ++i) {
                    auto &&name = record.children[i].name;
                    if (name == "loop-rotation" && rotation_index == SIZE_MAX) {
                        rotation_index = i;
                    }
                    if (name == "sroa" && sroa_index == SIZE_MAX) {
                        sroa_index = i;
                    }
                }
                expect(rotation_index != SIZE_MAX);
                expect(sroa_index != SIZE_MAX);
                if (rotation_index != SIZE_MAX && sroa_index != SIZE_MAX) {
                    expect(rotation_index < sroa_index);
                    expect(sroa_index >= 2u);
                    if (sroa_index >= 2u) {
                        expect(record.children[sroa_index - 2u].name == "loop-simplify");
                        expect(record.children[sroa_index - 1u].name == "lcssa");
                    }
                    auto cleanup_ok = sroa_index + 5u < record.children.size();
                    expect(cleanup_ok);
                    if (cleanup_ok) {
                        expect(record.children[sroa_index + 0u].name == "sroa");
                        expect(record.children[sroa_index + 1u].name == "mem2reg");
                        expect(record.children[sroa_index + 2u].name == "const-fold");
                        expect(record.children[sroa_index + 3u].name == "inst-combine");
                        expect(record.children[sroa_index + 4u].name == "sccp");
                        expect(record.children[sroa_index + 5u].name == "dce");
                    }
                }
            }
            for (auto &&child : record.children) { self(self, child); }
        };
        for (auto &&record : disabled_stats.records) {
            check_disabled_finalize(check_disabled_finalize, record);
        }

        // Custom loop_unroll_options are forwarded to the pass: the default
        // factory uses the Pareto-optimal profitability gate, so a counted
        // buffer-write loop is left untouched by default, while explicitly
        // opting out via loop_unroll_options restores the raw unroll modes.
        OptimizationPipelineOptions default_options;
        expect(default_options.loop_unroll_options.enable_full_unroll);
        expect(default_options.loop_unroll_options.enable_partial_unroll);
        expect(default_options.loop_unroll_options.enable_profitability_heuristic);

        for (auto trip_count : {4u, 16u}) {
            auto write_module = make_counted_write_loop_module(trip_count);
            expect(xir_verify_module(write_module.get()).succeeded());
            auto write_pipeline = create_ssa_optimization_pipeline(
                {.enable_fast_math = false});
            auto write_stats = write_pipeline.run(write_module.get());
            expect(write_stats.succeeded());
            auto *unroll_record = find_leaf_record(write_stats, "loop-unroll");
            expect(unroll_record != nullptr);
            if (unroll_record != nullptr) {
                expect(!unroll_record->changed)
                    << "default pipeline must not unroll memory loops";
                expect(report_value(unroll_record->report,
                                    "fully_unrolled_loop_count") == 0u);
                expect(report_value(unroll_record->report,
                                    "partially_unrolled_loop_count") == 0u);
            }
            expect(xir_verify_module(write_module.get()).succeeded());
        }

        // The default pipeline fully unrolls an IV-indexed local-array loop so
        // SROA + mem2reg can scalarize the local array.
        {
            auto local_module = make_iv_local_array_loop_module(16u);
            expect(xir_verify_module(local_module.get()).succeeded());
            auto local_pipeline = create_ssa_optimization_pipeline(
                {.enable_fast_math = false});
            auto local_stats = local_pipeline.run(local_module.get());
            expect(local_stats.succeeded());
            auto *unroll_record = find_leaf_record(local_stats, "loop-unroll");
            expect(unroll_record != nullptr);
            if (unroll_record != nullptr) {
                expect(report_value(unroll_record->report,
                                    "fully_unrolled_loop_count") >= 1u)
                    << "IV-indexed local alloca must full-unroll by default";
            }
            expect(xir_verify_module(local_module.get()).succeeded());
        }

        // Explicit override: disabling the profitability gate restores full
        // unrolling of the 4-trip counted write loop.
        {
            auto full_module = make_counted_write_loop_module(4u);
            expect(xir_verify_module(full_module.get()).succeeded());
            LoopUnrollOptions full_options;
            full_options.enable_profitability_heuristic = false;
            full_options.enable_full_unroll = true;
            auto full_pipeline = create_ssa_optimization_pipeline(
                {.enable_fast_math = false,
                 .enable_loop_unroll = true,
                 .loop_unroll_options = full_options});
            auto full_stats = full_pipeline.run(full_module.get());
            expect(full_stats.succeeded());
            auto *full_record = find_leaf_record(full_stats, "loop-unroll");
            expect(full_record != nullptr);
            if (full_record != nullptr) {
                expect(full_record->changed);
                expect(report_value(full_record->report,
                                    "fully_unrolled_loop_count") >= 1u);
            }
            expect(xir_verify_module(full_module.get()).succeeded());
        }

        // Explicit override: disabling the profitability gate with full unroll
        // off restores legacy partial unrolling of the 4-trip write loop.
        {
            auto partial_module = make_counted_write_loop_module(4u);
            expect(xir_verify_module(partial_module.get()).succeeded());
            LoopUnrollOptions partial_options;
            partial_options.enable_profitability_heuristic = false;
            partial_options.enable_full_unroll = false;
            partial_options.enable_partial_unroll = true;
            auto partial_pipeline = create_ssa_optimization_pipeline(
                {.enable_fast_math = false,
                 .enable_loop_unroll = true,
                 .loop_unroll_options = partial_options});
            auto partial_stats = partial_pipeline.run(partial_module.get());
            expect(partial_stats.succeeded());
            auto *partial_record = find_leaf_record(partial_stats, "loop-unroll");
            expect(partial_record != nullptr);
            if (partial_record != nullptr) {
                expect(partial_record->changed);
                expect(report_value(partial_record->report,
                                    "partially_unrolled_loop_count") >= 1u);
            }
            expect(xir_verify_module(partial_module.get()).succeeded());
        }

        auto gated_module = make_counted_write_loop_module(4u);
        expect(xir_verify_module(gated_module.get()).succeeded());
        LoopUnrollOptions gated_options;
        gated_options.enable_profitability_heuristic = false;
        gated_options.enable_full_unroll = false;
        gated_options.enable_partial_unroll = false;
        gated_options.enable_peeling = false;
        auto gated_pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .enable_loop_unroll = true,
             .loop_unroll_options = gated_options});
        auto gated_stats = gated_pipeline.run(gated_module.get());
        expect(gated_stats.succeeded());
        auto *gated_record = find_leaf_record(gated_stats, "loop-unroll");
        expect(gated_record != nullptr);
        if (gated_record != nullptr) {
            expect(!gated_record->changed);
            expect(report_value(gated_record->report,
                                "fully_unrolled_loop_count") == 0u);
            expect(report_value(gated_record->report,
                                "partially_unrolled_loop_count") == 0u);
            expect(report_value(gated_record->report,
                                "peeled_loop_count") == 0u);
            expect(report_value(gated_record->report,
                                "runtime_unrolled_loop_count") == 0u);
        }
        expect(xir_verify_module(gated_module.get()).succeeded());

        // Downstream-LLVM targets ignore enable_loop_unroll.
        Module downstream_module;
        auto downstream_pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .enable_loop_unroll = true,
             .target_has_downstream_llvm_opt = true});
        auto downstream_stats = downstream_pipeline.run(&downstream_module);
        expect(downstream_stats.succeeded());
        expect(!has_leaf(downstream_stats, "loop-unroll"));
    };

    "factory_pipelines_converge_and_are_idempotent"_test = [] {
        auto check_factory = [](auto make_pipeline,
                                OptimizationPipelineOptions options,
                                bool structured) {
            auto module = structured ?
                              make_representative_structured_module() :
                              make_representative_plain_cfg_module();
            expect(xir_verify_module(module.get()).succeeded());
            auto first = make_pipeline(options);
            auto first_stats = first.run(module.get());
            expect(first_stats.succeeded());
            expect(xir_verify_module(module.get()).succeeded());
            auto second = make_pipeline(options);
            auto second_stats = second.run(module.get());
            expect(second_stats.succeeded());
            expect(!any_changed(second_stats))
                << "factory pipelines must be idempotent on representative IR";
            expect(xir_verify_module(module.get()).succeeded());
        };
        for (auto fast_math : {false, true}) {
            OptimizationPipelineOptions options{.enable_fast_math = fast_math};
            for (auto structured : {false, true}) {
                check_factory([](OptimizationPipelineOptions o) {
                    return create_basic_optimization_pipeline(o);
                }, options, structured);
                check_factory([](OptimizationPipelineOptions o) {
                    return create_post_inline_cleanup_pipeline(o);
                }, options, structured);
            }
            check_factory([](OptimizationPipelineOptions o) {
                return create_ssa_optimization_pipeline(o);
            }, options, false);
        }
    };

    "factory_fast_math_option_controls_radix_pow_canonicalization"_test = [] {
        auto run = [](bool enable_fast_math) noexcept {
            Module m;
            auto *function = m.create_callable(Type::of<float>());
            auto *exponent =
                function->create_value_argument(Type::of<float>());
            auto *body = function->create_body_block();
            auto *one = m.create_constant_one(Type::of<float>());
            XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *base = builder.call(
                Type::of<float>(), ArithmeticOp::BINARY_ADD,
                {one, one});
            auto *power = builder.call(
                Type::of<float>(), ArithmeticOp::POW,
                {base, exponent});
            auto *ret = builder.return_(power);
            auto pipeline = create_basic_optimization_pipeline(
                {.enable_fast_math = enable_fast_math});
            auto stats = pipeline.run(&m);
            expect(stats.succeeded());
            expect(ret->return_value()->isa<ArithmeticInst>());
            return static_cast<ArithmeticInst *>(ret->return_value())
                ->op();
        };
        expect(run(false) == ArithmeticOp::POW);
        expect(run(true) == ArithmeticOp::EXP2);
    };

    "pass_report_set_overwrites"_test = [] {
        PassReport r;
        r.set("foo", 1u);
        r.set("foo", 2u);
        expect(r.entries().size() == 1u);
        expect(r.entries()[0].value == 2u);
    };

    "pass_report_merge_sum"_test = [] {
        PassReport a;
        a.set("x", 1u);
        a.set("y", 2u);
        PassReport b;
        b.set("x", 3u);
        b.set("z", 4u);
        a.merge_sum(b);
        expect(a.entries().size() == 3u);
        for (auto &e : a.entries()) {
            if (e.key == "x") expect(e.value == 4u);
            if (e.key == "y") expect(e.value == 2u);
            if (e.key == "z") expect(e.value == 4u);
        }
    };

    "factory_ssa_optimization_plan13_loop_options"_test = [] {
        Module m;
        auto default_pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false});
        auto default_stats = default_pipeline.run(&m);
        expect(default_stats.succeeded());
        expect(has_leaf(default_stats, "loop-idiom"));
        expect(has_leaf(default_stats, "loop-predication"));
        expect(has_leaf(default_stats, "loop-unswitch"));
        expect(has_leaf(default_stats, "loop-nest-opts"));
        expect(has_leaf(default_stats, "loop-sink"));
        expect(!has_leaf(default_stats, "loop-versioning-licm"));
        auto names = collect_leaf_names(default_stats);
        auto index_of = [&](luisa::string_view name) noexcept {
            for (size_t i = 0u; i < names.size(); ++i) {
                if (luisa::string_view{names[i]} == name) { return i; }
            }
            return SIZE_MAX;
        };
        auto idiom_index = index_of("loop-idiom");
        auto deletion_index = index_of("loop-deletion");
        auto predication_index = index_of("loop-predication");
        auto unswitch_index = index_of("loop-unswitch");
        auto nest_index = index_of("loop-nest-opts");
        auto rotation_index = index_of("loop-rotation");
        auto sink_index = index_of("loop-sink");
        expect(idiom_index != SIZE_MAX);
        expect(deletion_index != SIZE_MAX);
        expect(predication_index != SIZE_MAX);
        expect(unswitch_index != SIZE_MAX);
        expect(nest_index != SIZE_MAX);
        expect(rotation_index != SIZE_MAX);
        expect(sink_index != SIZE_MAX);
        if (idiom_index != SIZE_MAX && deletion_index != SIZE_MAX &&
            predication_index != SIZE_MAX && unswitch_index != SIZE_MAX &&
            nest_index != SIZE_MAX && rotation_index != SIZE_MAX &&
            sink_index != SIZE_MAX) {
            expect(idiom_index < deletion_index);
            expect(deletion_index < predication_index);
            expect(predication_index < unswitch_index);
            expect(unswitch_index < nest_index);
            expect(nest_index < rotation_index);
            expect(rotation_index < sink_index);
        }
        auto opt_in_pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .enable_loop_unswitch = false,
             .enable_loop_sink = false,
             .enable_loop_predication = false,
             .enable_loop_idiom = false,
             .enable_loop_flatten = false,
             .enable_loop_versioning_licm = true,
             .enable_loop_interchange = true,
             .enable_loop_unroll_and_jam = true,
             .enable_loop_distribute = true});
        auto opt_in_stats = opt_in_pipeline.run(&m);
        expect(opt_in_stats.succeeded());
        expect(!has_leaf(opt_in_stats, "loop-idiom"));
        expect(!has_leaf(opt_in_stats, "loop-predication"));
        expect(!has_leaf(opt_in_stats, "loop-unswitch"));
        expect(!has_leaf(opt_in_stats, "loop-sink"));
        expect(has_leaf(opt_in_stats, "loop-versioning-licm"));
        expect(has_leaf(opt_in_stats, "loop-nest-opts"));
        auto opt_in_names = collect_leaf_names(opt_in_stats);
        auto nest_opt_index = SIZE_MAX;
        auto versioning_index = SIZE_MAX;
        auto rotation_opt_index = SIZE_MAX;
        for (size_t i = 0u; i < opt_in_names.size(); ++i) {
            if (opt_in_names[i] == "loop-nest-opts" &&
                nest_opt_index == SIZE_MAX) {
                nest_opt_index = i;
            }
            if (opt_in_names[i] == "loop-versioning-licm" &&
                versioning_index == SIZE_MAX) {
                versioning_index = i;
            }
            if (opt_in_names[i] == "loop-rotation" &&
                rotation_opt_index == SIZE_MAX) {
                rotation_opt_index = i;
            }
        }
        expect(nest_opt_index != SIZE_MAX);
        expect(versioning_index != SIZE_MAX);
        expect(rotation_opt_index != SIZE_MAX);
        if (nest_opt_index != SIZE_MAX && versioning_index != SIZE_MAX &&
            rotation_opt_index != SIZE_MAX) {
            expect(nest_opt_index < versioning_index);
            expect(versioning_index < rotation_opt_index);
        }
        auto downstream = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .target_has_downstream_llvm_opt = true});
        auto downstream_stats = downstream.run(&m);
        expect(downstream_stats.succeeded());
        expect(!has_leaf(downstream_stats, "loop-idiom"));
        expect(!has_leaf(downstream_stats, "loop-predication"));
        expect(!has_leaf(downstream_stats, "loop-unswitch"));
        expect(!has_leaf(downstream_stats, "loop-nest-opts"));
        expect(!has_leaf(downstream_stats, "loop-sink"));
    };

    "factory_ssa_optimization_assume_and_constraint_elimination_wiring"_test = [] {
        Module m;
        auto default_pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false});
        auto default_stats = default_pipeline.run(&m);
        expect(default_stats.succeeded());
        expect(has_leaf(default_stats, "assume-simplify"));
        expect(has_leaf(default_stats, "constraint-elimination"));
        expect(has_leaf(default_stats, "assume-simplify-strip"));

        // `constraint-elimination` sits inside `ssa-simplify` immediately
        // after `cvp` and before `bdce`.
        auto check_core_order = [](auto &&self,
                                   const PassPipeline::Stats::Record &record) -> void {
            if (record.name == "ssa-simplify") {
                auto cvp_index = SIZE_MAX;
                auto ce_index = SIZE_MAX;
                auto bdce_index = SIZE_MAX;
                for (size_t i = 0u; i < record.children.size(); ++i) {
                    auto &&name = record.children[i].name;
                    if (name == "cvp" && cvp_index == SIZE_MAX) { cvp_index = i; }
                    if (name == "constraint-elimination" && ce_index == SIZE_MAX) { ce_index = i; }
                    if (name == "bdce" && bdce_index == SIZE_MAX) { bdce_index = i; }
                }
                expect(cvp_index != SIZE_MAX);
                expect(ce_index != SIZE_MAX);
                expect(bdce_index != SIZE_MAX);
                if (cvp_index != SIZE_MAX && ce_index != SIZE_MAX &&
                    bdce_index != SIZE_MAX) {
                    expect(cvp_index < ce_index);
                    expect(ce_index < bdce_index);
                }
            }
            for (auto &&child : record.children) { self(self, child); }
        };
        auto check_finalize_strip = [](auto &&self,
                                       const PassPipeline::Stats::Record &record) -> void {
            if (record.name == "ssa-finalize") {
                auto strip_index = SIZE_MAX;
                auto final_dce_index = SIZE_MAX;
                for (size_t i = 0u; i < record.children.size(); ++i) {
                    auto &&name = record.children[i].name;
                    if (name == "assume-simplify-strip" && strip_index == SIZE_MAX) {
                        strip_index = i;
                    }
                    if (name == "dce") { final_dce_index = i; }
                }
                expect(strip_index != SIZE_MAX);
                expect(final_dce_index != SIZE_MAX);
                if (strip_index != SIZE_MAX && final_dce_index != SIZE_MAX) {
                    expect(strip_index + 1u == final_dce_index);
                    expect(final_dce_index + 1u == record.children.size());
                }
            }
            for (auto &&child : record.children) { self(self, child); }
        };
        for (auto &&record : default_stats.records) {
            check_core_order(check_core_order, record);
            check_finalize_strip(check_finalize_strip, record);
        }

        auto no_ce = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .enable_constraint_elimination = false});
        auto no_ce_stats = no_ce.run(&m);
        expect(no_ce_stats.succeeded());
        expect(has_leaf(no_ce_stats, "assume-simplify"));
        expect(!has_leaf(no_ce_stats, "constraint-elimination"));
        expect(has_leaf(no_ce_stats, "assume-simplify-strip"));

        auto no_assume = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .enable_assume_simplify = false});
        auto no_assume_stats = no_assume.run(&m);
        expect(no_assume_stats.succeeded());
        expect(!has_leaf(no_assume_stats, "assume-simplify"));
        expect(has_leaf(no_assume_stats, "constraint-elimination"));
        expect(!has_leaf(no_assume_stats, "assume-simplify-strip"));

        auto downstream = create_ssa_optimization_pipeline(
            {.enable_fast_math = false,
             .target_has_downstream_llvm_opt = true});
        auto downstream_stats = downstream.run(&m);
        expect(downstream_stats.succeeded());
        expect(has_leaf(downstream_stats, "assume-simplify"));
        expect(has_leaf(downstream_stats, "constraint-elimination"));
        expect(!has_leaf(downstream_stats, "assume-simplify-strip"));
    };

    "factory_ssa_optimization_wave2_defaults"_test = [] {
        // Wave 2 reassociate options preserve a plain subtraction.
        Module m;
        auto *f = m.create_callable(Type::of<int>());
        auto *a = f->create_value_argument(Type::of<int>());
        auto *bv = f->create_value_argument(Type::of<int>());
        auto *body = f->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *sub = builder.call(Type::of<int>(),
                                 ArithmeticOp::BINARY_SUB, {a, bv});
        auto *ret = builder.return_(sub);
        auto pipeline = create_ssa_optimization_pipeline(
            {.enable_fast_math = false});
        auto stats = pipeline.run(&m);
        expect(stats.succeeded());
        expect(xir_verify_module(&m).succeeded());
        auto *value = ret->return_value();
        expect(value != nullptr && value->isa<ArithmeticInst>());
        if (value != nullptr && value->isa<ArithmeticInst>()) {
            expect(static_cast<ArithmeticInst *>(value)->op() ==
                   ArithmeticOp::BINARY_SUB);
        }
    };
}
