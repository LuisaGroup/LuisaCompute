// A pointer computed outside the region can survive XIR lowering as its
// own capture. DSL recording often sinks the GEP back into the child.
#include "ut/ut.hpp"
#include "coro_spawn_internal.h"
#include <luisa/xir/argument.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/verifier.h>

namespace {

enum class Projection { dynamic_root, same_element, distinct_elements };

void check_projection(Projection projection, bool suspend) {
    using namespace luisa;
    using namespace luisa::compute;
    using namespace luisa::compute::xir;
    namespace dt = luisa::compute::detail;

    Module module;
    auto *scalar = Type::of<uint>();
    auto *pair = Type::of<uint2>();
    auto *fn = module.create_callable(scalar);
    auto *index = fn->create_value_argument(scalar);
    auto *initial = fn->create_value_argument(pair);
    auto *next = fn->create_value_argument(pair);
    XIRBuilder b;
    b.set_insertion_point(fn->create_body_block());
    auto *value = b.alloca_local(pair);
    auto *result = b.alloca_local(scalar);
    auto *zero = module.create_constant_zero(scalar);
    auto *one = module.create_constant_one(scalar);
    b.store(value, initial);

    // Keep the two address computations distinct, even for an identical
    // offset. Moving the child may not separate the write from its read.
    auto dynamic = projection == Projection::dynamic_root;
    auto *read = b.gep(scalar, value, {dynamic ? static_cast<Value *>(index) : one});
    auto *write = b.gep(scalar, value, {projection == Projection::distinct_elements ? zero : one});
    auto *group = b.spawn();
    auto *merge = group->create_merge_block();
    auto *child = fn->create_basic_block();
    group->add_task("writer", child);
    b.set_insertion_point(child);
    if (dynamic) {
        b.store(value, next);
    } else {
        b.store(write, one);
    }
    if (suspend) {
        auto *pause = fn->create_basic_block();
        auto *resume = fn->create_basic_block();
        b.cond_br(module.create_constant_one(Type::of<bool>()), pause, resume);
        b.set_insertion_point(pause);
        b.coro_suspend(40u, "pause", nullptr);
        b.set_insertion_point(resume);
        b.coro_resume(40u, nullptr);
    }
    b.store(result, b.load(scalar, read));
    b.join(merge);
    b.set_insertion_point(merge);
    b.return_(b.call(scalar, ArithmeticOp::BINARY_ADD,
                     {b.load(scalar, result), b.load(scalar, write)}));
    using boost::ut::expect;
    expect(xir_verify_module(&module).succeeded());

    auto site = dt::find_spawn_site(fn->definition());
    luisa::vector<luisa::vector<dt::ScalarLeafDesc>> leaves;
    for (auto &&capture : site.captures) {
        leaves.emplace_back(dt::flatten_type_leaves(capture.type));
    }
    luisa::vector<luisa::vector<dt::CaptureLeafAccess>> access(1u);
    dt::analyze_job_capture_accesses(site.jobs.front(), site.captures, leaves, access.front());
    // This is mandatory storage identity even with optional fusion off.
    auto retained = dt::coalesce_tasks(site, leaves, access, false);
    expect(retained == (projection != Projection::distinct_elements));
    expect(xir_verify_module(&module).succeeded());
}

}// namespace

void test_await_projections() {
    using namespace boost::ut;
    using namespace boost::ut::literals;
    "await_single_region_captured_gep_shares_enclosing_storage"_test = [] {
        for (auto suspend : {false, true}) {
            check_projection(Projection::dynamic_root, suspend);
            check_projection(Projection::same_element, suspend);
            check_projection(Projection::distinct_elements, suspend);
        }
    };
}
