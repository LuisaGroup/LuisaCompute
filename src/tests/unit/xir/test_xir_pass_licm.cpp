#include "ut/ut.hpp"
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/ray.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;

namespace {

[[nodiscard]] KernelFunction *make_kernel_with_body(Module &m, BasicBlock *&body_out) noexcept {
    auto *k = m.create_kernel();
    body_out = k->create_body_block();
    return k;
}

[[nodiscard]] size_t count_instructions_in_block(BasicBlock *bb) noexcept {
    size_t n = 0u;
    for (auto *inst : bb->instructions()) {
        (void)inst;
        n++;
    }
    return n;
}

struct LICMPressureFixture {
    KernelFunction *kernel{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *exit{nullptr};
    ArithmeticInst *invariant_tree_root{nullptr};
    ArithmeticInst *expensive_op{nullptr};
    luisa::vector<ArithmeticInst *> offsets;
};

[[nodiscard]] LICMPressureFixture make_licm_pressure_fixture(
    Module &m, size_t pressure_arg_count, size_t offset_count) noexcept {
    LICMPressureFixture fx;
    fx.kernel = m.create_kernel();
    auto *def = fx.kernel->definition();
    auto *cond = fx.kernel->create_value_argument(Type::of<bool>());
    auto *base = fx.kernel->create_value_argument(Type::of<uint32_t>());
    auto *x = fx.kernel->create_value_argument(Type::of<uint32_t>());
    auto *y = fx.kernel->create_value_argument(Type::of<uint32_t>());
    auto *sin_arg = fx.kernel->create_value_argument(Type::of<float>());
    luisa::vector<Value *> pressure_args;
    pressure_args.reserve(pressure_arg_count);
    for (size_t i = 0; i < pressure_arg_count; ++i) {
        pressure_args.emplace_back(
            fx.kernel->create_value_argument(Type::of<uint32_t>()));
    }
    fx.entry = fx.kernel->create_body_block();
    fx.header = def->create_basic_block();
    fx.body = def->create_basic_block();
    fx.exit = def->create_basic_block();
    auto *zero = m.create_constant_zero(Type::of<uint32_t>());
    auto *one = m.create_constant_one(Type::of<uint32_t>());
    XIRBuilder b;
    b.set_insertion_point(fx.entry);
    b.br(fx.header);
    b.set_insertion_point(fx.header);
    auto *iv = b.phi(Type::of<uint32_t>());
    b.cond_br(cond, fx.body, fx.exit);
    b.set_insertion_point(fx.body);
    // net_delta <= 0 tree: hoisting t = x + y removes x and y from live-in
    // and only adds t.
    fx.invariant_tree_root =
        b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {x, y});
    static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {fx.invariant_tree_root, iv}));
    // Expensive invariant op with a loop-variant consumer; sin_arg keeps a
    // second loop-variant use so hoisting SIN adds +1 live-in register.
    fx.expensive_op = b.call(Type::of<float>(), ArithmeticOp::SIN, {sin_arg});
    auto *iv_f = b.cast_(Type::of<float>(), CastOp::STATIC_CAST, iv);
    static_cast<void>(b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                             {fx.expensive_op, iv_f}));
    static_cast<void>(b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                             {sin_arg, iv_f}));
    // Keep `base` and the pressure arguments live-in across the loop.
    static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                             {base, iv}));
    for (auto *arg : pressure_args) {
        static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                                 {arg, iv}));
    }
    fx.offsets.reserve(offset_count);
    for (size_t i = 0; i < offset_count; ++i) {
        auto v = static_cast<uint32_t>(i + 1u);
        auto *k = m.create_constant(Type::of<uint32_t>(), &v);
        auto *offset = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                              {base, k});
        fx.offsets.emplace_back(offset);
        static_cast<void>(b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                                 {offset, iv}));
    }
    auto *next = b.call(Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                        {iv, one});
    b.br(fx.header);
    b.set_insertion_point(fx.exit);
    b.return_void();
    iv->add_incoming(zero, fx.entry);
    iv->add_incoming(next, fx.body);
    return fx;
}

[[nodiscard]] bool appears_before(BasicBlock *block,
                                  Instruction *first,
                                  Instruction *second) noexcept {
    auto saw_first = false;
    for (auto *inst : block->instructions()) {
        if (inst == first) { saw_first = true; }
        if (inst == second) { return saw_first; }
    }
    return false;
}

}// namespace

void reg_licm() {

    "licm_hoist_pure_arith"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *inv_add = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {c0, c1});
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(true_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 1u);
        expect(inv_add->parent_block() == prep);
    };

    "licm_no_hoist_store"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *alloca = b.alloca_local(Type::of<int>());
        auto *c0 = m.create_constant_zero(Type::of<int>());
        b.store(alloca, c0);
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(true_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
    };

    "licm_no_hoist_load"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        // Install the local and its initialization before the LoopInst
        // terminator so this remains a valid structured entry block.
        auto *ext_alloca = b.alloca_local(Type::of<int>());
        auto *one = m.create_constant_one(Type::of<int>());
        b.store(ext_alloca, one);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *ld = b.load(Type::of<int>(), ext_alloca);
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(true_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        // Load is not pure (reads memory), so not hoisted
        expect(info.hoisted_count == 0u);
        expect(ld->parent_block() == lbody);
    };

    "licm_no_speculative_global_read"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *false_const = m.create_constant_zero(Type::of<bool>());
        b.cond_br(false_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *zero = m.create_constant_zero(Type::of<uint>());
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        b.br(upd);

        b.set_insertion_point(upd);
        b.br(prep);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(read->parent_block() == lbody);
    };

    "licm_no_speculative_undefined_arithmetic"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        b.cond_br(m.create_constant_zero(Type::of<bool>()), lbody, merge);

        int32_t one_value = 1;
        int32_t shift_value = 32;
        auto *one = m.create_constant(Type::of<int>(), &one_value);
        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *shift = m.create_constant(Type::of<int>(), &shift_value);
        b.set_insertion_point(lbody);
        auto *div = b.call(Type::of<int>(), ArithmeticOp::BINARY_DIV, {one, zero});
        auto *shl = b.call(Type::of<int>(), ArithmeticOp::BINARY_SHIFT_LEFT, {one, shift});
        b.br(upd);

        b.set_insertion_point(upd);
        b.br(prep);
        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(div->parent_block() == lbody);
        expect(shl->parent_block() == lbody);
    };

    "licm_unknown_arithmetic_op_is_fail_closed"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        b.cond_br(m.create_constant_zero(Type::of<bool>()), lbody, merge);

        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *one = m.create_constant_one(Type::of<int>());
        b.set_insertion_point(lbody);
        // Model a future ArithmeticOp that LICM has not audited yet. The pass
        // must reject it instead of inheriting speculative safety from a
        // default switch arm.
        auto *unknown = b.call(
            Type::of<int>(), static_cast<ArithmeticOp>(0x7fffffffu),
            {zero, one});
        b.br(upd);

        b.set_insertion_point(upd);
        b.br(prep);
        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(unknown->parent_block() == lbody);
    };

    "licm_does_not_speculate_dynamic_aggregate_indexing"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *aggregate =
            k->create_value_argument(Type::of<int4>());
        auto *element = k->create_value_argument(Type::of<int>());
        auto *index = k->create_value_argument(Type::of<uint>());
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *storage = b.alloca_local(Type::of<int4>());
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        b.cond_br(m.create_constant_zero(Type::of<bool>()), lbody, merge);
        b.set_insertion_point(lbody);
        auto *extract = b.call(
            Type::of<int>(), ArithmeticOp::EXTRACT, {aggregate, index});
        auto *insert = b.call(
            Type::of<int4>(), ArithmeticOp::INSERT,
            {aggregate, element, index});
        auto *shuffle = b.call(
            Type::of<int2>(), ArithmeticOp::SHUFFLE,
            {aggregate, index, index});
        auto *gep = b.gep(Type::of<int>(), storage, {index});
        b.br(upd);
        b.set_insertion_point(upd);
        b.br(prep);
        b.set_insertion_point(merge);
        b.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(extract->parent_block() == lbody);
        expect(insert->parent_block() == lbody);
        expect(shuffle->parent_block() == lbody);
        expect(gep->parent_block() == lbody);
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_static_cast_is_not_speculated_but_bit_cast_is_safe"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *floating =
            k->create_value_argument(Type::of<float>());
        auto *bits = k->create_value_argument(Type::of<int>());
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        b.cond_br(m.create_constant_zero(Type::of<bool>()), lbody, merge);
        b.set_insertion_point(lbody);
        auto *numeric =
            b.static_cast_(Type::of<int>(), floating);
        auto *bitwise =
            b.bit_cast_(Type::of<uint>(), bits);
        b.br(upd);
        b.set_insertion_point(upd);
        b.br(prep);
        b.set_insertion_point(merge);
        b.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 1u);
        expect(numeric->parent_block() == lbody);
        expect(bitwise->parent_block() == prep);
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_fixed_point_chained_invariant"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *c2 = [&]() { int32_t v = 2; return m.create_constant(Type::of<int>(), &v); }();
        auto *a = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {c0, c1});
        auto *b_inst = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, c2});
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(true_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 2u);
        expect(a->parent_block() == prep);
        expect(b_inst->parent_block() == prep);
    };

    "licm_cross_block_invariants_preserve_def_use_order"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.set_insertion_point(prep);
        b.cond_br(true_const, lbody, merge);

        // The producer is in the body and its user is in update. The pass used
        // to collect these blocks from an unordered_set, which commonly visits
        // update first and emits the consumer before the producer in prepare.
        auto *zero = m.create_constant_zero(Type::of<int>());
        auto *one = m.create_constant_one(Type::of<int>());
        b.set_insertion_point(lbody);
        auto *producer = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                                {zero, one});
        b.br(upd);

        b.set_insertion_point(upd);
        auto *consumer = b.call(Type::of<int>(), ArithmeticOp::BINARY_MUL,
                                {producer, one});
        b.br(prep);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);

        expect(info.hoisted_count == 2u);
        expect(producer->parent_block() == prep);
        expect(consumer->parent_block() == prep);
        expect(consumer->operand(0u) == producer);
        expect(appears_before(prep, producer, consumer));
        expect(appears_before(prep, consumer, prep->terminator()));
    };

    "licm_no_hoist_loop_variant_operand"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *alloca = b.alloca_local(Type::of<int>());
        auto *c0 = m.create_constant_zero(Type::of<int>());
        b.store(alloca, c0);
        auto *ld = b.load(Type::of<int>(), alloca);
        auto *c1 = m.create_constant_one(Type::of<int>());
        auto *variant_use = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {ld, c1});
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(true_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        // variant_use depends on ld which reads memory in the loop body
        // ld is not invariant, so variant_use should not be hoisted
        expect(info.hoisted_count == 0u);
    };

    "licm_hoist_resource_query"_test = [] {
        // Stable resource metadata is pure and may be hoisted.
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *false_const = m.create_constant_zero(Type::of<bool>());
        b.cond_br(false_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *size_query = b.call(Type::of<uint>(), ResourceQueryOp::BUFFER_SIZE, {buffer});
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(false_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 1u);
        expect(size_query->parent_block() == prep);
        expect(appears_before(prep, size_query, prep->terminator()));
    };

    "licm_does_not_hoist_mutable_accel_query"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *accel = k->create_resource_argument(Type::of<Accel>());
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        auto *false_const = m.create_constant_zero(Type::of<bool>());
        b.set_insertion_point(prep);
        b.cond_br(false_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *instance = m.create_constant_zero(Type::of<uint>());
        auto *query = b.call(
            Type::of<uint>(),
            ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID,
            {accel, instance});
        b.br(upd);

        b.set_insertion_point(upd);
        b.br(prep);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);

        expect(info.hoisted_count == 0u);
        expect(query->parent_block() == lbody);
    };

    "licm_does_not_speculate_bindless_metadata_queries"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        auto *heap =
            k->create_resource_argument(Type::from("bindless_array"));
        auto *slot = k->create_value_argument(Type::of<uint>());
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        b.cond_br(m.create_constant_zero(Type::of<bool>()), lbody, merge);
        b.set_insertion_point(lbody);
        auto *size = b.call(
            Type::of<uint>(),
            ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE,
            {heap, slot});
        auto *address = b.call(
            Type::of<uint64_t>(),
            ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS,
            {heap, slot});
        b.br(upd);
        b.set_insertion_point(upd);
        b.br(prep);
        b.set_insertion_point(merge);
        b.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(size->parent_block() == lbody);
        expect(address->parent_block() == lbody);
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_empty_module"_test = [] {
        Module m;
        auto info = licm_pass_run_on_module(&m);
        expect(info.hoisted_count == 0u);
    };

    "licm_no_loop"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;
        b.set_insertion_point(body);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
    };

    "licm_idempotent"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, lbody, merge);

        b.set_insertion_point(lbody);
        auto *c0 = m.create_constant_zero(Type::of<int>());
        auto *c1 = m.create_constant_one(Type::of<int>());
        b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {c0, c1});
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(true_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto first = licm_pass_run_on_function(k);
        auto second = licm_pass_run_on_function(k);
        expect(first.hoisted_count == 1u);
        expect(second.hoisted_count == 0u);
    };

    "licm_module_runs_all_functions"_test = [] {
        Module m;
        constexpr size_t kFns = 3u;
        for (size_t i = 0; i < kFns; ++i) {
            BasicBlock *body;
            auto *k = make_kernel_with_body(m, body);
            XIRBuilder b;

            b.set_insertion_point(body);
            auto *loop = b.loop();
            auto *prep = loop->create_prepare_block();
            auto *lbody = loop->create_body_block();
            auto *upd = loop->create_update_block();
            auto *merge = loop->create_merge_block();

            b.set_insertion_point(prep);
            auto *true_const = m.create_constant_one(Type::of<bool>());
            b.cond_br(true_const, lbody, merge);

            b.set_insertion_point(lbody);
            auto *c0 = m.create_constant_zero(Type::of<int>());
            auto *c1 = m.create_constant_one(Type::of<int>());
            b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {c0, c1});
            b.br(upd);

            b.set_insertion_point(upd);
            b.cond_br(true_const, prep, merge);

            b.set_insertion_point(merge);
            b.return_void();
        }
        auto info = licm_pass_run_on_module(&m);
        expect(info.hoisted_count == kFns);
    };

    "licm_no_hoist_terminal"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, lbody, merge);

        b.set_insertion_point(lbody);
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(true_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        // Nothing to hoist - terminators are skipped
        expect(info.hoisted_count == 0u);
    };

    "licm_no_hoist_alloca"_test = [] {
        Module m;
        BasicBlock *body;
        auto *k = make_kernel_with_body(m, body);
        XIRBuilder b;

        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *lbody = loop->create_body_block();
        auto *upd = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        b.set_insertion_point(prep);
        auto *true_const = m.create_constant_one(Type::of<bool>());
        b.cond_br(true_const, lbody, merge);

        b.set_insertion_point(lbody);
        b.alloca_local(Type::of<int>());
        b.br(upd);

        b.set_insertion_point(upd);
        b.cond_br(true_const, prep, merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
    };
    "licm_plain_cfg_hoist_pure_arith_preserves_metadata_and_counters"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.br(header);
        builder.set_insertion_point(header);
        builder.cond_br(cond, body, exit);
        builder.set_insertion_point(body);
        auto *sum = builder.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b});
        auto *scaled = builder.call(Type::of<int>(), ArithmeticOp::BINARY_MUL, {sum, a});
        scaled->create_metadata<CommentMD>()->set_comment("loop invariant");
        builder.br(header);
        builder.set_insertion_point(exit);
        builder.return_void();

        expect(xir_verify_module(&m).succeeded());
        PassReport report;
        auto info = licm_pass_run_on_module(&m, &report);
        expect(info.hoisted_count == 2u);
        expect(info.hoisted_plain_cfg_count == 2u);
        expect(info.hoisted_structured_count == 0u);
        expect(info.changed());
        expect(sum->parent_block() == entry);
        expect(scaled->parent_block() == entry);
        expect(appears_before(entry, sum, scaled));
        expect(appears_before(entry, scaled, entry->terminator()));
        auto *comment = scaled->find_metadata<CommentMD>();
        expect(comment != nullptr);
        if (comment != nullptr) {
            expect(comment->comment() == "loop invariant");
        }
        auto report_value = [&](luisa::string_view key) noexcept -> uint64_t {
            for (auto &&entry_value : report.entries()) {
                if (entry_value.key == key) { return entry_value.value; }
            }
            return ~uint64_t{0u};
        };
        expect(report_value("hoisted") == 2u);
        expect(report_value("hoisted_structured") == 0u);
        expect(report_value("hoisted_plain_cfg") == 2u);
        expect(xir_verify_module(&m).succeeded());
        auto second = licm_pass_run_on_function(k);
        expect(second.hoisted_count == 0u);
    };

    "licm_plain_cfg_does_not_speculate_conditional_int_division"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
    auto *cond = k->create_value_argument(Type::of<bool>());
    auto *a = k->create_value_argument(Type::of<int>());
    auto *d = k->create_value_argument(Type::of<int>());
    XIRBuilder builder;
    builder.set_insertion_point(entry);
    builder.br(header);
    builder.set_insertion_point(header);
    builder.cond_br(cond, body, exit);
    builder.set_insertion_point(body);
    auto *division = builder.call(
        Type::of<int>(), ArithmeticOp::BINARY_DIV, {a, d});
    builder.br(header);
    builder.set_insertion_point(exit);
    builder.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(division->parent_block() == body);
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_respects_register_pressure_cap_on_cheap_offsets"_test = [] {
        // Baseline live-in: cond(1) + base(1) + x(1) + y(1) + sin_arg(1) +
        // iv phi(1) + 14 pressure args = 20. The invariant tree `x + y` has
        // net_delta -1, SIN has net_delta +1, and each `base + k` offset has
        // net_delta +1.
        {
            Module m;
            auto fx = make_licm_pressure_fixture(m, 14u, 32u);
            expect(xir_verify_module(&m).succeeded());
            auto options = LICMOptions{};
            // Isolate the live-in cap from the single-op remat threshold.
            options.max_remat_offset_live_in_32b = 100u;
            auto info = licm_pass_run_on_function(fx.kernel, options);
            expect(fx.invariant_tree_root->parent_block() == fx.entry)
                << "net_delta <= 0 tree must always hoist";
            expect(fx.expensive_op->parent_block() == fx.entry)
                << "expensive invariant op must hoist under the expensive cap";
            size_t hoisted_offsets = 0u;
            for (auto *offset : fx.offsets) {
                if (offset->parent_block() == fx.entry) { ++hoisted_offsets; }
            }
            // 20 baseline -> 19 after the -1 tree -> 20 after SIN; the 24-cap
            // admits only four more cheap offsets.
            expect(hoisted_offsets == 4u)
                << "cheap live-in register cap must bound offset hoisting";
            expect(info.hoisted_plain_cfg_count == 6u);
            expect(xir_verify_module(&m).succeeded());
        }
        // Expensive hoist cap boundary: live-in is 5 after the -1 tree.
        {
            Module m;
            auto fx = make_licm_pressure_fixture(m, 0u, 0u);
            expect(xir_verify_module(&m).succeeded());
            LICMOptions options;
            options.max_cheap_hoist_live_in_32b = 1u;
            options.max_expensive_hoist_live_in_32b = 6u;
            auto info = licm_pass_run_on_function(fx.kernel, options);
            expect(fx.invariant_tree_root->parent_block() == fx.entry);
            expect(fx.expensive_op->parent_block() == fx.entry);
            expect(info.hoisted_count == 2u);
            expect(xir_verify_module(&m).succeeded());
        }
        {
            Module m;
            auto fx = make_licm_pressure_fixture(m, 0u, 0u);
            expect(xir_verify_module(&m).succeeded());
            LICMOptions options;
            options.max_cheap_hoist_live_in_32b = 1u;
            options.max_expensive_hoist_live_in_32b = 5u;
            auto info = licm_pass_run_on_function(fx.kernel, options);
            expect(fx.invariant_tree_root->parent_block() == fx.entry);
            expect(fx.expensive_op->parent_block() == fx.body);
            expect(info.hoisted_count == 1u);
            expect(xir_verify_module(&m).succeeded());
        }
    };

    "licm_plain_cfg_hoists_guaranteed_int_division"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *a = k->create_value_argument(Type::of<int>());
        auto *one = m.create_constant_one(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.br(header);
        builder.set_insertion_point(header);
        builder.br(body);
        builder.set_insertion_point(body);
        auto *division = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_DIV, {a, one});
        builder.cond_br(cond, header, exit);
        builder.set_insertion_point(exit);
        builder.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        // `body` is the only loop-exit edge source, so the division executes
        // on every terminating path and may be hoisted even though integer
        // division is not safe to speculate in general.
        expect(info.hoisted_count == 1u);
        expect(info.hoisted_plain_cfg_count == 1u);
        expect(division->parent_block() == entry);
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_plain_cfg_never_hoists_convergent_or_stateful_ops"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *u = k->create_value_argument(Type::of<uint>());
        auto *accel = k->create_resource_argument(Type::of<Accel>());
        auto *ray = k->create_value_argument(Type::of<Ray>());
        auto *mask = m.create_constant_one(Type::of<uint>());
        auto *query_type = Type::custom("LC_RayQueryAll");
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *query_storage = builder.alloca_local(query_type);
        builder.br(header);
        builder.set_insertion_point(header);
        builder.cond_br(cond, body, exit);
        builder.set_insertion_point(body);
        auto *warp = builder.call(
            Type::of<uint>(), ThreadGroupOp::WARP_ACTIVE_SUM, {u});
        auto *clock = builder.clock();
        auto *query = builder.call(
            query_type, ResourceQueryOp::RAY_TRACING_QUERY_ALL,
            {accel, ray, mask});
        builder.store(query_storage, query);
        builder.br(header);
        builder.set_insertion_point(exit);
        builder.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(warp->parent_block() == body);
        expect(clock->parent_block() == body);
        expect(query->parent_block() == body);
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_plain_cfg_respects_coro_suspend_boundary"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *latch = def->create_basic_block();
        auto *suspend = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.br(header);
        builder.set_insertion_point(header);
        builder.cond_br(cond, body, exit);
        builder.set_insertion_point(body);
        builder.cond_br(cond, latch, suspend);
        builder.set_insertion_point(latch);
        auto *sum = builder.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b});
        builder.br(header);
        builder.set_insertion_point(suspend);
        builder.coro_suspend(7u, "suspend", nullptr);
        builder.set_insertion_point(exit);
        builder.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(sum->parent_block() == latch);
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_plain_cfg_nested_loops_hoist_to_outer_preheader"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *outer_header = def->create_basic_block();
        auto *outer_body = def->create_basic_block();
        auto *inner_pre = def->create_basic_block();
        auto *inner_header = def->create_basic_block();
        auto *inner_body = def->create_basic_block();
        auto *inner_exit = def->create_basic_block();
        auto *outer_exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.br(outer_header);
        builder.set_insertion_point(outer_header);
        builder.cond_br(cond, outer_body, outer_exit);
        builder.set_insertion_point(outer_body);
        auto *outer_inv = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_MUL, {a, b});
        builder.br(inner_pre);
        builder.set_insertion_point(inner_pre);
        builder.br(inner_header);
        builder.set_insertion_point(inner_header);
        builder.cond_br(cond, inner_body, inner_exit);
        builder.set_insertion_point(inner_body);
        auto *inner_inv = builder.call(
            Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b});
        builder.br(inner_header);
        builder.set_insertion_point(inner_exit);
        builder.br(outer_header);
        builder.set_insertion_point(outer_exit);
        builder.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        // inner_inv moves inner body -> inner_pre -> entry (two hoists), and
        // outer_inv moves outer_body -> entry (one hoist).
        expect(info.hoisted_count == 3u);
        expect(info.hoisted_plain_cfg_count == 3u);
        expect(info.hoisted_structured_count == 0u);
        expect(inner_inv->parent_block() == entry);
        expect(outer_inv->parent_block() == entry);
        expect(appears_before(entry, inner_inv, entry->terminator()));
        expect(appears_before(entry, outer_inv, entry->terminator()));
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_plain_cfg_skips_multiple_outside_predecessors"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *entry = k->create_body_block();
        auto *left = def->create_basic_block();
        auto *right = def->create_basic_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.cond_br(cond, left, right);
        builder.set_insertion_point(left);
        builder.br(header);
        builder.set_insertion_point(right);
        builder.br(header);
        builder.set_insertion_point(header);
        builder.cond_br(cond, body, exit);
        builder.set_insertion_point(body);
        auto *sum = builder.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b});
        builder.br(header);
        builder.set_insertion_point(exit);
        builder.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 0u);
        expect(sum->parent_block() == body);
        expect(xir_verify_module(&m).succeeded());
    };

    "licm_simple_loop_hoists_structured_invariant"_test = [] {
        Module m;
        BasicBlock *owner;
        auto *k = make_kernel_with_body(m, owner);
        auto *a = k->create_value_argument(Type::of<int>());
        auto *b = k->create_value_argument(Type::of<int>());
        XIRBuilder builder;
        builder.set_insertion_point(owner);
        auto *loop = builder.simple_loop();
        auto *body = loop->create_body_block();
        auto *merge = loop->create_merge_block();
        builder.set_insertion_point(body);
        auto *sum = builder.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {a, b});
        auto *condition = m.create_constant_one(Type::of<bool>());
        builder.cond_br(condition, body, merge);
        builder.set_insertion_point(merge);
        builder.return_void();

        expect(xir_verify_module(&m).succeeded());
        auto info = licm_pass_run_on_function(k);
        expect(info.hoisted_count == 1u);
        expect(info.hoisted_structured_count == 1u);
        expect(info.hoisted_plain_cfg_count == 0u);
        expect(sum->parent_block() == owner);
        expect(appears_before(owner, sum, loop));
        expect(xir_verify_module(&m).succeeded());
    };

}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_licm();
    return 0;
}
