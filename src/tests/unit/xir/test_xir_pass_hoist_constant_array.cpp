// Tests for the `hoist_constant_array` pass.
//
// The pass replaces a local array that is fully initialized with constants in
// the entry block by an aggregate `Constant`, rewriting element loads into
// `EXTRACT` on that constant. Every test re-verifies the module so a rejected
// (no-op) case is as observable as an accepted one.

#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/ast/type_registry.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/hoist_constant_array.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/verifier.h>

#include <array>
#include <cstring>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] size_t count_tag(FunctionDefinition *f,
                               DerivedInstructionTag tag) noexcept {
    if (f == nullptr) { return 0u; }
    size_t count = 0u;
    f->traverse_instructions([&](Instruction *inst) noexcept {
        if (inst->derived_instruction_tag() == tag) { count++; }
    });
    return count;
}

[[nodiscard]] Constant *uint32_constant(Module &m, uint32_t value) noexcept {
    return m.create_constant(Type::of<uint32_t>(), &value);
}

[[nodiscard]] Constant *float_constant(Module &m, float value) noexcept {
    return m.create_constant(Type::of<float>(), &value);
}

[[nodiscard]] Constant *int_constant(Module &m, int32_t value) noexcept {
    return m.create_constant(Type::of<int>(), &value);
}

}// namespace

void reg_hoist_constant_array() {

    "hoist_constant_array_element_stores_become_extract"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *index = f->create_value_argument(Type::of<uint32_t>());
        auto *body = f->create_body_block();
        auto *array_type = Type::array(Type::of<float>(), 3u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        std::array<float, 3u> expected{1.5f, -2.0f, 4.25f};
        for (auto i = 0u; i < expected.size(); ++i) {
            auto *element = b.gep(Type::of<float>(), array,
                                  {uint32_constant(m, i)});
            b.store(element, float_constant(m, expected[i]));
        }
        auto *dynamic_gep = b.gep(Type::of<float>(), array, {index});
        auto *loaded = b.load(Type::of<float>(), dynamic_gep);
        auto *ret = b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(info.hoisted_array_count == 1u);
        expect(info.rewritten_load_count == 1u);
        expect(info.changed());
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 0u)
            << "the local allocation must be removed";
        expect(count_tag(f, DerivedInstructionTag::STORE) == 0u);
        expect(count_tag(f, DerivedInstructionTag::LOAD) == 0u);
        expect(ret->return_value() != loaded);
        expect(ret->return_value()->isa<ArithmeticInst>());
        auto *extract = static_cast<ArithmeticInst *>(ret->return_value());
        expect(extract->op() == ArithmeticOp::EXTRACT);
        expect(extract->operand_count() == 2u);
        expect(extract->operand(1u) == index);
        expect(extract->operand(0u)->isa<Constant>());
        auto *hoisted = static_cast<Constant *>(extract->operand(0u));
        expect(hoisted->type() == array_type);
        expect(std::memcmp(hoisted->data(), expected.data(),
                           sizeof(expected)) == 0)
            << "the hoisted aggregate must hold the exact stored bytes";
        expect(xir_verify_module(&m).succeeded());

        auto second = hoist_constant_array_pass_run_on_function(f);
        expect(!second.changed());
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_whole_array_store_feeds_whole_array_load"_test = [] {
        Module m;
        auto *array_type = Type::array(Type::of<int>(), 4u);
        auto *f = m.create_callable(array_type);
        auto *body = f->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        b.store(array, m.create_constant_zero(array_type));
        auto *overridden = b.gep(Type::of<int>(), array, {uint32_constant(m, 2u)});
        b.store(overridden, int_constant(m, 9));
        auto *loaded = b.load(array_type, array);
        auto *ret = b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(info.hoisted_array_count == 1u);
        expect(info.rewritten_load_count == 1u);
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 0u);
        expect(count_tag(f, DerivedInstructionTag::STORE) == 0u);
        expect(ret->return_value() != loaded);
        expect(ret->return_value()->isa<Constant>());
        auto *hoisted = static_cast<Constant *>(ret->return_value());
        expect(hoisted->type() == array_type);
        std::array<int32_t, 4u> expected{0, 0, 9, 0};
        expect(std::memcmp(hoisted->data(), expected.data(),
                           sizeof(expected)) == 0);
        expect(xir_verify_module(&m).succeeded());

        auto second = hoist_constant_array_pass_run_on_function(f);
        expect(!second.changed());
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_later_store_overrides_earlier"_test = [] {
        Module m;
        auto *array_type = Type::array(Type::of<int>(), 2u);
        auto *f = m.create_callable(array_type);
        auto *body = f->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        auto *first = b.gep(Type::of<int>(), array, {uint32_constant(m, 0u)});
        auto *second = b.gep(Type::of<int>(), array, {uint32_constant(m, 1u)});
        b.store(first, int_constant(m, 1));
        b.store(second, int_constant(m, 2));
        // A later constant store to the same element wins.
        b.store(first, int_constant(m, 7));
        auto *loaded = b.load(array_type, array);
        auto *ret = b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(info.hoisted_array_count == 1u);
        expect(ret->return_value()->isa<Constant>());
        std::array<int32_t, 2u> expected{7, 2};
        expect(std::memcmp(static_cast<Constant *>(ret->return_value())->data(),
                           expected.data(), sizeof(expected)) == 0);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_whole_array_store_after_element_stores_wins"_test = [] {
        Module m;
        auto *array_type = Type::array(Type::of<int>(), 3u);
        auto *f = m.create_callable(array_type);
        auto *body = f->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        b.store(b.gep(Type::of<int>(), array, {uint32_constant(m, 0u)}),
                int_constant(m, 5));
        std::array<int32_t, 3u> raw{-3, -3, -3};
        b.store(array, m.create_constant(array_type, raw.data()));
        auto *loaded = b.load(array_type, array);
        auto *ret = b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(info.hoisted_array_count == 1u);
        expect(ret->return_value()->isa<Constant>());
        expect(std::memcmp(static_cast<Constant *>(ret->return_value())->data(),
                           raw.data(), sizeof(raw)) == 0);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_rejects_partially_initialized_array"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *index = f->create_value_argument(Type::of<uint32_t>());
        auto *body = f->create_body_block();
        auto *array_type = Type::array(Type::of<float>(), 3u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        for (auto i = 0u; i < 2u; ++i) {
            auto *element = b.gep(Type::of<float>(), array,
                                  {uint32_constant(m, i)});
            b.store(element, float_constant(m, 1.0f));
        }
        auto *loaded = b.load(Type::of<float>(),
                              b.gep(Type::of<float>(), array, {index}));
        b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(!info.changed()) << "element 2 has no proven initial value";
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 1u);
        expect(count_tag(f, DerivedInstructionTag::STORE) == 2u);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_rejects_non_constant_store_value"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *value = f->create_value_argument(Type::of<float>());
        auto *body = f->create_body_block();
        auto *array_type = Type::array(Type::of<float>(), 2u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        b.store(b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)}), value);
        b.store(b.gep(Type::of<float>(), array, {uint32_constant(m, 1u)}),
                float_constant(m, 3.0f));
        auto *loaded = b.load(Type::of<float>(),
                              b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)}));
        b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(!info.changed());
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_rejects_dynamic_index_store"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *index = f->create_value_argument(Type::of<uint32_t>());
        auto *body = f->create_body_block();
        auto *array_type = Type::array(Type::of<float>(), 2u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        b.store(b.gep(Type::of<float>(), array, {index}), float_constant(m, 1.0f));
        b.store(b.gep(Type::of<float>(), array, {uint32_constant(m, 1u)}),
                float_constant(m, 2.0f));
        auto *loaded = b.load(Type::of<float>(),
                              b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)}));
        b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(!info.changed());
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_rejects_store_outside_entry_block"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *flag = f->create_value_argument(Type::of<bool>());
        auto *body = f->create_body_block();
        auto *array_type = Type::array(Type::of<float>(), 2u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        b.store(b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)}),
                float_constant(m, 1.0f));
        auto *if_inst = b.if_(flag);
        auto *true_block = if_inst->create_true_block();
        auto *false_block = if_inst->create_false_block();
        auto *merge = if_inst->create_merge_block();
        b.set_insertion_point(true_block);
        b.store(b.gep(Type::of<float>(), array, {uint32_constant(m, 1u)}),
                float_constant(m, 2.0f));
        b.br(merge);
        b.set_insertion_point(false_block);
        b.br(merge);
        b.set_insertion_point(merge);
        auto *loaded = b.load(Type::of<float>(),
                              b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)}));
        b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(!info.changed()) << "the entry block does not fully initialize the array";
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_rejects_store_after_load"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *body = f->create_body_block();
        auto *array_type = Type::array(Type::of<float>(), 2u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        auto *zero = b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)});
        auto *one = b.gep(Type::of<float>(), array, {uint32_constant(m, 1u)});
        auto *early = b.load(Type::of<float>(), zero);
        b.store(zero, float_constant(m, 1.0f));
        b.store(one, float_constant(m, 2.0f));
        auto *sum = b.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                           {early, float_constant(m, 0.5f)});
        b.return_(sum);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(!info.changed()) << "a load observes the pre-store contents";
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_rejects_pointer_passed_to_call"_test = [] {
        Module m;
        auto *array_type = Type::array(Type::of<float>(), 2u);
        auto *callee = m.create_callable(Type::of<void>());
        callee->create_reference_argument(array_type);
        auto *callee_body = callee->create_body_block();
        XIRBuilder cb;
        cb.set_insertion_point(callee_body);
        cb.return_void();

        auto *f = m.create_callable(Type::of<float>());
        auto *body = f->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        b.store(array, m.create_constant_zero(array_type));
        b.call(Type::of<void>(), callee, {array});
        auto *loaded = b.load(Type::of<float>(),
                              b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)}));
        b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(!info.changed());
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_rejects_shared_allocation"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *body = f->create_body_block();
        auto *array_type = Type::array(Type::of<float>(), 2u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_shared(array_type);
        b.store(array, m.create_constant_zero(array_type));
        auto *loaded = b.load(Type::of<float>(),
                              b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)}));
        b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(!info.changed()) << "shared memory is not private immutable storage";
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_rejects_annotated_load"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<float>());
        auto *body = f->create_body_block();
        auto *array_type = Type::array(Type::of<float>(), 2u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *array = b.alloca_local(array_type);
        b.store(array, m.create_constant_zero(array_type));
        auto *loaded = b.load(Type::of<float>(),
                              b.gep(Type::of<float>(), array, {uint32_constant(m, 0u)}));
        loaded->set_location("hoist_constant_array.cpp", 11);
        b.return_(loaded);

        auto info = hoist_constant_array_pass_run_on_function(f);
        expect(!info.changed()) << "an annotated load has a unique metadata owner";
        expect(count_tag(f, DerivedInstructionTag::ALLOCA) == 1u);
        expect(xir_verify_module(&m).succeeded());
    };

    "hoist_constant_array_null_and_bodyless_inputs_are_noops"_test = [] {
        expect(!hoist_constant_array_pass_run_on_function(nullptr).changed());
        expect(!hoist_constant_array_pass_run_on_module(nullptr).changed());
        Module empty;
        PassReport empty_report;
        expect(!hoist_constant_array_pass_run_on_module(&empty, &empty_report)
                    .changed());
        expect(empty_report.entries().size() == 2u);

        Module m;
        auto *declaration = m.create_callable(Type::of<void>());
        expect(!hoist_constant_array_pass_run_on_function(declaration).changed());
        // A body with no array candidates at all.
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        b.return_void();
        expect(!hoist_constant_array_pass_run_on_function(k).changed());
        expect(xir_verify_function(k).succeeded());
    };

    "hoist_constant_array_reports_module_statistics"_test = [] {
        Module m;
        for (auto i = 0; i < 2; ++i) {
            auto *f = m.create_callable(Type::of<float>());
            auto *body = f->create_body_block();
            auto *array_type = Type::array(Type::of<float>(), 2u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *array = b.alloca_local(array_type);
            b.store(array, m.create_constant_zero(array_type));
            auto *loaded = b.load(Type::of<float>(),
                                  b.gep(Type::of<float>(), array,
                                        {uint32_constant(m, 0u)}));
            b.return_(loaded);
        }
        PassReport report;
        auto info = hoist_constant_array_pass_run_on_module(&m, &report);
        expect(info.hoisted_array_count == 2u);
        expect(info.rewritten_load_count == 2u);
        expect(report.entries().size() == 2u);
        auto found_hoisted = false;
        auto found_rewritten = false;
        for (auto &&entry : report.entries()) {
            if (entry.key == "hoisted_array" && entry.value == 2u) {
                found_hoisted = true;
            }
            if (entry.key == "rewritten_load" && entry.value == 2u) {
                found_rewritten = true;
            }
        }
        expect(found_hoisted);
        expect(found_rewritten);
        expect(xir_verify_module(&m).succeeded());
        expect(!hoist_constant_array_pass_run_on_module(&m).changed());
        expect(xir_verify_module(&m).succeeded());
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_hoist_constant_array();
    return 0;
}
