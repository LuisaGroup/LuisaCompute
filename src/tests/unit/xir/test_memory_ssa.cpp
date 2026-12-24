// Test for Scoped 3-Partition MemorySSA and MemorySSA-aware EarlyCSE/GVN/
// LICM/DSE (Plan 04 Part A).
// This test covers:
// - alias analysis strengthening (byte intervals, resource kinds, flattened
//   GEP paths, texture-sample vs write contract)
// - MemorySSA construction: 3-scope partitioning, dominance-frontier
//   MemoryPhi placement on diamonds and loops, clobber walker NoAlias
//   skipping, clobber-all stops (barriers, atomics, volatile, aliasing
//   writes, reference-argument stores, calls), and read-only CLOCK /
//   stateful ray-query handling
// - MemorySSA-backed early_cse (load CSE, store->load forwarding, negative
//   barrier/aliasing/volatile/metadata cases)
// - MemorySSA-backed gvn (load value numbering, conservative load PRE,
//   non-speculative global reads, excluded sampling/ray-query reads)
// - MemorySSA-backed licm (invariant buffer-read hoisting, 0-trip guards,
//   3-partition isolation, bounded local alloca scalar promotion and
//   negative escape/metadata/coro cases)
// - MemorySSA + PostDomTree dead_store_elimination (cross-block overwritten
//   stores, barrier/read/atomic/call guards, dead end-of-function local
//   stores, metadata and volatile retention)

#include "ut/ut.hpp"

#include <luisa/ast/type.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/ray.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/function.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/metadata/comment.h>
#include <luisa/xir/metadata/location.h>
#include <luisa/xir/passes/alias_analysis.h>
#include <luisa/xir/passes/dead_store_elimination.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/gvn.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/memory_ssa.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] Constant *uint_const(Module &m, uint32_t value) noexcept {
    return m.create_constant(Type::of<uint>(), &value);
}

[[nodiscard]] Constant *int_const(Module &m, int32_t value) noexcept {
    return m.create_constant(Type::of<int>(), &value);
}

[[nodiscard]] Constant *float_const(Module &m, float value) noexcept {
    return m.create_constant(Type::of<float>(), &value);
}

void expect_verify(Module &m) noexcept {
    auto result = xir_verify_module(&m);
    expect(result.succeeded())
        << (result.errors.empty() ?
                "unknown XIR verification error" :
                result.errors.front().message.c_str());
}

[[nodiscard]] CallableFunction *make_void_callee(Module &m) noexcept {
    auto *callee = m.create_callable(nullptr);
    auto *body = callee->create_body_block();
    XIRBuilder b;
    b.set_insertion_point(body);
    b.return_void();
    return callee;
}

[[nodiscard]] size_t count_phi_in_block(BasicBlock *block) noexcept {
    size_t count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->isa<PhiInst>()) { ++count; }
    }
    return count;
}

[[nodiscard]] size_t count_tag_in_block(BasicBlock *block,
                                        DerivedInstructionTag tag) noexcept {
    size_t count = 0u;
    for (auto *inst : block->instructions()) {
        if (inst->derived_instruction_tag() == tag) { ++count; }
    }
    return count;
}

}// namespace

// ---------------------------------------------------------------------------
// Alias analysis strengthening
// ---------------------------------------------------------------------------

static void reg_alias_strengthening() {

    "alias_strengthening_byte_buffer_intervals"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *read0 = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                             {buffer, uint_const(m, 0u)});
        auto *read4 = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                             {buffer, uint_const(m, 4u)});
        auto *read0_again = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                                   {buffer, uint_const(m, 0u)});
        auto *read2 = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                             {buffer, uint_const(m, 2u)});
        b.return_void();

        expect(alias_analysis_query(read0, read4) == AliasResult::NoAlias);
        expect(alias_analysis_query(read0, read0_again) == AliasResult::MustAlias);
        expect(alias_analysis_query(read0, read2) == AliasResult::MayAlias);
    };

    "alias_strengthening_device_address_intervals"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *address = k->create_value_argument(Type::of<uint64_t>());
        uint64_t four_value = 4u;
        auto *four = m.create_constant(Type::of<uint64_t>(), &four_value);
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *base_read = b.call(Type::of<float>(), ResourceReadOp::DEVICE_ADDRESS_READ,
                                 {address});
        auto *offset4 = b.call(Type::of<uint64_t>(), ArithmeticOp::BINARY_ADD,
                               {address, four});
        auto *disjoint_read = b.call(Type::of<float>(), ResourceReadOp::DEVICE_ADDRESS_READ,
                                     {offset4});
        auto *same_offset = b.call(Type::of<uint64_t>(), ArithmeticOp::BINARY_ADD,
                                   {address, four});
        auto *same_read = b.call(Type::of<float>(), ResourceReadOp::DEVICE_ADDRESS_READ,
                                 {same_offset});
        b.return_void();

        expect(alias_analysis_query(base_read, disjoint_read) == AliasResult::NoAlias);
        expect(alias_analysis_query(disjoint_read, same_read) == AliasResult::MustAlias);
    };

    "alias_strengthening_resource_kinds_and_texture_sample_contract"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *texture = k->create_resource_argument(Type::texture(Type::of<float>(), 2u));
        auto *accel = k->create_resource_argument(Type::of<Accel>());
        auto *indirect = k->create_reference_argument(Type::custom("LC_IndirectDispatchBuffer"));
        auto *body = k->create_body_block();
        auto *instance = m.create_constant_zero(Type::of<uint>());
        auto *new_user_id = m.create_constant_one(Type::of<uint>());
        auto *uv = m.create_constant_zero(Type::of<float2>());
        auto *selector = m.create_constant_zero(Type::of<uint>());
        auto *zero = m.create_constant_zero(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *buffer_write = b.call(ResourceWriteOp::BUFFER_WRITE,
                                    {buffer, zero, int_const(m, 1)});
        auto *texture_read = b.call(Type::of<float4>(), ResourceReadOp::TEXTURE2D_READ,
                                    {texture, uv});
        auto *accel_write = b.call(ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID,
                                   {accel, instance, new_user_id});
        auto *indirect_write = b.call(ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL,
                                      {indirect, zero, m.create_constant_one(Type::of<uint3>()),
                                       m.create_constant_one(Type::of<uint3>()), zero});
        auto *sample = b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                              {texture, uv, selector, selector});
        b.return_void();

        expect(alias_analysis_query(buffer_write, texture_read) == AliasResult::NoAlias);
        expect(alias_analysis_query(buffer_write, accel_write) == AliasResult::NoAlias);
        expect(alias_analysis_query(buffer_write, indirect_write) == AliasResult::NoAlias);
        expect(alias_analysis_query(texture_read, accel_write) == AliasResult::NoAlias);
        expect(alias_analysis_query(sample, buffer_write) == AliasResult::NoAlias);
        expect(alias_analysis_query(sample, accel_write) == AliasResult::NoAlias);
        // Distinct buffer arguments may still alias (overlapping views).
        auto *other_buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *other_read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                  {other_buffer, zero});
        auto *buffer_read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                   {buffer, zero});
        expect(alias_analysis_query(buffer_read, other_read) == AliasResult::MayAlias);
        expect(alias_analysis_query(sample, texture_read) == AliasResult::MayAlias);
    };

    "alias_strengthening_flattened_nested_gep_disjointness"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *inner = Type::array(Type::of<float>(), 2u);
        auto *outer = Type::array(inner, 2u);
        auto *base = b.alloca_local(outer);
        auto *row0 = b.gep(inner, base, {uint_const(m, 0u)});
        auto *row1 = b.gep(inner, base, {uint_const(m, 1u)});
        auto *row0_field0 = b.gep(Type::of<float>(), row0, {uint_const(m, 0u)});
        auto *row0_field1 = b.gep(Type::of<float>(), row0, {uint_const(m, 1u)});
        auto *row1_field0 = b.gep(Type::of<float>(), row1, {uint_const(m, 0u)});
        auto *load00 = b.load(Type::of<float>(), row0_field0);
        auto *load01 = b.load(Type::of<float>(), row0_field1);
        auto *load10 = b.load(Type::of<float>(), row1_field0);
        b.return_void();

        expect(alias_analysis_query(load00, load01) == AliasResult::NoAlias);
        expect(alias_analysis_query(load00, load10) == AliasResult::NoAlias);
        expect(alias_analysis_query(load01, load10) == AliasResult::NoAlias);
    };
}

// ---------------------------------------------------------------------------
// MemorySSA construction
// ---------------------------------------------------------------------------

static void reg_memory_ssa() {

    "memory_ssa_three_partition_scopes"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *one = int_const(m, 1);
        auto *zero = uint_const(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<int>());
        auto *shared = b.alloca_shared(Type::of<int>());
        auto *sink = b.alloca_local(Type::of<int2>());
        auto *local_store = b.store(local, one);
        auto *buffer_write = b.call(ResourceWriteOp::BUFFER_WRITE,
                                    {buffer, zero, one});
        auto *shared_store = b.store(shared, one);
        auto *local_load = b.load(Type::of<int>(), local);
        auto *buffer_read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                   {buffer, zero});
        b.store(sink, b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE,
                             {local_load, buffer_read}));
        b.return_void();

        auto dom_tree = compute_dom_tree(k);
        MemorySSA mssa;
        mssa.build(k, dom_tree);
        expect(mssa.is_valid());
        expect(mssa.get_live_on_entry(MemoryPartition::LOCAL) != nullptr);
        expect(mssa.get_live_on_entry(MemoryPartition::SHARED) != nullptr);
        expect(mssa.get_live_on_entry(MemoryPartition::GLOBAL) != nullptr);
        expect(mssa.get_live_on_entry(MemoryPartition::LOCAL) !=
               mssa.get_live_on_entry(MemoryPartition::GLOBAL));

        auto *local_store_access = mssa.get_access(local_store, MemoryPartition::LOCAL);
        expect(local_store_access != nullptr);
        expect(local_store_access->kind() == MemoryAccessKind::DEF);
        expect(mssa.get_access(local_store, MemoryPartition::SHARED) == nullptr);
        expect(mssa.get_access(local_store, MemoryPartition::GLOBAL) == nullptr);

        auto *shared_store_access = mssa.get_access(shared_store, MemoryPartition::SHARED);
        expect(shared_store_access != nullptr);
        expect(shared_store_access->kind() == MemoryAccessKind::DEF);
        expect(mssa.get_access(shared_store, MemoryPartition::LOCAL) == nullptr);
        expect(mssa.get_access(shared_store, MemoryPartition::GLOBAL) == nullptr);

        auto *buffer_write_access = mssa.get_access(buffer_write, MemoryPartition::GLOBAL);
        expect(buffer_write_access != nullptr);
        expect(buffer_write_access->kind() == MemoryAccessKind::DEF);
        expect(mssa.get_access(buffer_write, MemoryPartition::LOCAL) == nullptr);
        expect(mssa.get_access(buffer_write, MemoryPartition::SHARED) == nullptr);

        // Cross-scope clobbers are skipped: the local load resolves to the
        // local store even though a global write happened in between.
        auto *local_load_access = mssa.get_access(local_load, MemoryPartition::LOCAL);
        expect(local_load_access != nullptr);
        expect(local_load_access->kind() == MemoryAccessKind::USE);
        expect(mssa.get_clobbering_access(local_load_access) == local_store_access);
        expect(!mssa.is_clobber_all(local_store_access));

        auto *buffer_read_access = mssa.get_access(buffer_read, MemoryPartition::GLOBAL);
        expect(buffer_read_access != nullptr);
        expect(mssa.get_clobbering_access(buffer_read_access) == buffer_write_access);
    };

    "memory_ssa_structured_cfg_fails_closed"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *loop = b.loop();
        auto *prep = loop->create_prepare_block();
        auto *loop_body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        b.set_insertion_point(prep);
        b.br(loop_body);
        b.set_insertion_point(loop_body);
        b.br(update);
        b.set_insertion_point(update);
        b.br(prep);
        b.set_insertion_point(merge);
        b.return_void();

        auto dom_tree = compute_dom_tree(k);
        MemorySSA mssa;
        mssa.build(k, dom_tree);
        expect(!mssa.is_valid());
        expect(mssa.get_live_on_entry(MemoryPartition::LOCAL) == nullptr);
        expect(mssa.get_clobbering_access(nullptr) == nullptr);
    };

    "memory_ssa_diamond_phi_placement"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = int_const(m, 1);
        auto *two = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *write_true = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *write_false = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        b.return_void();

        auto dom_tree = compute_dom_tree(k);
        MemorySSA mssa;
        mssa.build(k, dom_tree);
        expect(mssa.is_valid());
        auto *phi = mssa.get_block_phi(merge_block, MemoryPartition::GLOBAL);
        expect(phi != nullptr);
        expect(phi->kind() == MemoryAccessKind::PHI);
        expect(phi->partition() == MemoryPartition::GLOBAL);
        expect(phi->incoming_count() == 2u);
        expect(mssa.get_block_phi(merge_block, MemoryPartition::LOCAL) == nullptr);
        expect(mssa.get_block_phi(merge_block, MemoryPartition::SHARED) == nullptr);
        auto *access_true = mssa.get_access(write_true, MemoryPartition::GLOBAL);
        auto *access_false = mssa.get_access(write_false, MemoryPartition::GLOBAL);
        expect(phi->incoming_for(true_block) == access_true);
        expect(phi->incoming_for(false_block) == access_false);

        auto *read_access = mssa.get_access(read, MemoryPartition::GLOBAL);
        expect(read_access != nullptr);
        expect(read_access->kind() == MemoryAccessKind::USE);
        expect(mssa.get_clobbering_access(read_access) == phi);
    };

    "memory_ssa_loop_phi_and_noalias_write_skip"_test = [] {
        // Aliasing loop write creates a phi that becomes the clobber.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(header);
            b.set_insertion_point(header);
            auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            b.cond_br(cond, body, exit);
            b.set_insertion_point(body);
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
            b.br(header);
            b.set_insertion_point(exit);
            b.return_void();

            auto dom_tree = compute_dom_tree(k);
            MemorySSA mssa;
            mssa.build(k, dom_tree);
            expect(mssa.is_valid());
            auto *phi = mssa.get_block_phi(header, MemoryPartition::GLOBAL);
            expect(phi != nullptr);
            expect(phi->incoming_count() == 2u);
            auto *read_access = mssa.get_access(read, MemoryPartition::GLOBAL);
            expect(read_access != nullptr);
            expect(mssa.get_clobbering_access(read_access) == phi);
        }
        // A NoAlias loop write is skipped; the walker still resolves to
        // live-on-entry despite the header memory phi.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            auto *one = uint_const(m, 1u);
            auto *value = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(entry);
            b.br(header);
            b.set_insertion_point(header);
            auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            b.cond_br(cond, body, exit);
            b.set_insertion_point(body);
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one, value});
            b.br(header);
            b.set_insertion_point(exit);
            b.return_void();

            auto dom_tree = compute_dom_tree(k);
            MemorySSA mssa;
            mssa.build(k, dom_tree);
            expect(mssa.is_valid());
            expect(mssa.get_block_phi(header, MemoryPartition::GLOBAL) != nullptr);
            auto *read_access = mssa.get_access(read, MemoryPartition::GLOBAL);
            expect(read_access != nullptr);
            expect(mssa.get_clobbering_access(read_access) ==
                   mssa.get_live_on_entry(MemoryPartition::GLOBAL));
        }
    };

    "memory_ssa_clobber_walker_stops_at_barriers_atomics_volatile_calls"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *one = int_const(m, 1);
        auto *zero = uint_const(m, 0u);
        auto *index_one = uint_const(m, 1u);
        auto *callee = m.create_external_function(nullptr);
        callee->create_reference_argument(Type::of<int>());
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *local = b.alloca_local(Type::of<int>());
        auto *shared = b.alloca_shared(Type::of<int>());
        auto *sink = b.alloca_local(Type::of<int>());
        auto *local_store = b.store(local, one);
        auto *sync = b.synchronize_block();
        auto *local_load = b.load(Type::of<int>(), local);
        auto *shared_store = b.store(shared, one);
        auto *sync2 = b.synchronize_block();
        auto *shared_load = b.load(Type::of<int>(), shared);
        auto *buffer_write = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
        auto *buffer_read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                   {buffer, zero});
        auto *other_write = b.call(ResourceWriteOp::BUFFER_WRITE,
                                   {buffer, index_one, one});
        auto *buffer_read2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                    {buffer, zero});
        auto *volatile_read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_VOLATILE_READ,
                                     {buffer, zero});
        auto *buffer_read3 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                    {buffer, zero});
        auto *shared_atomic = b.atomic_fetch_add(Type::of<int>(), shared, {}, one);
        auto *shared_load2 = b.load(Type::of<int>(), shared);
        auto *split_wait = b.split_barrier_wait();
        auto *shared_load3 = b.load(Type::of<int>(), shared);
        auto *call = b.call(nullptr, callee, {local});
        auto *local_load2 = b.load(Type::of<int>(), local);
        // Keep values live so the verifier sees ordinary IR.
        b.store(sink, b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                             {local_load, shared_load}));
        b.store(sink, b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                             {buffer_read, buffer_read2}));
        b.store(sink, b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                             {buffer_read3, shared_load2}));
        b.store(sink, b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD,
                             {shared_load3, local_load2}));
        b.return_void();

        auto dom_tree = compute_dom_tree(k);
        MemorySSA mssa;
        mssa.build(k, dom_tree);
        expect(mssa.is_valid());

        // Barrier clobbers SHARED and GLOBAL but NEVER LOCAL.
        expect(mssa.get_access(sync, MemoryPartition::LOCAL) == nullptr);
        auto *sync_shared = mssa.get_access(sync, MemoryPartition::SHARED);
        auto *sync_global = mssa.get_access(sync, MemoryPartition::GLOBAL);
        expect(sync_shared != nullptr && sync_shared->is_clobber_all());
        expect(sync_global != nullptr && sync_global->is_clobber_all());
        expect(mssa.is_clobber_all(sync_shared));
        expect(mssa.get_clobbering_access(
                   mssa.get_access(local_load, MemoryPartition::LOCAL)) ==
               mssa.get_access(local_store, MemoryPartition::LOCAL));
        expect(mssa.get_clobbering_access(
                   mssa.get_access(shared_load, MemoryPartition::SHARED)) ==
               mssa.get_access(sync2, MemoryPartition::SHARED));

        // Normal resource write is a precise (non-clobber-all) def; a NoAlias
        // write in between is skipped.
        auto *write_access = mssa.get_access(buffer_write, MemoryPartition::GLOBAL);
        auto *read_access = mssa.get_access(buffer_read, MemoryPartition::GLOBAL);
        expect(write_access != nullptr && !write_access->is_clobber_all());
        expect(mssa.get_clobbering_access(read_access) == write_access);
        auto *other_write_access = mssa.get_access(other_write, MemoryPartition::GLOBAL);
        auto *read2_access = mssa.get_access(buffer_read2, MemoryPartition::GLOBAL);
        expect(mssa.get_clobbering_access(read2_access) == write_access);
        expect(mssa.get_clobbering_access(read2_access) != other_write_access);

        // Volatile read acts as a clobber-all stop.
        auto *volatile_access = mssa.get_access(volatile_read, MemoryPartition::GLOBAL);
        expect(volatile_access != nullptr);
        expect(volatile_access->kind() == MemoryAccessKind::DEF);
        expect(mssa.is_clobber_all(volatile_access));
        expect(mssa.get_clobbering_access(
                   mssa.get_access(buffer_read3, MemoryPartition::GLOBAL)) ==
               volatile_access);

        // Shared atomic stops the shared walk.
        auto *atomic_access = mssa.get_access(shared_atomic, MemoryPartition::SHARED);
        expect(atomic_access != nullptr);
        expect(atomic_access->kind() == MemoryAccessKind::DEF);
        expect(mssa.is_clobber_all(atomic_access));
        expect(mssa.get_clobbering_access(
                   mssa.get_access(shared_load2, MemoryPartition::SHARED)) ==
               atomic_access);

        // Split barrier wait clobbers SHARED and GLOBAL.
        auto *split_shared = mssa.get_access(split_wait, MemoryPartition::SHARED);
        expect(split_shared != nullptr && split_shared->is_clobber_all());
        expect(mssa.get_clobbering_access(
                   mssa.get_access(shared_load3, MemoryPartition::SHARED)) ==
               split_shared);

        // Call clobbers every partition.
        auto *call_local = mssa.get_access(call, MemoryPartition::LOCAL);
        expect(call_local != nullptr && call_local->is_clobber_all());
        expect(mssa.get_access(call, MemoryPartition::SHARED) != nullptr);
        expect(mssa.get_access(call, MemoryPartition::GLOBAL) != nullptr);
        expect(mssa.get_clobbering_access(
                   mssa.get_access(local_load2, MemoryPartition::LOCAL)) ==
               call_local);
    };

    "memory_ssa_reference_argument_store_defs_local_and_shared"_test = [] {
        Module m;
        auto *f = m.create_callable(nullptr);
        auto *ref = f->create_reference_argument(Type::of<int>());
        auto *body = f->create_body_block();
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *ref_store = b.store(ref, one);
        auto *ref_load = b.load(Type::of<int>(), ref);
        b.return_void();

        auto dom_tree = compute_dom_tree(f);
        MemorySSA mssa;
        mssa.build(f, dom_tree);
        expect(mssa.is_valid());
        auto *local_def = mssa.get_access(ref_store, MemoryPartition::LOCAL);
        auto *shared_def = mssa.get_access(ref_store, MemoryPartition::SHARED);
        expect(local_def != nullptr && local_def->kind() == MemoryAccessKind::DEF);
        expect(local_def->is_clobber_all());
        expect(shared_def != nullptr && shared_def->kind() == MemoryAccessKind::DEF);
        expect(shared_def->is_clobber_all());
        expect(mssa.get_access(ref_store, MemoryPartition::GLOBAL) == nullptr);
        auto *local_use = mssa.get_access(ref_load, MemoryPartition::LOCAL);
        auto *shared_use = mssa.get_access(ref_load, MemoryPartition::SHARED);
        expect(local_use != nullptr && local_use->kind() == MemoryAccessKind::USE);
        expect(shared_use != nullptr && shared_use->kind() == MemoryAccessKind::USE);
        expect(mssa.get_clobbering_access(local_use) == local_def);
        expect(mssa.get_clobbering_access(shared_use) == shared_def);
    };

    "memory_ssa_ignores_clock_and_ray_query_reads_in_clobber_walk"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *accel = k->create_resource_argument(Type::of<Accel>());
        auto *ray = k->create_value_argument(Type::of<Ray>());
        auto *mask = m.create_constant_one(Type::of<uint>());
        auto *body = k->create_body_block();
        auto *one = int_const(m, 1);
        auto *zero = uint_const(m, 0u);
        auto *sink = int_const(m, 0);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
        auto *clock = b.clock();
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        auto *query = b.call(Type::custom("LC_RayQueryAll"),
                             ResourceQueryOp::RAY_TRACING_QUERY_ALL,
                             {accel, ray, mask});
        auto *read2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        b.store(b.alloca_local(Type::of<int>()),
                b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {read, read2}));
        static_cast<void>(clock);
        static_cast<void>(query);
        static_cast<void>(sink);
        b.return_void();

        auto dom_tree = compute_dom_tree(k);
        MemorySSA mssa;
        mssa.build(k, dom_tree);
        expect(mssa.is_valid());
        auto *clock_access = mssa.get_access(clock, MemoryPartition::GLOBAL);
        expect(clock_access != nullptr);
        expect(clock_access->kind() == MemoryAccessKind::USE);
        expect(!clock_access->is_clobber_all());
        auto *query_access = mssa.get_access(query, MemoryPartition::GLOBAL);
        expect(query_access != nullptr);
        expect(query_access->kind() == MemoryAccessKind::USE);
        expect(!query_access->is_clobber_all());
        // CLOCK and the ray-query constructor are USEs: they never clobber the
        // buffer read that follows.
        auto *write_access = mssa.get_access(write, MemoryPartition::GLOBAL);
        expect(mssa.get_clobbering_access(
                   mssa.get_access(read, MemoryPartition::GLOBAL)) == write_access);
        expect(mssa.get_clobbering_access(
                   mssa.get_access(read2, MemoryPartition::GLOBAL)) == write_access);
    };
}

// ---------------------------------------------------------------------------
// EarlyCSE
// ---------------------------------------------------------------------------

static void reg_memory_early_cse() {

    "memory_early_cse_cses_buffer_reads_across_noalias_write"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one_index = uint_const(m, 1u);
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *r1 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_index, one});
        auto *r2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
        auto *sink = b.alloca_local(Type::of<int2>());
        b.store(sink, pair);
        b.return_void();

        expect_verify(m);
        // Removing an instruction releases its list ownership. Hold it until
        // the post-pass linkage checks have finished.
        [[maybe_unused]] auto r2_lock = r2->lock();
        auto info = early_cse_pass_run_on_function(k);
        expect(info.eliminated_inst_count == 1u);
        expect(pair->operand(0u) == r1);
        expect(pair->operand(1u) == r1);
        expect(!r2->is_linked());
        expect(r1->is_linked());
        expect_verify(m);
    };

    "memory_early_cse_forwards_buffer_store_to_read"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *write = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        auto *sink = b.alloca_local(Type::of<int>());
        b.store(sink, read);
        b.return_void();

        expect_verify(m);
        [[maybe_unused]] auto read_lock = read->lock();
        auto info = early_cse_pass_run_on_function(k);
        expect(info.eliminated_inst_count == 1u);
        expect(!read->is_linked());
        expect(write->is_linked());
        expect_verify(m);
    };

    "memory_early_cse_forwards_byte_buffer_and_shared_store"_test = [] {
        // Byte-buffer store -> load forwarding.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(nullptr));
            auto *body = k->create_body_block();
            auto *zero = uint_const(m, 0u);
            auto *value = float_const(m, 2.5f);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *write = b.call(ResourceWriteOp::BYTE_BUFFER_WRITE,
                                 {buffer, zero, value});
            auto *read = b.call(Type::of<float>(), ResourceReadOp::BYTE_BUFFER_READ,
                                {buffer, zero});
            auto *sink = b.alloca_local(Type::of<float>());
            b.store(sink, read);
            b.return_void();

            expect_verify(m);
            [[maybe_unused]] auto read_lock = read->lock();
            auto info = early_cse_pass_run_on_function(k);
            expect(info.eliminated_inst_count == 1u);
            expect(!read->is_linked());
            expect(write->is_linked());
        }
        // Shared alloca store -> load forwarding.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *shared = b.alloca_shared(Type::of<int>());
            auto *store = b.store(shared, one);
            auto *load = b.load(Type::of<int>(), shared);
            auto *sink = b.alloca_local(Type::of<int>());
            b.store(sink, load);
            b.return_void();

            expect_verify(m);
            [[maybe_unused]] auto load_lock = load->lock();
            auto info = early_cse_pass_run_on_function(k);
            expect(info.eliminated_inst_count == 1u);
            expect(!load->is_linked());
            expect(store->is_linked());
        }
    };

    "memory_early_cse_refuses_cse_across_aliasing_shared_write"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *dynamic = k->create_value_argument(Type::of<uint>());
        auto *dynamic2 = k->create_value_argument(Type::of<uint>());
        auto *body = k->create_body_block();
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *shared = b.alloca_shared(Type::array(Type::of<int>(), 4u));
        auto *p1 = b.gep(Type::of<int>(), shared, {dynamic});
        auto *p2 = b.gep(Type::of<int>(), shared, {dynamic2});
        auto *r1 = b.load(Type::of<int>(), p1);
        b.store(p2, one);
        auto *r2 = b.load(Type::of<int>(), p1);
        auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
        auto *sink = b.alloca_local(Type::of<int2>());
        b.store(sink, pair);
        b.return_void();

        expect_verify(m);
        auto info = early_cse_pass_run_on_function(k);
        expect(info.eliminated_inst_count == 0u);
        expect(pair->operand(0u) == r1);
        expect(pair->operand(1u) == r2);
        expect(r1->is_linked());
        expect(r2->is_linked());
    };

    "memory_early_cse_refuses_cse_across_barrier_and_volatile"_test = [] {
        // Barrier between shared loads prevents CSE.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *shared = b.alloca_shared(Type::of<int>());
            auto *r1 = b.load(Type::of<int>(), shared);
            b.synchronize_block();
            auto *r2 = b.load(Type::of<int>(), shared);
            auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
            auto *sink = b.alloca_local(Type::of<int2>());
            b.store(sink, pair);
            b.return_void();

            auto info = early_cse_pass_run_on_function(k);
            expect(info.eliminated_inst_count == 0u);
            expect(pair->operand(0u) == r1);
            expect(pair->operand(1u) == r2);
        }
        // Volatile buffer reads are never deduplicated.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *body = k->create_body_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *r1 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_VOLATILE_READ,
                              {buffer, zero});
            auto *r2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_VOLATILE_READ,
                              {buffer, zero});
            auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
            auto *sink = b.alloca_local(Type::of<int2>());
            b.store(sink, pair);
            b.return_void();

            auto info = early_cse_pass_run_on_function(k);
            expect(info.eliminated_inst_count == 0u);
            expect(pair->operand(0u) == r1);
            expect(pair->operand(1u) == r2);
        }
    };

    "memory_early_cse_skips_implicit_lod_clock_and_stateful_ray_queries"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *texture = k->create_resource_argument(Type::texture(Type::of<float>(), 2u));
        auto *accel = k->create_resource_argument(Type::of<Accel>());
        auto *ray = k->create_value_argument(Type::of<Ray>());
        auto *uv = m.create_constant_zero(Type::of<float2>());
        auto *mask = m.create_constant_one(Type::of<uint>());
        auto *selector = m.create_constant_zero(Type::of<uint>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *sample0 = b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                               {texture, uv, selector, selector});
        auto *sample1 = b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                               {texture, uv, selector, selector});
        auto *sum = b.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD,
                           {sample0, sample1});
        auto *sink = b.alloca_local(Type::of<float4>());
        b.store(sink, sum);
        auto *clock0 = b.clock();
        auto *clock1 = b.clock();
        auto *query0 = b.call(Type::custom("LC_RayQueryAll"),
                              ResourceQueryOp::RAY_TRACING_QUERY_ALL,
                              {accel, ray, mask});
        auto *query1 = b.call(Type::custom("LC_RayQueryAll"),
                              ResourceQueryOp::RAY_TRACING_QUERY_ALL,
                              {accel, ray, mask});
        auto *query_storage = b.alloca_local(Type::custom("LC_RayQueryAll"));
        b.store(query_storage, query1);
        b.return_void();
        static_cast<void>(clock0);
        static_cast<void>(clock1);
        static_cast<void>(query0);

        auto info = early_cse_pass_run_on_function(k);
        expect(info.eliminated_inst_count == 0u);
        expect(sum->operand(0u) == sample0);
        expect(sum->operand(1u) == sample1);
        expect(sample0->is_linked());
        expect(sample1->is_linked());
        expect(clock0->is_linked());
        expect(clock1->is_linked());
        expect(query0->is_linked());
        expect(query1->is_linked());
    };

    "memory_early_cse_preserves_metadata_on_forwarded_and_cse_reads"_test = [] {
        // Annotated load is never replaced by a forwarded store value.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *body = k->create_body_block();
            auto *zero = uint_const(m, 0u);
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(body);
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
            auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                                {buffer, zero});
            read->set_location("memory_ssa_cse_meta.cpp", 5);
            auto *sink = b.alloca_local(Type::of<int>());
            b.store(sink, read);
            b.return_void();

            expect_verify(m);
            auto info = early_cse_pass_run_on_function(k);
            expect(info.eliminated_inst_count == 0u);
            expect(read->is_linked());
            expect(read->find_metadata<LocationMD>() != nullptr);
        }
        // Annotated duplicate read retains its distinct metadata owner.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *body = k->create_body_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *r1 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
            auto *r2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ,
                              {buffer, zero});
            r2->set_location("memory_ssa_cse_meta.cpp", 9);
            auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
            auto *sink = b.alloca_local(Type::of<int2>());
            b.store(sink, pair);
            b.return_void();

            expect_verify(m);
            auto info = early_cse_pass_run_on_function(k);
            expect(info.eliminated_inst_count == 0u);
            expect(r2->is_linked());
            expect(r2->find_metadata<LocationMD>() != nullptr);
        }
    };
}

// ---------------------------------------------------------------------------
// GVN
// ---------------------------------------------------------------------------

static void reg_memory_gvn() {

    "memory_gvn_cses_buffer_reads_same_and_across_blocks"_test = [] {
        // Same-block reads separated by a NoAlias write.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *body = k->create_body_block();
            auto *zero = uint_const(m, 0u);
            auto *one_index = uint_const(m, 1u);
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *r1 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, one_index, one});
            auto *r2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
            auto *sink = b.alloca_local(Type::of<int2>());
            b.store(sink, pair);
            b.return_void();

            expect_verify(m);
            [[maybe_unused]] auto r2_lock = r2->lock();
            auto info = gvn_pass_run_on_function(k);
            expect(info.replaced_inst_count == 1u);
            expect(pair->operand(0u) == r1);
            expect(pair->operand(1u) == r1);
            expect(!r2->is_linked());
            expect_verify(m);
        }
        // Cross-block read with the same clobbering access (live-on-entry).
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *entry = k->create_body_block();
            auto *next = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *r1 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            b.br(next);
            b.set_insertion_point(next);
            auto *r2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
            auto *sink = b.alloca_local(Type::of<int2>());
            b.store(sink, pair);
            b.return_void();

            expect_verify(m);
            [[maybe_unused]] auto r2_lock = r2->lock();
            auto info = gvn_pass_run_on_function(k);
            expect(info.replaced_inst_count == 1u);
            expect(pair->operand(0u) == r1);
            expect(pair->operand(1u) == r1);
            expect(!r2->is_linked());
            expect_verify(m);
        }
    };

    "memory_gvn_refuses_cse_across_aliasing_write_barrier_and_call"_test = [] {
        // Aliasing write to the exact same index.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *body = k->create_body_block();
            auto *zero = uint_const(m, 0u);
            auto *one = int_const(m, 1);
            auto *two = int_const(m, 2);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *r1 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two});
            auto *r2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
            auto *sink = b.alloca_local(Type::of<int2>());
            b.store(sink, pair);
            b.return_void();
            static_cast<void>(one);

            expect_verify(m);
            auto info = gvn_pass_run_on_function(k);
            expect(info.replaced_inst_count == 0u);
            expect(pair->operand(0u) == r1);
            expect(pair->operand(1u) == r2);
        }
        // Barrier between shared loads.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *shared = b.alloca_shared(Type::of<int>());
            auto *r1 = b.load(Type::of<int>(), shared);
            b.synchronize_block();
            auto *r2 = b.load(Type::of<int>(), shared);
            auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
            auto *sink = b.alloca_local(Type::of<int2>());
            b.store(sink, pair);
            b.return_void();

            auto info = gvn_pass_run_on_function(k);
            expect(info.replaced_inst_count == 0u);
            expect(pair->operand(0u) == r1);
            expect(pair->operand(1u) == r2);
        }
        // Unknown call clobbers every partition.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *callee = m.create_external_function(nullptr);
            auto *body = k->create_body_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *r1 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            b.call(nullptr, callee, std::initializer_list<Value *>{});
            auto *r2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
            auto *sink = b.alloca_local(Type::of<int2>());
            b.store(sink, pair);
            b.return_void();

            expect_verify(m);
            auto info = gvn_pass_run_on_function(k);
            expect(info.replaced_inst_count == 0u);
            expect(pair->operand(0u) == r1);
            expect(pair->operand(1u) == r2);
        }
    };

    "memory_gvn_never_value_numbers_implicit_lod_or_stateful_ray_queries"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *texture = k->create_resource_argument(Type::texture(Type::of<float>(), 2u));
        auto *accel = k->create_resource_argument(Type::of<Accel>());
        auto *ray = k->create_value_argument(Type::of<Ray>());
        auto *uv = m.create_constant_zero(Type::of<float2>());
        auto *selector = m.create_constant_zero(Type::of<uint>());
        auto *mask = m.create_constant_one(Type::of<uint>());
        auto *body = k->create_body_block();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *sample0 = b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                               {texture, uv, selector, selector});
        auto *sample1 = b.call(Type::of<float4>(), ResourceQueryOp::TEXTURE2D_SAMPLE,
                               {texture, uv, selector, selector});
        auto *sum = b.call(Type::of<float4>(), ArithmeticOp::BINARY_ADD,
                           {sample0, sample1});
        auto *sink = b.alloca_local(Type::of<float4>());
        b.store(sink, sum);
        auto *query0 = b.call(Type::custom("LC_RayQueryAll"),
                              ResourceQueryOp::RAY_TRACING_QUERY_ALL,
                              {accel, ray, mask});
        auto *query1 = b.call(Type::custom("LC_RayQueryAll"),
                              ResourceQueryOp::RAY_TRACING_QUERY_ALL,
                              {accel, ray, mask});
        auto *query_sink0 = b.alloca_local(Type::custom("LC_RayQueryAll"));
        b.store(query_sink0, query0);
        auto *query_sink1 = b.alloca_local(Type::custom("LC_RayQueryAll"));
        b.store(query_sink1, query1);
        b.return_void();

        auto info = gvn_pass_run_on_function(k);
        expect(info.replaced_inst_count == 0u);
        expect(sum->operand(0u) == sample0);
        expect(sum->operand(1u) == sample1);
        expect(query0->is_linked());
        expect(query1->is_linked());
    };

    "memory_gvn_load_pre_local_alloca_merge"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *callee = m.create_external_function(nullptr);
        callee->create_reference_argument(Type::of<int>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = int_const(m, 0);
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *local = b.alloca_local(Type::of<int>());
        b.store(local, zero);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.store(local, one);
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.call(nullptr, callee, {local});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *load = b.load(Type::of<int>(), local);
        auto *sink = b.alloca_local(Type::of<int>());
        b.store(sink, load);
        b.return_void();

        expect_verify(m);
        [[maybe_unused]] auto load_lock = load->lock();
        auto info = gvn_pass_run_on_function(k);
        expect(info.replaced_inst_count >= 1u);
        expect(!load->is_linked());
        // A phi is introduced at the merge block and a new load is inserted
        // in the single missing predecessor (the false arm).
        auto *phi = [&]() noexcept -> PhiInst * {
            for (auto *inst : merge_block->instructions()) {
                if (inst->isa<PhiInst>()) {
                    return static_cast<PhiInst *>(inst);
                }
            }
            return nullptr;
        }();
        expect(phi != nullptr);
        if (phi != nullptr) {
            expect(phi->type() == Type::of<int>());
            expect(phi->incoming_count() == 2u);
            expect(phi->incoming_value_uses()[0]->value() != nullptr);
        }
        expect(count_tag_in_block(false_block, DerivedInstructionTag::LOAD) == 1u);
        expect_verify(m);
    };

    "memory_gvn_pre_does_not_speculate_global_read"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *callee = make_void_callee(m);
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        b.call(nullptr, callee, std::initializer_list<Value *>{});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        auto *sink = b.alloca_local(Type::of<int>());
        b.store(sink, read);
        b.return_void();

        expect_verify(m);
        auto info = gvn_pass_run_on_function(k);
        expect(info.replaced_inst_count == 0u);
        expect(read->is_linked());
        expect(read->parent_block() == merge_block);
        expect(count_tag_in_block(false_block, DerivedInstructionTag::RESOURCE_READ) == 0u);
        expect(count_phi_in_block(merge_block) == 0u);
        expect_verify(m);
    };

    "memory_gvn_preserves_annotated_read_duplicate"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *body = k->create_body_block();
        auto *zero = uint_const(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *r1 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        auto *r2 = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        r2->set_location("memory_ssa_gvn_meta.cpp", 3);
        auto *pair = b.call(Type::of<int2>(), ArithmeticOp::AGGREGATE, {r1, r2});
        auto *sink = b.alloca_local(Type::of<int2>());
        b.store(sink, pair);
        b.return_void();

        expect_verify(m);
        auto info = gvn_pass_run_on_function(k);
        expect(info.replaced_inst_count == 0u);
        expect(pair->operand(0u) == r1);
        expect(pair->operand(1u) == r2);
        expect(r2->find_metadata<LocationMD>() != nullptr);
        expect_verify(m);
    };
}

// ---------------------------------------------------------------------------
// LICM
// ---------------------------------------------------------------------------

static void reg_memory_licm() {

    "memory_licm_hoists_invariant_buffer_read_in_header"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<int>());
        auto *def = f->definition();
        auto *buffer = f->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = f->create_value_argument(Type::of<bool>());
        auto *entry = f->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        b.cond_br(cond, body, exit);
        b.set_insertion_point(body);
        b.br(header);
        b.set_insertion_point(exit);
        b.return_(read);

        expect_verify(m);
        auto info = licm_pass_run_on_function(def);
        expect(info.hoisted_count == 1u);
        expect(info.hoisted_plain_cfg_count == 1u);
        expect(read->parent_block() == entry);
        expect_verify(m);
    };

    "memory_licm_refuses_global_read_in_zero_trip_body"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *sink = b.alloca_local(Type::of<int>());
        b.br(header);
        b.set_insertion_point(header);
        b.cond_br(cond, body, exit);
        b.set_insertion_point(body);
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        b.store(sink, read);
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();

        expect_verify(m);
        auto info = licm_pass_run_on_function(def);
        expect(info.hoisted_count == 0u);
        expect(read->parent_block() == body);
        expect(info.promoted_scalar_count == 0u);
        expect_verify(m);
    };

    "memory_licm_partition_isolation_shared_load_across_global_write"_test = [] {
        // A global buffer write inside the loop does not clobber an invariant
        // shared-memory load.
        {
            Module m;
            auto *f = m.create_callable(Type::of<int>());
            auto *def = f->definition();
            auto *buffer = f->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *cond = f->create_value_argument(Type::of<bool>());
            auto *entry = f->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *shared = b.alloca_shared(Type::of<int>());
            b.store(shared, one);
            b.br(header);
            b.set_insertion_point(header);
            auto *shared_load = b.load(Type::of<int>(), shared);
            b.cond_br(cond, body, exit);
            b.set_insertion_point(body);
            b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
            b.br(header);
            b.set_insertion_point(exit);
            b.return_(shared_load);

            expect_verify(m);
            auto info = licm_pass_run_on_function(def);
            expect(info.hoisted_count == 1u);
            expect(shared_load->parent_block() == entry);
            expect_verify(m);
        }
        // A workgroup barrier inside the loop clobbers shared memory.
        {
            Module m;
            auto *f = m.create_callable(Type::of<int>());
            auto *def = f->definition();
            auto *cond = f->create_value_argument(Type::of<bool>());
            auto *entry = f->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *shared = b.alloca_shared(Type::of<int>());
            b.store(shared, one);
            b.br(header);
            b.set_insertion_point(header);
            auto *shared_load = b.load(Type::of<int>(), shared);
            b.cond_br(cond, body, exit);
            b.set_insertion_point(body);
            b.synchronize_block();
            b.br(header);
            b.set_insertion_point(exit);
            b.return_(shared_load);

            expect_verify(m);
            auto info = licm_pass_run_on_function(def);
            expect(info.hoisted_count == 0u);
            expect(shared_load->parent_block() == header);
            expect_verify(m);
        }
    };

    "memory_licm_refuses_loop_clobbered_buffer_read"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<int>());
        auto *def = f->definition();
        auto *buffer = f->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = f->create_value_argument(Type::of<bool>());
        auto *entry = f->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.br(header);
        b.set_insertion_point(header);
        auto *read = b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
        b.cond_br(cond, body, exit);
        b.set_insertion_point(body);
        b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
        b.br(header);
        b.set_insertion_point(exit);
        b.return_(read);

        expect_verify(m);
        auto info = licm_pass_run_on_function(def);
        expect(info.hoisted_count == 0u);
        expect(read->parent_block() == header);
        expect_verify(m);
    };

    "memory_licm_does_not_speculate_dynamic_local_gep_load"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *index = k->create_value_argument(Type::of<uint>());
        auto *entry = k->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *array = b.alloca_local(Type::array(Type::of<int>(), 4u));
        auto *element = b.gep(Type::of<int>(), array, {index});
        auto *sink = b.alloca_local(Type::of<int>());
        b.br(header);
        b.set_insertion_point(header);
        b.cond_br(cond, body, exit);
        b.set_insertion_point(body);
        auto *load = b.load(Type::of<int>(), element);
        b.store(sink, load);
        b.br(header);
        b.set_insertion_point(exit);
        b.return_void();

        expect_verify(m);
        auto info = licm_pass_run_on_function(def);
        expect(info.hoisted_count == 0u);
        expect(info.promoted_scalar_count == 0u);
        expect(load->parent_block() == body);
        expect_verify(m);
    };

    "memory_licm_promotes_local_accumulator_to_phi"_test = [] {
        Module m;
        auto *f = m.create_callable(Type::of<int>());
        auto *def = f->definition();
        auto *cond = f->create_value_argument(Type::of<bool>());
        auto *entry = f->create_body_block();
        auto *header = def->create_basic_block();
        auto *body = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = int_const(m, 0);
        auto *one = int_const(m, 1);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *acc = b.alloca_local(Type::of<int>());
        b.store(acc, zero);
        b.br(header);
        b.set_insertion_point(header);
        b.cond_br(cond, body, exit);
        b.set_insertion_point(body);
        auto *load = b.load(Type::of<int>(), acc);
        auto *add = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {load, one});
        auto *store = b.store(acc, add);
        b.br(header);
        b.set_insertion_point(exit);
        auto *result = b.load(Type::of<int>(), acc);
        b.return_(result);

        expect_verify(m);
        [[maybe_unused]] auto load_lock = load->lock();
        [[maybe_unused]] auto store_lock = store->lock();
        auto info = licm_pass_run_on_function(def);
        expect(info.promoted_scalar_count == 1u);
        expect(!load->is_linked());
        expect(!store->is_linked());
        expect(count_phi_in_block(header) == 1u);
        expect(count_tag_in_block(entry, DerivedInstructionTag::LOAD) == 1u);
        expect(count_tag_in_block(exit, DerivedInstructionTag::STORE) == 1u);
        expect_verify(m);

        auto second = licm_pass_run_on_function(def);
        expect(second.promoted_scalar_count == 0u);
        expect_verify(m);
    };

    "memory_licm_promotion_skips_escaping_annotated_and_coro_loops"_test = [] {
        // Escaping alloca (passed to a call) is not promoted.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *callee_fn = m.create_callable(nullptr);
            auto *ref = callee_fn->create_reference_argument(Type::of<int>());
            auto *callee_body = callee_fn->create_body_block();
            XIRBuilder cb;
            cb.set_insertion_point(callee_body);
            cb.store(ref, int_const(m, 0));
            cb.return_void();
            auto *entry = k->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = int_const(m, 0);
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *acc = b.alloca_local(Type::of<int>());
            b.store(acc, zero);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(cond, body, exit);
            b.set_insertion_point(body);
            auto *load = b.load(Type::of<int>(), acc);
            auto *add = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {load, one});
            auto *store = b.store(acc, add);
            b.call(nullptr, callee_fn, {acc});
            b.br(header);
            b.set_insertion_point(exit);
            b.return_void();

            auto info = licm_pass_run_on_function(def);
            expect(info.promoted_scalar_count == 0u);
            expect(load->is_linked());
            expect(store->is_linked());
        }
        // Annotated loads/stores are retained as distinct metadata owners.
        {
            Module m;
            auto *f = m.create_callable(Type::of<int>());
            auto *def = f->definition();
            auto *cond = f->create_value_argument(Type::of<bool>());
            auto *entry = f->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = int_const(m, 0);
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *acc = b.alloca_local(Type::of<int>());
            b.store(acc, zero);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(cond, body, exit);
            b.set_insertion_point(body);
            auto *load = b.load(Type::of<int>(), acc);
            load->set_location("memory_ssa_promo_meta.cpp", 11);
            auto *add = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {load, one});
            auto *store = b.store(acc, add);
            b.br(header);
            b.set_insertion_point(exit);
            auto *result = b.load(Type::of<int>(), acc);
            b.return_(result);

            auto info = licm_pass_run_on_function(def);
            expect(info.promoted_scalar_count == 0u);
            expect(load->is_linked());
            expect(store->is_linked());
            expect(load->find_metadata<LocationMD>() != nullptr);
        }
        // A coroutine suspension anywhere in the function disables promotion
        // and memory read hoisting.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *cond = k->create_value_argument(Type::of<bool>());
            auto *entry = k->create_body_block();
            auto *header = def->create_basic_block();
            auto *body = def->create_basic_block();
            auto *latch = def->create_basic_block();
            auto *suspend_block = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = int_const(m, 0);
            auto *one = int_const(m, 1);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *acc = b.alloca_local(Type::of<int>());
            b.store(acc, zero);
            b.br(header);
            b.set_insertion_point(header);
            b.cond_br(cond, body, exit);
            b.set_insertion_point(body);
            b.cond_br(cond, latch, suspend_block);
            b.set_insertion_point(latch);
            auto *load = b.load(Type::of<int>(), acc);
            auto *add = b.call(Type::of<int>(), ArithmeticOp::BINARY_ADD, {load, one});
            auto *store = b.store(acc, add);
            b.br(header);
            b.set_insertion_point(suspend_block);
            b.coro_suspend(7u, "suspend", nullptr);
            b.set_insertion_point(exit);
            b.return_void();

            auto info = licm_pass_run_on_function(def);
            expect(info.promoted_scalar_count == 0u);
            expect(info.hoisted_count == 0u);
            expect(load->is_linked());
            expect(store->is_linked());
        }
    };
}

// ---------------------------------------------------------------------------
// Dead Store Elimination
// ---------------------------------------------------------------------------

static void reg_memory_dse() {

    "memory_dse_cross_block_overwritten_buffer_write"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *entry = k->create_body_block();
        auto *next = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = int_const(m, 1);
        auto *two = int_const(m, 2);
        XIRBuilder b;
        b.set_insertion_point(entry);
        auto *first = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
        b.br(next);
        b.set_insertion_point(next);
        auto *second = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two});
        b.br(exit);
        b.set_insertion_point(exit);
        b.return_void();

        expect_verify(m);
        [[maybe_unused]] auto first_lock = first->lock();
        auto info = dead_store_elimination_pass_run_on_function(k);
        expect(info.eliminated_store_count == 1u);
        expect(!first->is_linked());
        expect(second->is_linked());
        expect_verify(m);
    };

    "memory_dse_cross_block_diamond_overwritten_writes"_test = [] {
        Module m;
        auto *k = m.create_kernel();
        auto *def = k->definition();
        auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *cond = k->create_value_argument(Type::of<bool>());
        auto *entry = k->create_body_block();
        auto *true_block = def->create_basic_block();
        auto *false_block = def->create_basic_block();
        auto *merge_block = def->create_basic_block();
        auto *exit = def->create_basic_block();
        auto *zero = uint_const(m, 0u);
        auto *one = int_const(m, 1);
        auto *two = int_const(m, 2);
        auto *three = int_const(m, 3);
        XIRBuilder b;
        b.set_insertion_point(entry);
        b.cond_br(cond, true_block, false_block);
        b.set_insertion_point(true_block);
        auto *write_true = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, one});
        b.br(merge_block);
        b.set_insertion_point(false_block);
        auto *write_false = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, two});
        b.br(merge_block);
        b.set_insertion_point(merge_block);
        auto *write_merge = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, three});
        b.br(exit);
        b.set_insertion_point(exit);
        b.return_void();

        expect_verify(m);
        [[maybe_unused]] auto write_true_lock = write_true->lock();
        [[maybe_unused]] auto write_false_lock = write_false->lock();
        auto info = dead_store_elimination_pass_run_on_function(k);
        expect(info.eliminated_store_count == 2u);
        expect(!write_true->is_linked());
        expect(!write_false->is_linked());
        expect(write_merge->is_linked());
        expect_verify(m);
    };

    "memory_dse_preserves_store_before_barrier_read_and_exit"_test = [] {
        // A barrier between two shared stores prevents overwrite elimination.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *shared = b.alloca_shared(Type::of<int>());
            auto *first = b.store(shared, int_const(m, 1));
            b.synchronize_block();
            auto *second = b.store(shared, int_const(m, 2));
            b.return_void();

            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(first->is_linked());
            expect(second->is_linked());
        }
        // An intervening aliasing read prevents overwrite elimination.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *entry = k->create_body_block();
            auto *next = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *first = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, int_const(m, 1)});
            b.br(next);
            b.set_insertion_point(next);
            b.call(Type::of<int>(), ResourceReadOp::BUFFER_READ, {buffer, zero});
            auto *second = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, int_const(m, 2)});
            b.br(exit);
            b.set_insertion_point(exit);
            b.return_void();

            expect_verify(m);
            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(first->is_linked());
            expect(second->is_linked());
        }
        // An atomic between aliasing writes prevents elimination.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *shared = b.alloca_shared(Type::of<int>());
            auto *one = int_const(m, 1);
            auto *first = b.store(shared, one);
            b.atomic_fetch_add(Type::of<int>(), shared, {}, one);
            auto *second = b.store(shared, int_const(m, 2));
            b.return_void();

            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(first->is_linked());
            expect(second->is_linked());
        }
        // A call between matching writes prevents elimination.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
        auto *callee = m.create_external_function(nullptr);
            auto *entry = k->create_body_block();
            auto *next = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *first = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, int_const(m, 1)});
            b.br(next);
            b.set_insertion_point(next);
            b.call(nullptr, callee, std::initializer_list<Value *>{});
            auto *second = b.call(ResourceWriteOp::BUFFER_WRITE, {buffer, zero, int_const(m, 2)});
            b.br(exit);
            b.set_insertion_point(exit);
            b.return_void();

            expect_verify(m);
            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(first->is_linked());
            expect(second->is_linked());
        }
        // A single global store reaching function exit is never eliminated.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *body = k->create_body_block();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *write = b.call(ResourceWriteOp::BUFFER_WRITE,
                                 {buffer, uint_const(m, 0u), int_const(m, 7)});
            b.return_void();

            expect_verify(m);
            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(write->is_linked());
        }
    };

    "memory_dse_dead_end_of_function_local_store"_test = [] {
        // No reachable load: the local store is dead across blocks.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *entry = k->create_body_block();
            auto *next = def->create_basic_block();
            auto *exit = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *local = b.alloca_local(Type::of<int>());
            auto *store = b.store(local, int_const(m, 1));
            b.br(next);
            b.set_insertion_point(next);
            b.br(exit);
            b.set_insertion_point(exit);
            b.return_void();

            expect_verify(m);
            [[maybe_unused]] auto store_lock = store->lock();
            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 1u);
            expect(!store->is_linked());
            expect_verify(m);
        }
        // A reachable load observes the store.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *entry = k->create_body_block();
            auto *next = def->create_basic_block();
            auto *exit = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *local = b.alloca_local(Type::of<int>());
            auto *store = b.store(local, int_const(m, 1));
            b.br(next);
            b.set_insertion_point(next);
            b.load(Type::of<int>(), local);
            b.br(exit);
            b.set_insertion_point(exit);
            b.return_void();

            expect_verify(m);
            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(store->is_linked());
        }
        // An escaping local pointer is not removed.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *callee = m.create_callable(nullptr);
            auto *ref = callee->create_reference_argument(Type::of<int>());
            auto *callee_body = callee->create_body_block();
            XIRBuilder cb;
            cb.set_insertion_point(callee_body);
            cb.store(ref, int_const(m, 0));
            cb.return_void();
            auto *body = k->create_body_block();
            XIRBuilder b;
            b.set_insertion_point(body);
            auto *local = b.alloca_local(Type::of<int>());
            auto *store = b.store(local, int_const(m, 1));
            b.call(nullptr, callee, {local});
            b.return_void();

            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(store->is_linked());
        }
        // A cycle without a proven overwrite is conservatively preserved.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *entry = k->create_body_block();
            auto *cycle_block = def->create_basic_block();
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *local = b.alloca_local(Type::of<int>());
            b.store(local, int_const(m, 0));
            b.br(cycle_block);
            b.set_insertion_point(cycle_block);
            auto *cycle_store = b.store(local, int_const(m, 1));
            b.br(entry);
            static_cast<void>(cycle_store);

            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 1u);
            expect(cycle_store->is_linked());
        }
    };

    "memory_dse_preserves_annotated_and_volatile_stores"_test = [] {
        // Annotated cross-block overwritten write is retained.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *entry = k->create_body_block();
            auto *next = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *first = b.call(ResourceWriteOp::BUFFER_WRITE,
                                 {buffer, zero, int_const(m, 1)});
            first->add_comment("annotated write owner");
            b.br(next);
            b.set_insertion_point(next);
            auto *second = b.call(ResourceWriteOp::BUFFER_WRITE,
                                  {buffer, zero, int_const(m, 2)});
            b.br(exit);
            b.set_insertion_point(exit);
            b.return_void();

            expect_verify(m);
            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(first->is_linked());
            expect(second->is_linked());
            expect(first->find_metadata<CommentMD>() != nullptr);
            expect_verify(m);
        }
        // Volatile stores are never treated as dead overwrites.
        {
            Module m;
            auto *k = m.create_kernel();
            auto *def = k->definition();
            auto *buffer = k->create_resource_argument(Type::buffer(Type::of<int>()));
            auto *entry = k->create_body_block();
            auto *next = def->create_basic_block();
            auto *exit = def->create_basic_block();
            auto *zero = uint_const(m, 0u);
            XIRBuilder b;
            b.set_insertion_point(entry);
            auto *first = b.call(ResourceWriteOp::BUFFER_VOLATILE_WRITE,
                                 {buffer, zero, int_const(m, 1)});
            b.br(next);
            b.set_insertion_point(next);
            auto *second = b.call(ResourceWriteOp::BUFFER_VOLATILE_WRITE,
                                  {buffer, zero, int_const(m, 2)});
            b.br(exit);
            b.set_insertion_point(exit);
            b.return_void();

            expect_verify(m);
            auto info = dead_store_elimination_pass_run_on_function(k);
            expect(info.eliminated_store_count == 0u);
            expect(first->is_linked());
            expect(second->is_linked());
        }
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_alias_strengthening();
    reg_memory_ssa();
    reg_memory_early_cse();
    reg_memory_gvn();
    reg_memory_licm();
    reg_memory_dse();
    return 0;
}
