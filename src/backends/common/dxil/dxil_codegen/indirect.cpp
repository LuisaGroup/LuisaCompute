#include "emit.h"

#include <array>

#include <luisa/core/stl/format.h>
#include <luisa/xir/instructions/resource.h>

#include "../../indirect_dispatch_layout.h"

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

// ---------------------------------------------------------------------------
// M3c: GPU-authored indirect dispatch records
// ---------------------------------------------------------------------------
//
// DirectX executes the *same* `uint` source ABI the Vulkan path already uses
// (`03_abi_types_and_control_flow.md` §3, `04_lowering.md` §9):
//
//   word 0        authored record count
//   record i      logical dispatch size xyz, kernel id, group count xyz
//
// `IndirectDispatchBuffer` is bound as one `RWStructuredBuffer<uint>` (stride 4),
// so every write below is a plain 32-bit store: 1 header word or 7 record words
// starting at `offset * 7 + 1`.
//
// The physical group count is *derived here* from the logical dispatch size and the
// record's own block size, so a writer cannot under-dispatch a target whose block
// size differs from the one it authored the record with. The arithmetic is
// overflow-safe (no `size + block - 1`, which can wrap) and div-by-zero-safe (a
// zero block component is replaced by 1 before the division); a record with a zero
// block component stores an all-zero group count, i.e. it dispatches nothing.
//
// The slot capacity is never read with `GetDimensions`: a DX root UAV descriptor
// carries no view size. It comes from the compile-time binding of a captured
// buffer (`Function::BufferBinding::size`, which holds the *slot count* for this
// type) or from this argument's `_Global` trailer word, which the host fills with
// exactly `IndirectDispatchBuffer::capacity()`.
void DxilCodegenContext::emit_indirect_dispatch_write(
    const xir::Instruction *instruction) noexcept {
    auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
    auto is_record_write =
        write->op() == xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL;
    auto expected_operands = is_record_write ? 5u : 2u;
    if (write->operand_count() != expected_operands) {
        add_error_at(instruction,
                     luisa::format("indirect-dispatch write '{}' requires {} "
                                   "operands, got {}",
                                   xir::to_string(write->op()), expected_operands,
                                   write->operand_count()));
        return;
    }
    auto *base = write->operand(0u);
    auto argument_it = _resource_argument_indices.find(base);
    if (argument_it == _resource_argument_indices.end()) {
        add_error_at(instruction,
                     "the indirect-dispatch buffer operand is not a bound kernel "
                     "argument");
        return;
    }
    auto *entry = _resources.find(argument_it->second);
    if (entry == nullptr || entry->kind != DxilResourceKind::BufferUAV) {
        add_error_at(instruction,
                     luisa::format("kernel argument {} has no writable "
                                   "dispatch-record descriptor",
                                   argument_it->second));
        return;
    }
    auto handle = emit_value(base);
    if (!handle) {
        add_error_at(instruction,
                     "the indirect-dispatch buffer handle is not available");
        return;
    }
    auto i32 = _builder.make_int_type(32u);
    auto word = [&](uint32_t value) noexcept {
        return _builder.make_int_constant(32u, value);
    };

    // -----------------------------------------------------------------------
    // Slot capacity: compile-time binding, else the `_Global` trailer word
    // -----------------------------------------------------------------------
    luisa::dxil::ValueId capacity{};
    if (entry->indirect_fixed_capacity.has_value()) {
        capacity = word(*entry->indirect_fixed_capacity);
    } else if (entry->trailer_byte_offset != ~size_t{0u}) {
        if (!_has_global_resource || !_global_handle) {
            add_error_at(instruction,
                         "the _Global argument buffer is not available for the "
                         "dispatch-buffer capacity word");
            return;
        }
        DxilAddress global_address{
            .kind = DxilAddress::Kind::StructuredBuffer,
            .handle = _global_handle,
            .base = word(0u),
            .stride = static_cast<uint32_t>(_uniforms.total_size_bytes),
            .alignment = 4u,
            .layout = DxilLayoutKind::Physical};
        capacity = emit_load_word(global_address,
                                  static_cast<uint32_t>(entry->trailer_byte_offset));
        if (!capacity) {
            add_error_at(instruction,
                         luisa::format("failed to read the dispatch-buffer capacity "
                                       "word of kernel argument {} from _Global",
                                       argument_it->second));
            return;
        }
    }
    // One `uint` store at structured element `word_index` (stride 4, offset 0).
    auto store_word = [&](luisa::dxil::ValueId word_index,
                          luisa::dxil::ValueId value) noexcept {
        std::array<luisa::dxil::ValueId, 4u> values{value, {}, {}, {}};
        _builder.create_raw_buffer_store(handle, word_index, word(0u), values,
                                         0x1u, 4u, i32);
    };
    if (!is_record_write) {
        auto count = emit_value(write->operand(1u));
        if (!count) {
            add_error_at(instruction, "the dispatch count operand is not available");
            return;
        }
        if (capacity) {
            // A count past the slot capacity would make the host's
            // `ExecuteIndirect` walk off the buffer, so it is clamped.
            auto exceeds = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGT,
                                               count, capacity);
            count = _builder.create_select(exceeds, capacity, count);
            if (!count) {
                add_error_at(instruction,
                             "failed to clamp the dispatch count to the buffer "
                             "capacity");
                return;
            }
        }
        // The count header is word 0 of the record buffer.
        store_word(word(0u), count);
        return;
    }

    auto offset = emit_value(write->operand(1u));
    auto block_size = emit_value(write->operand(2u));
    auto dispatch_size = emit_value(write->operand(3u));
    auto kernel_id = emit_value(write->operand(4u));
    if (!offset || !block_size || !dispatch_size || !kernel_id) {
        add_error_at(instruction, "the dispatch record operand is not available");
        return;
    }
    // The record itself, emitted at the current build point:
    //
    //   for c in xyz: group[c] = (blk[c] == 0 || any blk == 0) ? 0
    //                                                          : ceil(size[c] / blk[c])
    //   base = offset * 7 + 1
    //   base + 0..2 = size.xyz, base + 3 = kernel_id, base + 4..6 = group.xyz
    auto emit_record = [&]() noexcept -> bool {
        auto lane = [&](luisa::dxil::ValueId vector,
                        uint32_t index) noexcept {
            return _builder.create_extract_element(vector, word(index));
        };
        auto valid_block = _builder.make_bool_constant(true);
        for (auto component = 0u; component < 3u; ++component) {
            auto block_component = lane(block_size, component);
            if (!block_component) {
                add_error_at(instruction,
                             "the dispatch record block size is not available");
                return false;
            }
            auto nonzero = _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE,
                                               block_component, word(0u));
            if (!nonzero) {
                add_error_at(instruction,
                             "failed to test the dispatch record block size");
                return false;
            }
            valid_block = _builder.create_bin_op(luisa::dxil::BinaryOp::And,
                                                 valid_block, nonzero);
            if (!valid_block) {
                add_error_at(instruction,
                             "failed to combine the dispatch record block size");
                return false;
            }
        }
        std::array<luisa::dxil::ValueId, 3u> groups{};
        for (auto component = 0u; component < 3u; ++component) {
            auto block_component = lane(block_size, component);
            auto size_component = lane(dispatch_size, component);
            if (!block_component || !size_component) {
                add_error_at(instruction,
                             "the dispatch record operand is not available");
                return false;
            }
            auto divisible = _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE,
                                                 block_component, word(0u));
            auto safe_block = _builder.create_select(divisible, block_component,
                                                     word(1u));
            auto quotient = _builder.create_bin_op(luisa::dxil::BinaryOp::UDiv,
                                                   size_component, safe_block);
            auto remainder = _builder.create_bin_op(luisa::dxil::BinaryOp::URem,
                                                    size_component, safe_block);
            auto has_remainder = _builder.create_cmp(luisa::dxil::CmpPred::ICmpNE,
                                                     remainder, word(0u));
            auto rounding = _builder.create_select(has_remainder, word(1u),
                                                   word(0u));
            auto rounded = _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                                  quotient, rounding);
            groups[component] = _builder.create_select(valid_block, rounded,
                                                       word(0u));
            if (!groups[component]) {
                add_error_at(instruction,
                             "failed to compute the dispatch record group count");
                return false;
            }
        }
        auto record_word = _builder.create_bin_op(
            luisa::dxil::BinaryOp::Mul, offset,
            word(IndirectDispatchLayout::record_word_count));
        record_word = _builder.create_bin_op(
            luisa::dxil::BinaryOp::Add, record_word,
            word(IndirectDispatchLayout::header_word_count));
        if (!record_word) {
            add_error_at(instruction,
                         "failed to compute the dispatch record word offset");
            return false;
        }
        auto store_component = [&](uint32_t word_offset,
                                   luisa::dxil::ValueId value) noexcept -> bool {
            auto index = word_offset == 0u ?
                             record_word :
                             _builder.create_bin_op(luisa::dxil::BinaryOp::Add,
                                                    record_word, word(word_offset));
            if (!index) {
                add_error_at(instruction,
                             "failed to compute a dispatch record word index");
                return false;
            }
            store_word(index, value);
            return true;
        };
        for (auto component = 0u; component < 3u; ++component) {
            if (!store_component(IndirectDispatchLayout::logical_size_word + component,
                                 lane(dispatch_size, component))) {
                return false;
            }
        }
        if (!store_component(IndirectDispatchLayout::kernel_id_word, kernel_id)) {
            return false;
        }
        for (auto component = 0u; component < 3u; ++component) {
            if (!store_component(IndirectDispatchLayout::group_count_word + component,
                                 groups[component])) {
                return false;
            }
        }
        return true;
    };
    if (!capacity) {
        // A hand-built XIR module without a trailer and without a captured binding
        // simply has no capacity to guard against.
        (void)emit_record();
        return;
    }
    // Out-of-range record index: skip the write instead of running off the buffer.
    // The guard is a raw conditional branch, so the continuation block becomes the
    // exit the downstream XIR PHI nodes must name.
    auto function = _current_scope == nullptr ?
                        luisa::dxil::FunctionId{} :
                        _current_scope->function_id;
    if (!function) {
        add_error_at(instruction,
                     "the indirect-dispatch record write has no enclosing DXIL "
                     "function");
        return;
    }
    auto write_block = _builder.make_block(function, "indirect_record");
    auto merge_block = _builder.make_block(function, "indirect_merge");
    if (!write_block || !merge_block) {
        add_error_at(instruction,
                     "failed to create the indirect-dispatch record blocks");
        return;
    }
    auto in_range = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, offset,
                                        capacity);
    if (!in_range) {
        add_error_at(instruction,
                     "failed to build the dispatch record bounds guard");
        return;
    }
    _builder.create_cond_branch(in_range, write_block, merge_block);
    _builder.set_build_point(write_block);
    if (!emit_record()) { return; }
    _builder.create_branch(merge_block);
    _builder.set_build_point(merge_block);
    if (_current_xir_block != nullptr) {
        _block_exits.insert_or_assign(_current_xir_block, merge_block);
    }
}

}// namespace lc::dxil