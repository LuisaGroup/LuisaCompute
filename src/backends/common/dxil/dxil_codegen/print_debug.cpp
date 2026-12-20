#include "emit.h"
#include "raster.h"

#include <luisa/ast/type_registry.h>

#include <algorithm>
#include <array>

#include <luisa/core/stl/format.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/assert.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/print.h>
#include <luisa/xir/instructions/resource.h>

#include "aggregate_index.h"

// M4a: native printing, debug assertions and debug out-of-range reporting
// (plan 04 §10).
//
// The record ABI is the one the DX runtime already implements for the legacy HLSL
// path, so the host needs no new decoding step:
//
//   struct Record {                 // per print site, from `_printCounter`
//       uint printer_index;          // offset 0
//       // padding up to `align`
//       <Luisa layout payload>;      // offset `max(struct_alignment, 4)`
//   };                              // total size align16(align + payload)
//
// `LCCmdBuffer` reserves one `align16(align + size)` slot per record, reads the
// resident `printer_index` from word 0, and decodes the payload with
// `ShaderPrintFormatter{format, Type::structure(argument_types), false}` starting
// at `record + align`. The device side therefore has to agree on exactly two
// numbers - the struct alignment and the struct size - and on the Luisa type
// layout for every field, which is what `emit_store_value` already implements for
// every buffer address.
namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

namespace xir = luisa::compute::xir;

// The one `LC OOB access` report format. `LC OOB access` is the substring the
// existing DX runtime tests match on.
constexpr auto k_oob_report_format =
    luisa::string_view{"LC OOB access: kind={} index={} bound={} dispatch=({},{},{})"};

// The report payload is `{kind, index, bound, dispatch.xyz}`: six `u32` words.
constexpr auto k_report_member_count = 6u;

[[nodiscard]] std::array<const Type *, k_report_member_count> report_members() noexcept {
    std::array<const Type *, k_report_member_count> members{};
    members.fill(Type::of<uint32_t>());
    return members;
}

// ---------------------------------------------------------------------------
// Reachability-aware module scans
// ---------------------------------------------------------------------------

// Kernel-reachable definitions in callee-before-caller order. This is the exact
// traversal of `normalize.cpp`'s `collect_reachable_functions` and of the
// emitter's `collect_reachable_callables`, so "reachable" means the same thing in
// the policy helpers, the legalizer and the emitter.
void collect_reachable_definitions(const xir::FunctionDefinition *definition,
                                   luisa::unordered_set<const xir::Function *> &visited,
                                   luisa::vector<const xir::FunctionDefinition *> &post_order) noexcept {
    if (definition == nullptr) { return; }
    struct Frame {
        const xir::FunctionDefinition *definition{nullptr};
        luisa::vector<const xir::CallableFunction *> callees;
        size_t next{0u};
    };
    auto gather = [](const xir::FunctionDefinition *function) noexcept {
        luisa::vector<const xir::CallableFunction *> result;
        if (function == nullptr) { return result; }
        function->traverse_basic_blocks(
            xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
            [&result](const xir::BasicBlock *block) noexcept {
                for (auto *instruction : block->instructions()) {
                    if (instruction->derived_instruction_tag() !=
                        xir::DerivedInstructionTag::CALL) {
                        continue;
                    }
                    auto *call = static_cast<const xir::CallInst *>(instruction);
                    auto *callee = call->callee();
                    if (callee == nullptr ||
                        callee->derived_function_tag() !=
                            xir::DerivedFunctionTag::CALLABLE) {
                        continue;
                    }
                    result.emplace_back(
                        static_cast<const xir::CallableFunction *>(callee));
                }
            });
        return result;
    };
    luisa::vector<Frame> stack;
    visited.emplace(definition);
    stack.emplace_back(Frame{definition, gather(definition), 0u});
    while (!stack.empty()) {
        auto &frame = stack.back();
        if (frame.next < frame.callees.size()) {
            auto *callee = frame.callees[frame.next++];
            if (visited.emplace(callee).second) {
                stack.emplace_back(Frame{callee, gather(callee), 0u});
            }
            continue;
        }
        auto *current = frame.definition;
        stack.pop_back();
        post_order.emplace_back(current);
    }
}

[[nodiscard]] const xir::FunctionDefinition *find_print_debug_kernel(const xir::Module *module) noexcept {
    if (module == nullptr) { return nullptr; }
    for (auto *function : module->function_list()) {
        if (function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL ||
            function->derived_function_tag() == xir::DerivedFunctionTag::RASTER_STAGE) {
            return function->definition();
        }
    }
    return nullptr;
}

// Visits every reachable instruction of the kernel and of every kernel-reachable
// callable in reverse post order and stops at the first `visit` that returns true.
template<typename Visit>
[[nodiscard]] bool any_reachable_instruction(const xir::Module *module,
                                             Visit &&visit) noexcept {
    auto *kernel = find_print_debug_kernel(module);
    if (kernel == nullptr) { return false; }
    luisa::unordered_set<const xir::Function *> visited;
    luisa::vector<const xir::FunctionDefinition *> definitions;
    collect_reachable_definitions(kernel, visited, definitions);
    for (auto *definition : definitions) {
        auto found = false;
        definition->traverse_basic_blocks(
            xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
            [&](const xir::BasicBlock *block) noexcept {
                if (found) { return; }
                for (auto *instruction : block->instructions()) {
                    if (visit(instruction)) {
                        found = true;
                        return;
                    }
                }
            });
        if (found) { return true; }
    }
    return false;
}

// AST argument index of one XIR kernel argument, or `~size_t{0}` when `value` is
// not an argument of `kernel`.
[[nodiscard]] size_t argument_index(const xir::FunctionDefinition *kernel,
                                    const xir::Value *value) noexcept {
    if (kernel == nullptr || value == nullptr ||
        value->derived_value_tag() != xir::DerivedValueTag::ARGUMENT) {
        return ~size_t{0u};
    }
    auto index = size_t{0u};
    for (auto *argument : kernel->arguments()) {
        if (argument == value) { return index; }
        ++index;
    }
    return ~size_t{0u};
}

// True when the runtime bound of argument `index` is available to the shader: a
// captured binding carries it at compile time, an unbound one through its
// `_Global` trailer word (a debug compile always plans the complete trailer).
[[nodiscard]] bool argument_has_bound(luisa::compute::Function ast_kernel,
                                      size_t index) noexcept {
    if (index == ~size_t{0u}) { return false; }
    if (ast_kernel.tag() == luisa::compute::Function::Tag::RASTER_STAGE) { return true; }
    auto bound_count = ast_kernel.bound_arguments().size();
    if (index < bound_count) {
        // Only a captured *buffer* carries an element count; a captured texture or
        // bindless array has no per-access range to check.
        return luisa::get_if<luisa::compute::Function::BufferBinding>(
                   &ast_kernel.bound_arguments()[index]) != nullptr;
    }
    return true;// unbound: its resource trailer word is planned
}

// True when `value` (the base of a `GEP`/`ATOMIC`) is a function-local or
// thread-group object. An offset pointer into such an object is what the emitter
// turns into a word-granular image access, so a dynamic array index inside it can
// walk out of the object and must be guarded.
struct LocalBase {
    bool is_local{false};
    bool is_shared{false};
};

[[nodiscard]] LocalBase local_base(const xir::Value *value) noexcept {
    auto *root = value;
    while (root != nullptr && root->isa<xir::GEPInst>()) {
        root = static_cast<const xir::GEPInst *>(root)->base();
    }
    if (root == nullptr || !root->isa<xir::AllocaInst>()) { return {}; }
    auto *alloca = static_cast<const xir::AllocaInst *>(root);
    return LocalBase{.is_local = alloca->is_local(), .is_shared = alloca->is_shared()};
}

// True when the planned walk of `base_type` through `indices` contains a *dynamic*
// `ArrayElement` step: an array element index that is only known at run time.
[[nodiscard]] bool has_dynamic_array_step(const Type *base_type,
                                          luisa::span<const xir::Value *const> indices,
                                          const Type *result_type,
                                          DxilLayoutKind layout) noexcept {
    if (base_type == nullptr) { return false; }
    auto walk = DxilAggregateWalk{};
    auto diagnostic = luisa::string{};
    if (!plan_aggregate_index(base_type, indices, result_type, layout, walk, diagnostic)) {
        // Malformed indices are the dialect validator's business; a scan never
        // reports a guardable access for a module that cannot be emitted anyway.
        return false;
    }
    for (auto &&step : walk.steps) {
        if (step.dynamic && step.level != nullptr && step.level->is_array()) {
            return true;
        }
    }
    return false;
}

}// namespace

// ---------------------------------------------------------------------------
// Policy helpers (declared in `resource_plan.h`)
// ---------------------------------------------------------------------------
bool module_has_print(const xir::Module *module) noexcept {
    return any_reachable_instruction(module, [](const xir::Instruction *instruction) noexcept {
        return instruction->derived_instruction_tag() ==
               xir::DerivedInstructionTag::PRINT;
    });
}

bool module_has_assert(const xir::Module *module) noexcept {
    return any_reachable_instruction(module, [](const xir::Instruction *instruction) noexcept {
        return instruction->derived_instruction_tag() ==
               xir::DerivedInstructionTag::ASSERT;
    });
}

bool module_has_oob_checkable_access(luisa::compute::Function kernel,
                                     const xir::Module *module) noexcept {
    if (!kernel || module == nullptr) { return false; }
    auto *xir_kernel = find_print_debug_kernel(module);
    // The AST and the XIR kernel agree by contract (`validate_dxil_xir_kernel_abi`
    // checks the argument list), so the XIR argument order is the AST argument
    // order.
    auto buffer_argument = [&](const xir::Value *value) noexcept {
        return argument_has_bound(kernel, argument_index(xir_kernel, value));
    };
    auto bindless_argument_is_unbound = [&](const xir::Value *value) noexcept {
        auto index = argument_index(xir_kernel, value);
        if (index == ~size_t{0u}) { return false; }
        // A captured `BindlessArrayBinding` carries no capacity, so only an unbound
        // array (which owns a `_Global` trailer word holding the slot count) can be
        // range-checked.
        return kernel.tag() == luisa::compute::Function::Tag::RASTER_STAGE ||
               index >= kernel.bound_arguments().size();
    };
    return any_reachable_instruction(module, [&](const xir::Instruction *instruction) noexcept {
        switch (instruction->derived_instruction_tag()) {
            case xir::DerivedInstructionTag::RESOURCE_READ: {
                auto *read = static_cast<const xir::ResourceReadInst *>(instruction);
                switch (read->op()) {
                    case xir::ResourceReadOp::BUFFER_READ:
                    case xir::ResourceReadOp::BUFFER_VOLATILE_READ:
                    case xir::ResourceReadOp::BYTE_BUFFER_READ:
                    case xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ:
                        return buffer_argument(read->operand(0u));
                    default: break;
                }
                return xir::is_bindless_resource_op(read->op()) &&
                       bindless_argument_is_unbound(read->operand(0u));
            }
case xir::DerivedInstructionTag::RESOURCE_WRITE: {
          auto *write = static_cast<const xir::ResourceWriteInst *>(instruction);
          switch (write->op()) {
              case xir::ResourceWriteOp::BUFFER_WRITE:
              case xir::ResourceWriteOp::BUFFER_VOLATILE_WRITE:
              case xir::ResourceWriteOp::BYTE_BUFFER_WRITE:
              case xir::ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE:
                  return buffer_argument(write->operand(0u));
              // M4c: the four `_MeshInst` instance mutations.
              case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM:
              case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
              case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY:
              case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID:
                  return argument_has_bound(kernel,
                                            argument_index(xir_kernel,
                                                           write->operand(0u)));
              default: break;
          }
          return xir::is_bindless_resource_op(write->op()) &&
                 bindless_argument_is_unbound(write->operand(0u));
      }
case xir::DerivedInstructionTag::RESOURCE_QUERY: {
          auto *query = static_cast<const xir::ResourceQueryInst *>(instruction);
          // M4c: every `_MeshInst` instance accessor indexes the acceleration
          // structure's instance stream, so a debug build range-checks the index
          // against the host-injected instance count.
          switch (query->op()) {
              case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM:
              case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
              case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK:
                  return argument_has_bound(kernel,
                                            argument_index(xir_kernel,
                                                           query->operand(0u)));
              default: break;
          }
          return xir::is_bindless_resource_op(query->op()) &&
                 bindless_argument_is_unbound(query->operand(0u));
      }
            case xir::DerivedInstructionTag::ATOMIC: {
                auto *atomic = static_cast<const xir::AtomicInst *>(instruction);
                auto *base = atomic->base();
                auto *base_type = base == nullptr ? nullptr : base->type();
                if (base_type != nullptr && base_type->is_buffer()) {
                    return buffer_argument(base);
                }
                auto local = local_base(base);
                if (!local.is_shared) { return false; }
                luisa::vector<const xir::Value *> indices;
                indices.reserve(atomic->index_count());
                for (auto i = size_t{0u}; i < atomic->index_count(); ++i) {
                    indices.emplace_back(atomic->operand(1u + i));
                }
                return has_dynamic_array_step(
                    base_type,
                    luisa::span<const xir::Value *const>{indices.data(), indices.size()},
                    atomic->type(), DxilLayoutKind::Memory);
            }
            case xir::DerivedInstructionTag::GEP: {
                auto *gep = static_cast<const xir::GEPInst *>(instruction);
                auto local = local_base(gep->base());
                if (!local.is_local && !local.is_shared) { return false; }
                luisa::vector<const xir::Value *> indices;
                indices.reserve(gep->index_count());
                for (auto i = size_t{0u}; i < gep->index_count(); ++i) {
                    indices.emplace_back(gep->index(i));
                }
                return has_dynamic_array_step(
                    gep->base() == nullptr ? nullptr : gep->base()->type(),
                    luisa::span<const xir::Value *const>{indices.data(), indices.size()},
                    gep->type(), DxilLayoutKind::Memory);
            }
            case xir::DerivedInstructionTag::ARITHMETIC: {
                auto *arith = static_cast<const xir::ArithmeticInst *>(instruction);
                if (arith->op() != xir::ArithmeticOp::EXTRACT &&
                    arith->op() != xir::ArithmeticOp::INSERT) {
                    return false;
                }
                // `EXTRACT`/`INSERT` index path: (aggregate, [value,] indices...).
                auto first_index = arith->op() == xir::ArithmeticOp::EXTRACT ? 1u : 2u;
                if (arith->operand_count() <= first_index) { return false; }
                luisa::vector<const xir::Value *> indices;
                indices.reserve(arith->operand_count() - first_index);
                for (auto i = first_index; i < arith->operand_count(); ++i) {
                    indices.emplace_back(arith->operand(i));
                }
                auto *base_operand = arith->operand(0u);
                // `INSERT` produces the aggregate again, so the walk's reached type is
                // the inserted element, not the result: pass no expected result type.
                auto *expected_result = arith->op() == xir::ArithmeticOp::EXTRACT ?
                                            arith->type() :
                                            nullptr;
                return has_dynamic_array_step(
                    base_operand == nullptr ? nullptr : base_operand->type(),
                    luisa::span<const xir::Value *const>{indices.data(), indices.size()},
                    expected_result, DxilLayoutKind::Physical);
            }
            default: break;
        }
        return false;
    });
}

bool module_needs_printers(luisa::compute::Function kernel,
                           const xir::Module *module,
                           const luisa::compute::ShaderOption &option) noexcept {
    if (module_has_print(module)) { return true; }
    if (option.enable_debug_info && module_has_assert(module)) { return true; }
    return is_debug_oob_check_enabled(option) &&
           module_has_oob_checkable_access(kernel, module);
}

// ---------------------------------------------------------------------------
// Printer table and handle materialization
// ---------------------------------------------------------------------------
uint32_t DxilCodegenContext::register_printer(luisa::string_view format,
                                              const Type *struct_type) noexcept {
    // One entry per *site*, in emission order: the host decodes a record with the
    // entry its header word names, so two identical print statements must still be
    // two entries (they may be on different code paths).
    _printers.emplace_back(vstd::string{format}, struct_type);
    return static_cast<uint32_t>(_printers.size() - 1u) + (_raster ? _raster->printer_offset : 0u);
}

uint32_t DxilCodegenContext::ensure_oob_printer_index() noexcept {
    if (_oob_printer_index.has_value()) { return *_oob_printer_index; }
    auto members = report_members();
    auto *struct_type = Type::structure(
        luisa::span<const Type *const>{members.data(), members.size()});
    auto index = register_printer(k_oob_report_format, struct_type);
    _oob_printer_index = index;
    return index;
}

void DxilCodegenContext::materialize_printer_handles() noexcept {
    if (!_has_printer_resources) { return; }
    auto annotate_if_needed = [&](luisa::dxil::ValueId handle,
                                  const luisa::dxil::ResourcePropertiesDesc &props,
                                  luisa::string_view label) noexcept -> luisa::dxil::ValueId {
        if (!handle || !shader_model().at_least(6u, 6u)) { return handle; }
        auto annotated = _builder.annotate_handle(handle, props);
        if (!annotated) {
            add_error("codegen",
                      luisa::format("failed to annotate the SM 6.6+ resource handle for {}",
                                    label));
            return {};
        }
        return annotated;
    };
    if (!_print_counter_handle) {
        auto raw = _builder.create_resource_handle(_print_counter_resource);
        if (!raw) {
            add_error("codegen", "failed to create the _printCounter resource handle");
            return;
        }
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::UAV;
        props.kind = luisa::dxil::ResourceKind::StructuredBuffer;
        props.struct_stride = 4u;
        _print_counter_handle = annotate_if_needed(raw, props, "_printCounter");
        if (!_print_counter_handle) { return; }
    }
    if (!_print_buffer_handle) {
        auto raw = _builder.create_resource_handle(_print_buffer_resource);
        if (!raw) {
            add_error("codegen", "failed to create the _printBuffer resource handle");
            return;
        }
        luisa::dxil::ResourcePropertiesDesc props{};
        props.res_class = luisa::dxil::ResourceClass::UAV;
        props.kind = luisa::dxil::ResourceKind::RawBuffer;
        _print_buffer_handle = annotate_if_needed(raw, props, "_printBuffer");
        if (!_print_buffer_handle) { return; }
    }
}

// ---------------------------------------------------------------------------
// Runtime resource bounds (debug OOB checks)
// ---------------------------------------------------------------------------
luisa::dxil::ValueId
DxilCodegenContext::emit_resource_oob_bound(const xir::Value *resource_value) noexcept {
    auto index_it = _resource_argument_indices.find(resource_value);
    if (index_it == _resource_argument_indices.end()) { return {}; }
    auto *entry = _resources.find(index_it->second);
    if (entry == nullptr) { return {}; }
    if (entry->fixed_element_bound.has_value()) {
        // Captured binding: the bound is a compile-time constant.
        return _builder.make_int_constant(32u, *entry->fixed_element_bound);
    }
    if (entry->trailer_byte_offset == ~size_t{0u} ||
        !_has_global_resource || !_global_handle) {
        return {};
    }
    auto global_address = argument_block_address();
    return emit_load_word(global_address,
                          static_cast<uint32_t>(entry->trailer_byte_offset));
}

// ---------------------------------------------------------------------------
// Print records
// ---------------------------------------------------------------------------
void DxilCodegenContext::emit_print_record(
    uint32_t printer_index,
    const Type *struct_type,
    luisa::span<const Type *const> arg_types,
    luisa::span<const luisa::dxil::ValueId> arg_values,
    luisa::string_view block_prefix) noexcept {
    if (!_has_printer_resources || !_print_counter_handle || !_print_buffer_handle) {
        add_error("codegen",
                  "a print record needs the printer UAVs; the resource plan did not "
                  "reserve _printCounter/_printBuffer");
        return;
    }
    if (struct_type == nullptr) {
        add_error("codegen", "a print record needs the argument-pack structure type");
        return;
    }
    auto function = _current_scope == nullptr ? luisa::dxil::FunctionId{} :
                                                _current_scope->function_id;
    if (!function) {
        add_error("codegen", "a print record has no enclosing DXIL function");
        return;
    }
    auto i32 = _builder.make_int_type(32u);
    // Exact host-side arithmetic (`LCCmdBuffer`):
    //   align  = max(struct_alignment, 4)
    //   record = align16(align + struct_size)
    auto align = std::max<uint32_t>(4u, static_cast<uint32_t>(struct_type->alignment()));
    auto payload_bytes = struct_type->size();
    if (payload_bytes > kDxPrintBufferCapacityBytes || align > kDxPrintBufferCapacityBytes - payload_bytes) {
        add_error("codegen", "print record exceeds the printer payload capacity");
        return;
    }
    auto record_bytes = (align + static_cast<uint32_t>(payload_bytes) + 15u) & ~15u;
    auto zero = _builder.make_int_constant(32u, 0u);
    std::array<luisa::dxil::ValueId, 3u> counter_coord{zero, zero, luisa::dxil::ValueId{}};
    auto write_block = _builder.make_block(function, luisa::format("{}_write", block_prefix));
    auto merge_block = _builder.make_block(function, luisa::format("{}_merge", block_prefix));
    if (!write_block || !merge_block) {
        add_error("codegen", "failed to create the print record blocks");
        return;
    }
    auto bytes = _builder.make_int_constant(32u, record_bytes);
    auto limit = _builder.make_int_constant(32u, kDxPrintBufferCapacityBytes - record_bytes);
    luisa::dxil::ValueId offset;
    if (_raster) {
        // Exclude helpers before the first CAS attempt.
        auto before = _builder.build_point();
        auto check = _builder.make_block(function, luisa::format("{}_check", block_prefix));
        auto reserve = _builder.make_block(function, luisa::format("{}_reserve", block_prefix));
        if (!check || !reserve) {
            add_error("codegen", "failed to create the print reservation loop");
            return;
        }
        if (_shader_model.kind == luisa::dxil::ShaderKind::Pixel) {
            auto helper = emit_is_pixel_helper_lane();
            if (!helper) {
                add_error("codegen", "failed to identify pixel helper lanes");
                return;
            }
            _builder.create_cond_branch(helper, merge_block, check);
        } else {
            _builder.create_branch(check);
        }
        // Start optimistically at zero. Every failed exchange supplies the
        // next expected offset. Check before adding so the counter never wraps.
        _builder.set_build_point(check);
        offset = _builder.create_phi(i32, 2u, "print_offset");
        auto fits = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULE, offset, limit);
        _builder.create_cond_branch(fits, reserve, merge_block);
        _builder.set_build_point(reserve);
        auto next = _builder.create_bin_op(luisa::dxil::BinaryOp::Add, offset, bytes);
        auto previous = _builder.create_atomic_compare_exchange(_print_counter_handle, counter_coord, offset, next);
        if (!previous) {
            add_error("codegen", "failed to reserve the raster print record");
            return;
        }
        _builder.add_phi_incoming(offset, zero, before);
        _builder.add_phi_incoming(offset, previous, reserve);
        auto acquired = _builder.create_cmp(luisa::dxil::CmpPred::ICmpEQ, previous, offset);
        _builder.create_cond_branch(acquired, write_block, check);
    } else {
        offset = _builder.create_atomic_bin_op(_print_counter_handle, luisa::dxil::AtomicOp::Add, counter_coord, bytes);
        if (!offset) {
            add_error("codegen", "failed to reserve the print record");
            return;
        }
        auto fits = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULE, offset, limit);
        _builder.create_cond_branch(fits, write_block, merge_block);
    }
    _builder.set_build_point(write_block);
    // Zero the whole record in 16-byte chunks, so the padding the host's layout
    // walk skips (a `vec3` tail, an over-aligned member) is deterministic.
    for (auto chunk = uint32_t{0u}; chunk < record_bytes; chunk += 16u) {
        auto chunk_offset = chunk == 0u ?
                                offset :
                                _builder.create_bin_op(
                                    luisa::dxil::BinaryOp::Add, offset,
                                    _builder.make_int_constant(32u, chunk));
        if (!chunk_offset) {
            add_error("codegen", "failed to build the print record clear address");
            return;
        }
        std::array<luisa::dxil::ValueId, 4u> zeros{zero, zero, zero, zero};
        _builder.create_raw_buffer_store(_print_buffer_handle, chunk_offset, {}, zeros,
                                         0xfu, 16u, i32);
    }
    // The header word: the host looks the format up with exactly this index. The
    // store is four bytes wide, so its alignment operand is 4 (the record offset is
    // 16-byte aligned, so the promise holds).
    std::array<luisa::dxil::ValueId, 4u> header{
        _builder.make_int_constant(32u, printer_index),
        luisa::dxil::ValueId{}, luisa::dxil::ValueId{}, luisa::dxil::ValueId{}};
    _builder.create_raw_buffer_store(_print_buffer_handle, offset, {}, header,
                                     0x1u, 4u, i32);
    // The payload, at the exact offsets the host's Luisa layout walk expects.
    DxilAddress print_address{
        .kind = DxilAddress::Kind::RawBuffer,
        .handle = _print_buffer_handle,
        .base = offset,
        .stride = 0u,
        .alignment = 16u,
        .layout = DxilLayoutKind::Physical};
    auto field_offset = uint32_t{0u};
    for (auto i = size_t{0u}; i < arg_types.size(); ++i) {
        auto *argument_type = arg_types[i];
        if (argument_type == nullptr) {
            add_error("codegen", "a print operand has no type");
            return;
        }
        auto argument_align = std::max<uint32_t>(
            1u, static_cast<uint32_t>(argument_type->alignment()));
        field_offset = (field_offset + argument_align - 1u) & ~(argument_align - 1u);
        emit_store_value(print_address, argument_type, arg_values[i],
                         align + field_offset);
        field_offset += static_cast<uint32_t>(argument_type->size());
    }
    // `emit_store_value` may have split the block (the one-byte boolean store is a
    // compare-exchange loop), so the branch starts wherever it ended.
    if (!_builder.is_current_block_terminated()) {
        _builder.create_branch(merge_block);
    }
    _builder.set_build_point(merge_block);
    if (_current_xir_block != nullptr) {
        _block_exits.insert_or_assign(_current_xir_block, merge_block);
    }
}

luisa::dxil::ValueId DxilCodegenContext::emit_print(
    const xir::Instruction *instruction) noexcept {
    auto *print = static_cast<const xir::PrintInst *>(instruction);
    luisa::vector<const Type *> arg_types;
    luisa::vector<luisa::dxil::ValueId> arg_values;
    arg_types.reserve(print->operand_count());
    arg_values.reserve(print->operand_count());
    for (auto i = 0u; i < print->operand_count(); ++i) {
        auto *operand = print->operand(i);
        auto *type = operand == nullptr ? nullptr : operand->type();
        if (type == nullptr) {
            add_error_at(instruction,
                         luisa::format("print operand {} has no type", i));
            return {};
        }
        auto value = emit_value(operand);
        if (!value) {
            add_error_at(instruction,
                         luisa::format("print operand {} is not available", i));
            return {};
        }
        arg_types.emplace_back(type);
        arg_values.emplace_back(value);
    }
    // The payload type is exactly the host decoder's argument pack: the Luisa
    // layout of `Type::structure(argument_types)` with no header fields (the header
    // lives in the record prefix the host skips).
    auto *struct_type = Type::structure(
        luisa::span<const Type *const>{arg_types.data(), arg_types.size()});
    auto printer_index = register_printer(print->format(), struct_type);
    emit_print_record(printer_index, struct_type,
                      luisa::span<const Type *const>{arg_types.data(), arg_types.size()},
                      luisa::span<const luisa::dxil::ValueId>{arg_values.data(),
                                                              arg_values.size()},
                      "print");
    // `PRINT` is a statement, never a value.
    return {};
}

// ---------------------------------------------------------------------------
// Debug assertions
// ---------------------------------------------------------------------------
luisa::dxil::ValueId DxilCodegenContext::emit_assert(
    const xir::Instruction *instruction) noexcept {
    if (!_option.enable_debug_info) {
        // Documented release lowering: the dialect validator accepted the assertion
        // *because* `release_assertions_are_no_op` was set, so dropping it preserves
        // every defined result.
        return {};
    }
    auto *assert_inst = static_cast<const xir::AssertInst *>(instruction);
    auto condition = emit_value(assert_inst->condition());
    if (!condition) {
        add_error_at(instruction, "the assertion condition is not available");
        return {};
    }
    auto function = _current_scope == nullptr ? luisa::dxil::FunctionId{} :
                                                _current_scope->function_id;
    if (!function) {
        add_error_at(instruction, "the assertion has no enclosing DXIL function");
        return {};
    }
    auto assert_fail = _builder.make_block(function, "assert_fail");
    auto assert_ok = _builder.make_block(function, "assert_ok");
    if (!assert_fail || !assert_ok) {
        add_error_at(instruction, "failed to create the assertion blocks");
        return {};
    }
    if (_shader_model.kind == luisa::dxil::ShaderKind::Pixel) { condition = _builder.create_bin_op(luisa::dxil::BinaryOp::Or, condition, emit_is_pixel_helper_lane()); }
    _builder.create_cond_branch(condition, assert_ok, assert_fail);
    _builder.set_build_point(assert_fail);
    // The message is a *format string*: a literal brace must be escaped, otherwise
    // the host formatter rejects it.
    auto message = luisa::string{};
    for (auto c : assert_inst->message()) {
        if (c == '{') {
            message += "{{";
        } else if (c == '}') {
            message += "}}";
        } else {
            message.push_back(c);
        }
    }
    auto format = message.empty() ?
                      luisa::string{"LC assert failed at dispatch=({},{},{})"} :
                      luisa::format("LC assert failed: {} at dispatch=({{}},{{}},{{}})",
                                    message);
    std::array<const Type *, 3u> members{Type::of<uint32_t>(), Type::of<uint32_t>(),
                                         Type::of<uint32_t>()};
    auto *struct_type = Type::structure(
        luisa::span<const Type *const>{members.data(), members.size()});
    std::array<luisa::dxil::ValueId, 3u> dispatch{_thread_id[0], _thread_id[1],
                                                 _thread_id[2]};
    if (_current_scope == nullptr || !_current_scope->is_kernel) {
        // An outlined callee has no dispatch id available (the normalizer inlines
        // every callable that can print or assert, so this is a defensive path).
        auto zero = _builder.make_int_constant(32u, 0u);
        dispatch = {zero, zero, zero};
    }
    auto printer_index = register_printer(format, struct_type);
    emit_print_record(printer_index, struct_type,
                      luisa::span<const Type *const>{members.data(), members.size()},
                      luisa::span<const luisa::dxil::ValueId>{dispatch.data(),
                                                              dispatch.size()},
                      "assert");
    if (_current_scope != nullptr && _current_scope->is_kernel) {
        // Abort the whole invocation: the kernel exit block is the one the dispatch
        // bounds guard already returns from.
        if (!_builder.is_current_block_terminated()) {
            _builder.create_branch(_exit_block);
        }
    } else {
        // A callee cannot reach the kernel exit block, so it returns its own value
        // (an undef of its return type, or nothing for a void callable).
        luisa::dxil::ValueId return_value{};
        if (auto *return_type = _current_scope == nullptr ? nullptr :
                                                            _current_scope->function->type();
            return_type != nullptr) {
            if (auto type_id = _types.register_type(return_type); type_id) {
                return_value = _builder.make_null_constant(type_id);
            }
        }
        if (!_builder.is_current_block_terminated()) {
            _builder.create_return(return_value);
        }
    }
    _builder.set_build_point(assert_ok);
    if (_current_xir_block != nullptr) {
        _block_exits.insert_or_assign(_current_xir_block, assert_ok);
    }
    return {};
}

// ---------------------------------------------------------------------------
// Debug out-of-range guards
// ---------------------------------------------------------------------------
void DxilCodegenContext::emit_oob_guard(luisa::dxil::ValueId index,
                                        luisa::dxil::ValueId bound,
                                        uint32_t kind) noexcept {
    if (!is_debug_oob_check_enabled(_option) ||
        _current_scope == nullptr || !_current_scope->is_kernel) {
        return;
    }
    if (!index || !bound) { return; }
    auto function = _current_scope->function_id;
    auto i32 = _builder.make_int_type(32u);
    auto is_oob = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGE, index, bound);
    if (!is_oob) {
        add_error("codegen", "failed to build the out-of-range comparison");
        return;
    }
    auto oob_trap = _builder.make_block(function, "oob_trap");
    auto oob_ok = _builder.make_block(function, "oob_ok");
    if (!oob_trap || !oob_ok) {
        add_error("codegen", "failed to create the out-of-range blocks");
        return;
    }
    if (_shader_model.kind == luisa::dxil::ShaderKind::Pixel) { is_oob = _builder.create_select(emit_is_pixel_helper_lane(), _builder.make_int_constant(1u, 0u), is_oob); }
    _builder.create_cond_branch(is_oob, oob_trap, oob_ok);
    _builder.set_build_point(oob_trap);
    auto members = report_members();
    std::array<luisa::dxil::ValueId, k_report_member_count> values{
        _builder.make_int_constant(32u, kind), index, bound,
        _thread_id[0], _thread_id[1], _thread_id[2]};
    auto printer_index = ensure_oob_printer_index();
    emit_print_record(printer_index,
                      Type::structure(luisa::span<const Type *const>{members.data(),
                                                                     members.size()}),
                      luisa::span<const Type *const>{members.data(), members.size()},
                      luisa::span<const luisa::dxil::ValueId>{values.data(), values.size()},
                      "oob");
    // The invocation leaves through the kernel exit block *before* the offending
    // access is emitted, so no invalid address ever reaches the GPU and no later
    // side effect of this invocation runs.
    if (!_builder.is_current_block_terminated()) {
        _builder.create_branch(_exit_block);
    }
    _builder.set_build_point(oob_ok);
    if (_current_xir_block != nullptr) {
        _block_exits.insert_or_assign(_current_xir_block, oob_ok);
    }
}

void DxilCodegenContext::emit_oob_guard_range(luisa::dxil::ValueId byte_offset,
                                              uint32_t access_bytes,
                                              luisa::dxil::ValueId byte_bound,
                                              uint32_t kind) noexcept {
    if (!is_debug_oob_check_enabled(_option) ||
        _current_scope == nullptr || !_current_scope->is_kernel) {
        return;
    }
    if (!byte_offset || !byte_bound) { return; }
    if (access_bytes <= 1u) {
        emit_oob_guard(byte_offset, byte_bound, kind);
        return;
    }
    auto function = _current_scope->function_id;
    auto access = _builder.make_int_constant(32u, access_bytes);
    // A raw (byte address) access is in range iff the whole access window fits:
    // `bound >= access_bytes && byte_offset <= bound - access_bytes`.
    auto too_small = _builder.create_cmp(luisa::dxil::CmpPred::ICmpULT, byte_bound, access);
    auto max_offset = _builder.create_bin_op(luisa::dxil::BinaryOp::Sub, byte_bound, access);
    if (!too_small || !max_offset) {
        add_error("codegen", "failed to build the byte-range comparison");
        return;
    }
    auto past_end = _builder.create_cmp(luisa::dxil::CmpPred::ICmpUGT, byte_offset,
                                        max_offset);
    auto is_oob = _builder.create_bin_op(luisa::dxil::BinaryOp::Or, too_small, past_end);
    if (!is_oob) {
        add_error("codegen", "failed to combine the byte-range checks");
        return;
    }
    auto oob_trap = _builder.make_block(function, "oob_trap");
    auto oob_ok = _builder.make_block(function, "oob_ok");
    if (!oob_trap || !oob_ok) {
        add_error("codegen", "failed to create the byte-range blocks");
        return;
    }
    if (_shader_model.kind == luisa::dxil::ShaderKind::Pixel) { is_oob = _builder.create_select(emit_is_pixel_helper_lane(), _builder.make_int_constant(1u, 0u), is_oob); }
    _builder.create_cond_branch(is_oob, oob_trap, oob_ok);
    _builder.set_build_point(oob_trap);
    auto members = report_members();
    std::array<luisa::dxil::ValueId, k_report_member_count> values{
        _builder.make_int_constant(32u, kind), byte_offset, byte_bound,
        _thread_id[0], _thread_id[1], _thread_id[2]};
    auto printer_index = ensure_oob_printer_index();
    emit_print_record(printer_index,
                      Type::structure(luisa::span<const Type *const>{members.data(),
                                                                     members.size()}),
                      luisa::span<const Type *const>{members.data(), members.size()},
                      luisa::span<const luisa::dxil::ValueId>{values.data(), values.size()},
                      "oob");
    if (!_builder.is_current_block_terminated()) {
        _builder.create_branch(_exit_block);
    }
    _builder.set_build_point(oob_ok);
    if (_current_xir_block != nullptr) {
        _block_exits.insert_or_assign(_current_xir_block, oob_ok);
    }
}

}// namespace lc::dxil