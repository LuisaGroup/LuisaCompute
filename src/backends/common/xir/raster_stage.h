#pragma once

#include "../shader_abi/raster_plan.h"
#include <luisa/core/stl/format.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/metadata/no_inline.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/break.h>
#include <luisa/xir/instructions/continue.h>
#include <luisa/xir/module.h>
#include <luisa/xir/verifier.h>
#include <luisa/xir/special_register.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/thread_group.h>

namespace lc::raster {

// Only the two native code generators include this header. The runtime shader
// ABI library deliberately has no dependency on XIR.
// Optional exact-XIR handoff for clients that already own two legalized
// modules. The AST pair in Plan still defines the external interface.
struct StageModules {
    const xir::Module &vertex;
    const xir::Module &fragment;
    [[nodiscard]] const xir::Module *get(Stage role) const noexcept {
        return role == Stage::vertex ? &vertex : &fragment;
    }
};

struct StageInfo {
    const Plan *plan{};
    const xir::RasterStageFunction *entry{};
    Stage stage{};
    Depth depth{};
    VertexInputs vertex_inputs;
    bool object_id{};
    bool base_instance{};
    bool primitive_id{};
    bool barycentrics{};
    bool front_facing{};
      bool discard{};
      bool has_quad_operations{};
      bool protect_quad_operations{};
      // The stage reads a subgroup special register or executes a subgroup/quad
      // collective. Kept separate from `has_quad_operations` (which also covers
      // fragment derivatives and implicit sampling and drives convergence
      // protection) so callers can inspect subgroup use independently.
      bool uses_subgroup_operations{};
      luisa::string diagnostic;
      [[nodiscard]] bool vertex() const noexcept { return stage == Stage::vertex; }
  };

  [[nodiscard]] constexpr Depth depth_mode(xir::ThreadGroupOp op) noexcept {
      switch (op) {
          case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH: return Depth::any;
          case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH_GREATER_EQUAL: return Depth::greater_equal;
          case xir::ThreadGroupOp::RASTER_SET_Z_DEPTH_LESS_EQUAL: return Depth::less_equal;
          default: return Depth::none;
      }
  }

  // Subgroup and quad collectives that are legal in vertex and fragment stages
  // when the target supports the corresponding subgroup capability. Workgroup
  // operations (`SYNCHRONIZE_BLOCK`, split barriers) and raster-only operations
  // (`RASTER_*`) are deliberately not part of this predicate. Vulkan's
  // `SubgroupId` / `NumSubgroups` builtins are compute/mesh/task-only and are
  // special registers rather than thread-group operations.
  [[nodiscard]] constexpr bool is_raster_subgroup_operation(
      xir::ThreadGroupOp op) noexcept {
      switch (op) {
          case xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE:
          case xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
          case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL:
          case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND:
          case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR:
          case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
          case xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
          case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
          case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
          case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
          case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
          case xir::ThreadGroupOp::WARP_ACTIVE_ALL:
          case xir::ThreadGroupOp::WARP_ACTIVE_ANY:
          case xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK:
          case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS:
          case xir::ThreadGroupOp::WARP_PREFIX_SUM:
          case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT:
          case xir::ThreadGroupOp::WARP_READ_LANE:
          case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
          case xir::ThreadGroupOp::WARP_BROADCAST:
          case xir::ThreadGroupOp::WARP_SHUFFLE_XOR:
          case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
          case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN:
          case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
          case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
          case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
          case xir::ThreadGroupOp::WARP_LAST_ACTIVE_LANE:
          case xir::ThreadGroupOp::WARP_BALLOT_FIND_MSB:
          case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT:
          case xir::ThreadGroupOp::WARP_INVERSE_BALLOT:
          case xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP:
          case xir::ThreadGroupOp::WARP_MATCH_ANY:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR:
          case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS:
          case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
          case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
          case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
          case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
          case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
          case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
          case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR:
          case xir::ThreadGroupOp::QUAD_READ_LANE_AT:
          case xir::ThreadGroupOp::QUAD_SWAP_X:
          case xir::ThreadGroupOp::QUAD_SWAP_Y:
          case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL:
          case xir::ThreadGroupOp::QUAD_ALL:
          case xir::ThreadGroupOp::QUAD_ANY:
          case xir::ThreadGroupOp::WARP_ROTATE: return true;
          default: return false;
      }
  }

[[nodiscard]] inline bool implicit_sample(xir::ResourceQueryOp op) noexcept {
    using Query = xir::ResourceQueryOp;
    switch (op) {
        case Query::TEXTURE2D_SAMPLE:
        case Query::TEXTURE3D_SAMPLE:
        case Query::BINDLESS_TEXTURE2D_SAMPLE:
        case Query::BINDLESS_TEXTURE3D_SAMPLE:
        case Query::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case Query::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER: return true;
        default: return false;
    }
}

[[nodiscard]] inline auto reachable_raster_functions(const xir::Module &module) noexcept {
    luisa::unordered_set<const xir::Function *> seen;
    luisa::vector<const xir::Function *> work;
    for (auto f : module.function_list()) {
        if (f->isa<xir::RasterStageFunction>()) { work.emplace_back(f); }
    }
    while (!work.empty()) {
        auto f = work.back();
        work.pop_back();
        if (!f || !seen.emplace(f).second || !f->definition()) { continue; }
        f->definition()->traverse_instructions([&](const xir::Instruction *inst) noexcept {
            if (inst->isa<xir::CallInst>()) { work.emplace_back(static_cast<const xir::CallInst *>(inst)->callee()); }
        });
    }
    return seen;
}

struct FragmentQuads {
    bool protect{};
    bool invalid_discard{};
    xir::CallableFunction *discard{};
};

// XIR discard terminates a block. Before destructuring loses the source
// merge, isolate a conditional discard in a void callable. With DXIL or
// SPIR-V demotion the helper returns to the nearest live merge and still
// participates in subsequent derivatives. OpKill still exits the invocation.
[[nodiscard]] inline FragmentQuads prepare_fragment_quads(xir::Module &module) noexcept {
    using namespace xir;
    FragmentQuads result{};
    auto reachable = reachable_raster_functions(module);
    struct Exit {
        BasicBlock *target;
        DerivedInstructionTag kind;
        size_t distance{};
    };
    luisa::unordered_map<BasicBlock *, Exit> exits;
    luisa::vector<BasicBlock *> callable_exits;
    auto collect = [&](Instruction *inst, BasicBlock *loop_body = nullptr) noexcept {
        auto merge = inst->control_flow_merge()->merge_block();
        auto live = merge && !merge->use_list().empty();
        if (loop_body && !live) { return; }
        auto target = live ? merge : nullptr;
        auto kind = loop_body ? DerivedInstructionTag::BREAK : DerivedInstructionTag::BRANCH;
        struct Arm { BasicBlock *block; size_t depth; };
        luisa::unordered_set<BasicBlock *> visited;
        luisa::vector<Arm> pending, discards;
        auto descend = [&](BasicBlock *block, size_t depth) noexcept {
            block->traverse_successors(true, [&](BasicBlock *child) noexcept {
                pending.push_back({child, depth});
            });
        };
        // Start inside the loop, skipping the prepare/update blocks of a for
        // loop. A dead inner selection can still supply a closer break/continue.
        if (loop_body) { pending.push_back({loop_body, 0u}); }
        else { descend(inst->parent_block(), 0u); }
        while (!pending.empty()) {
            auto [block, depth] = pending.back();
            pending.pop_back();
            if (!block || block == merge || !block->is_terminated() || !visited.emplace(block).second) { continue; }
            auto term = block->terminator();
            if (term->isa<RasterDiscardInst>()) {
                discards.push_back({block, depth});
            } else if (term->isa<IfInst>() || term->isa<SwitchInst>() || term->isa<LoopInst>() || term->isa<SimpleLoopInst>()) {
                auto next = term->control_flow_merge()->merge_block();
                if (next && !next->use_list().empty()) {
                    pending.push_back({next, depth});
                } else if (term->isa<IfInst>() || term->isa<SwitchInst>()) {
                    descend(block, depth + 1u);
                }
            } else if (term->isa<BreakInst>()) {
                if (!live) {
                    target = static_cast<BreakInst *>(term)->target_block();
                    kind = DerivedInstructionTag::BREAK;
                }
            } else if (term->isa<ContinueInst>()) {
                if (!target) {
                    target = static_cast<ContinueInst *>(term)->target_block();
                    kind = DerivedInstructionTag::CONTINUE;
                }
            } else if (term->isa<BranchInst>()) {
                pending.push_back({static_cast<BranchInst *>(term)->target_block(), depth});
            }
        }
        if (!target) { return; }
        // Choose the innermost legal continuation before mutating any arm.
        // A dead inner selection may exit a loop before a live outer merge.
        for (auto [arm, depth] : discards) {
            auto [it, inserted] = exits.emplace(arm, Exit{target, kind, depth});
            if (!inserted && depth < it->second.distance) { it->second = {target, kind, depth}; }
        }
    };
    for (auto f : module.function_list()) {
        if (!reachable.contains(f) || !f->definition()) { continue; }
        f->definition()->traverse_instructions([&](Instruction *inst) noexcept {
              if (inst->isa<ThreadGroupInst>()) {
                  auto op = static_cast<ThreadGroupInst *>(inst)->op();
                  // Subgroup/quad collectives and derivatives are convergence
                  // sensitive: a lane that exits early must instead demote to a
                  // helper and rejoin its continuation so the remaining active
                  // lanes still observe the complete subgroup/quad.
                  result.protect |= is_raster_subgroup_operation(op) ||
                                    op == ThreadGroupOp::RASTER_QUAD_DDX ||
                                    op == ThreadGroupOp::RASTER_QUAD_DDY;
              } else if (inst->isa<ResourceQueryInst>()) {
                result.protect |= lc::raster::implicit_sample(static_cast<ResourceQueryInst *>(inst)->op());
            } else if (inst->isa<RasterDiscardInst>() && f->isa<CallableFunction>()) {
                callable_exits.emplace_back(inst->parent_block());
            } else if (inst->isa<IfInst>() || inst->isa<SwitchInst>()) {
                collect(inst);
            } else if (inst->isa<LoopInst>()) {
                collect(inst, static_cast<LoopInst *>(inst)->body_block());
            } else if (inst->isa<SimpleLoopInst>()) {
                collect(inst, static_cast<SimpleLoopInst *>(inst)->body_block());
            }
        });
    }
    if (!result.protect) { return result; }
    // A callable may itself be invoked conditionally. Only a void callable
    // can rejoin its caller without inventing a value for helper lanes.
    for (auto arm : callable_exits) {
        if (exits.contains(arm)) { continue; }
        if (arm->terminator()->parent_function()->type()) {
            result.invalid_discard = true;
            return result;
        }
        exits.emplace(arm, Exit{nullptr, DerivedInstructionTag::RETURN});
    }
    if (!exits.empty()) {
        auto discard = result.discard = module.create_callable(nullptr);
        static_cast<void>(discard->create_metadata<NoInlineMD>());
        XIRBuilder builder;
        builder.set_insertion_point(discard->create_body_block());
        builder.raster_discard();
        for (auto &&[arm, exit] : exits) {
            auto [merge, kind, distance] = exit;
            static_cast<void>(arm->terminator()->remove_self());
            builder.set_insertion_point(arm);
            builder.call(nullptr, discard, {});
            if (kind == DerivedInstructionTag::RETURN) { builder.return_void(); }
            else if (kind == DerivedInstructionTag::BREAK) { builder.break_(merge); }
            else if (kind == DerivedInstructionTag::CONTINUE) { builder.continue_(merge); }
            else { builder.br(merge); }
        }
    }
    return result;
}

// A callable that writes on all normal exits cuts off the search just
// like a direct depth store. A discard has no normal continuation. Cache
// the per-function fact locally so shared callees are analyzed only once.
[[nodiscard]] inline bool all_paths_write_depth(const xir::RasterStageFunction &entry) noexcept {
    using Block = const xir::BasicBlock *;
    using Function = const xir::FunctionDefinition *;
    luisa::unordered_map<Function, bool> results;
    auto writes = [&](auto &&self, Function function) noexcept -> bool {
        if (!function || !function->body_block()) { return false; }
        if (auto it = results.find(function); it != results.end()) { return it->second; }
        results.emplace(function, false);
        luisa::unordered_set<Block> visited;
        luisa::vector<Block> work{function->body_block()};
        while (!work.empty()) {
            auto block = work.back();
            work.pop_back();
            if (!visited.emplace(block).second) { continue; }
            auto written = false;
            for (auto inst : block->instructions()) {
                if (inst->isa<xir::ThreadGroupInst>()) {
                    written = depth_mode(static_cast<const xir::ThreadGroupInst *>(inst)->op()) != Depth::none;
                } else if (inst->isa<xir::CallInst>()) {
                    auto callee = static_cast<const xir::CallInst *>(inst)->callee();
                    written = callee && self(self, callee->definition());
                } else if (inst->derived_instruction_tag() == xir::DerivedInstructionTag::RETURN) {
                    return false;
                }
                if (written) { break; }
            }
            if (written) { continue; }
            // Structured terminators also own merge and continue blocks. Only
            // follow executable edges, including a case targeting the merge
            // directly and the zero-trip edge from a loop's prepare block.
            auto term = block->terminator();
            if (term->isa<xir::IfInst>()) {
                auto branch = static_cast<const xir::IfInst *>(term);
                work.emplace_back(branch->true_block());
                work.emplace_back(branch->false_block());
            } else if (term->isa<xir::SwitchInst>()) {
                auto branch = static_cast<const xir::SwitchInst *>(term);
                work.emplace_back(branch->default_block());
                for (auto i = 0u; i < branch->case_count(); ++i) {
                    work.emplace_back(branch->case_block(i));
                }
            } else if (term->isa<xir::LoopInst>()) {
                work.emplace_back(static_cast<const xir::LoopInst *>(term)->prepare_block());
            } else if (term->isa<xir::SimpleLoopInst>()) {
                work.emplace_back(static_cast<const xir::SimpleLoopInst *>(term)->body_block());
            } else {
                block->traverse_successors(true, [&](Block next) noexcept { work.emplace_back(next); });
            }
        }
        results[function] = true;
        return true;
    };
    return writes(writes, &entry);
}

[[nodiscard]] inline const Type *unsupported_type(const Type *type) noexcept {
    if (!type) { return nullptr; }
    if (type->is_structure()) {
        for (auto member : type->members()) {
            if (auto bad = unsupported_type(member)) { return bad; }
        }
    } else if (type->is_array() || type->is_vector() || type->is_matrix() ||
               type->is_buffer() || type->is_texture()) {
        return unsupported_type(type->element());
    } else if (type->is_float64() || type->is_float8() || type->is_int4() || type->is_fp4()) {
        return type;
    }
    return nullptr;
}

// Run after XIR verification and callable legalization. Compute dialect
// checks must never grant access to a raster intrinsic in a kernel module.
[[nodiscard]] inline StageInfo analyze_stage(const Plan &plan, Stage stage, const xir::Module &module) noexcept {
    using Tag = xir::DerivedInstructionTag;
    using Reg = xir::DerivedSpecialRegisterTag;
    auto fragment = stage == Stage::fragment;
    auto expected = fragment ? xir::RasterStage::FRAGMENT : xir::RasterStage::VERTEX;
    StageInfo info{.plan = &plan, .stage = stage};
    auto invalid_type = [&](const Type *type) noexcept {
        if (auto bad = unsupported_type(type)) {
            info.diagnostic = luisa::format("Unsupported XIR raster type '{}'.", bad->description());
            return true;
        }
        return false;
    };
    auto conditional = false;
    auto has_quad = false;
    auto reachable = reachable_raster_functions(module);
    for (auto f : module.function_list()) {
        auto tag = f->derived_function_tag();
        if (tag == xir::DerivedFunctionTag::CALLABLE && !reachable.contains(f)) { continue; }
        if (tag == xir::DerivedFunctionTag::RASTER_STAGE) {
            auto entry = static_cast<const xir::RasterStageFunction *>(f);
            if (info.entry || entry->stage() != expected) {
                info.diagnostic = "Invalid XIR raster stage identity.";
                return info;
            }
            info.entry = entry;
            auto ast = plan.function(stage);
            if (entry->type() != ast.return_type()) {
                info.diagnostic = "XIR raster output type mismatch.";
                return info;
            }
            auto index = 0u;
            for (auto arg : entry->arguments()) {
                if (index >= ast.arguments().size() || arg->type() != ast.arguments()[index].type()) {
                    info.diagnostic = luisa::format("XIR raster stage argument {} does not match AST.", index);
                    return info;
                }
                if (invalid_type(arg->type())) { return info; }
                if (!fragment && index == 0u) {
                    auto error = info.vertex_inputs.map(plan.mesh, arg->type());
                    if (!error.empty()) {
                        info.diagnostic = luisa::string{error};
                        return info;
                    }
                }
                ++index;
            }
            if (index != ast.arguments().size()) {
                info.diagnostic = "XIR raster argument count mismatch.";
                return info;
            }
        } else if (tag != xir::DerivedFunctionTag::CALLABLE || !f->definition()) {
            info.diagnostic = "A raster module can only contain a stage and its callables.";
            return info;
        }
        f->definition()->traverse_instructions([&](const xir::Instruction *inst) noexcept {
            if (!info.diagnostic.empty() || invalid_type(inst->type())) { return; }
            for (auto use : inst->operand_uses()) {
                auto value = use->value();
                if (!value) { continue; }
                if (invalid_type(value->type())) { return; }
                if (value->derived_value_tag() != xir::DerivedValueTag::SPECIAL_REGISTER) { continue; }
                auto reg = static_cast<const xir::SpecialRegister *>(value)->derived_special_register_tag();
                  switch (reg) {
                      case Reg::RASTER_OBJECT_ID: info.object_id = true; break;
                      case Reg::KERNEL_ID: info.primitive_id = fragment; break;
                      case Reg::RASTER_BASE_INSTANCE:
                          if (fragment) { info.diagnostic = "Raster base instance is vertex-only."; return; }
                          info.base_instance = true;
                          break;
                      case Reg::RASTER_FRONT_FACING:
                          if (!fragment) { info.diagnostic = "Raster front facing is fragment-only."; return; }
                          info.front_facing = true;
                          break;
                      case Reg::RASTER_BARYCENTRICS:
                          if (!fragment) { info.diagnostic = "Raster barycentrics are fragment-only."; return; }
                          info.barycentrics = true;
                          break;
                      case Reg::WARP_LANE_ID:
                      case Reg::WARP_SIZE:
                      case Reg::WARP_LANE_MASK_EQ:
                      case Reg::WARP_LANE_MASK_GE:
                      case Reg::WARP_LANE_MASK_GT:
                      case Reg::WARP_LANE_MASK_LE:
                      case Reg::WARP_LANE_MASK_LT:
                          info.uses_subgroup_operations = true;
                          break;
                      case Reg::SUBGROUP_COUNT:
                          info.diagnostic =
                              "Invalid raster special register 'subgroup_count': "
                              "BuiltIn NumSubgroups is only valid in compute, mesh, "
                              "and task execution models (VUID-NumSubgroups-NumSubgroups-04293); "
                              "vertex and fragment shaders cannot use it.";
                          return;
                      case Reg::SUBGROUP_ID:
                          info.diagnostic =
                              "Invalid raster special register 'subgroup_id': "
                              "BuiltIn SubgroupId is only valid in compute, mesh, "
                              "and task execution models (VUID-SubgroupId-SubgroupId-04367); "
                              "vertex and fragment shaders cannot use it.";
                          return;
                      default:
                          info.diagnostic = luisa::format("Invalid raster special register '{}'.", xir::to_string(reg));
                          return;
                  }
            }
            auto quad_operation = false;
            switch (inst->derived_instruction_tag()) {
                case Tag::IF:
                case Tag::SWITCH:
                case Tag::LOOP:
                case Tag::SIMPLE_LOOP:
                case Tag::INDEXED_BRANCH:
                case Tag::CONDITIONAL_BRANCH: conditional = true; break;
                case Tag::ALLOCA:
                    if (static_cast<const xir::AllocaInst *>(inst)->is_shared()) {
                        info.diagnostic = "Raster stages cannot use shared memory.";
                    }
                    break;
                case Tag::RASTER_DISCARD:
                    if (!fragment) { info.diagnostic = "Raster discard is fragment-only."; }
                    if (f != info.entry && f->type()) { info.diagnostic = "A discard helper must return void."; }
                    info.discard = true;
                    break;
                  case Tag::THREAD_GROUP: {
                      auto op = static_cast<const xir::ThreadGroupInst *>(inst)->op();
                      auto depth = depth_mode(op);
                      if (depth != Depth::none ||
                          op == xir::ThreadGroupOp::RASTER_QUAD_DDX ||
                          op == xir::ThreadGroupOp::RASTER_QUAD_DDY) {
                          if (!fragment || inst->operand_count() != 1u) {
                              info.diagnostic = "Invalid thread-group operation in raster stage.";
                              return;
                          }
                          auto type = inst->operand(0u)->type();
                          if (depth != Depth::none) {
                              if (!type || !type->is_float32() || inst->type()) {
                                  info.diagnostic = "Raster depth output requires a float in the fragment stage.";
                                  return;
                              }
                              if (info.depth != Depth::none && info.depth != depth) {
                                  info.diagnostic = "Raster fragment depth qualifiers must match.";
                                  return;
                              }
                              info.depth = depth;
                          } else if (type && type == inst->type() &&
                                     (type->is_float16() || type->is_float32() ||
                                      type->is_float16_vector() || type->is_float32_vector())) {
                              quad_operation = true;
                          } else {
                              info.diagnostic = "Only float/half derivatives and depth writes are valid raster thread-group operations.";
                          }
                      } else if (op == xir::ThreadGroupOp::SHADER_EXECUTION_REORDER) {
                          // Scheduling hint only; a semantic no-op in every stage.
                      } else if (is_raster_subgroup_operation(op)) {
                          // Operand/result shape and target capability checks are
                          // enforced by the SPIR-V dialect handoff and emitter.
                          info.uses_subgroup_operations = true;
                          // Subgroup and quad collectives are convergence-sensitive
                          // for helper-lane/discard protection just like derivatives.
                          quad_operation = true;
                      } else if (op == xir::ThreadGroupOp::SYNCHRONIZE_BLOCK ||
                                 op == xir::ThreadGroupOp::SPLIT_BARRIER_ARRIVE ||
                                 op == xir::ThreadGroupOp::SPLIT_BARRIER_WAIT) {
                          info.diagnostic = "Raster stages only support subgroup and quad thread-group operations; workgroup barriers are unavailable.";
                      } else {
                          info.diagnostic = "Invalid thread-group operation in raster stage.";
                      }
                      break;
                  }
                case Tag::RESOURCE_QUERY: {
                    using Query = xir::ResourceQueryOp;
                    auto query = static_cast<const xir::ResourceQueryInst *>(inst)->op();
                    if (query == Query::RAY_TRACING_QUERY_ALL || query == Query::RAY_TRACING_QUERY_ANY ||
                        query == Query::RAY_TRACING_QUERY_ALL_MOTION_BLUR || query == Query::RAY_TRACING_QUERY_ANY_MOTION_BLUR) {
                        info.diagnostic = "Stateful ray queries are invalid in raster stages.";
                    }
                    quad_operation = fragment && implicit_sample(query);
                    break;
                }
                case Tag::DEBUG_BREAK:
                case Tag::RAY_QUERY_LOOP:
                case Tag::RAY_QUERY_DISPATCH:
                case Tag::RAY_QUERY_OBJECT_READ:
                case Tag::RAY_QUERY_OBJECT_WRITE:
                case Tag::RAY_QUERY_PIPELINE:
                    info.diagnostic = luisa::format("Invalid XIR raster operation '{}'.", xir::to_string(inst->derived_instruction_tag()));
                    break;
                default: break;
            }
            has_quad |= quad_operation;
        });
        if (!info.diagnostic.empty()) { return info; }
    }
    info.has_quad_operations = has_quad;
    info.protect_quad_operations = has_quad && (conditional || info.discard);
    if (!info.entry) {
        info.diagnostic = "Missing XIR raster entry point.";
    } else if (info.depth != Depth::none && !all_paths_write_depth(*info.entry)) {
        info.diagnostic = "Every non-discard fragment return must write depth.";
    }
    return info;
}

}// namespace lc::raster
