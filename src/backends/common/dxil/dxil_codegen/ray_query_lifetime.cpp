#include "ray_query_lifetime.h"

#include <utility>

#include <luisa/core/stl/format.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/passes/dom_tree.h>

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

// The two opaque query object types of the DSL (`LUISA_CUSTOM_STRUCT_REFLECT` in
// `luisa/dsl/rtx/ray_query.h`).
constexpr auto k_ray_query_all_name = luisa::string_view{"LC_RayQueryAll"};
constexpr auto k_ray_query_any_name = luisa::string_view{"LC_RayQueryAny"};

[[nodiscard]] bool is_query_all_type(const Type *type) noexcept {
    return type != nullptr && type->is_custom() &&
           type->description() == k_ray_query_all_name;
}

[[nodiscard]] bool is_query_any_type(const Type *type) noexcept {
    return type != nullptr && type->is_custom() &&
           type->description() == k_ray_query_any_name;
}

// The initializer operation that may create the matching query object.
[[nodiscard]] bool is_query_initializer(const xir::Value *value) noexcept {
    if (value == nullptr || !value->isa<xir::ResourceQueryInst>()) { return false; }
    auto *query = static_cast<const xir::ResourceQueryInst *>(value);
    switch (query->op()) {
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY: return true;
        default: return false;
    }
}

// `LC_RayQueryAll` may only be produced by `RAY_TRACING_QUERY_ALL` and vice
// versa: a mismatch would silently change the traversal flags (the "any" form
// stops at the first hit).
[[nodiscard]] bool initializer_matches_type(const xir::ResourceQueryInst *initializer,
                                            const Type *type) noexcept {
    if (initializer == nullptr) { return false; }
    switch (initializer->op()) {
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL: return is_query_all_type(type);
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY: return is_query_any_type(type);
        default: return false;
    }
}

}// namespace

bool is_dxil_ray_query_type(const Type *type) noexcept {
    return is_query_all_type(type) || is_query_any_type(type);
}

bool is_dxil_ray_query_initializer(const xir::Instruction *instruction) noexcept {
    return instruction != nullptr && is_query_initializer(instruction);
}

DxilRayQueryLifetimeValidationResult
validate_dxil_ray_query_lifetimes(const xir::FunctionDefinition *function) noexcept {
    DxilRayQueryLifetimeValidationResult result;
    auto error = [&result](const xir::BasicBlock *block,
                           const xir::Instruction *instruction,
                           luisa::string message) noexcept {
        result.diagnostics.emplace_back(DxilRayQueryLifetimeDiagnostic{
            .block = block,
            .instruction = instruction,
            .message = std::move(message),
        });
    };
    if (function == nullptr) {
        error(nullptr, nullptr,
              "native XIR-to-DXIL ray-query lifetime validation requires a non-null "
              "function definition");
        return result;
    }
    auto function_name = function->name().value_or("<unnamed>");
    // -----------------------------------------------------------------------
    // 1. DXIL validator rule `DeclRayQueryInFnSig`: no ray-query object may
    //    appear in a function signature, neither as the return value nor as a
    //    parameter (by value or by reference).
    // -----------------------------------------------------------------------
    if (is_dxil_ray_query_type(function->type())) {
        error(nullptr, nullptr,
              luisa::format(
                  "native XIR-to-DXIL function '{}' returns the opaque ray-query type "
                  "'{}'; DXIL forbids a ray-query object in a function signature "
                  "(`DeclRayQueryInFnSig`)",
                  function_name, function->type()->description()));
    }
    for (auto *argument : function->arguments()) {
        if (argument == nullptr || !is_dxil_ray_query_type(argument->type())) { continue; }
        error(nullptr, nullptr,
              luisa::format(
                  "native XIR-to-DXIL function '{}' takes the opaque ray-query argument "
                  "'{}' ({}); DXIL forbids a ray-query object in a function signature "
                  "(`DeclRayQueryInFnSig`), so such a call must be inlined into its "
                  "call site",
                  function_name,
                  argument->type()->description(),
                  argument->is_reference() ? "by reference" : "by value"));
    }
    if (function->body_block() == nullptr) { return result; }

    // Only the blocks the emitter walks take part: an orphan block cannot reach
    // the emitted function body, so its (possibly malformed) query use is not a
    // handoff error.
    auto dom = xir::compute_dom_tree(const_cast<xir::FunctionDefinition *>(function));
    auto reachable = [&dom](const xir::BasicBlock *block) noexcept {
        return block != nullptr &&
               dom.contains(const_cast<xir::BasicBlock *>(block));
    };

    // -----------------------------------------------------------------------
    // 2. Every ray-query typed value must be produced by a LOCAL alloca or by a
    //    `RAY_TRACING_QUERY_ALL/ANY` constructor.
    // -----------------------------------------------------------------------
    luisa::unordered_map<const xir::Instruction *, size_t> instruction_indices;
    luisa::unordered_map<const xir::Value *, const xir::StoreInst *> initializer_bindings;
    luisa::vector<const xir::AllocaInst *> query_allocas;
    luisa::vector<const xir::ResourceQueryInst *> query_initializers;
    for (auto *block : function->basic_blocks()) {
        if (!reachable(block)) { continue; }
        auto instruction_index = size_t{0u};
        for (auto *instruction : block->instructions()) {
            instruction_indices.emplace(instruction, instruction_index++);
            if (instruction->derived_instruction_tag() ==
                xir::DerivedInstructionTag::STORE) {
                auto *store = static_cast<const xir::StoreInst *>(instruction);
                auto *value = store->value();
                if (value != nullptr && is_dxil_ray_query_type(value->type())) {
                    auto *variable = store->variable();
                    auto *variable_type = variable == nullptr ? nullptr : variable->type();
                    if (variable == nullptr ||
                        !variable->isa<xir::AllocaInst>() ||
                        !is_dxil_ray_query_type(variable_type) ||
                        !is_query_initializer(value)) {
                        error(block, store,
                              luisa::format(
                                  "native XIR-to-DXIL function '{}' cannot copy or rebind "
                                  "an opaque ray-query object; only a direct query "
                                  "constructor may bind a LOCAL query alloca once",
                                  function_name));
                    } else if (!initializer_matches_type(
                                   static_cast<const xir::ResourceQueryInst *>(value),
                                   variable_type)) {
                        error(block, store,
                              luisa::format(
                                  "native XIR-to-DXIL function '{}' initializes a '{}' "
                                  "object from a '{}' constructor; the query kind must "
                                  "match the object type",
                                  function_name,
                                  variable_type->description(),
                                  xir::to_string(static_cast<const xir::ResourceQueryInst *>(value)->op())));
                    } else if (!initializer_bindings.emplace(value, store).second) {
                        error(block, store,
                              luisa::format(
                                  "native XIR-to-DXIL function '{}' binds one opaque "
                                  "ray-query initializer to more than one object",
                                  function_name));
                    }
                }
            }
            if (!is_dxil_ray_query_type(instruction->type())) { continue; }
            if (instruction->isa<xir::AllocaInst>()) {
                auto *alloca = static_cast<const xir::AllocaInst *>(instruction);
                if (!alloca->is_local()) {
                    error(block, alloca,
                          luisa::format(
                              "native XIR-to-DXIL function '{}' cannot place an opaque "
                              "ray-query object in thread-group memory",
                              function_name));
                }
                query_allocas.emplace_back(alloca);
                continue;
            }
            if (is_query_initializer(instruction)) {
                query_initializers.emplace_back(
                    static_cast<const xir::ResourceQueryInst *>(instruction));
                continue;
            }
            error(block, instruction,
                  luisa::format(
                      "native XIR-to-DXIL function '{}' cannot materialize an opaque "
                      "ray-query value with instruction '{}'; ray-query PHI, select, "
                      "load, call-return, cast and composite forms are unsupported",
                      function_name,
                      xir::to_string(instruction->derived_instruction_tag())));
        }
    }

    // -----------------------------------------------------------------------
    // 3. A query constructor either binds exactly one alloca through one store,
    //    or is consumed directly by the state-machine instructions. It never
    //    escapes into PHI/select/call/return/memory.
    // -----------------------------------------------------------------------
    for (auto *initializer : query_initializers) {
        auto binding = initializer_bindings.find(static_cast<const xir::Value *>(initializer));
        auto *binding_store = binding == initializer_bindings.end() ? nullptr : binding->second;
        for (auto *use : initializer->use_list()) {
            auto *user = use->user();
            if (user == nullptr) { continue; }
            if (!user->isa<xir::Instruction>()) {
                error(initializer->parent_block(), initializer,
                      luisa::format(
                          "native XIR-to-DXIL function '{}' found a non-instruction use "
                          "of an opaque ray-query constructor",
                          function_name));
                continue;
            }
            auto *user_instruction = static_cast<const xir::Instruction *>(user);
            if (!reachable(user_instruction->parent_block())) { continue; }
            if (user_instruction == binding_store) { continue; }
            auto allowed = user_instruction->isa<xir::RayQueryObjectReadInst>() ||
                           user_instruction->isa<xir::RayQueryObjectWriteInst>();
            if (!allowed) {
                error(user_instruction->parent_block(), user_instruction,
                      luisa::format(
                          "native XIR-to-DXIL function '{}' has unsupported '{}' use of "
                          "an opaque ray-query constructor; the value may only initialize "
                          "one LOCAL object or feed the ray-query state machine",
                          function_name,
                          xir::to_string(user_instruction->derived_instruction_tag())));
            }
        }
        // The constructor itself must dominate its direct consumers, which is the
        // same SSA rule the emitter relies on for the `i32` query handle.
        if (binding_store != nullptr &&
            !dom.contains(const_cast<xir::BasicBlock *>(binding_store->parent_block()))) {
            error(binding_store->parent_block(), binding_store,
                  luisa::format("native XIR-to-DXIL function '{}' has an unreachable "
                                "ray-query initialization",
                                function_name));
        }
    }

    // -----------------------------------------------------------------------
    // 4. Every query object has at most one initializing store, it must be
    //    reachable, and it must dominate every state-machine use. The object may
    //    not escape into a call, a GEP, a store value or any other instruction.
    // -----------------------------------------------------------------------
    if (query_allocas.empty()) { return result; }
    auto dominates = [&](const xir::Instruction *definition,
                         const xir::Instruction *use) noexcept {
        auto *definition_block =
            const_cast<xir::BasicBlock *>(definition->parent_block());
        auto *use_block = const_cast<xir::BasicBlock *>(use->parent_block());
        if (!dom.contains(definition_block) || !dom.contains(use_block)) {
            return false;
        }
        if (definition_block != use_block) {
            return dom.dominates(definition_block, use_block);
        }
        auto definition_index = instruction_indices.find(definition);
        auto use_index = instruction_indices.find(use);
        return definition_index != instruction_indices.end() &&
               use_index != instruction_indices.end() &&
               definition_index->second < use_index->second;
    };
    for (auto *alloca : query_allocas) {
        const xir::StoreInst *binding_store = nullptr;
        luisa::vector<const xir::Instruction *> object_uses;
        for (auto *use : alloca->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<xir::Instruction>()) {
                error(alloca->parent_block(), alloca,
                      luisa::format(
                          "native XIR-to-DXIL function '{}' found a non-instruction use "
                          "of an opaque ray-query alloca",
                          function_name));
                continue;
            }
            auto *user_instruction = static_cast<const xir::Instruction *>(user);
            if (!reachable(user_instruction->parent_block())) { continue; }
            if (user_instruction->isa<xir::StoreInst>()) {
                auto *store = static_cast<const xir::StoreInst *>(user_instruction);
                if (store->variable() != alloca) {
                    error(user_instruction->parent_block(), store,
                          luisa::format(
                              "native XIR-to-DXIL function '{}' cannot copy an opaque "
                              "ray-query alloca",
                              function_name));
                    continue;
                }
                if (binding_store != nullptr) {
                    error(user_instruction->parent_block(), store,
                          luisa::format(
                              "native XIR-to-DXIL function '{}' cannot reassign an opaque "
                              "ray-query object; conditional re-initialization is "
                              "unsupported",
                              function_name));
                    continue;
                }
                binding_store = store;
                continue;
            }
            auto allowed = user_instruction->isa<xir::RayQueryObjectReadInst>() ||
                           user_instruction->isa<xir::RayQueryObjectWriteInst>();
            if (!allowed) {
                error(user_instruction->parent_block(), user_instruction,
                      luisa::format(
                          "native XIR-to-DXIL function '{}' has unsupported '{}' use of "
                          "an opaque ray-query alloca; the object may only be initialized "
                          "once and consumed by the ray-query state machine",
                          function_name,
                          xir::to_string(user_instruction->derived_instruction_tag())));
                continue;
            }
            object_uses.emplace_back(user_instruction);
        }
        if (binding_store == nullptr) {
            if (!object_uses.empty()) {
                error(object_uses.front()->parent_block(), object_uses.front(),
                      luisa::format(
                          "native XIR-to-DXIL function '{}' uses an opaque ray-query alloca "
                          "that is never initialized",
                          function_name));
            }
            continue;
        }
        if (!is_query_initializer(binding_store->value()) ||
            !initializer_matches_type(
                static_cast<const xir::ResourceQueryInst *>(binding_store->value()),
                alloca->type())) {
            error(binding_store->parent_block(), binding_store,
                  luisa::format(
                      "native XIR-to-DXIL function '{}' cannot initialize an opaque "
                      "ray-query alloca from a copied or mismatched query",
                      function_name));
        }
        for (auto *use : object_uses) {
            if (!dominates(binding_store, use)) {
                error(use->parent_block(), use,
                      luisa::format(
                          "native XIR-to-DXIL function '{}' requires the single ray-query "
                          "initialization to dominate every use; a conditional "
                          "initialization is unsupported",
                          function_name));
            }
        }
    }
    // A constructor consumed directly (the mem2reg-promoted form) must dominate
    // those same uses.
    for (auto *initializer : query_initializers) {
        for (auto *use : initializer->use_list()) {
            auto *user = use->user();
            if (user == nullptr || !user->isa<xir::Instruction>()) { continue; }
            auto *user_instruction = static_cast<const xir::Instruction *>(user);
            if (!reachable(user_instruction->parent_block())) { continue; }
            auto is_object_use =
                user_instruction->isa<xir::RayQueryObjectReadInst>() ||
                user_instruction->isa<xir::RayQueryObjectWriteInst>();
            if (!is_object_use) { continue; }
            if (!dominates(initializer, user_instruction)) {
                error(user_instruction->parent_block(), user_instruction,
                      luisa::format(
                          "native XIR-to-DXIL function '{}' requires the ray-query "
                          "constructor to dominate every state-machine use",
                          function_name));
            }
        }
    }
    return result;
}

}// namespace lc::dxil