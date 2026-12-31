#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/ast/coro_suspend.h>
#include <luisa/xir/passes/pass_verification.h>

namespace luisa::compute::xir {

class BasicBlock;
class Function;
class FunctionDefinition;
class Module;
class Value;

}// namespace luisa::compute::xir

namespace luisa::compute {
class Type;
}// namespace luisa::compute

namespace luisa::compute::xir {

// Complete suspend-extension ownership at one coroutine boundary. Binding
// indices in every extension resolve into binding_values. The wrapper is
// deeply copyable so a distilled CFG remains a regular analysis certificate;
// copying never aliases plugin objects or loses unknown extension payloads.
struct CoroSuspendExtensionOwner {
    luisa::vector<CoroSuspendExtensionPtr> extensions;
    luisa::vector<Value *> binding_values;

    CoroSuspendExtensionOwner() noexcept = default;
    CoroSuspendExtensionOwner(
        const CoroSuspendExtensionOwner &other) noexcept
        : binding_values{other.binding_values} {
        extensions.reserve(other.extensions.size());
        for (auto &&extension : other.extensions) {
            extensions.emplace_back(
                extension == nullptr ? nullptr : extension->clone());
        }
    }
    CoroSuspendExtensionOwner(
        CoroSuspendExtensionOwner &&) noexcept = default;
    CoroSuspendExtensionOwner &operator=(
        const CoroSuspendExtensionOwner &other) noexcept {
        if (this != &other) {
            CoroSuspendExtensionOwner copy{other};
            *this = std::move(copy);
        }
        return *this;
    }
    CoroSuspendExtensionOwner &operator=(
        CoroSuspendExtensionOwner &&) noexcept = default;

    [[nodiscard]] bool empty() const noexcept {
        return extensions.empty() && binding_values.empty();
    }
};

struct CoroCfgDistillResult {

    struct FrameValue {
        // Root SSA value or local allocation. A non-empty access chain
        // identifies a disjoint statically indexed subobject. Paths of an SSA
        // root form a complete partition and are reconstructed at continuation
        // entry; local-allocation paths may be only the live subset. Frame
        // analysis operates on this (root, path) identity; source XIR is
        // deliberately left aggregate so frame minimization does not inflate
        // the computation IR.
        Value *value{nullptr};
        luisa::vector<uint32_t> access_chain;
        luisa::string name;
        // Explicit scheduler ABI aliases. Diagnostic SSA/local names are not
        // aliases unless a suspension boundary exports them semantically.
        // One logical value may have several aliases; all resolve to its one
        // physical frame slot after coloring.
        luisa::vector<luisa::string> aliases;
        const Type *type{nullptr};
        // Physical payload slot assigned by interference coloring. Several
        // exact-typed logical values may share a slot when their
        // continuation/transition lifetimes do not overlap; Boolean values
        // additionally share a uint slot through distinct bit offsets. Their
        // names remain physical-field aliases in CoroMaterializeInfo.
        size_t slot{0u};
        // Boolean values are colored at bit granularity. A present offset
        // selects one bit in a physical uint slot; interfering values receive
        // distinct (slot, bit) identities, while disjoint lifetimes may reuse
        // the same bit. Non-Boolean values keep this empty.
        luisa::optional<uint32_t> bit_offset;
    };

    struct FrameSlot {
        luisa::string name;
        const Type *type{nullptr};
    };

    struct Scope {
        struct SelectedSuccessor {
            BasicBlock *block{nullptr};
            BasicBlock *successor{nullptr};
            [[nodiscard]] bool operator==(const SelectedSuccessor &) const noexcept = default;
        };
        struct AllowedIndexedBranch {
            BasicBlock *block{nullptr};
            luisa::vector<uint64_t> case_values;
            luisa::vector<BasicBlock *> successors;
            bool allow_default{false};
            [[nodiscard]] bool operator==(const AllowedIndexedBranch &) const noexcept = default;
        };
        struct SuspendPoint {
            BasicBlock *block{nullptr};
            uint32_t token{0u};
            luisa::string name;
            CoroSuspendExtensionOwner extension_owner;
        };
        luisa::vector<BasicBlock *> blocks;
        // Executable one-arm proofs are scope-specific, not mutations of the
        // shared input CFG. Dataflow and split must consume the same sealed
        // relation; pruning graph metadata alone would leave false token
        // stores in the cloned continuation.
        luisa::vector<SelectedSuccessor> selected_successors;
        luisa::vector<AllowedIndexedBranch> allowed_indexed_branches;
        [[nodiscard]] BasicBlock *selected_successor(const BasicBlock *block) const noexcept {
            for (auto selected : selected_successors) {
                if (selected.block == block) { return selected.successor; }
            }
            return nullptr;
        }
        [[nodiscard]] const AllowedIndexedBranch *allowed_indexed_branch(
            const BasicBlock *block) const noexcept {
            for (const auto &allowed : allowed_indexed_branches) {
                if (allowed.block == block) { return &allowed; }
            }
            return nullptr;
        }
        [[nodiscard]] bool allows_successor(const BasicBlock *block,
                                            const BasicBlock *successor) const noexcept {
            if (auto *selected = selected_successor(block)) {
                return selected == successor;
            }
            if (const auto *allowed = allowed_indexed_branch(block)) {
                for (const auto *candidate : allowed->successors) {
                    if (candidate == successor) { return true; }
                }
                return false;
            }
            return true;
        }
        luisa::vector<SuspendPoint> suspend_points;
        int scope_id{0};
        luisa::optional<uint32_t> suspend_token;
        luisa::optional<luisa::string> suspend_name;
        uint32_t trigger_token{0u};
        luisa::optional<luisa::string> trigger_name;
        luisa::vector<Value *> external_values;
        luisa::vector<Value *> touched_values;
        luisa::vector<Value *> live_in_values;
        luisa::vector<Value *> live_out_values;
        // Primary lossless frame-state relations. The legacy Value* vectors
        // above contain unique roots for source-level diagnostics; one root
        // can correspond to several access-path frame values.
        luisa::vector<size_t> external_frame_value_indices;
        luisa::vector<size_t> touched_frame_value_indices;
        luisa::vector<size_t> live_in_frame_value_indices;
        luisa::vector<size_t> live_out_frame_value_indices;
        luisa::vector<luisa::string> external_variables;
        luisa::vector<luisa::string> touched_variables;
        luisa::vector<luisa::string> live_in_variables;
        luisa::vector<luisa::string> live_out_variables;
        bool is_terminal{false};
    };

    struct Edge {
        struct SuspendStageDataflow {
            // Logical frame-value effects for one Extension in owner order.
            // live_in = use union (live_out - def). The graph projects these
            // exact sets through coloring into partial-frame slot plans.
            luisa::vector<size_t> use_frame_value_indices;
            luisa::vector<size_t> def_frame_value_indices;
            luisa::vector<size_t> live_in_frame_value_indices;
            luisa::vector<size_t> live_out_frame_value_indices;
        };

        size_t from_scope{0u};
        size_t to_scope{0u};
        uint32_t token{0u};
        BasicBlock *exit_block{nullptr};
        bool is_suspend{false};
        // Names are local to a static suspension. Map the exact SSA snapshot
        // to its logical frame value before interference coloring.
        struct Export {
            luisa::string name;
            size_t frame_value_index;
            bool operator==(const Export &) const noexcept = default;
        };
        luisa::vector<Export> exports;
        CoroSuspendExtensionOwner extension_owner;
        // For each owner binding, the logical frame-value pieces that encode
        // it after ABI decomposition. CoroGraph projects these through slot
        // coloring into CoroSlotAccess; the full Extension above remains the
        // semantic source of schema, access, lifetime, and attributes.
        luisa::vector<luisa::vector<size_t>>
            extension_binding_frame_value_indices;
        // Static local-lvalue path relative to the owning alloca. Empty for
        // rvalue bindings and whole-allocation lvalues. CoroSlotAccess removes
        // this prefix from FrameValue::access_chain when reconstructing the
        // binding's logical type; it does not allocate additional storage.
        luisa::vector<luisa::vector<uint32_t>>
            extension_binding_access_chains;
        // Complete target-token resident state before extension-only queued
        // values are added. This is larger than the target callable's
        // immediate reload set when dormant values pass through the scope.
        luisa::vector<size_t> target_live_frame_value_indices;
        luisa::vector<SuspendStageDataflow> extension_stage_dataflow;
        luisa::vector<Value *> killed_values;
        luisa::vector<Value *> touched_values;
        luisa::vector<Value *> live_values;
        luisa::vector<Value *> store_values;
        luisa::vector<size_t> killed_frame_value_indices;
        luisa::vector<size_t> touched_frame_value_indices;
        luisa::vector<size_t> live_frame_value_indices;
        luisa::vector<size_t> store_frame_value_indices;
        luisa::vector<luisa::string> killed_variables;
        luisa::vector<luisa::string> touched_variables;
        luisa::vector<luisa::string> live_variables;
        luisa::vector<luisa::string> store_variables;
    };

    // Sorted tokens whose resume blocks were proven unreachable in the
    // semantic CFG or by a valid predicate analysis. An absent transition
    // alone is not a proof that a task group can be dropped.
    luisa::vector<uint32_t> unreachable_resume_tokens;
    luisa::vector<Scope> scopes;
    luisa::vector<luisa::vector<size_t>> edges;
    luisa::vector<Edge> transition_edges;
    luisa::vector<FrameValue> frame_values;
    luisa::vector<FrameSlot> frame_slots;
    size_t structured_cfg_error_count{0u};
    size_t invalid_input_error_count{0u};
    size_t invalid_cfg_error_count{0u};
    size_t boundary_verifier_count{0u};

private:
    // A distilled result is an analysis certificate for one immutable source
    // CFG version. Split validates this seal in linear time instead of
    // rerunning the complete liveness fixed point. The seal covers the source
    // instruction graph and every semantic result field, so copying is valid
    // while mutation or reuse after CFG edits is rejected.
    FunctionDefinition *_source_definition{nullptr};
    uint64_t _validation_hash{0u};

    void _seal(FunctionDefinition *definition) noexcept;
    friend LUISA_XIR_API CoroCfgDistillResult
    coro_cfg_distill_pass_run_on_function(
        Function *f, const struct CoroCfgDistillOptions &options) noexcept;

public:
    [[nodiscard]] bool validation_certificate_matches(
        const FunctionDefinition *definition) const noexcept;

    [[nodiscard]] bool succeeded() const noexcept {
        return structured_cfg_error_count == 0u &&
               invalid_input_error_count == 0u &&
               invalid_cfg_error_count == 0u;
    }
};

// Optional host-analysis diagnostics. Counts are reset on every invocation,
// including rejected input, and do not participate in the immutable semantic
// certificate carried by CoroCfgDistillResult.
struct CoroCfgDistillStats {
    size_t reachability_state_count{0u};
    size_t selected_successor_count{0u};
    bool reachability_widened{false};
    size_t call_context_state_count{0u};
    size_t value_atom_count{0u};
    size_t scope_count{0u};
    // Sum of each scope's compact active atom domain. The corresponding
    // unprojected product size is value_atom_count * scope_count.
    size_t projected_scope_atom_count{0u};
    size_t max_projected_scope_atom_count{0u};
    size_t block_membership_count{0u};
    size_t must_block_evaluation_count{0u};
    size_t may_block_evaluation_count{0u};
};

struct CoroCfgDistillOptions {
    const XIRPassVerificationTransaction *verification_transaction{nullptr};
    CoroCfgDistillStats *stats{nullptr};
};

// These analysis entry points do not mutate the input. Their scope/liveness
// model requires verifier-valid, void, Phi-free raw CFG: call destructure_cfg
// for structured control and reg2mem for SSA Phis before distilling. Coroutine
// functions carrying a fixed SignatureConstraint cannot be split because the
// continuation ABI prepends a frame argument. Unsupported or invalid input
// returns an empty, explicitly failed result. The module overload returns the
// number of definitions successfully distilled.
[[nodiscard]] LUISA_XIR_API CoroCfgDistillResult coro_cfg_distill_pass_run_on_function(
    Function *f,
    const CoroCfgDistillOptions &options = {}) noexcept;
[[nodiscard]] LUISA_XIR_API size_t coro_cfg_distill_pass_run_on_module(Module *m) noexcept;

}// namespace luisa::compute::xir
