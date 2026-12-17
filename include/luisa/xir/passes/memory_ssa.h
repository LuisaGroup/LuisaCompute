#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class BasicBlock;
class Instruction;
class DomTree;
class MemoryAccess;
class FunctionAttrsAnalysis;

// GPU shaders keep three independent memory-state partitions so that
// unrelated storage classes never clobber each other:
//   LOCAL  - thread-private allocas. Barriers, shared/global atomics and
//            global resource writes never clobber LOCAL.
//   SHARED - workgroup shared allocas. Clobbered by shared writes, shared
//            atomics, workgroup barriers and calls writing shared memory.
//   GLOBAL - buffers, textures, bindless heaps and device addresses.
//            Clobbered by global writes, global atomics, workgroup barriers
//            (cross-thread visibility) and calls.
// Keep the numeric values stable: the array slot is used internally.
enum class MemoryPartition : uint8_t {
    LOCAL = 0u,
    SHARED = 1u,
    GLOBAL = 2u,
};

inline constexpr size_t memory_partition_count = 3u;

enum class MemoryAccessKind : uint8_t {
    // Root state before the function executes. Not an instruction.
    LIVE_ON_ENTRY = 0u,
    // Write (or read-modify-write) to the partition.
    DEF = 1u,
    // Non-clobbering read of the partition.
    USE = 2u,
    // Cytron dominance-frontier memory phi at the start of a block.
    PHI = 3u,
};

struct MemoryPhiIncoming {
    BasicBlock *block{nullptr};
    MemoryAccess *access{nullptr};
};

// A single node in a partition's memory SSA graph. Live-on-entry accesses,
// per-instruction defs/uses and block entry phis all share this type.
class LUISA_XIR_API MemoryAccess {

private:
    MemoryAccessKind _kind;
    MemoryPartition _partition;
    BasicBlock *_block{nullptr};
    Instruction *_instruction{nullptr};
    MemoryAccess *_defining_access{nullptr};
    uint32_t _id{0u};
    bool _clobber_all{false};
    luisa::vector<MemoryPhiIncoming> _incoming;

public:
    MemoryAccess(MemoryAccessKind kind, MemoryPartition partition,
                 BasicBlock *block, Instruction *instruction,
                 uint32_t id, bool clobber_all) noexcept;

    [[nodiscard]] MemoryAccessKind kind() const noexcept { return _kind; }
    [[nodiscard]] MemoryPartition partition() const noexcept { return _partition; }
    [[nodiscard]] BasicBlock *block() const noexcept { return _block; }
    [[nodiscard]] Instruction *instruction() const noexcept { return _instruction; }
    [[nodiscard]] uint32_t id() const noexcept { return _id; }
    // True for a def that cannot be skipped by an alias query (barrier,
    // volatile access, call, unknown side effect).
    [[nodiscard]] bool is_clobber_all() const noexcept { return _clobber_all; }

    // Previous memory state in program order (USE/DEF only; null for
    // LIVE_ON_ENTRY and PHI).
    [[nodiscard]] MemoryAccess *defining_access() const noexcept { return _defining_access; }
    void set_defining_access(MemoryAccess *access) noexcept { _defining_access = access; }

    // PHI support.
    [[nodiscard]] size_t incoming_count() const noexcept { return _incoming.size(); }
    [[nodiscard]] MemoryPhiIncoming incoming(size_t index) const noexcept { return _incoming[index]; }
    [[nodiscard]] MemoryAccess *incoming_for(const BasicBlock *block) const noexcept;
    void add_incoming(BasicBlock *block, MemoryAccess *access) noexcept;
    void set_incoming_access(const BasicBlock *block, MemoryAccess *access) noexcept;
};

// Scoped three-partition MemorySSA over a plain CFG. The analysis is built on
// demand from a FunctionDefinition and a DomTree; it fails closed (is_valid()
// returns false and every query returns null) for structured control flow,
// null/declaration-only functions, or an inconsistent dominator tree.
//
// Like the rest of XIR's analyses, the result is valid until the IR is
// mutated. Passes that insert, remove or move memory operations must rebuild
// it before further queries.
class LUISA_XIR_API MemorySSA : public concepts::Noncopyable {

private:
    struct InstAccessEntry {
        MemoryAccess *access[memory_partition_count]{nullptr, nullptr, nullptr};
    };
    struct BlockEntry {
        MemoryAccess *phi[memory_partition_count]{nullptr, nullptr, nullptr};
        luisa::vector<MemoryAccess *> accesses;
    };

    FunctionDefinition *_function{nullptr};
    bool _valid{false};
    uint32_t _next_id{0u};
    luisa::vector<luisa::unique_ptr<MemoryAccess>> _storage;
    MemoryAccess *_live_on_entry[memory_partition_count]{nullptr, nullptr, nullptr};
    luisa::unordered_map<const BasicBlock *, BlockEntry> _blocks;
    luisa::unordered_map<const Instruction *, InstAccessEntry> _inst_accesses;
    // Resolved clobbering access per queried USE/DEF access. Successful and
    // conservative budget-exhausted (null) outcomes are both cached.
    mutable luisa::unordered_map<const MemoryAccess *, MemoryAccess *> _clobber_cache;
    // Owned per-call memory summaries extracted from FunctionAttrsAnalysis.
    struct Impl;
    luisa::unique_ptr<Impl> _impl;

private:
    struct ClobberWalkMemo {
        luisa::unordered_map<const MemoryAccess *, const MemoryAccess *> memo;
        uint32_t cycle_hits{0u};
    };
    [[nodiscard]] MemoryAccess *_create_access(MemoryAccessKind kind,
                                               MemoryPartition partition,
                                               BasicBlock *block,
                                               Instruction *instruction,
                                               bool clobber_all) noexcept;
    [[nodiscard]] MemoryAccess *_resolve_clobber(const MemoryAccess *state,
                                                 const Instruction *query_instruction,
                                                 uint32_t &remaining_steps,
                                                 luisa::vector<const MemoryAccess *> &active_phis,
                                                 ClobberWalkMemo &memo) const noexcept;

public:
    MemorySSA() noexcept;
    ~MemorySSA() noexcept;

    // Builds (or rebuilds) the analysis. Equivalent to
    // `MemorySSA mssa; mssa.build(def, dom_tree);`.
    // When `function_attrs` is null and the function is attached to a module
    // and contains calls, a local FunctionAttrsAnalysis is computed and its
    // per-call summaries are copied into this MemorySSA instance, so callers
    // never need to keep the analysis alive.
    void build(FunctionDefinition *def, const DomTree &dom_tree,
               const FunctionAttrsAnalysis *function_attrs = nullptr) noexcept;

    [[nodiscard]] bool is_valid() const noexcept { return _valid; }
    [[nodiscard]] FunctionDefinition *function() const noexcept { return _function; }

    [[nodiscard]] MemoryAccess *get_live_on_entry(MemoryPartition partition) const noexcept;
    [[nodiscard]] MemoryAccess *get_access(const Instruction *instruction,
                                           MemoryPartition partition) const noexcept;
    // Returns the access for the instruction's primary partition. When an
    // instruction has accesses in several partitions (barriers, calls,
    // unknown-scope reference stores), GLOBAL is preferred, then LOCAL.
    [[nodiscard]] MemoryAccess *get_access(const Instruction *instruction) const noexcept;
    [[nodiscard]] MemoryAccess *get_block_phi(const BasicBlock *block,
                                              MemoryPartition partition) const noexcept;

    [[nodiscard]] bool is_clobber_all(const MemoryAccess *access) const noexcept;

    // Resolves the nearest preceding access that clobbers `access`'s
    // instruction along its defining memory state. Returns:
    //   - the LIVE_ON_ENTRY access when no clobber precedes it,
    //   - a MemoryDef (possibly clobber-all) when the nearest clobber is
    //     unambiguous,
    //   - a MemoryPhi when incoming paths resolve to different clobbers,
    //   - nullptr when the access is invalid or the walk exceeds max_steps.
    // PHI and LIVE_ON_ENTRY inputs return themselves.
    [[nodiscard]] MemoryAccess *get_clobbering_access(const MemoryAccess *access,
                                                      uint32_t max_steps = 64u) const noexcept;

    // Resolves the clobbering access starting from an arbitrary memory state
    // (for example a MemoryPhi incoming value) for the location read/written
    // by `query_instruction`. `query_instruction` must belong to this
    // MemorySSA's function. Returns nullptr on budget exhaustion.
    [[nodiscard]] MemoryAccess *resolve_clobbering_access_from(const MemoryAccess *state,
                                                               const Instruction *query_instruction,
                                                               uint32_t max_steps = 64u) const noexcept;
};

}// namespace luisa::compute::xir
