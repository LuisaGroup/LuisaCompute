#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/function.h>

namespace luisa::compute::xir {

class ArithmeticInst;
class BasicBlock;
class Constant;
class LoopInst;
class PassReport;
class PhiInst;
class Value;

class SCEV {
public:
    enum class Kind { UNKNOWN,
                      CONSTANT,
                      ADD_REC,
                      ADD,
                      MUL,
                      ZERO_EXTEND,
                      SIGN_EXTEND,
                      TRUNCATE,
                      UMIN,
                      UMAX,
                      SMIN,
                      SMAX,
                      UDIV };
    virtual ~SCEV() = default;
    [[nodiscard]] virtual Kind kind() const noexcept = 0;
    [[nodiscard]] virtual const Type *type() const noexcept = 0;
};

class SCEVUnknown : public SCEV {
    Value *_value;

public:
    explicit SCEVUnknown(Value *value) noexcept;
    [[nodiscard]] Kind kind() const noexcept override { return Kind::UNKNOWN; }
    [[nodiscard]] const Type *type() const noexcept override;
    [[nodiscard]] Value *value() const noexcept { return _value; }
    [[nodiscard]] Instruction *inst() const noexcept {
        return _value != nullptr && _value->isa<Instruction>() ?
                   static_cast<Instruction *>(_value) :
                   nullptr;
    }
};

class SCEVConstant : public SCEV {
    Constant *_constant;

public:
    explicit SCEVConstant(Constant *c) noexcept;
    [[nodiscard]] Kind kind() const noexcept override { return Kind::CONSTANT; }
    [[nodiscard]] const Type *type() const noexcept override;
    [[nodiscard]] Constant *constant() const noexcept { return _constant; }
};

// No-wrap flags carried by an affine SCEVAddRec. The flags are only attached
// when a loop exit guard proves that the recurrence cannot wrap in its
// induction type before the loop exits.
enum class SCEVNoWrapFlags : uint8_t {
    NONE = 0u,
    NUW = 1u,
    NSW = 2u,
    BOTH = 3u,
};

[[nodiscard]] constexpr SCEVNoWrapFlags operator|(SCEVNoWrapFlags a,
                                                  SCEVNoWrapFlags b) noexcept {
    return static_cast<SCEVNoWrapFlags>(
        static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}

[[nodiscard]] constexpr SCEVNoWrapFlags operator&(SCEVNoWrapFlags a,
                                                  SCEVNoWrapFlags b) noexcept {
    return static_cast<SCEVNoWrapFlags>(
        static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

class SCEVAddRec : public SCEV {
    const SCEV *_start;
    const SCEV *_stride;
    BasicBlock *_header;
    LoopInst *_loop;
    SCEVNoWrapFlags _flags;

public:
    SCEVAddRec(const SCEV *start, const SCEV *stride, LoopInst *loop) noexcept;
    SCEVAddRec(const SCEV *start, const SCEV *stride, BasicBlock *header,
               LoopInst *loop = nullptr,
               SCEVNoWrapFlags flags = SCEVNoWrapFlags::NONE) noexcept;
    [[nodiscard]] Kind kind() const noexcept override { return Kind::ADD_REC; }
    [[nodiscard]] const Type *type() const noexcept override;
    [[nodiscard]] const SCEV *start() const noexcept { return _start; }
    [[nodiscard]] const SCEV *stride() const noexcept { return _stride; }
    [[nodiscard]] LoopInst *loop() const noexcept { return _loop; }
    [[nodiscard]] BasicBlock *loop_header() const noexcept { return _header; }
    [[nodiscard]] SCEVNoWrapFlags no_wrap_flags() const noexcept { return _flags; }
    [[nodiscard]] bool has_nuw() const noexcept {
        return (static_cast<uint8_t>(_flags) &
                static_cast<uint8_t>(SCEVNoWrapFlags::NUW)) != 0u;
    }
    [[nodiscard]] bool has_nsw() const noexcept {
        return (static_cast<uint8_t>(_flags) &
                static_cast<uint8_t>(SCEVNoWrapFlags::NSW)) != 0u;
    }
    void set_no_wrap_flags(SCEVNoWrapFlags flags) noexcept { _flags = flags; }
};

class SCEVAddExpr : public SCEV {
    luisa::vector<const SCEV *> _operands;

public:
    explicit SCEVAddExpr(luisa::vector<const SCEV *> ops) noexcept;
    [[nodiscard]] Kind kind() const noexcept override { return Kind::ADD; }
    [[nodiscard]] const Type *type() const noexcept override;
    [[nodiscard]] luisa::span<const SCEV *const> operands() const noexcept { return _operands; }
};

class SCEVMulExpr : public SCEV {
    luisa::vector<const SCEV *> _operands;

public:
    explicit SCEVMulExpr(luisa::vector<const SCEV *> ops) noexcept;
    [[nodiscard]] Kind kind() const noexcept override { return Kind::MUL; }
    [[nodiscard]] const Type *type() const noexcept override;
    [[nodiscard]] luisa::span<const SCEV *const> operands() const noexcept { return _operands; }
};

// Base class for integral SCEV cast expressions. `kind()` is one of
// ZERO_EXTEND, SIGN_EXTEND, or TRUNCATE.
class SCEVCastExpr : public SCEV {
    const SCEV *_operand;
    const Type *_type;
    Kind _kind;

public:
    SCEVCastExpr(const SCEV *operand, const Type *type, Kind kind) noexcept;
    [[nodiscard]] Kind kind() const noexcept override { return _kind; }
    [[nodiscard]] const Type *type() const noexcept override { return _type; }
    [[nodiscard]] const SCEV *operand() const noexcept { return _operand; }
    [[nodiscard]] const SCEV *get_operand() const noexcept { return _operand; }
};

class SCEVZeroExtend : public SCEVCastExpr {
public:
    SCEVZeroExtend(const SCEV *operand, const Type *type) noexcept
        : SCEVCastExpr{operand, type, Kind::ZERO_EXTEND} {}
};

class SCEVSignExtend : public SCEVCastExpr {
public:
    SCEVSignExtend(const SCEV *operand, const Type *type) noexcept
        : SCEVCastExpr{operand, type, Kind::SIGN_EXTEND} {}
};

class SCEVTruncate : public SCEVCastExpr {
public:
    SCEVTruncate(const SCEV *operand, const Type *type) noexcept
        : SCEVCastExpr{operand, type, Kind::TRUNCATE} {}
};

// Base class for commutative min/max selections. `kind()` is one of UMIN,
// UMAX, SMIN, or SMAX.
class SCEVMinMaxExpr : public SCEV {
    Kind _kind;
    luisa::vector<const SCEV *> _operands;

public:
    SCEVMinMaxExpr(Kind kind, luisa::vector<const SCEV *> operands) noexcept;
    [[nodiscard]] Kind kind() const noexcept override { return _kind; }
    [[nodiscard]] const Type *type() const noexcept override;
    [[nodiscard]] luisa::span<const SCEV *const> operands() const noexcept { return _operands; }
};

class SCEVUMin : public SCEVMinMaxExpr {
public:
    explicit SCEVUMin(luisa::vector<const SCEV *> operands) noexcept
        : SCEVMinMaxExpr{Kind::UMIN, std::move(operands)} {}
};

class SCEVUMax : public SCEVMinMaxExpr {
public:
    explicit SCEVUMax(luisa::vector<const SCEV *> operands) noexcept
        : SCEVMinMaxExpr{Kind::UMAX, std::move(operands)} {}
};

class SCEVSMin : public SCEVMinMaxExpr {
public:
    explicit SCEVSMin(luisa::vector<const SCEV *> operands) noexcept
        : SCEVMinMaxExpr{Kind::SMIN, std::move(operands)} {}
};

class SCEVSMax : public SCEVMinMaxExpr {
public:
    explicit SCEVSMax(luisa::vector<const SCEV *> operands) noexcept
        : SCEVMinMaxExpr{Kind::SMAX, std::move(operands)} {}
};

class SCEVUDivExpr : public SCEV {
    const SCEV *_lhs;
    const SCEV *_rhs;

public:
    SCEVUDivExpr(const SCEV *lhs, const SCEV *rhs) noexcept;
    [[nodiscard]] Kind kind() const noexcept override { return Kind::UDIV; }
    [[nodiscard]] const Type *type() const noexcept override;
    [[nodiscard]] const SCEV *lhs() const noexcept { return _lhs; }
    [[nodiscard]] const SCEV *rhs() const noexcept { return _rhs; }
    [[nodiscard]] const SCEV *getLHS() const noexcept { return _lhs; }
    [[nodiscard]] const SCEV *getRHS() const noexcept { return _rhs; }
};

using SCEVUDiv = SCEVUDivExpr;

struct SCEVInfo {
    size_t analyzed_loop_count{0u};
    size_t rejected_loop_count{0u};
    size_t invalid_function_count{0u};

    [[nodiscard]] bool succeeded() const noexcept {
        return rejected_loop_count == 0u && invalid_function_count == 0u;
    }
};

// Exact or symbolic loop iteration count query result.
//
// Conventions:
// - `get_backedge_taken_count(header)` returns the number of times the loop
//   latch->header backedge is taken before the loop exits. For the canonical
//   header-tested loop `for (i = 0; i < 4; ++i)` the body executes 4 times and
//   the backedge is taken 4 times; for the rotated latch-tested loop
//   `do { body; ++i; } while (i < 4)` the body executes 4 times and the
//   backedge is taken 3 times.
// - `get_trip_count(header)` returns the number of times the loop body
//   executes (4 in both examples above; 0 for `for (i = 5; i < 4; ++i)`).
// - When `is_known` is false the count could not be proven (for example a
//   signed/unsigned wrap-around or an infinite loop); `induction_phi` and
//   `exit_comparison` still identify the matched induction pattern when one
//   exists.
// - `is_constant` true implies `constant_count` holds the exact count and
//   `symbolic_count` is null; otherwise `symbolic_count` is a loop-invariant
//   SCEV expression (e.g. `N` or `SMax(0, N)`).
struct SCEVTripCount {
    bool is_known{false};
    bool is_constant{false};
    uint64_t constant_count{0u};
    const SCEV *symbolic_count{nullptr};
    PhiInst *induction_phi{nullptr};
    ArithmeticInst *exit_comparison{nullptr};
};

// Null inputs and malformed bodyless kernels fail with
// invalid_function_count. A bodyless callable is an external declaration and
// produces a successful empty analysis.
[[nodiscard]] LUISA_XIR_API SCEVInfo scev_pass_run_on_function(FunctionDefinition *def) noexcept;
[[nodiscard]] LUISA_XIR_API SCEVInfo scev_pass_run_on_module(Module *module, PassReport *report = nullptr) noexcept;
[[nodiscard]] LUISA_XIR_API const SCEV *scev_get_for_value(Instruction *inst) noexcept;

class LUISA_XIR_API SCEVAnalysis {
private:
    struct Impl;
    luisa::unique_ptr<Impl> _impl;
    [[nodiscard]] const SCEV *_get_unchecked(Instruction *inst) const noexcept;
    [[nodiscard]] const SCEV *_get_unchecked(const Value *value) const noexcept;
    friend LUISA_XIR_API SCEVInfo scev_pass_run_on_function(FunctionDefinition *def) noexcept;
    friend LUISA_XIR_API const SCEV *scev_get_for_value(Instruction *inst) noexcept;

public:
    SCEVAnalysis() noexcept;
    ~SCEVAnalysis() noexcept;
    SCEVAnalysis(SCEVAnalysis &&) noexcept;
    SCEVAnalysis &operator=(SCEVAnalysis &&) noexcept;
    SCEVAnalysis(const SCEVAnalysis &) = delete;
    SCEVAnalysis &operator=(const SCEVAnalysis &) = delete;

    void clear() noexcept;
    [[nodiscard]] SCEVInfo analyze(FunctionDefinition *def) noexcept;
    [[nodiscard]] const SCEV *get(Instruction *inst) const noexcept;
    // Queries the SCEV of any value owned by the analyzed function, including
    // instructions, arguments, and constants.
    [[nodiscard]] const SCEV *get(const Value *value) const noexcept;
    [[nodiscard]] SCEVTripCount get_backedge_taken_count(BasicBlock *header) const noexcept;
    [[nodiscard]] SCEVTripCount get_trip_count(BasicBlock *header) const noexcept;
    [[nodiscard]] FunctionDefinition *function() const noexcept;
    [[nodiscard]] bool is_current() const noexcept;
};

namespace detail {
LUISA_XIR_API void scev_register_function(Function *function) noexcept;
LUISA_XIR_API void scev_invalidate_function(Function *function) noexcept;
}// namespace detail

}// namespace luisa::compute::xir
