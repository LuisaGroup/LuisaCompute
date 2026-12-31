#include "entry.h"
#include "raster.h"
#include "../../storage_buffer_metadata.h"
#include "arithmetic_support.h"
#include "buffer_layout.h"
#include "memory_access_plan.h"
#include "texture_sampling.h"
#include <luisa/core/logging.h>
#include <luisa/xir/passes/integer_alignment.h>
#include <luisa/xir/instructions/assume.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <SPIRV/GLSL.std.450.h>
#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include "../../indirect_dispatch_layout.h"

namespace lc::spirv {

namespace {

[[nodiscard]] bool spirv_is_bfloat16_scalar_or_vector(const Type *type) noexcept {
    return type != nullptr &&
           (type->is_bfloat16() ||
            (type->is_vector() && type->element()->is_bfloat16()));
}

struct FastMathFmaPlan {
    const xir::ArithmeticInst *multiply{nullptr};
    const xir::Value *addend{nullptr};

    [[nodiscard]] explicit operator bool() const noexcept {
        return multiply != nullptr;
    }
};

[[nodiscard]] FastMathFmaPlan plan_fast_math_fma(
    const xir::ArithmeticInst *add) noexcept {
    if (add == nullptr ||
        add->op() != xir::ArithmeticOp::BINARY_ADD ||
        add->type() == nullptr ||
        !add->type()->is_float_or_float_vector() ||
        spirv_is_bfloat16_scalar_or_vector(add->type())) {
        return {};
    }
    auto *type = add->type();
    for (auto multiply_operand = 0u; multiply_operand < 2u;
         ++multiply_operand) {
        auto *candidate = add->operand(multiply_operand);
        if (!candidate->isa<xir::ArithmeticInst>()) { continue; }
        auto *multiply = static_cast<const xir::ArithmeticInst *>(candidate);
        auto *addend = add->operand(1u - multiply_operand);
        if (multiply->op() == xir::ArithmeticOp::BINARY_MUL &&
            multiply->type() == type &&
            multiply->operand(0u)->type() == type &&
            multiply->operand(1u)->type() == type &&
            addend->type() == type) {
            return {.multiply = multiply, .addend = addend};
        }
    }
    return {};
}

[[nodiscard]] bool is_deferred_fast_math_fma_multiply(
      const xir::ArithmeticInst *inst) noexcept {
      if (inst == nullptr) { return false; }
      const xir::Use *only_use = nullptr;
      for (auto *use : inst->use_list()) {
          if (only_use != nullptr) { return false; }
          only_use = use;
      }
      if (only_use == nullptr || only_use->user() == nullptr ||
          !only_use->user()->isa<xir::ArithmeticInst>()) {
          return false;
      }
      auto *add = static_cast<const xir::ArithmeticInst *>(
          only_use->user());
      auto plan = plan_fast_math_fma(add);
      return plan && plan.multiply == inst;
  }

  // ---------------------------------------------------------------------------
  // Integer bitfield decode peepholes.
  //
  // The `q8_0`/`w4` weight decoders sign-extend a packed code with the exact
  // two's-complement idiom
  //     cast<int>(((word >> k) & mask) ^ half) - half   with half = 1 << (w - 1)
  // which costs five SPIR-V instructions per weight (OpShiftRightLogical,
  // OpBitwiseAnd, OpBitwiseXor, OpBitcast, OpISub) plus the final integer to
  // float conversion, and XIR normalization rewrites the subtraction into
  // `+ (-half)`. The value is exactly the `w`-bit signed field `word[k .. k+w)`
  // sign-extended to 32 bits, i.e. a single `OpBitFieldSExtract`; LLVM performs
  // the same fold for the CUDA backend (`cvt.s32.s8`).
  //
  // `bf16` decode likewise writes `(word & 0xFFFFu) << 16u` to move the high
  // half into the binary32 exponent field. Whenever the mask is exactly the low
  // bits that survive the constant left shift, `(x & mask) << k` is `x << k`.
  //
  // Both rewrites are exact identities on 32-bit two's-complement integers. Any
  // module that does not match every precondition below keeps the generic
  // emission path, so the folds cannot change a value that the patterns do not
  // cover.
  [[nodiscard]] bool is_uint32_scalar_or_vector(const Type *type) noexcept {
      return type != nullptr &&
             (type->is_uint32() ||
              (type->is_vector() && type->element()->is_uint32()));
  }

  [[nodiscard]] bool is_int32_scalar_or_vector(const Type *type) noexcept {
      return type != nullptr &&
             (type->is_int32() ||
              (type->is_vector() && type->element()->is_int32()));
  }

  [[nodiscard]] bool has_same_shape(const Type *lhs, const Type *rhs) noexcept {
      if (lhs == nullptr || rhs == nullptr) { return false; }
      return lhs->is_vector() == rhs->is_vector() &&
             (!lhs->is_vector() || lhs->dimension() == rhs->dimension());
  }

  // Decodes a 32-bit integer constant as raw bits, accepting a uniform vector
  // splat. Signed and unsigned 32-bit types are interchangeable here because
  // every consumer compares bit patterns: the decode idiom mixes a uint32 `^`
  // with a signed `- half`, and `-half` only survives as a bit pattern.
  [[nodiscard]] bool decode_uint32_constant_bits(
      const xir::Value *value, uint32_t &bits) noexcept {
      if (value == nullptr || !value->isa<xir::Constant>()) { return false; }
      auto *constant = static_cast<const xir::Constant *>(value);
      auto *type = constant->type();
      if (type == nullptr) { return false; }
      auto *element = type->is_vector() ? type->element() : type;
      if (!element->is_int32() && !element->is_uint32()) { return false; }
      auto *data = static_cast<const uint32_t *>(constant->data());
      // Decode into a local so a rejected non-uniform vector leaves the
      // caller's `bits` untouched.
      auto first = data[0u];
      if (type->is_vector()) {
          for (auto i = 1u; i < type->dimension(); ++i) {
              if (data[i] != first) { return false; }
          }
      }
      bits = first;
      return true;
  }

  // Returns the only instruction that uses `inst`, or null when the value has
  // no instruction user or more than one use. Folding a node away is only safe
  // while the consumer being rewritten is its sole reader, so a second use -
  // even from the same instruction, as in `v ^ v` - keeps the node alive. This
  // matches `is_deferred_fast_math_fma_multiply`.
  [[nodiscard]] const xir::Instruction *single_instruction_user(
      const xir::Instruction *inst) noexcept {
      const xir::Instruction *user = nullptr;
      for (auto *use : inst->use_list()) {
          auto *candidate = use->user();
          if (candidate == nullptr || !candidate->isa<xir::Instruction>()) {
              return nullptr;
          }
          auto *candidate_inst =
              static_cast<const xir::Instruction *>(candidate);
          if (user != nullptr) { return nullptr; }
          user = candidate_inst;
      }
      return user;
  }

  // Once an intermediate decode node has been materialized into _value_map,
  // its single-use producer may already have been skipped as dead. A later
  // consumer must reuse the emitted ID rather than folding through it to
  // reach operands that no longer exist in the emitted module.
  [[nodiscard]] bool spirv_already_emitted(
      const luisa::unordered_map<const xir::Value *, spv::Id> *emitted,
      const xir::Value *value) noexcept {
      return emitted != nullptr && emitted->find(value) != emitted->end();
  }

  struct MaskedShiftLeftPlan {
      const xir::Value *base{nullptr};
      const xir::Instruction *bit_and{nullptr};
      [[nodiscard]] explicit operator bool() const noexcept {
          return base != nullptr;
      }
  };

  // `(x & mask) << k` -> `x << k` for a constant `k` in `[1, 32)` whose
  // redundant-mask proof holds: `mask << k == ~0u << k`, i.e. the mask keeps
  // exactly the bits that the shift leaves inside the word. Both sides then
  // equal `x[0 .. 32-k)` and every higher bit is zero in either form.
  [[nodiscard]] MaskedShiftLeftPlan plan_masked_shift_left(
      const xir::ArithmeticInst *shift,
      const luisa::unordered_map<const xir::Value *, spv::Id> *emitted = nullptr) noexcept {
      if (shift == nullptr ||
          shift->op() != xir::ArithmeticOp::BINARY_SHIFT_LEFT ||
          shift->operand_count() != 2u ||
          !is_uint32_scalar_or_vector(shift->type())) {
          return {};
      }
      auto shift_bits = uint32_t{0u};
      if (!decode_uint32_constant_bits(shift->operand(1u), shift_bits) ||
          shift_bits == 0u || shift_bits >= 32u) {
          return {};
      }
      auto *masked = shift->operand(0u);
      if (masked == nullptr || !masked->isa<xir::ArithmeticInst>()) {
          return {};
      }
      auto *bit_and = static_cast<const xir::ArithmeticInst *>(masked);
      if (bit_and->op() != xir::ArithmeticOp::BINARY_BIT_AND ||
          bit_and->operand_count() != 2u ||
          bit_and->type() != shift->type()) {
          return {};
      }
      // Only bypass a mask that this shift removes. A shared mask can
      // lower to OpBitFieldUExtract, consuming its input shift. Other
      // users must then read the extracted field, not the elided shift.
      if (single_instruction_user(bit_and) != shift) { return {}; }
      auto expected_mask = ~0u << shift_bits;
      const xir::Value *base = nullptr;
      auto mask_seen = false;
      for (auto i = 0u; i < 2u; ++i) {
          auto mask_bits = uint32_t{0u};
          auto *candidate = bit_and->operand(i);
          if (decode_uint32_constant_bits(candidate, mask_bits)) {
              if (mask_seen || (mask_bits << shift_bits) != expected_mask) {
                  return {};
              }
              mask_seen = true;
          } else {
              base = candidate;
          }
      }
      if (!mask_seen || base == nullptr || base->isa<xir::Constant>() ||
          base->type() != shift->type() ||
          spirv_already_emitted(emitted, bit_and)) {
          return {};
      }
      return {.base = base, .bit_and = bit_and};
  }

  struct UnsignedRightShiftPlan {
      const xir::Value *base{nullptr};
      uint32_t amount{0u};
      const xir::Instruction *shift{nullptr};
      [[nodiscard]] explicit operator bool() const noexcept {
          return base != nullptr;
      }
  };

  // `x >> k` with a 32-bit unsigned, therefore logical, shift and a constant
  // count. A signed or non-32-bit shift is never part of a decode idiom.
  [[nodiscard]] UnsignedRightShiftPlan plan_unsigned_right_shift(
      const xir::Value *value) noexcept {
      if (value == nullptr || !value->isa<xir::ArithmeticInst>()) {
          return {};
      }
      auto *shift = static_cast<const xir::ArithmeticInst *>(value);
      if (shift->op() != xir::ArithmeticOp::BINARY_SHIFT_RIGHT ||
          shift->operand_count() != 2u ||
          !is_uint32_scalar_or_vector(shift->type()) ||
          shift->operand(0u) == nullptr ||
          shift->operand(0u)->type() != shift->type()) {
          return {};
      }
      auto amount = uint32_t{0u};
      if (!decode_uint32_constant_bits(shift->operand(1u), amount) ||
          amount >= 32u) {
          return {};
      }
      return {.base = shift->operand(0u), .amount = amount, .shift = shift};
  }

  struct SignedBitfieldExtractPlan {
      const xir::Value *base{nullptr};
      uint32_t offset{0u};
      uint32_t count{0u};
      const xir::Instruction *cast{nullptr};
      const xir::Instruction *bit_xor{nullptr};
      const xir::Instruction *bit_and{nullptr};
      // A duplicated `(v & mask) & mask`: the decoders mask the packed word at
      // the call site and again inside the decode helper, so the inner node is
      // just as dead as the outer one once the field is extracted.
      const xir::Instruction *nested_mask{nullptr};
      const xir::Instruction *shift{nullptr};
      [[nodiscard]] explicit operator bool() const noexcept {
          return base != nullptr;
      }
  };

  // Recognises `cast<int>(((x >> k) & mask) ^ half) - half` and its `+ (-half)`
  // normalization, for `half == 1 << (count - 1)`, `mask == (1 << count) - 1`
  // and `0 <= k` with `k + count <= 32`. The signed field is exactly
  // `OpBitFieldSExtract(bitcast(x), k, count)`.
  //
  // The unmasked `((x >> k) ^ half) - half` form is accepted only when
  // `k + count == 32`: the logical shift must already leave exactly `count`
  // bits, otherwise the XOR would not be looking at the field's sign bit.
  [[nodiscard]] SignedBitfieldExtractPlan plan_signed_bitfield_extract(
      const xir::ArithmeticInst *inst,
      const luisa::unordered_map<const xir::Value *, spv::Id> *emitted = nullptr) noexcept {
      if (inst == nullptr || inst->operand_count() != 2u ||
          !is_int32_scalar_or_vector(inst->type())) {
          return {};
      }
      // `-half` only ever appears as the bit pattern of a negated power of two,
      // so a single check covers the SUB and the normalized ADD form.
      auto count_of_half = [](uint32_t bits) noexcept {
          if (bits == 0u || (bits & (bits - 1u)) != 0u ||
              bits > 0x40000000u) {
              return 0u;
          }
          auto count = 0u;
          while ((bits >>= 1u) != 0u) { ++count; }
          return count + 1u;
      };
      const xir::Value *cast_value = nullptr;
      auto count = uint32_t{0u};
      if (inst->op() == xir::ArithmeticOp::BINARY_SUB) {
          auto half_bits = uint32_t{0u};
          if (!decode_uint32_constant_bits(inst->operand(1u), half_bits)) {
              return {};
          }
          cast_value = inst->operand(0u);
          count = count_of_half(half_bits);
      } else if (inst->op() == xir::ArithmeticOp::BINARY_ADD) {
          // `add(x, -half)` and the commuted `add(-half, x)` form: XIR
          // normalization rewrites the subtraction into an add, so the
          // compensation constant may sit on either side.
          auto constant = static_cast<const xir::Value *>(nullptr);
          auto half_bits = uint32_t{0u};
          for (auto i = 0u; i < 2u; ++i) {
              auto bits = uint32_t{0u};
              if (decode_uint32_constant_bits(inst->operand(i), bits)) {
                  if (constant != nullptr) { return {}; }
                  constant = inst->operand(i);
                  half_bits = bits;
              } else {
                  cast_value = inst->operand(i);
              }
          }
          if (constant == nullptr) { return {}; }
          count = count_of_half(0u - half_bits);
      } else {
          // Anything else carries no two's-complement compensation, so it
          // is never a signed decode idiom.
          return {};
      }
      if (count == 0u || cast_value == nullptr ||
          !cast_value->isa<xir::CastInst>()) {
          return {};
      }
      auto *cast = static_cast<const xir::CastInst *>(cast_value);
      if (spirv_already_emitted(emitted, cast) ||
          cast->op() != xir::CastOp::STATIC_CAST ||
          cast->type() != inst->type() ||
          !is_uint32_scalar_or_vector(cast->value()->type()) ||
          !has_same_shape(cast->type(), cast->value()->type())) {
          return {};
      }
      auto *xor_value = cast->value();
      if (!xor_value->isa<xir::ArithmeticInst>()) { return {}; }
      auto *bit_xor = static_cast<const xir::ArithmeticInst *>(xor_value);
      if (bit_xor->op() != xir::ArithmeticOp::BINARY_BIT_XOR ||
          bit_xor->operand_count() != 2u ||
          bit_xor->type() != xor_value->type()) {
          return {};
      }
      auto half = 1u << (count - 1u);
      const xir::Value *masked = nullptr;
      auto half_seen = false;
      for (auto i = 0u; i < 2u; ++i) {
          auto bits = uint32_t{0u};
          if (decode_uint32_constant_bits(bit_xor->operand(i), bits) &&
              bits == half) {
              if (half_seen) { return {}; }
              half_seen = true;
          } else {
              masked = bit_xor->operand(i);
          }
      }
      if (!half_seen || masked == nullptr || masked->isa<xir::Constant>() ||
          masked->type() != bit_xor->type()) {
          return {};
      }
      auto mask = (1u << count) - 1u;
      auto *bit_and = static_cast<const xir::Instruction *>(nullptr);
      auto *nested_mask = static_cast<const xir::Instruction *>(nullptr);
      auto offset = uint32_t{0u};
      auto shift = UnsignedRightShiftPlan{};
      if (masked->isa<xir::ArithmeticInst>()) {
          auto *and_candidate =
              static_cast<const xir::ArithmeticInst *>(masked);
          if (and_candidate->op() == xir::ArithmeticOp::BINARY_BIT_AND &&
              and_candidate->operand_count() == 2u &&
              and_candidate->type() == bit_xor->type()) {
              auto *inner = static_cast<const xir::Value *>(nullptr);
              auto mask_seen = false;
              for (auto i = 0u; i < 2u; ++i) {
                  auto bits = uint32_t{0u};
                  auto *candidate = and_candidate->operand(i);
                  if (decode_uint32_constant_bits(candidate, bits)) {
                      if (mask_seen || bits != mask) { return {}; }
                      mask_seen = true;
                  } else {
                      inner = candidate;
                  }
              }
              if (!mask_seen || inner == nullptr ||
                  inner->isa<xir::Constant>() ||
                  inner->type() != bit_xor->type()) {
                  return {};
              }
              bit_and = and_candidate;
              masked = inner;
              // `(v & mask) & mask` collapses to one mask: the decoders mask
              // the packed word at the call site and again inside the decode
              // helper, so peel an identical nested mask off as well.
              if (masked->isa<xir::ArithmeticInst>()) {
                  auto *nested =
                      static_cast<const xir::ArithmeticInst *>(masked);
                  if (nested->op() == xir::ArithmeticOp::BINARY_BIT_AND &&
                      nested->operand_count() == 2u &&
                      nested->type() == bit_xor->type()) {
                      auto *peeled = static_cast<const xir::Value *>(nullptr);
                      auto nested_mask_seen = false;
                      for (auto i = 0u; i < 2u; ++i) {
                          auto bits = uint32_t{0u};
                          auto *candidate = nested->operand(i);
                          if (decode_uint32_constant_bits(candidate, bits)) {
                              if (nested_mask_seen || bits != mask) { return {}; }
                              nested_mask_seen = true;
                          } else {
                              peeled = candidate;
                          }
                      }
                      if (!nested_mask_seen || peeled == nullptr ||
                          peeled->isa<xir::Constant>() ||
                          peeled->type() != bit_xor->type()) {
                          return {};
                      }
                      nested_mask = nested;
                      masked = peeled;
                  }
              }
          }
      }
      if (bit_and != nullptr) {
          if (auto planned_shift = plan_unsigned_right_shift(masked)) {
              if (planned_shift.amount + count > 32u) { return {}; }
              offset = planned_shift.amount;
              shift = planned_shift;
          } else {
              // Stop peeling at a shared mask. It can already be an unsigned
              // extract with a dynamic offset and no separate shift result.
              // A shared xor or cast also keeps its mask live.
              if (single_instruction_user(cast) != inst ||
                  single_instruction_user(bit_xor) != cast ||
                  single_instruction_user(bit_and) != bit_xor) {
                  masked = bit_and;
                  bit_and = nested_mask = nullptr;
              } else if (nested_mask != nullptr &&
                         single_instruction_user(nested_mask) != bit_and) {
                  masked = nested_mask;
                  nested_mask = nullptr;
              }
              shift = {.base = masked};
          }
      } else {
          auto planned_shift = plan_unsigned_right_shift(masked);
          if (!planned_shift || planned_shift.amount + count != 32u) {
              return {};
          }
          offset = planned_shift.amount;
          shift = planned_shift;
      }
      return {.base = shift.base,
              .offset = offset,
              .count = count,
              .cast = cast,
              .bit_xor = bit_xor,
              .bit_and = bit_and,
              .nested_mask = nested_mask,
              .shift = shift.shift};
  }

  struct SignedShiftExtractPlan {
      const xir::Value *base{nullptr};
      uint32_t count{0u};
      const xir::Instruction *shift_left{nullptr};
      [[nodiscard]] explicit operator bool() const noexcept {
          return base != nullptr;
      }
  };

  // Recognises signed `(x << s) >> s` for a constant `1 <= s < 32`. The
  // arithmetic shift right replicates the sign bit of the low `32 - s` bits,
  // which is exactly `OpBitFieldSExtract(x, 0, 32 - s)`.
  [[nodiscard]] SignedShiftExtractPlan plan_signed_shift_extract(
      const xir::ArithmeticInst *inst,
      const luisa::unordered_map<const xir::Value *, spv::Id> *emitted = nullptr) noexcept {
      if (inst == nullptr ||
          inst->op() != xir::ArithmeticOp::BINARY_SHIFT_RIGHT ||
          inst->operand_count() != 2u ||
          !is_int32_scalar_or_vector(inst->type()) ||
          inst->operand(0u) == nullptr ||
          inst->operand(0u)->type() != inst->type()) {
          return {};
      }
      auto amount = uint32_t{0u};
      if (!decode_uint32_constant_bits(inst->operand(1u), amount) ||
          amount == 0u || amount >= 32u) {
          return {};
      }
      auto *lhs = inst->operand(0u);
      if (!lhs->isa<xir::ArithmeticInst>()) { return {}; }
      auto *shift_left = static_cast<const xir::ArithmeticInst *>(lhs);
      if (spirv_already_emitted(emitted, shift_left) ||
          shift_left->op() != xir::ArithmeticOp::BINARY_SHIFT_LEFT ||
          shift_left->operand_count() != 2u ||
          shift_left->type() != inst->type() ||
          shift_left->operand(0u) == nullptr ||
          shift_left->operand(0u)->type() != inst->type()) {
          return {};
      }
      auto lhs_amount = uint32_t{0u};
      if (!decode_uint32_constant_bits(shift_left->operand(1u), lhs_amount) ||
          lhs_amount != amount) {
          return {};
      }
      return {.base = shift_left->operand(0u), .count = 32u - amount,
              .shift_left = shift_left};
  }

  // Conservative unsigned upper bound for a 32-bit integer expression, used
  // to prove that a dynamic bitfield extract offset keeps `offset + count`
  // inside the 32-bit word (SPIR-V leaves out-of-range extracts undefined).
  [[nodiscard]] bool uint32_scalar_upper_bound(
      const xir::Value *value, uint32_t &bound) noexcept {
      if (value == nullptr) { return false; }
      auto bits = uint32_t{0u};
      if (decode_uint32_constant_bits(value, bits)) {
          bound = bits;
          return true;
      }
      if (!value->isa<xir::ArithmeticInst>()) { return false; }
      auto *arith = static_cast<const xir::ArithmeticInst *>(value);
      if (arith->operand_count() != 2u ||
          arith->type() == nullptr || !arith->type()->is_uint32()) {
          return false;
      }
      auto lhs = uint32_t{0u};
      auto rhs = uint32_t{0u};
      switch (arith->op()) {
          case xir::ArithmeticOp::BINARY_BIT_AND:
              if (decode_uint32_constant_bits(arith->operand(1u), lhs)) {
                  bound = lhs;
                  return true;
              }
              if (decode_uint32_constant_bits(arith->operand(0u), lhs)) {
                  bound = lhs;
                  return true;
              }
              return false;
          case xir::ArithmeticOp::BINARY_MUL: {
              if (!uint32_scalar_upper_bound(arith->operand(0u), lhs) ||
                  !uint32_scalar_upper_bound(arith->operand(1u), rhs)) {
                  return false;
              }
              auto product = static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs);
              if (product > std::numeric_limits<uint32_t>::max()) { return false; }
              bound = static_cast<uint32_t>(product);
              return true;
          }
          case xir::ArithmeticOp::BINARY_ADD: {
              if (!uint32_scalar_upper_bound(arith->operand(0u), lhs) ||
                  !uint32_scalar_upper_bound(arith->operand(1u), rhs)) {
                  return false;
              }
              auto sum = static_cast<uint64_t>(lhs) + static_cast<uint64_t>(rhs);
              if (sum > std::numeric_limits<uint32_t>::max()) { return false; }
              bound = static_cast<uint32_t>(sum);
              return true;
          }
          case xir::ArithmeticOp::BINARY_SHIFT_LEFT: {
              if (!uint32_scalar_upper_bound(arith->operand(0u), lhs) ||
                  !decode_uint32_constant_bits(arith->operand(1u), rhs) ||
                  rhs >= 32u) {
                  return false;
              }
              auto shifted = static_cast<uint64_t>(lhs) << rhs;
              if (shifted > std::numeric_limits<uint32_t>::max()) { return false; }
              bound = static_cast<uint32_t>(shifted);
              return true;
          }
          default: return false;
      }
  }

  struct UnsignedShiftMaskExtractPlan {
      const xir::Value *base{nullptr};
      const xir::Value *offset{nullptr};
      uint32_t count{0u};
      const xir::Instruction *shift{nullptr};
      [[nodiscard]] explicit operator bool() const noexcept {
          return base != nullptr;
      }
  };

  // Recognises unsigned scalar `(x >> s) & mask` where `mask` is a contiguous
  // low-bit mask `(1 << count) - 1` and `s + count <= 32` is provable. The
  // result is exactly `OpBitFieldUExtract(x, s, count)`.
  [[nodiscard]] UnsignedShiftMaskExtractPlan plan_unsigned_shift_mask_extract(
      const xir::ArithmeticInst *inst,
      const luisa::unordered_map<const xir::Value *, spv::Id> *emitted = nullptr) noexcept {
      if (inst == nullptr ||
          inst->op() != xir::ArithmeticOp::BINARY_BIT_AND ||
          inst->operand_count() != 2u ||
          inst->type() == nullptr || !inst->type()->is_uint32()) {
          return {};
      }
      auto mask = uint32_t{0u};
      const xir::Value *shifted = nullptr;
      auto mask_seen = false;
      for (auto i = 0u; i < 2u; ++i) {
          auto bits = uint32_t{0u};
          auto *candidate = inst->operand(i);
          if (decode_uint32_constant_bits(candidate, bits)) {
              if (mask_seen || bits == 0u || (bits & (bits + 1u)) != 0u) {
                  return {};
              }
              mask_seen = true;
              mask = bits;
          } else {
              if (shifted != nullptr) { return {}; }
              shifted = candidate;
          }
      }
      if (!mask_seen || shifted == nullptr || shifted->isa<xir::Constant>() ||
          !shifted->isa<xir::ArithmeticInst>() ||
          shifted->type() != inst->type()) {
          return {};
      }
      auto *shift = static_cast<const xir::ArithmeticInst *>(shifted);
      if (spirv_already_emitted(emitted, shift) ||
          shift->op() != xir::ArithmeticOp::BINARY_SHIFT_RIGHT ||
          shift->operand_count() != 2u || shift->type() != inst->type() ||
          shift->operand(0u) == nullptr ||
          shift->operand(0u)->type() != inst->type() ||
          shift->operand(1u) == nullptr ||
          shift->operand(1u)->type() != inst->type()) {
          return {};
      }
      auto count = 0u;
      for (auto m = mask; (m & 1u) != 0u; m >>= 1u) { ++count; }
      if (count == 0u || count >= 32u) { return {}; }
      auto offset_bound = uint32_t{0u};
      if (!uint32_scalar_upper_bound(shift->operand(1u), offset_bound) ||
          static_cast<uint64_t>(offset_bound) + count > 32u) {
          return {};
      }
      return {.base = shift->operand(0u), .offset = shift->operand(1u),
              .count = count, .shift = shift};
  }

  [[nodiscard]] bool is_folded_bitfield_peephole_node(
      const xir::Instruction *inst,
      const luisa::unordered_map<const xir::Value *, spv::Id> *emitted = nullptr) noexcept;

  // True when a left/right shift node is the single source of a consumer
  // that folds into `OpBitFieldSExtract`/`OpBitFieldUExtract`; the shift has
  // no reader left and does not need to be emitted.
  [[nodiscard]] bool is_folded_shift_extract_node(
      const xir::Instruction *inst,
      const luisa::unordered_map<const xir::Value *, spv::Id> *emitted = nullptr) noexcept {
      if (inst == nullptr || !inst->isa<xir::ArithmeticInst>()) { return false; }
      auto *arith = static_cast<const xir::ArithmeticInst *>(inst);
      auto *user = single_instruction_user(inst);
      if (user == nullptr || !user->isa<xir::ArithmeticInst>()) { return false; }
      auto *consumer = static_cast<const xir::ArithmeticInst *>(user);
      // The older signed-decode and redundant-mask folds may suppress the
      // consumer as well. Their replacement can still use this shift as its
      // base (notably a dynamic shift feeding a signed field decode), so only
      // defer the shift when its direct consumer will actually be emitted.
      if (is_folded_bitfield_peephole_node(consumer, emitted)) { return false; }
      if (arith->op() == xir::ArithmeticOp::BINARY_SHIFT_LEFT) {
          auto plan = plan_signed_shift_extract(consumer, emitted);
          return plan && plan.shift_left == inst;
      }
      if (arith->op() == xir::ArithmeticOp::BINARY_SHIFT_RIGHT) {
          auto plan = plan_unsigned_shift_mask_extract(consumer, emitted);
          return plan && plan.shift == inst;
      }
      return false;
  }

  // True when `inst` is a node that a consumer fold rewrites away. Emission
  // skips such a node so the surplus instructions never reach the module; the
  // node still counts as defined because no other value reads it. The walk
  // covers at most `mask -> xor -> cast -> consumer`.
  [[nodiscard]] bool is_bitfield_peephole_candidate(
      const xir::Instruction *inst) noexcept {
      if (inst->isa<xir::CastInst>()) {
          auto *cast = static_cast<const xir::CastInst *>(inst);
          return cast->op() == xir::CastOp::STATIC_CAST &&
                 is_int32_scalar_or_vector(cast->type()) &&
                 is_uint32_scalar_or_vector(cast->value()->type());
      }
      if (inst->isa<xir::ArithmeticInst>()) {
          auto *arith = static_cast<const xir::ArithmeticInst *>(inst);
          if (!is_uint32_scalar_or_vector(arith->type())) { return false; }
          return arith->op() == xir::ArithmeticOp::BINARY_BIT_AND ||
                 arith->op() == xir::ArithmeticOp::BINARY_BIT_XOR ||
                 arith->op() == xir::ArithmeticOp::BINARY_SHIFT_RIGHT;
      }
      return false;
  }

  [[nodiscard]] bool is_folded_bitfield_peephole_node(
      const xir::Instruction *inst,
      const luisa::unordered_map<const xir::Value *, spv::Id> *emitted) noexcept {
      auto *current = inst;
      for (auto depth = 0u; depth < 5u; ++depth) {
          auto *user = single_instruction_user(current);
          if (user == nullptr) { return false; }
          if (user->isa<xir::CastInst>()) {
              current = user;
              continue;
          }
          if (!user->isa<xir::ArithmeticInst>()) { return false; }
          auto *consumer = static_cast<const xir::ArithmeticInst *>(user);
          // Follow single-use masks and XORs to the signed decode. Only the
          // matched plan below decides which nodes disappear and which base
          // (in particular a dynamic shift) must still be emitted.
          if (consumer->op() == xir::ArithmeticOp::BINARY_BIT_AND ||
              consumer->op() == xir::ArithmeticOp::BINARY_BIT_XOR) {
              current = user;
              continue;
          }
          if (consumer->op() == xir::ArithmeticOp::BINARY_SHIFT_LEFT) {
              // `(x & mask) << k` only eliminates the `bit_and` itself; its
              // replacement still reads the mask's base, so any node upstream
              // of that `bit_and` remains live.
              auto plan = plan_masked_shift_left(consumer, emitted);
              return plan && plan.bit_and == inst;
          }
          if (consumer->op() == xir::ArithmeticOp::BINARY_SUB ||
              consumer->op() == xir::ArithmeticOp::BINARY_ADD) {
              auto plan = plan_signed_bitfield_extract(consumer, emitted);
              if (!plan || plan.cast != current) { return false; }
              // The signed decode replaces the exact single-use chain
              // `shift -> mask -> nested_mask -> xor -> cast` with
              // `OpBitFieldSExtract(base, ...)`. Only nodes on that chain are
              // dead; `plan.base` itself stays live.
              for (auto *node = current; node != nullptr;) {
                  if (node == inst) { return true; }
                  if (node == plan.cast) {
                      node = plan.bit_xor;
                  } else if (node == plan.bit_xor) {
                      node = plan.bit_and != nullptr ? plan.bit_and : plan.shift;
                  } else if (node == plan.bit_and) {
                      node = plan.nested_mask != nullptr ? plan.nested_mask :
                                                           plan.shift;
                  } else if (node == plan.nested_mask) {
                      node = plan.shift;
                  } else {
                      break;
                  }
              }
              return false;
          }
          // Any other arithmetic consumer (including an unfolded add/sub) is
          // emitted normally and still reads `current`.
          return false;
      }
      return false;
  }

// Returns the bitmask of top-level struct member indices extracted from a
// ray-query read instruction. Returns ~0u conservatively if any use is not a
// constant-index ArithmeticOp::EXTRACT (e.g. aggregate pass-through or store).
[[nodiscard]] uint32_t ray_query_read_used_fields(
    const xir::RayQueryObjectReadInst *inst) noexcept {
    if (inst == nullptr) { return ~0u; }
    uint32_t mask = 0u;
    for (auto *use : inst->use_list()) {
        auto *user = use->user();
        if (user == nullptr || !user->isa<xir::ArithmeticInst>()) {
            return ~0u;
        }
        auto *arith = static_cast<const xir::ArithmeticInst *>(user);
        if (arith->op() != xir::ArithmeticOp::EXTRACT ||
            arith->operand_count() < 2u ||
            arith->operand(0u) != inst) {
            return ~0u;
        }
        auto *idx_val = arith->operand(1u);
        if (!idx_val->isa<xir::Constant>()) {
            return ~0u;
        }
        auto *c = static_cast<const xir::Constant *>(idx_val);
        auto *idx_type = c->type();
        uint64_t idx = 0u;
        if (idx_type->is_int32()) {
            auto v = c->as<int32_t>();
            if (v < 0) { return ~0u; }
            idx = static_cast<uint64_t>(v);
        } else if (idx_type->is_uint32()) {
            idx = c->as<uint32_t>();
        } else if (idx_type->is_int64()) {
            auto v = c->as<int64_t>();
            if (v < 0) { return ~0u; }
            idx = static_cast<uint64_t>(v);
        } else if (idx_type->is_uint64()) {
            idx = c->as<uint64_t>();
        } else {
            return ~0u;
        }
        if (idx >= 32u) { return ~0u; }
        mask |= (1u << static_cast<uint32_t>(idx));
    }
    return mask;
}

// Largest scalar (in bytes) reachable from a storage type. The `Aligned` literal
// of a load/store has to cover the largest scalar the access touches; a `bool`
// occupies one 32-bit word in the word ABI. Zero means the type carries no
// scalar at all (and therefore no alignment proof).
[[nodiscard]] size_t largest_storage_scalar_size(const Type *type) noexcept {
    if (type == nullptr) { return 0u; }
    if (type->is_scalar()) {
        return type->is_bool() ? size_t{4u} : type->size();
    }
    if (type->is_vector() || type->is_matrix() || type->is_array()) {
        return largest_storage_scalar_size(type->element());
    }
    if (type->is_structure()) {
        auto largest = size_t{0u};
        for (auto *member : type->members()) {
            largest = std::max(largest, largest_storage_scalar_size(member));
        }
        return largest;
    }
    return size_t{0u};
}

}// namespace

std::vector<spv::Id>
SpirvCodegenEntry::_emit_aggregate_access_indices(
    const SpirvAggregateIndexPlan &plan) noexcept {
    LUISA_ASSERT(plan.succeeded(),
                 "Cannot emit a failed SPIR-V aggregate index plan: {}",
                 plan.diagnostic);
    std::vector<spv::Id> indices;
    indices.reserve(plan.steps.size());
    for (auto &&step : plan.steps) {
        if (step.kind ==
            SpirvAggregateIndexKind::STRUCTURE_MEMBER) {
            LUISA_ASSERT(step.is_constant &&
                             step.constant_index <=
                                 std::numeric_limits<uint32_t>::max(),
                         "SPIR-V structure member index was not canonicalizable.");
            // OpAccessChain requires a structure member to be selected by a
            // 32-bit OpConstant. Never forward the XIR constant ID here: XIR
            // deliberately admits signed/unsigned constants of other widths.
            indices.emplace_back(_builder.makeUintConstant(
                static_cast<uint32_t>(step.constant_index)));
        } else {
            // Array/vector/matrix/buffer indices are ordinary integer IDs.
            // Preserve dynamic values and legal non-32-bit constants exactly.
            indices.emplace_back(_emit_value(step.index));
        }
    }
    return indices;
}

void SpirvCodegenEntry::_emit_arithmetic_inst(const xir::ArithmeticInst *inst) noexcept {
    // SPV_KHR_bfloat16 deliberately permits transport, conversion, select,
    // dot and cooperative-matrix operations, but not general arithmetic,
    // comparisons, or GLSL.std.450 instructions. Compute all ordinary BF16
    // math in binary32 and round only the BF16 result back to its declared
    // type. Composite transport and SELECT remain native BF16 operations.
      auto native_bfloat16_transport =
          inst->op() == xir::ArithmeticOp::SELECT ||
          inst->op() == xir::ArithmeticOp::AGGREGATE ||
          inst->op() == xir::ArithmeticOp::SHUFFLE ||
          inst->op() == xir::ArithmeticOp::INSERT ||
          inst->op() == xir::ArithmeticOp::EXTRACT;
      // Native BFloat16DotProductKHR: OpDot on two bfloat16 vectors with a
      // bfloat16 scalar result is legal only when the capability is enabled.
        auto native_bfloat16_dot =
            inst->op() == xir::ArithmeticOp::DOT &&
            _target_features.shader_bfloat16 &&
            _target_features.shader_bfloat16_dot_product &&
          inst->operand_count() == 2u &&
          inst->operand(0) != nullptr && inst->operand(1) != nullptr &&
          inst->operand(0)->type() != nullptr &&
          inst->operand(1)->type() != nullptr &&
          inst->operand(0)->type()->is_vector() &&
          inst->operand(1)->type()->is_vector() &&
          inst->operand(0)->type()->element()->is_bfloat16() &&
          inst->operand(1)->type()->element()->is_bfloat16() &&
          inst->operand(0)->type()->dimension() ==
              inst->operand(1)->type()->dimension() &&
          inst->type() != nullptr && inst->type()->is_bfloat16();
      auto promote_bfloat16 = !native_bfloat16_transport &&
                              !native_bfloat16_dot &&
                              spirv_is_bfloat16_scalar_or_vector(inst->type());
      if (!native_bfloat16_transport && !native_bfloat16_dot) {
          for (auto i = 0u; i < inst->operand_count(); ++i) {
              promote_bfloat16 = promote_bfloat16 ||
                                 spirv_is_bfloat16_scalar_or_vector(
                                     inst->operand(i)->type());
          }
      }
    auto computation_type = [&](const Type *value_type) noexcept {
        if (promote_bfloat16 && spirv_is_bfloat16_scalar_or_vector(value_type)) {
            return value_type->is_vector() ?
                       Type::vector(Type::of<float>(), value_type->dimension()) :
                       Type::of<float>();
        }
        return value_type;
    };
    auto t = computation_type(inst->type());
    auto type = _convert_type(t, Usage::READ);
    auto elem = t->is_vector() || t->is_matrix() ? t->element() : t;
    if (elem->is_float8() &&
        !spirv_fp8_transport_op_supported(inst->op())) {
        LUISA_ERROR_WITH_LOCATION(
            "SPIR-V backend does not support general arithmetic on FP8 types. "
            "Please up-convert to float16 or float32, perform arithmetic, and down-convert.");
    }
    auto is_float = elem->is_float();
    auto is_signed_int = elem->is_int();
    auto is_bool = elem->is_bool();
    auto is_scalar = t->is_scalar();

    auto operand_type = [&](size_t i) noexcept {
        return computation_type(inst->operand(i)->type());
    };
      auto operand = [&](size_t i) noexcept {
          auto value = _emit_value(inst->operand(i));
          if (!promote_bfloat16) { return value; }
          if (!_target_features.shader_bfloat16 &&
              spirv_is_bfloat16_scalar_or_vector(inst->operand(i)->type())) {
              return _bfloat16_to_float32_sw(value);
          }
          return _ensure_type(value, _convert_type(operand_type(i), Usage::READ));
      };
    spv::Id id = spv::NoResult;

    auto require_uint32_bit_operation = [&]() noexcept {
        LUISA_ASSERT(
            (t->is_scalar() || t->is_vector()) && elem->is_uint32(),
            "SPIR-V bit operation '{}' requires a uint32 scalar/vector, got {}.",
            xir::to_string(inst->op()), t->description());
    };

    auto make_float_scalar_constant = [&](const Type *scalar_type, double value) noexcept -> spv::Id {
        if (scalar_type->is_float16()) { return _builder.makeFloat16Constant(static_cast<float>(value)); }
        if (scalar_type->is_float32()) { return _builder.makeFloatConstant(static_cast<float>(value)); }
        if (scalar_type->is_float64()) { return _builder.makeDoubleConstant(value); }
        LUISA_ERROR_WITH_LOCATION("Unsupported floating-point constant type {}.", scalar_type->description());
    };
    auto make_integer_constant = [&](const Type *value_type, uint64_t value) noexcept -> spv::Id {
        auto scalar_type = value_type->is_vector() ? value_type->element() : value_type;
        auto scalar_spv_type = _convert_type(scalar_type, Usage::READ);
        auto bit_width = static_cast<uint32_t>(scalar_type->size() * 8u);
        auto scalar = bit_width == 64u ?
                          _builder.makeInt64Constant(scalar_spv_type, value, false) :
                          _builder.makeIntConstant(scalar_spv_type, static_cast<uint32_t>(value), false);
        return value_type->is_vector() ?
                   _builder.smearScalar(spv::NoPrecision, scalar, _convert_type(value_type, Usage::READ)) :
                   scalar;
    };
    auto decode_constant_index = [](const xir::Constant *constant) noexcept {
        auto decoded = decode_spirv_aggregate_index_constant(constant);
        if (!decoded) {
            LUISA_ERROR_WITH_LOCATION("{}", decoded.diagnostic);
        }
        return decoded.value;
    };
    auto make_aggregate_index_plan = [&](const Type *aggregate_type,
                                         size_t first_index) noexcept {
        LUISA_ASSERT(first_index <= inst->operand_count(),
                     "SPIR-V arithmetic aggregate index offset {} exceeds "
                     "the {} operands of '{}'.",
                     first_index, inst->operand_count(),
                     xir::to_string(inst->op()));
        luisa::vector<const xir::Value *> index_values;
        index_values.reserve(inst->operand_count() - first_index);
        for (auto i = first_index; i < inst->operand_count(); ++i) {
            index_values.emplace_back(inst->operand(i));
        }
        auto plan = plan_spirv_aggregate_indices(
            aggregate_type, luisa::span{index_values});
        if (!plan) {
            LUISA_ERROR_WITH_LOCATION(
                "Invalid aggregate indices for SPIR-V arithmetic '{}': {}",
                xir::to_string(inst->op()), plan.diagnostic);
        }
        return plan;
    };

    auto make_glsl_call = [&](int builtin, spv::Id result_type, std::vector<spv::Id> ops) noexcept -> spv::Id {
        auto needs_8bit_promote = [&](spv::Id ty) noexcept -> bool {
            auto scalar = _builder.getScalarTypeId(ty);
            return _builder.getTypeClass(scalar) == spv::Op::OpTypeInt && _builder.getScalarTypeWidth(scalar) == 8;
        };
        bool promote = needs_8bit_promote(result_type);
        for (auto op : ops) promote = promote || needs_8bit_promote(_builder.getTypeId(op));
        if (promote) {
            spv::Id target_scalar;
            if (needs_8bit_promote(result_type)) {
                auto result_scalar = _builder.getScalarTypeId(result_type);
                target_scalar = _builder.isIntType(result_scalar) ? _builder.makeIntType(32) : _builder.makeUintType(32);
            } else {
                target_scalar = _builder.getScalarTypeId(result_type);
            }
            spv::Id target_type = result_type;
            if (_builder.isVectorType(result_type)) {
                target_type = _builder.makeVectorType(target_scalar, _builder.getNumTypeComponents(result_type));
            } else {
                target_type = target_scalar;
            }
            std::vector<spv::Id> wide_ops;
            for (auto op : ops) {
                wide_ops.push_back(_ensure_type(op, target_type));
            }
            spv::Id wide_result = _builder.createBuiltinCall(target_type, _glsl450, builtin, wide_ops);
            return _ensure_type(wide_result, result_type);
        }
        return _builder.createBuiltinCall(result_type, _glsl450, builtin, ops);
    };

    auto glsl = [&](int builtin, auto... args) noexcept -> spv::Id {
        return make_glsl_call(builtin, type, {args...});
    };

    auto glsl_typed = [&](int f_builtin, int s_builtin, int u_builtin, auto... args) noexcept -> spv::Id {
        int builtin = f_builtin;
        if (is_signed_int)
            builtin = s_builtin;
        else if (is_bool || elem->is_uint())
            builtin = u_builtin;
        return make_glsl_call(builtin, type, {args...});
    };

    auto unary = [&](spv::Op op) noexcept -> spv::Id {
        return _builder.createUnaryOp(op, type, operand(0));
    };
    auto binary = [&](spv::Op op) noexcept -> spv::Id {
        return _builder.createBinOp(op, type, operand(0), operand(1));
    };
    auto emit_signed_bitfield_extract = [&](const SignedBitfieldExtractPlan &plan) noexcept -> spv::Id {
          // OpBitFieldSExtract requires Base and Result Type to be the same
          // signed 32-bit type, and Offset/Count to be scalar integer
          // constants even for a vector Base. The bit-cast is a register
          // renaming no-op; it replaces the four instructions of the
          // two's-complement decode idiom (OpShiftRightLogical, OpBitwiseAnd,
          // OpBitwiseXor and the OpIAdd of -half).
          auto base = _emit_value(plan.base);
          auto signed_base = plan.base->type() == inst->type() ?
                                 base :
                                 _builder.createUnaryOp(spv::Op::OpBitcast, type, base);
          auto offset = _builder.makeIntConstant(
              _builder.makeUintType(32), plan.offset, false);
          auto count = _builder.makeIntConstant(
              _builder.makeUintType(32), plan.count, false);
          return _builder.createTriOp(
              spv::Op::OpBitFieldSExtract, type,
              signed_base, offset, count);
      };
      auto emit_unsigned_shift_mask_extract =
          [&](const UnsignedShiftMaskExtractPlan &plan) noexcept -> spv::Id {
          auto base = _emit_value(plan.base);
          auto offset = _emit_value(plan.offset);
          auto count = _builder.makeIntConstant(
              _builder.makeUintType(32), plan.count, false);
          return _builder.createTriOp(
              spv::Op::OpBitFieldUExtract, type, base, offset, count);
      };
      auto mark_no_contraction = [&](spv::Id arithmetic) noexcept {
        if (!_enable_fast_math) {
            _builder.addDecoration(
                arithmetic, spv::Decoration::NoContraction);
        }
        return arithmetic;
    };
    auto emit_dot = [&](spv::Id lhs, spv::Id rhs,
                        const Type *vector_type) noexcept -> spv::Id {
        auto scalar_type = _convert_type(vector_type->element(), Usage::READ);
        if (_enable_fast_math) {
            return _builder.createBinOp(spv::Op::OpDot, scalar_type, lhs, rhs);
        }
        // OpDot may evaluate its internal products and sum at higher precision
        // even when decorated NoContraction. Explicit operations preserve each
        // declared-width product's rounding before the ordered additions.
        auto product = [&](uint32_t i) noexcept {
            auto a = _builder.createCompositeExtract(lhs, scalar_type, i);
            auto b = _builder.createCompositeExtract(rhs, scalar_type, i);
            return mark_no_contraction(
                _builder.createBinOp(spv::Op::OpFMul, scalar_type, a, b));
        };
        auto sum = product(0u);
        for (auto i = 1u; i < vector_type->dimension(); ++i) {
            sum = mark_no_contraction(_builder.createBinOp(
                spv::Op::OpFAdd, scalar_type, sum, product(i)));
        }
        return sum;
    };
    auto operand_matching_result_type = [&](size_t i) noexcept -> spv::Id {
        auto value = operand(i);
        auto source_type = operand_type(i);
        if (t->is_vector() && source_type->is_scalar()) {
            LUISA_ASSERT(source_type == t->element(),
                         "Cannot broadcast {} to {}.",
                         source_type->description(), t->description());
            value = _builder.smearScalar(spv::NoPrecision, value, type);
        }
        return value;
    };
    auto copy_float_sign = [&](spv::Id magnitude_value,
                               spv::Id sign_value) noexcept -> spv::Id {
        LUISA_ASSERT(is_float,
                     "SPIR-V floating sign copy requires a floating-point result.");
        auto bit_width = static_cast<uint32_t>(elem->size() * 8u);
        auto uint_scalar_type =
            _builder.makeUintType(static_cast<int32_t>(bit_width));
        auto uint_type = is_scalar ?
                             uint_scalar_type :
                             _builder.makeVectorType(
                                 uint_scalar_type, t->dimension());
        auto make_bit_constant = [&](uint64_t value) noexcept {
            auto scalar = bit_width == 64u ?
                              _builder.makeInt64Constant(
                                  uint_scalar_type, value, false) :
                              _builder.makeIntConstant(
                                  uint_scalar_type,
                                  static_cast<uint32_t>(value), false);
            return is_scalar ?
                       scalar :
                       _builder.smearScalar(
                           spv::NoPrecision, scalar, uint_type);
        };
        auto sign_bit_value = uint64_t{1} << (bit_width - 1u);
        auto sign_bit = make_bit_constant(sign_bit_value);
        auto magnitude_bits = make_bit_constant(sign_bit_value - 1u);
        auto value_bits = _builder.createUnaryOp(
            spv::Op::OpBitcast, uint_type, magnitude_value);
        auto source_sign_bits = _builder.createUnaryOp(
            spv::Op::OpBitcast, uint_type, sign_value);
        auto magnitude = _builder.createBinOp(
            spv::Op::OpBitwiseAnd, uint_type,
            value_bits, magnitude_bits);
        auto sign = _builder.createBinOp(
            spv::Op::OpBitwiseAnd, uint_type,
            source_sign_bits, sign_bit);
        auto copied = _builder.createBinOp(
            spv::Op::OpBitwiseOr, uint_type, magnitude, sign);
        return _builder.createUnaryOp(
            spv::Op::OpBitcast, type, copied);
    };
    auto strict_float32_constant = [&](double value) noexcept {
        auto scalar = make_float_scalar_constant(elem, value);
        return is_scalar ?
                   scalar :
                   _builder.smearScalar(
                       spv::NoPrecision,
                       scalar,
                       type);
    };
    auto strict_float32_mul =
        [&](spv::Id lhs, spv::Id rhs) noexcept {
            return mark_no_contraction(
                _builder.createBinOp(
                    spv::Op::OpFMul,
                    type,
                    lhs,
                    rhs));
        };
    auto strict_float32_add =
        [&](spv::Id lhs, spv::Id rhs) noexcept {
            return mark_no_contraction(
                _builder.createBinOp(
                    spv::Op::OpFAdd,
                    type,
                    lhs,
                    rhs));
        };
    auto strict_float32_sub =
        [&](spv::Id lhs, spv::Id rhs) noexcept {
            return mark_no_contraction(
                _builder.createBinOp(
                    spv::Op::OpFSub,
                    type,
                    lhs,
                    rhs));
        };
    // `float32_type` is the binary32 scalar/vector type of the same shape as
    // the declared result. It equals `type` for a binary32 remainder and is the
    // exact widened representation for a binary16 remainder, which is computed
    // here and narrowed afterwards.
    auto exact_float32_fmod =
        [&](spv::Id x, spv::Id y, spv::Id float32_type) noexcept {
            LUISA_ASSERT(
                (elem->is_float32() || elem->is_float16()) &&
                    (t->is_scalar() || t->is_vector()),
                "Exact SPIR-V fmod requires float16/float32 scalar/vector operands.");

            // For a finite binary32 value, write the magnitude as
            //
            //   significand * 2^(scale - 149),
            //
            // where scale is max(biased_exponent - 1, 0). If |x| >= |y|,
            // the exact remainder is therefore
            //
            //   ((sig_x * 2^(scale_x - scale_y)) mod sig_y)
            //       * 2^(scale_y - 149).
            //
            // Compute the 32-bit integer modulus incrementally in 8-bit chunks:
            // since rem < safe_y_significand <= 2^24, shifting left by at most
            // 8 bits always stays below 2^32, avoiding OpCapability Int64.
            auto uint_scalar_type = _builder.makeUintType(32);
            auto uint_type = is_scalar ?
                                 uint_scalar_type :
                                 _builder.makeVectorType(
                                     uint_scalar_type, t->dimension());
            auto bool_scalar_type = _builder.makeBoolType();
            auto bool_type = is_scalar ?
                                 bool_scalar_type :
                                 _builder.makeVectorType(
                                     bool_scalar_type,
                                     t->dimension());
            auto make_u32 = [&](uint32_t value) noexcept {
                auto scalar = _builder.makeIntConstant(
                    uint_scalar_type, value, false);
                return is_scalar ?
                           scalar :
                           _builder.smearScalar(
                               spv::NoPrecision, scalar, uint_type);
            };
            auto select_u32 = [&](spv::Id condition,
                                  spv::Id when_true,
                                  spv::Id when_false) noexcept {
                return _builder.createTriOp(
                    spv::Op::OpSelect, uint_type,
                    condition, when_true, when_false);
            };

            auto zero = make_u32(0u);
            auto one = make_u32(1u);
            auto eight = make_u32(8u);
            auto exponent_mask = make_u32(0xffu);
            auto fraction_mask = make_u32(0x007fffffu);
            auto magnitude_mask = make_u32(0x7fffffffu);
            auto sign_mask = make_u32(0x80000000u);
            auto hidden_bit = make_u32(0x00800000u);
            auto infinity_bits = make_u32(0x7f800000u);
            auto quiet_nan_bits = make_u32(0x7fc00000u);

            auto x_bits = _builder.createUnaryOp(
                spv::Op::OpBitcast, uint_type, x);
            auto y_bits = _builder.createUnaryOp(
                spv::Op::OpBitcast, uint_type, y);
            auto x_magnitude = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, uint_type,
                x_bits, magnitude_mask);
            auto y_magnitude = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, uint_type,
                y_bits, magnitude_mask);
            auto x_exponent = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, uint_type,
                _builder.createBinOp(
                    spv::Op::OpShiftRightLogical, uint_type,
                    x_magnitude, make_u32(23u)),
                exponent_mask);
            auto y_exponent = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, uint_type,
                _builder.createBinOp(
                    spv::Op::OpShiftRightLogical, uint_type,
                    y_magnitude, make_u32(23u)),
                exponent_mask);
            auto x_is_normal = _builder.createBinOp(
                spv::Op::OpINotEqual, bool_type, x_exponent, zero);
            auto y_is_normal = _builder.createBinOp(
                spv::Op::OpINotEqual, bool_type, y_exponent, zero);
            auto x_significand = _builder.createBinOp(
                spv::Op::OpBitwiseOr, uint_type,
                _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type,
                    x_magnitude, fraction_mask),
                select_u32(x_is_normal, hidden_bit, zero));
            auto y_significand = _builder.createBinOp(
                spv::Op::OpBitwiseOr, uint_type,
                _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type,
                    y_magnitude, fraction_mask),
                select_u32(y_is_normal, hidden_bit, zero));
            auto x_scale = select_u32(
                x_is_normal,
                _builder.createBinOp(
                    spv::Op::OpISub, uint_type, x_exponent, one),
                zero);
            auto y_scale = select_u32(
                y_is_normal,
                _builder.createBinOp(
                    spv::Op::OpISub, uint_type, y_exponent, one),
                zero);
            auto scales_ordered = _builder.createBinOp(
                spv::Op::OpUGreaterThanEqual, bool_type,
                x_scale, y_scale);
            auto exponent_delta = select_u32(
                scales_ordered,
                _builder.createBinOp(
                    spv::Op::OpISub, uint_type, x_scale, y_scale),
                zero);

            auto invalid = _builder.createBinOp(
                spv::Op::OpLogicalOr, bool_type,
                _builder.createBinOp(
                    spv::Op::OpUGreaterThanEqual, bool_type,
                    x_magnitude, infinity_bits),
                _builder.createBinOp(
                    spv::Op::OpLogicalOr, bool_type,
                    _builder.createBinOp(
                        spv::Op::OpUGreaterThan, bool_type,
                        y_magnitude, infinity_bits),
                    _builder.createBinOp(
                        spv::Op::OpIEqual, bool_type,
                        y_magnitude, zero)));
            auto compute_remainder = _builder.createBinOp(
                spv::Op::OpLogicalAnd, bool_type,
                _builder.createUnaryOp(
                    spv::Op::OpLogicalNot, bool_type, invalid),
                _builder.createBinOp(
                    spv::Op::OpLogicalAnd, bool_type,
                    _builder.createBinOp(
                        spv::Op::OpULessThan, bool_type,
                        y_magnitude, infinity_bits),
                    _builder.createBinOp(
                        spv::Op::OpUGreaterThanEqual, bool_type,
                        x_magnitude, y_magnitude)));

            auto y_significand_is_zero = _builder.createBinOp(
                spv::Op::OpIEqual, bool_type, y_significand, zero);
            auto safe_y_significand = select_u32(
                y_significand_is_zero, one, y_significand);
            auto init_rem = _builder.createBinOp(
                spv::Op::OpUMod, uint_type,
                x_significand, safe_y_significand);
            auto init_delta = select_u32(
                compute_remainder, exponent_delta, zero);

            auto *preheader = _builder.getBuildPoint();
            LUISA_ASSERT(preheader != nullptr && !preheader->isTerminated(),
                         "Exact SPIR-V fmod32 loop requires an unterminated preheader.");
            auto *loop_header = _create_physical_block();
            auto *loop_body = _create_physical_block();
            auto *loop_continue = _create_physical_block();
            auto *merge = _create_physical_block();

            _builder.createBranch(false, loop_header);

            _set_current_tail(loop_header);
            auto rem_phi_inst_uptr = luisa::make_unique<spv::Instruction>(
                _builder.getUniqueId(), uint_type, spv::Op::OpPhi);
            auto *rem_phi_inst = rem_phi_inst_uptr.get();
            auto rem_phi = rem_phi_inst->getResultId();
            rem_phi_inst->reserveOperands(4u);
            rem_phi_inst->addIdOperand(init_rem);
            rem_phi_inst->addIdOperand(preheader->getId());
            loop_header->addInstruction(to_std_unique_ptr(std::move(rem_phi_inst_uptr)));

            auto delta_phi_inst_uptr = luisa::make_unique<spv::Instruction>(
                _builder.getUniqueId(), uint_type, spv::Op::OpPhi);
            auto *delta_phi_inst = delta_phi_inst_uptr.get();
            auto delta_phi = delta_phi_inst->getResultId();
            delta_phi_inst->reserveOperands(4u);
            delta_phi_inst->addIdOperand(init_delta);
            delta_phi_inst->addIdOperand(preheader->getId());
            loop_header->addInstruction(to_std_unique_ptr(std::move(delta_phi_inst_uptr)));

            auto active_vec = _builder.createBinOp(
                spv::Op::OpINotEqual, bool_type, delta_phi, zero);
            auto any_active = is_scalar ?
                                  active_vec :
                                  _builder.createUnaryOp(
                                      spv::Op::OpAny, bool_scalar_type, active_vec);
            _builder.createLoopMerge(
                merge, loop_continue, spv::LoopControlMask::MaskNone, {});
            _builder.createConditionalBranch(any_active, loop_body, merge);

            _set_current_tail(loop_body);
            auto step = select_u32(
                _builder.createBinOp(
                    spv::Op::OpUGreaterThan, bool_type, delta_phi, eight),
                eight, delta_phi);
            auto shifted = _builder.createBinOp(
                spv::Op::OpShiftLeftLogical, uint_type, rem_phi, step);
            auto reduced = _builder.createBinOp(
                spv::Op::OpUMod, uint_type, shifted, safe_y_significand);
            auto next_rem = select_u32(active_vec, reduced, rem_phi);
            auto next_delta = _builder.createBinOp(
                spv::Op::OpISub, uint_type, delta_phi, step);
            _builder.createBranch(false, loop_continue);

            _set_current_tail(loop_continue);
            _builder.createBranch(false, loop_header);
            rem_phi_inst->addIdOperand(next_rem);
            rem_phi_inst->addIdOperand(loop_continue->getId());
            delta_phi_inst->addIdOperand(next_delta);
            delta_phi_inst->addIdOperand(loop_continue->getId());

            _set_current_tail(merge);
            auto remainder_bits = rem_phi;

            // Re-encode remainder * 2^(scale_y - 149) without performing a
            // floating-point operation, so subnormal results are preserved.
            auto remainder_is_zero = _builder.createBinOp(
                spv::Op::OpIEqual, bool_type, remainder_bits, zero);
            auto remainder_msb = _builder.createBuiltinCall(
                uint_type, _glsl450, GLSLstd450FindUMsb,
                std::vector<spv::Id>{remainder_bits});
            auto safe_msb = select_u32(
                remainder_is_zero, zero, remainder_msb);
            auto exponent_sum = _builder.createBinOp(
                spv::Op::OpIAdd, uint_type,
                safe_msb, y_exponent);
            auto normal_result = _builder.createBinOp(
                spv::Op::OpLogicalAnd, bool_type,
                _builder.createUnaryOp(
                    spv::Op::OpLogicalNot, bool_type,
                    remainder_is_zero),
                _builder.createBinOp(
                    spv::Op::OpUGreaterThanEqual, bool_type,
                    exponent_sum, make_u32(24u)));
            auto normalized_significand = _builder.createBinOp(
                spv::Op::OpShiftLeftLogical, uint_type,
                remainder_bits,
                _builder.createBinOp(
                    spv::Op::OpISub, uint_type,
                    make_u32(23u), safe_msb));
            auto normal_bits = _builder.createBinOp(
                spv::Op::OpBitwiseOr, uint_type,
                _builder.createBinOp(
                    spv::Op::OpShiftLeftLogical, uint_type,
                    _builder.createBinOp(
                        spv::Op::OpISub, uint_type,
                        exponent_sum, make_u32(23u)),
                    make_u32(23u)),
                _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type,
                    normalized_significand, fraction_mask));
            auto subnormal_shift = select_u32(
                y_is_normal,
                _builder.createBinOp(
                    spv::Op::OpISub, uint_type, y_exponent, one),
                zero);
            auto clamped_subnormal_shift = select_u32(
                _builder.createBinOp(
                    spv::Op::OpUGreaterThan, bool_type,
                    subnormal_shift, make_u32(23u)),
                make_u32(23u), subnormal_shift);
            auto subnormal_bits = _builder.createBinOp(
                spv::Op::OpShiftLeftLogical, uint_type,
                remainder_bits, clamped_subnormal_shift);
            auto magnitude_result = select_u32(
                normal_result, normal_bits, subnormal_bits);
            auto signed_result = _builder.createBinOp(
                spv::Op::OpBitwiseOr, uint_type,
                magnitude_result,
                _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type,
                    x_bits, sign_mask));

            auto result_bits = select_u32(
                invalid,
                quiet_nan_bits,
                select_u32(
                    compute_remainder, signed_result, x_bits));
            return _builder.createUnaryOp(
                spv::Op::OpBitcast, float32_type, result_bits);
        };
    // Binary64 remainder. `OpFRem` is not required to be exact, and the common
    // implementation forms the rounded quotient `x / y`, which overflows or
    // annihilates every remainder bit as soon as that quotient leaves the
    // significand range. Reduce exactly instead, in chunks of at most 2^52
    // quotient bits:
    //
    //   s = clamp(exponent(|x|) - exponent(|y|) - 52, 0, 2045)
    //   t = |y| * 2^s, so q = floor(r / t) is an integer below 2^53
    //
    // `r - q * t` is a multiple of t's ulp strictly below t, so it is exactly
    // representable and the single-rounding FMA residual reproduces it
    // exactly. Every residual is therefore exact, and 41 chunks cover the
    // whole binary64 exponent range (2045 / 52 < 40.3).
    //
    // The correctly rounded quotient can round one below or one above the true
    // integer quotient, so both candidates are materialized. A negative first
    // residual means the quotient was one too large and `+ t` recovers it; a
    // first residual that is not below `t` means the quotient was one too small
    // and the `q + 1` residual, exact for that case, is used instead. Neither
    // correction rounds.
    auto exact_float64_fmod = [&](spv::Id x, spv::Id y) noexcept {
        LUISA_ASSERT(
            elem->is_float64() && (t->is_scalar() || t->is_vector()),
            "Exact SPIR-V fmod requires float64 scalar/vector operands.");
        constexpr auto chunk_bits = int64_t{52};
        // The widest binary64 exponent difference is 1023 - (-1074) = 2097, so
        // a chunk shift above 2097 - 52 can never be requested; clamping there
        // also keeps both power-of-two factors (at most 2^1023) representable.
        constexpr auto chunk_limit = int64_t{2045};
        // Each chunk removes exactly 52 from the exponent delta, so 40 chunks
        // always exhaust the largest delta; the 41st is a spare that keeps the
        // bound independent of the in-chunk bookkeeping.
        constexpr auto chunk_count = uint32_t{41};
        auto u32_scalar_type = _builder.makeUintType(32);
        auto u64_scalar_type = _builder.makeUintType(64);
        auto i64_scalar_type = _builder.makeIntType(64);
        auto u64_type = is_scalar ?
                            u64_scalar_type :
                            _builder.makeVectorType(u64_scalar_type, t->dimension());
        auto i64_type = is_scalar ?
                            i64_scalar_type :
                            _builder.makeVectorType(i64_scalar_type, t->dimension());
        auto bool_scalar_type = _builder.makeBoolType();
        auto bool_type = is_scalar ?
                             bool_scalar_type :
                             _builder.makeVectorType(
                                 bool_scalar_type, t->dimension());
        auto make_u64 = [&](uint64_t value) noexcept {
            auto scalar = _builder.makeInt64Constant(u64_scalar_type, value, false);
            return is_scalar ?
                       scalar :
                       _builder.smearScalar(spv::NoPrecision, scalar, u64_type);
        };
        auto make_i64 = [&](int64_t value) noexcept {
            auto scalar = _builder.makeInt64Constant(
                i64_scalar_type, static_cast<uint64_t>(value), false);
            return is_scalar ?
                       scalar :
                       _builder.smearScalar(spv::NoPrecision, scalar, i64_type);
        };
        auto float64_constant = [&](double value) noexcept {
            auto scalar = make_float_scalar_constant(elem, value);
            return is_scalar ?
                       scalar :
                       _builder.smearScalar(spv::NoPrecision, scalar, type);
        };
        auto bitcast_u64 = [&](spv::Id value) noexcept {
            return _builder.createUnaryOp(spv::Op::OpBitcast, u64_type, value);
        };
        auto bitcast_f64 = [&](spv::Id value) noexcept {
            return _builder.createUnaryOp(spv::Op::OpBitcast, type, value);
        };
        auto raw_exponent = [&](spv::Id value) noexcept {
            return _builder.createBinOp(
                spv::Op::OpBitwiseAnd, u64_type,
                _builder.createBinOp(
                    spv::Op::OpShiftRightLogical, u64_type,
                    bitcast_u64(value), make_u64(52u)),
                make_u64(0x7ffu));
        };
        auto magnitude = [&](spv::Id value) noexcept {
            return bitcast_f64(_builder.createBinOp(
                spv::Op::OpBitwiseAnd, u64_type,
                bitcast_u64(value), make_u64(0x7fffffffffffffffull)));
        };
        auto logical_or = [&](spv::Id lhs, spv::Id rhs) noexcept {
            return _builder.createBinOp(
                spv::Op::OpLogicalOr, bool_type, lhs, rhs);
        };
        auto select_f64 = [&](spv::Id condition, spv::Id when_true,
                              spv::Id when_false) noexcept {
            return _builder.createTriOp(
                spv::Op::OpSelect, type, condition, when_true, when_false);
        };
        auto force_no_contraction = [&](spv::Id arithmetic) noexcept {
            _builder.addDecoration(
                arithmetic, spv::Decoration::NoContraction);
            return arithmetic;
        };
        auto f64_mul = [&](spv::Id lhs, spv::Id rhs) noexcept {
            return force_no_contraction(_builder.createBinOp(
                spv::Op::OpFMul, type, lhs, rhs));
        };
        auto f64_add = [&](spv::Id lhs, spv::Id rhs) noexcept {
            return force_no_contraction(_builder.createBinOp(
                spv::Op::OpFAdd, type, lhs, rhs));
        };
        auto f64_negate = [&](spv::Id value) noexcept {
            return _builder.createUnaryOp(spv::Op::OpFNegate, type, value);
        };
        auto f64_fma = [&](spv::Id a, spv::Id b, spv::Id c) noexcept {
            return force_no_contraction(glsl(GLSLstd450Fma, a, b, c));
        };
        auto r = magnitude(x);
        auto m = magnitude(y);
        auto invalid = logical_or(
            logical_or(
                _builder.createUnaryOp(spv::Op::OpIsNan, bool_type, x),
                _builder.createUnaryOp(spv::Op::OpIsInf, bool_type, x)),
            logical_or(
                _builder.createUnaryOp(spv::Op::OpIsNan, bool_type, y),
                _builder.createBinOp(
                    spv::Op::OpFOrdEqual, bool_type, m, float64_constant(0.0))));
        auto y_is_inf = _builder.createUnaryOp(spv::Op::OpIsInf, bool_type, y);
        auto eligible = _builder.createBinOp(
            spv::Op::OpLogicalAnd, bool_type,
            _builder.createUnaryOp(spv::Op::OpLogicalNot, bool_type, invalid),
            _builder.createUnaryOp(spv::Op::OpLogicalNot, bool_type, y_is_inf));
        // The divisor exponent is loop invariant. A subnormal divisor has a
        // zero exponent field, so recover its exponent from |y| * 2^52, which
        // is normal and exact.
        auto m_raw = raw_exponent(m);
        auto m_scaled_raw = raw_exponent(f64_mul(
            m, bitcast_f64(make_u64(0x4330000000000000ull))));
        // Keep the divisor exponent in the same biased encoding as the raw
        // exponent field of the dividend, so the difference below is the plain
        // exponent delta with no bias term. For a subnormal divisor the
        // exponent of |y| * 2^52 is `exponent + 52`.
        auto m_exponent = _builder.createTriOp(
            spv::Op::OpSelect, i64_type,
            _builder.createBinOp(
                spv::Op::OpINotEqual, bool_type, m_raw, make_u64(0u)),
            _builder.createUnaryOp(spv::Op::OpBitcast, i64_type, m_raw),
            _builder.createBinOp(
                spv::Op::OpISub, i64_type,
                _builder.createUnaryOp(spv::Op::OpBitcast, i64_type, m_scaled_raw),
                make_i64(52)));
        auto one = float64_constant(1.0);
        auto zero = float64_constant(0.0);
        auto bias = make_i64(1023);
        auto zero_u32 = _builder.makeIntConstant(u32_scalar_type, 0u, false);
        auto one_u32 = _builder.makeIntConstant(u32_scalar_type, 1u, false);
        auto chunk_bound = _builder.makeIntConstant(u32_scalar_type, chunk_count, false);

        auto *preheader = _builder.getBuildPoint();
        LUISA_ASSERT(preheader != nullptr && !preheader->isTerminated(),
                     "Exact SPIR-V fmod64 loop requires an unterminated preheader.");
        auto *loop_header = _create_physical_block();
        auto *loop_body = _create_physical_block();
        auto *loop_continue = _create_physical_block();
        auto *merge = _create_physical_block();

        _builder.createBranch(false, loop_header);

        _set_current_tail(loop_header);
        auto r_phi_inst_uptr = luisa::make_unique<spv::Instruction>(
            _builder.getUniqueId(), type, spv::Op::OpPhi);
        auto *r_phi_inst = r_phi_inst_uptr.get();
        auto r_phi = r_phi_inst->getResultId();
        r_phi_inst->reserveOperands(4u);
        r_phi_inst->addIdOperand(r);
        r_phi_inst->addIdOperand(preheader->getId());
        loop_header->addInstruction(to_std_unique_ptr(std::move(r_phi_inst_uptr)));

        auto iter_phi_inst_uptr = luisa::make_unique<spv::Instruction>(
            _builder.getUniqueId(), u32_scalar_type, spv::Op::OpPhi);
        auto *iter_phi_inst = iter_phi_inst_uptr.get();
        auto iter_phi = iter_phi_inst->getResultId();
        iter_phi_inst->reserveOperands(4u);
        iter_phi_inst->addIdOperand(zero_u32);
        iter_phi_inst->addIdOperand(preheader->getId());
        loop_header->addInstruction(to_std_unique_ptr(std::move(iter_phi_inst_uptr)));

        auto lane_active = _builder.createBinOp(
            spv::Op::OpLogicalAnd, bool_type,
            eligible,
            _builder.createBinOp(
                spv::Op::OpFOrdGreaterThanEqual, bool_type, r_phi, m));
        auto any_active = is_scalar ?
                              lane_active :
                              _builder.createUnaryOp(
                                  spv::Op::OpAny, bool_scalar_type, lane_active);
        auto within_bound = _builder.createBinOp(
            spv::Op::OpULessThan, bool_scalar_type, iter_phi, chunk_bound);
        auto loop_cond = _builder.createBinOp(
            spv::Op::OpLogicalAnd, bool_scalar_type, within_bound, any_active);
        _builder.createLoopMerge(
            merge, loop_continue, spv::LoopControlMask::MaskNone, {});
        _builder.createConditionalBranch(loop_cond, loop_body, merge);

        _set_current_tail(loop_body);
        auto r_exponent = _builder.createUnaryOp(
            spv::Op::OpBitcast, i64_type, raw_exponent(r_phi));
        auto delta = _builder.createBinOp(
            spv::Op::OpISub, i64_type, r_exponent, m_exponent);
        auto shift = _builder.createTriOp(
            spv::Op::OpSelect, i64_type,
            _builder.createBinOp(
                spv::Op::OpSGreaterThan, bool_type,
                make_i64(0),
                _builder.createBinOp(
                    spv::Op::OpISub, i64_type, delta,
                    make_i64(chunk_bits))),
            make_i64(0),
            _builder.createTriOp(
                spv::Op::OpSelect, i64_type,
                _builder.createBinOp(
                    spv::Op::OpSGreaterThan, bool_type,
                    _builder.createBinOp(
                        spv::Op::OpISub, i64_type, delta,
                        make_i64(chunk_bits)),
                    make_i64(chunk_limit)),
                make_i64(chunk_limit),
                _builder.createBinOp(
                    spv::Op::OpISub, i64_type, delta,
                    make_i64(chunk_bits))));
        // |y| * 2^shift with both factors of the power of two in range.
        auto shift_hi = _builder.createBinOp(
            spv::Op::OpShiftRightLogical, i64_type, shift, make_i64(1));
        auto shift_lo = _builder.createBinOp(
            spv::Op::OpISub, i64_type, shift, shift_hi);
        auto power_of_two = [&](spv::Id amount) noexcept {
            return bitcast_f64(_builder.createBinOp(
                spv::Op::OpShiftLeftLogical, i64_type,
                _builder.createBinOp(
                    spv::Op::OpIAdd, i64_type, amount, bias),
                make_i64(chunk_bits)));
        };
        auto chunk_divisor = f64_mul(
            f64_mul(m, power_of_two(shift_hi)),
            power_of_two(shift_lo));
        auto quotient = glsl(
            GLSLstd450Floor,
            _builder.createBinOp(
                spv::Op::OpFDiv, type, r_phi, chunk_divisor));
        auto quotient_next = f64_add(quotient, one);
        auto residual = f64_fma(
            f64_negate(quotient), chunk_divisor, r_phi);
        auto residual_next = f64_fma(
            f64_negate(quotient_next), chunk_divisor, r_phi);
        auto r_step = select_f64(
            _builder.createBinOp(
                spv::Op::OpFOrdLessThan, bool_type, residual, zero),
            f64_add(residual, chunk_divisor),
            select_f64(
                _builder.createBinOp(
                    spv::Op::OpFOrdGreaterThanEqual, bool_type,
                    residual, chunk_divisor),
                residual_next,
                residual));
        auto r_next = select_f64(lane_active, r_step, r_phi);
        auto iter_next = _builder.createBinOp(
            spv::Op::OpIAdd, u32_scalar_type, iter_phi, one_u32);
        _builder.createBranch(false, loop_continue);

        _set_current_tail(loop_continue);
        _builder.createBranch(false, loop_header);
        r_phi_inst->addIdOperand(r_next);
        r_phi_inst->addIdOperand(loop_continue->getId());
        iter_phi_inst->addIdOperand(iter_next);
        iter_phi_inst->addIdOperand(loop_continue->getId());

        _set_current_tail(merge);
        auto quiet_nan = bitcast_f64(make_u64(0x7ff8000000000000ull));
        // |x| < |y| needs no reduction, and an infinite divisor always
        // returns the dividend; both avoid the 0 * inf FMA residual.
        return select_f64(
            invalid, quiet_nan,
            select_f64(y_is_inf, x, copy_float_sign(r_phi, x)));
    };
    auto strict_float32_asin = [&](spv::Id x) noexcept {
        LUISA_ASSERT(
            elem->is_float32(),
            "Strict SPIR-V asin requires float32 operands.");
        auto magnitude = glsl(GLSLstd450FAbs, x);
        auto half = strict_float32_constant(0.5);
        auto one = strict_float32_constant(1.0);
        auto two = strict_float32_constant(2.0);
        auto half_pi = strict_float32_constant(
            1.57079632679489661923);
        auto bool_type = is_scalar ?
                             _builder.makeBoolType() :
                             _builder.makeVectorType(
                                 _builder.makeBoolType(),
                                 t->dimension());
        auto use_complement =
            _builder.createBinOp(
                spv::Op::OpFOrdGreaterThan,
                bool_type,
                magnitude,
                half);
        auto complement =
            strict_float32_mul(
                half,
                strict_float32_sub(one, magnitude));
        auto reduced_complement =
            glsl(GLSLstd450Sqrt, complement);
        auto reduced =
            _builder.createTriOp(
                spv::Op::OpSelect,
                type,
                use_complement,
                reduced_complement,
                magnitude);
        auto squared =
            strict_float32_mul(reduced, reduced);

        auto polynomial =
            strict_float32_constant(4.2163199048e-2);
        polynomial = strict_float32_add(
            strict_float32_mul(polynomial, squared),
            strict_float32_constant(2.4181311049e-2));
        polynomial = strict_float32_add(
            strict_float32_mul(polynomial, squared),
            strict_float32_constant(4.5470025998e-2));
        polynomial = strict_float32_add(
            strict_float32_mul(polynomial, squared),
            strict_float32_constant(7.4953002686e-2));
        polynomial = strict_float32_add(
            strict_float32_mul(polynomial, squared),
            strict_float32_constant(1.6666752422e-1));

        auto reduced_result =
            strict_float32_add(
                reduced,
                strict_float32_mul(
                    strict_float32_mul(reduced, squared),
                    polynomial));
        auto complement_result =
            strict_float32_sub(
                half_pi,
                strict_float32_mul(two, reduced_result));
        auto result_magnitude =
            _builder.createTriOp(
                spv::Op::OpSelect,
                type,
                use_complement,
                complement_result,
                reduced_result);
        return copy_float_sign(result_magnitude, x);
    };
    LUISA_ASSERT(
        !spirv_glsl_transcendental_rejects_float64(inst->op()) ||
            !elem->is_float64(),
        "SPIR-V dialect validation failed to reject float64 operands for "
        "GLSL.std.450 transcendental operation '{}'.",
        xir::to_string(inst->op()));

    switch (inst->op()) {
        case xir::ArithmeticOp::UNARY_MINUS:
            if (is_float)
                id = unary(spv::Op::OpFNegate);
            else
                id = unary(spv::Op::OpSNegate);
            break;
        case xir::ArithmeticOp::UNARY_BIT_NOT:
            if (is_bool)
                id = unary(spv::Op::OpLogicalNot);
            else
                id = unary(spv::Op::OpNot);
            break;
        case xir::ArithmeticOp::BINARY_ADD: {
            if (is_float && _enable_fast_math && !promote_bfloat16) {
                // Peephole: detect FMul+FAdd pattern and emit fused multiply-add (FMA).
                // BINARY_ADD(BINARY_MUL(a, b), c) -> Fma(a, b, c)
                // BINARY_ADD(c, BINARY_MUL(a, b)) -> Fma(a, b, c)
                if (auto fma = plan_fast_math_fma(inst)) {
                    // The multiply's operands dominate this add. A single-use
                    // multiply is deliberately deferred by _emit_instruction;
                    // multi-use multiplies remain materialized for their other
                    // consumers while this add still receives an FMA.
                    auto a = _emit_value(fma.multiply->operand(0u));
                    auto b = _emit_value(fma.multiply->operand(1u));
                    auto c = _emit_value(fma.addend);
                    id = _builder.createBuiltinCall(type, _glsl450, GLSLstd450Fma, {a, b, c});
} else {
                      id = binary(spv::Op::OpFAdd);
                  }
              } else if (auto bitfield = plan_signed_bitfield_extract(inst, &_value_map)) {
                  id = emit_signed_bitfield_extract(bitfield);
              } else {
                  id = binary(is_float ?
                                  spv::Op::OpFAdd :
                                  spv::Op::OpIAdd);
              }
              break;
          }
          case xir::ArithmeticOp::BINARY_SUB:
              if (is_float)
                  id = binary(spv::Op::OpFSub);
              else if (auto bitfield = plan_signed_bitfield_extract(inst, &_value_map))
                  id = emit_signed_bitfield_extract(bitfield);
              else
                  id = binary(spv::Op::OpISub);
              break;
          case xir::ArithmeticOp::BINARY_MUL: {
            id = binary(is_float ?
                            spv::Op::OpFMul :
                            spv::Op::OpIMul);
            break;
        }
        case xir::ArithmeticOp::BINARY_DIV:
            if (is_float) {
                if (elem->is_float16() && (t->is_scalar() || t->is_vector())) {
                    // Some SPIR-V drivers mishandle float16 division of
                    // denormal operands (e.g. denormal/denormal returns inf
                    // instead of the correctly-rounded normal quotient).
                    // Compute the division in float32 and narrow the result;
                    // the extra float32 rounding is negligible compared with
                    // the driver defect it avoids.
                    auto f32_scalar = _builder.makeFloatType(32);
                    auto f32_type = is_scalar ? f32_scalar :
                                                _builder.makeVectorType(f32_scalar, t->dimension());
                    auto a32 = _ensure_type(operand(0), f32_type);
                    auto b32 = _ensure_type(operand(1), f32_type);
                    auto q32 = _builder.createBinOp(
                        spv::Op::OpFDiv, f32_type, a32, b32);
                    id = _ensure_type(q32, type);
                } else {
                    id = binary(spv::Op::OpFDiv);
                }
            } else if (is_signed_int) {
                id = binary(spv::Op::OpSDiv);
            } else {
                id = binary(spv::Op::OpUDiv);
            }
            break;
        case xir::ArithmeticOp::BINARY_MOD:
            // The floating remainder is always the exact C `fmod`, in fast-math
            // mode too. `OpFRem` looks like the natural native choice, but its
            // result is not the C remainder on every driver: NVIDIA lowers it to
            // a reciprocal-multiply range reduction whose quotient loses all
            // precision once |x / y| is large, so e.g. `65504 % 6.28125` came back
            // as 28.25 and `6.6e215 % 3e79` as -inf. There is no cheaper *correct*
            // instruction, and a remainder that silently returns a wrong residue
            // is worse than the software reduction (`test_hip_fmod` pins this
            // down for float16/32/64 in both modes).
            if (elem->is_float32()) {
                id = exact_float32_fmod(operand(0), operand(1), type);
            } else if (elem->is_float16()) {
                // A binary16 value is exactly representable in binary32, and
                // so is the exact remainder of two of them, so the exact
                // binary32 reduction below is exact for binary16 as well and
                // the narrowing conversion cannot round.
                auto float32_scalar_type = _builder.makeFloatType(32);
                auto float32_type = is_scalar ?
                                        float32_scalar_type :
                                        _builder.makeVectorType(
                                            float32_scalar_type, t->dimension());
                id = _ensure_type(
                    exact_float32_fmod(
                        _ensure_type(operand(0), float32_type),
                        _ensure_type(operand(1), float32_type),
                        float32_type),
                    type);
            } else if (elem->is_float64()) {
                id = exact_float64_fmod(operand(0), operand(1));
            } else if (is_float) {
                id = binary(spv::Op::OpFRem);
            } else if (is_signed_int) {
                id = binary(spv::Op::OpSRem);
            } else {
                id = binary(spv::Op::OpUMod);
            }
            break;
        case xir::ArithmeticOp::BINARY_BIT_AND:
            if (is_bool)
                id = binary(spv::Op::OpLogicalAnd);
            else if (auto bitfield = plan_unsigned_shift_mask_extract(inst, &_value_map))
                id = emit_unsigned_shift_mask_extract(bitfield);
            else
                id = binary(spv::Op::OpBitwiseAnd);
            break;
        case xir::ArithmeticOp::BINARY_BIT_OR:
            if (is_bool)
                id = binary(spv::Op::OpLogicalOr);
            else
                id = binary(spv::Op::OpBitwiseOr);
            break;
        case xir::ArithmeticOp::BINARY_BIT_XOR:
            if (is_bool)
                id = binary(spv::Op::OpLogicalNotEqual);
            else
                id = binary(spv::Op::OpBitwiseXor);
            break;
case xir::ArithmeticOp::BINARY_SHIFT_LEFT:
              if (auto masked = plan_masked_shift_left(inst, &_value_map)) {
                  // `(x & mask) << k` with a mask that keeps exactly the bits
                  // the shift keeps: the mask is redundant, so shift the source
                  // directly instead of materializing a dead OpBitwiseAnd.
                  id = _builder.createBinOp(
                      spv::Op::OpShiftLeftLogical, type,
                      _emit_value(masked.base), operand(1u));
              } else {
                  id = binary(spv::Op::OpShiftLeftLogical);
              }
              break;
        case xir::ArithmeticOp::BINARY_SHIFT_RIGHT:
            if (is_signed_int) {
                if (auto folded = plan_signed_shift_extract(inst, &_value_map)) {
                    id = emit_signed_bitfield_extract(
                        SignedBitfieldExtractPlan{
                            .base = folded.base,
                            .offset = 0u,
                            .count = folded.count});
                } else {
                    id = binary(spv::Op::OpShiftRightArithmetic);
                }
            } else {
                id = binary(spv::Op::OpShiftRightLogical);
            }
            break;
        case xir::ArithmeticOp::BINARY_ROTATE_LEFT: {
            auto a = operand(0);
            auto b = operand(1);
            auto width = t->is_scalar() ? t->size() * 8 : t->element()->size() * 8;
            auto shift_type = inst->operand(1)->type();
            auto shift_element = shift_type->is_vector() ? shift_type->element() : shift_type;
            auto shift_unsigned_scalar_type = _builder.makeUintType(
                static_cast<int32_t>(shift_element->size() * 8u));
            auto shift_unsigned_type = shift_type->is_vector() ?
                                           _builder.makeVectorType(shift_unsigned_scalar_type, shift_type->dimension()) :
                                           shift_unsigned_scalar_type;
            if (shift_element->is_int()) {
                b = _builder.createUnaryOp(spv::Op::OpBitcast, shift_unsigned_type, b);
            }
            auto width_scalar = shift_element->size() == 8u ?
                                    _builder.makeInt64Constant(shift_unsigned_scalar_type, width, false) :
                                    _builder.makeIntConstant(shift_unsigned_scalar_type, static_cast<uint32_t>(width), false);
            auto width_id = shift_type->is_vector() ?
                                _builder.smearScalar(spv::NoPrecision, width_scalar, shift_unsigned_type) :
                                width_scalar;
            auto b_mod = _builder.createBinOp(spv::Op::OpUMod, shift_unsigned_type, b, width_id);
            auto reverse_shift = _builder.createBinOp(
                spv::Op::OpUMod, shift_unsigned_type,
                _builder.createBinOp(spv::Op::OpISub, shift_unsigned_type, width_id, b_mod),
                width_id);
            auto left = _builder.createBinOp(spv::Op::OpShiftLeftLogical, type, a, b_mod);
            auto right = _builder.createBinOp(spv::Op::OpShiftRightLogical, type, a, reverse_shift);
            id = _builder.createBinOp(spv::Op::OpBitwiseOr, type, left, right);
            break;
        }
        case xir::ArithmeticOp::BINARY_ROTATE_RIGHT: {
            auto a = operand(0);
            auto b = operand(1);
            auto width = t->is_scalar() ? t->size() * 8 : t->element()->size() * 8;
            auto shift_type = inst->operand(1)->type();
            auto shift_element = shift_type->is_vector() ? shift_type->element() : shift_type;
            auto shift_unsigned_scalar_type = _builder.makeUintType(
                static_cast<int32_t>(shift_element->size() * 8u));
            auto shift_unsigned_type = shift_type->is_vector() ?
                                           _builder.makeVectorType(shift_unsigned_scalar_type, shift_type->dimension()) :
                                           shift_unsigned_scalar_type;
            if (shift_element->is_int()) {
                b = _builder.createUnaryOp(spv::Op::OpBitcast, shift_unsigned_type, b);
            }
            auto width_scalar = shift_element->size() == 8u ?
                                    _builder.makeInt64Constant(shift_unsigned_scalar_type, width, false) :
                                    _builder.makeIntConstant(shift_unsigned_scalar_type, static_cast<uint32_t>(width), false);
            auto width_id = shift_type->is_vector() ?
                                _builder.smearScalar(spv::NoPrecision, width_scalar, shift_unsigned_type) :
                                width_scalar;
            auto b_mod = _builder.createBinOp(spv::Op::OpUMod, shift_unsigned_type, b, width_id);
            auto reverse_shift = _builder.createBinOp(
                spv::Op::OpUMod, shift_unsigned_type,
                _builder.createBinOp(spv::Op::OpISub, shift_unsigned_type, width_id, b_mod),
                width_id);
            auto right = _builder.createBinOp(spv::Op::OpShiftRightLogical, type, a, b_mod);
            auto left = _builder.createBinOp(spv::Op::OpShiftLeftLogical, type, a, reverse_shift);
            id = _builder.createBinOp(spv::Op::OpBitwiseOr, type, left, right);
            break;
        }
        case xir::ArithmeticOp::BINARY_LESS: {
            auto op_elem = inst->operand(0)->type();
            op_elem = op_elem->is_vector() ? op_elem->element() : op_elem;
            if (op_elem->is_float())
                id = binary(spv::Op::OpFOrdLessThan);
            else if (op_elem->is_int())
                id = binary(spv::Op::OpSLessThan);
            else
                id = binary(spv::Op::OpULessThan);
            break;
        }
        case xir::ArithmeticOp::BINARY_GREATER: {
            auto op_elem = inst->operand(0)->type();
            op_elem = op_elem->is_vector() ? op_elem->element() : op_elem;
            if (op_elem->is_float())
                id = binary(spv::Op::OpFOrdGreaterThan);
            else if (op_elem->is_int())
                id = binary(spv::Op::OpSGreaterThan);
            else
                id = binary(spv::Op::OpUGreaterThan);
            break;
        }
        case xir::ArithmeticOp::BINARY_LESS_EQUAL: {
            auto op_elem = inst->operand(0)->type();
            op_elem = op_elem->is_vector() ? op_elem->element() : op_elem;
            if (op_elem->is_float())
                id = binary(spv::Op::OpFOrdLessThanEqual);
            else if (op_elem->is_int())
                id = binary(spv::Op::OpSLessThanEqual);
            else
                id = binary(spv::Op::OpULessThanEqual);
            break;
        }
        case xir::ArithmeticOp::BINARY_GREATER_EQUAL: {
            auto op_elem = inst->operand(0)->type();
            op_elem = op_elem->is_vector() ? op_elem->element() : op_elem;
            if (op_elem->is_float())
                id = binary(spv::Op::OpFOrdGreaterThanEqual);
            else if (op_elem->is_int())
                id = binary(spv::Op::OpSGreaterThanEqual);
            else
                id = binary(spv::Op::OpUGreaterThanEqual);
            break;
        }
        case xir::ArithmeticOp::BINARY_EQUAL: {
            auto op_elem = inst->operand(0)->type();
            op_elem = op_elem->is_vector() ? op_elem->element() : op_elem;
            if (op_elem->is_float())
                id = binary(spv::Op::OpFOrdEqual);
            else if (op_elem->is_bool())
                id = binary(spv::Op::OpLogicalEqual);
            else
                id = binary(spv::Op::OpIEqual);
            break;
        }
        case xir::ArithmeticOp::BINARY_NOT_EQUAL: {
            auto op_elem = inst->operand(0)->type();
            op_elem = op_elem->is_vector() ? op_elem->element() : op_elem;
            if (op_elem->is_float())
                id = binary(spv::Op::OpFUnordNotEqual);
            else if (op_elem->is_bool())
                id = binary(spv::Op::OpLogicalNotEqual);
            else
                id = binary(spv::Op::OpINotEqual);
            break;
        }
        case xir::ArithmeticOp::SELECT: {
            // XIR SELECT operands are (false_value, true_value, condition)
            auto cond = operand(2);
            auto cond_type = _builder.getTypeId(cond);
            auto is_bool_condition =
                _builder.isBoolType(cond_type) ||
                (_builder.isVectorType(cond_type) &&
                 _builder.isBoolType(
                     _builder.getContainedTypeId(cond_type)));
            LUISA_ASSERT(
                is_bool_condition,
                "SPIR-V arithmetic emission received a SELECT condition "
                "that did not lower to bool or bool vector.");
            id = _builder.createTriOp(spv::Op::OpSelect, type, cond, operand(1), operand(0));
            break;
        }

        // Boolean reductions
        case xir::ArithmeticOp::ALL:
            id = unary(spv::Op::OpAll);
            break;
        case xir::ArithmeticOp::ANY:
            id = unary(spv::Op::OpAny);
            break;

        // Math builtins via GLSL.std.450
        case xir::ArithmeticOp::CLAMP:
            // Luisa's floating min/max contract matches C fmin/fmax and the
            // LLVM minnum/maxnum intrinsics used by the CUDA, HIP, and
            // fallback XIR backends: a lone NaN yields the numeric operand.
            // GLSL FClamp inherits the implementation-dependent NaN behavior
            // of FMin/FMax, while NClamp has the required number-preferring
            // semantics.
            id = glsl_typed(GLSLstd450NClamp, GLSLstd450SClamp, GLSLstd450UClamp,
                            operand(0), operand(1), operand(2));
            break;
        case xir::ArithmeticOp::SATURATE:
            if (is_float) {
                auto zero = make_float_scalar_constant(elem, 0.0);
                auto one = make_float_scalar_constant(elem, 1.0);
                if (!is_scalar) {
                    zero = _builder.smearScalar(spv::NoPrecision, zero, type);
                    one = _builder.smearScalar(spv::NoPrecision, one, type);
                }
                id = glsl(GLSLstd450NClamp, operand(0), zero, one);
            } else {
                LUISA_NOT_IMPLEMENTED("SPIR-V saturate for integer types.");
            }
            break;
        case xir::ArithmeticOp::LERP:
            id = glsl(GLSLstd450FMix,
                      operand_matching_result_type(0),
                      operand_matching_result_type(1),
                      operand_matching_result_type(2));
            break;
        case xir::ArithmeticOp::STEP:
            id = glsl(GLSLstd450Step,
                      operand_matching_result_type(0),
                      operand_matching_result_type(1));
            break;
        case xir::ArithmeticOp::SMOOTHSTEP:
            id = glsl(GLSLstd450SmoothStep,
                      operand_matching_result_type(0),
                      operand_matching_result_type(1),
                      operand_matching_result_type(2));
            break;
        case xir::ArithmeticOp::ABS:
            if (is_float)
                id = glsl(GLSLstd450FAbs, operand(0));
            else if (is_signed_int)
                id = glsl(GLSLstd450SAbs, operand(0));
            else
                id = operand(0);// uint abs is identity
            break;
        case xir::ArithmeticOp::MIN:
            id = glsl_typed(GLSLstd450NMin, GLSLstd450SMin, GLSLstd450UMin,
                            operand(0), operand(1));
            break;
        case xir::ArithmeticOp::MAX:
            id = glsl_typed(GLSLstd450NMax, GLSLstd450SMax, GLSLstd450UMax,
                            operand(0), operand(1));
            break;
        case xir::ArithmeticOp::CLZ: {
            require_uint32_bit_operation();
            auto find_msb = glsl(GLSLstd450FindUMsb, operand(0));
            auto bit_width = static_cast<int32_t>(t->is_scalar() ? t->size() * 8 : t->element()->size() * 8);
            auto bit_width_id = make_integer_constant(t, static_cast<uint32_t>(bit_width));
            auto all_ones = bit_width == 64 ?
                                std::numeric_limits<uint64_t>::max() :
                                (uint64_t{1} << static_cast<uint32_t>(bit_width)) - 1u;
            auto minus_one = make_integer_constant(t, all_ones);
            auto bool_type = is_scalar ?
                                 _builder.makeBoolType() :
                                 _builder.makeVectorType(_builder.makeBoolType(), t->dimension());
            auto is_zero = _builder.createBinOp(spv::Op::OpIEqual, bool_type, find_msb, minus_one);
            auto one = make_integer_constant(t, 1u);
            auto clz_val = _builder.createBinOp(spv::Op::OpISub, type, _builder.createBinOp(spv::Op::OpISub, type, bit_width_id, one), find_msb);
            id = _builder.createTriOp(spv::Op::OpSelect, type, is_zero, bit_width_id, clz_val);
            break;
        }
        case xir::ArithmeticOp::CTZ: {
            require_uint32_bit_operation();
            auto find_lsb = glsl(GLSLstd450FindILsb, operand(0));
            auto bit_width = static_cast<int32_t>(t->is_scalar() ? t->size() * 8 : t->element()->size() * 8);
            auto bit_width_id = make_integer_constant(t, static_cast<uint32_t>(bit_width));
            auto all_ones = bit_width == 64 ?
                                std::numeric_limits<uint64_t>::max() :
                                (uint64_t{1} << static_cast<uint32_t>(bit_width)) - 1u;
            auto minus_one = make_integer_constant(t, all_ones);
            auto bool_type = is_scalar ?
                                 _builder.makeBoolType() :
                                 _builder.makeVectorType(_builder.makeBoolType(), t->dimension());
            auto is_zero = _builder.createBinOp(spv::Op::OpIEqual, bool_type, find_lsb, minus_one);
            id = _builder.createTriOp(spv::Op::OpSelect, type, is_zero, bit_width_id, find_lsb);
            break;
        }
        case xir::ArithmeticOp::POPCOUNT: {
            require_uint32_bit_operation();
            id = unary(spv::Op::OpBitCount);
            break;
        }
        case xir::ArithmeticOp::REVERSE: {
            require_uint32_bit_operation();
            id = unary(spv::Op::OpBitReverse);
            break;
        }
        case xir::ArithmeticOp::ISINF:
            id = unary(spv::Op::OpIsInf);
            break;
        case xir::ArithmeticOp::ISNAN:
            id = unary(spv::Op::OpIsNan);
            break;
        case xir::ArithmeticOp::ACOS:
            if (!_enable_fast_math && elem->is_float32()) {
                // Keep strict acos stable at both endpoints. Expressing it
                // as pi/2 - asin(x) loses every significant bit near +1;
                // range-reduce by magnitude instead, then select the
                // negative half of the domain without cancellation.
                auto x = operand(0);
                auto magnitude = glsl(GLSLstd450FAbs, x);
                auto zero = strict_float32_constant(0.0);
                auto half = strict_float32_constant(0.5);
                auto one = strict_float32_constant(1.0);
                auto two = strict_float32_constant(2.0);
                auto pi = strict_float32_constant(
                    3.14159265358979323846);
                auto bool_type = is_scalar ?
                                     _builder.makeBoolType() :
                                     _builder.makeVectorType(
                                         _builder.makeBoolType(),
                                         t->dimension());
                auto negative =
                    _builder.createBinOp(
                        spv::Op::OpFOrdLessThan,
                        bool_type,
                        x,
                        zero);
                auto reduced = glsl(
                    GLSLstd450Sqrt,
                    strict_float32_mul(
                        half,
                        strict_float32_sub(one, magnitude)));
                auto positive_result =
                    strict_float32_mul(
                        two,
                        strict_float32_asin(reduced));
                auto negative_result =
                    strict_float32_sub(pi, positive_result);
                id = _builder.createTriOp(
                    spv::Op::OpSelect,
                    type,
                    negative,
                    negative_result,
                    positive_result);
            } else {
                id = glsl(GLSLstd450Acos, operand(0));
            }
            break;
        case xir::ArithmeticOp::ACOSH:
            id = glsl(GLSLstd450Acosh, operand(0));
            break;
        case xir::ArithmeticOp::ASIN:
            id = !_enable_fast_math && elem->is_float32() ?
                     strict_float32_asin(operand(0)) :
                     glsl(GLSLstd450Asin, operand(0));
            break;
        case xir::ArithmeticOp::ASINH:
            id = glsl(GLSLstd450Asinh, operand(0));
            break;
        case xir::ArithmeticOp::ATAN:
            id = glsl(GLSLstd450Atan, operand(0));
            break;
        case xir::ArithmeticOp::ATAN2:
            id = glsl(GLSLstd450Atan2, operand(0), operand(1));
            break;
        case xir::ArithmeticOp::ATANH:
            id = glsl(GLSLstd450Atanh, operand(0));
            break;
        case xir::ArithmeticOp::COS:
            id = glsl(GLSLstd450Cos, operand(0));
            break;
        case xir::ArithmeticOp::COSH:
            id = glsl(GLSLstd450Cosh, operand(0));
            break;
        case xir::ArithmeticOp::SIN:
            id = glsl(GLSLstd450Sin, operand(0));
            break;
        case xir::ArithmeticOp::SIN_2PI:
        case xir::ArithmeticOp::COS_2PI: {
            // Cyclic trig: sin/cos of an angle measured in turns. GLSL.std.450 has
            // no 2pi form, so the portable lowering scales the turn count by 2*pi
            // and evaluates the ordinary sine/cosine on it. The scale is marked
            // NoContraction so that a strict compile cannot fuse the multiply into
            // a later add and silently change the rounding the user wrote.
            auto is_cosine = inst->op() == xir::ArithmeticOp::COS_2PI;
            auto two_pi = strict_float32_constant(6.28318530717958647692);
            auto angle = strict_float32_mul(operand(0), two_pi);
            id = glsl(is_cosine ? GLSLstd450Cos : GLSLstd450Sin, angle);
            break;
        }
        case xir::ArithmeticOp::SINCOS_2PI: {
            // The scalar (float) -> float2 form. The result type is a composite, so
            // the 2*pi scale and the GLSL.std.450 calls are built in the scalar
            // element type: GLSL.std.450 requires every operand to match the result
            // type, and using the composite `type` here produces an invalid module.
            auto float_type = _builder.makeFloatType(32u);
            auto two_pi = make_float_scalar_constant(Type::of<float>(),
                                                     6.28318530717958647692);
            auto angle = mark_no_contraction(
                _builder.createBinOp(spv::Op::OpFMul, float_type,
                                     operand(0), two_pi));
auto sine = make_glsl_call(
GLSLstd450Sin, float_type, {angle});
auto cosine = make_glsl_call(
GLSLstd450Cos, float_type, {angle});
            id = _builder.createCompositeConstruct(type, {sine, cosine});
            break;
        }
        case xir::ArithmeticOp::SINH:
            id = glsl(GLSLstd450Sinh, operand(0));
            break;
        case xir::ArithmeticOp::TAN:
            id = glsl(GLSLstd450Tan, operand(0));
            break;
        case xir::ArithmeticOp::TANH:
            id = glsl(GLSLstd450Tanh, operand(0));
            break;
        case xir::ArithmeticOp::EXP:
            id = glsl(GLSLstd450Exp, operand(0));
            break;
        case xir::ArithmeticOp::EXP2:
            id = glsl(GLSLstd450Exp2, operand(0));
            break;
        case xir::ArithmeticOp::EXP10: {
            auto log2_10 = make_float_scalar_constant(elem, 3.321928094887362);
            spv::Id scaled;
            if (!is_scalar)
                scaled = _builder.createBinOp(spv::Op::OpVectorTimesScalar, type, operand(0), log2_10);
            else
                scaled = _builder.createBinOp(spv::Op::OpFMul, type, operand(0), log2_10);
            id = glsl(GLSLstd450Exp2, scaled);
            break;
        }
        case xir::ArithmeticOp::LOG:
            id = glsl(GLSLstd450Log, operand(0));
            break;
        case xir::ArithmeticOp::LOG2:
            id = glsl(GLSLstd450Log2, operand(0));
            break;
        case xir::ArithmeticOp::LOG10: {
            auto inv_log2_10 = make_float_scalar_constant(elem, 0.3010299956639812);
            auto log2_val = glsl(GLSLstd450Log2, operand(0));
            if (!is_scalar)
                id = _builder.createBinOp(spv::Op::OpVectorTimesScalar, type, log2_val, inv_log2_10);
            else
                id = _builder.createBinOp(spv::Op::OpFMul, type, log2_val, inv_log2_10);
            break;
        }
        case xir::ArithmeticOp::POW:
            id = glsl(GLSLstd450Pow, operand(0), operand(1));
            break;
        case xir::ArithmeticOp::POW_INT: {
            auto exponent = operand(1);
            auto exponent_xir_type = inst->operand(1)->type();
            auto exponent_element = exponent_xir_type->is_vector() ? exponent_xir_type->element() : exponent_xir_type;
            auto exponent_type = _convert_type(exponent_xir_type, Usage::READ);
            auto exponent_scalar_type = _builder.getScalarTypeId(exponent_type);
            auto exponent_width = static_cast<uint32_t>(_builder.getScalarTypeWidth(exponent_scalar_type));
            auto exponent_unsigned_scalar_type = _builder.makeUintType(static_cast<int>(exponent_width));
            auto exponent_unsigned_type = exponent_xir_type->is_vector() ?
                                              _builder.makeVectorType(exponent_unsigned_scalar_type, exponent_xir_type->dimension()) :
                                              exponent_unsigned_scalar_type;
            auto bool_type = exponent_xir_type->is_vector() ?
                                 _builder.makeVectorType(_builder.makeBoolType(), exponent_xir_type->dimension()) :
                                 _builder.makeBoolType();
            auto make_exponent_constant = [&](uint64_t value) noexcept {
                auto scalar = exponent_width == 64u ?
                                  _builder.makeInt64Constant(exponent_unsigned_scalar_type, value, false) :
                                  _builder.makeIntConstant(exponent_unsigned_scalar_type, static_cast<uint32_t>(value), false);
                return exponent_xir_type->is_vector() ?
                           _builder.smearScalar(spv::NoPrecision, scalar, exponent_unsigned_type) :
                           scalar;
            };
            auto make_float_constant = [&](double value) noexcept {
                auto scalar = elem->is_float16() ?
                                  _builder.makeFloat16Constant(static_cast<float>(value)) :
                              elem->is_float64() ?
                                  _builder.makeDoubleConstant(value) :
                                  _builder.makeFloatConstant(static_cast<float>(value));
                return is_scalar ? scalar : _builder.smearScalar(spv::NoPrecision, scalar, type);
            };
            auto zero_unsigned = make_exponent_constant(0u);
            auto exponent_bits = _builder.createUnaryOp(spv::Op::OpBitcast, exponent_unsigned_type, exponent);
            spv::Id negative = spv::NoResult;
            spv::Id magnitude = exponent_bits;
            if (exponent_element->is_int()) {
                auto zero_signed_scalar = exponent_width == 64u ?
                                              _builder.makeInt64Constant(exponent_scalar_type, 0u, false) :
                                              _builder.makeIntConstant(exponent_scalar_type, 0u, false);
                auto zero_signed = exponent_xir_type->is_vector() ?
                                       _builder.smearScalar(spv::NoPrecision, zero_signed_scalar, exponent_type) :
                                       zero_signed_scalar;
                negative = _builder.createBinOp(spv::Op::OpSLessThan, bool_type, exponent, zero_signed);
                auto negated = _builder.createBinOp(spv::Op::OpISub, exponent_unsigned_type, zero_unsigned, exponent_bits);
                magnitude = _builder.createTriOp(spv::Op::OpSelect, exponent_unsigned_type, negative, negated, exponent_bits);
            }
            auto result = make_float_constant(1.0);
            auto factor = operand(0);
            if (negative != spv::NoResult) {
                // Invert the base before exponentiation: the positive power
                // can underflow even when the negative power is finite.
                auto reciprocal = _builder.createBinOp(spv::Op::OpFDiv, type, result, factor);
                factor = _builder.createTriOp(spv::Op::OpSelect, type, negative, reciprocal, factor);
            }
            for (uint32_t bit = 0u; bit < exponent_width; ++bit) {
                auto mask = make_exponent_constant(uint64_t{1} << bit);
                auto masked = _builder.createBinOp(spv::Op::OpBitwiseAnd, exponent_unsigned_type, magnitude, mask);
                auto bit_set = _builder.createBinOp(spv::Op::OpINotEqual, bool_type, masked, zero_unsigned);
                auto product = _builder.createBinOp(spv::Op::OpFMul, type, result, factor);
                result = _builder.createTriOp(spv::Op::OpSelect, type, bit_set, product, result);
                if (bit + 1u < exponent_width) {
                    factor = _builder.createBinOp(spv::Op::OpFMul, type, factor, factor);
                }
            }
            id = result;
            break;
        }
        case xir::ArithmeticOp::LDEXP: {
            // GLSL.std.450 Ldexp is a 16/32-bit genF/genI instruction, so the
            // exponent is converted to the matching 32-bit integer shape, and a
            // scalar exponent is broadcast over the mantissa lanes (the XIR LDEXP
            // contract allows the scalar-exponent form).
            auto exponent_xir_type = inst->operand(1u)->type();
            auto exponent = operand(1u);
            auto exponent_type = _convert_type(exponent_xir_type, Usage::READ);
            auto exponent_scalar_type = _builder.getScalarTypeId(exponent_type);
            auto exponent_width =
                static_cast<uint32_t>(_builder.getScalarTypeWidth(exponent_scalar_type));
            auto exponent_is_unsigned = exponent_xir_type->element()->is_uint();
            auto i32_scalar_type = exponent_is_unsigned ?
                                       _builder.makeUintType(32) :
                                       _builder.makeIntType(32);
            // GLSL.std.450 Ldexp takes a plain 32-bit integer exponent, so an exponent
            // that does not fit in that range must be saturated before the narrowing
            // below: that conversion is only a bit reinterpretation for an operand that
            // is already 32 bits wide, i.e. a reinterpreted (uint)0x80000000 reads as a
            // hugely negative exponent and returns 0 instead of +inf.  An exponent
            // outside [INT32_MIN, INT32_MAX] already saturates the mantissa to 0/+inf,
            // so clamping keeps the result exact (the same rule as lc_ldexp in
            // cuda_device_math.h).
            if (exponent_is_unsigned) {
                // uint8/uint16 exponents can never exceed INT32_MAX.
                if (exponent_width >= 32u) {
                    auto int32_max = make_integer_constant(exponent_xir_type, 0x7fffffffu);
                    exponent = make_glsl_call(GLSLstd450UMin, exponent_type, {exponent, int32_max});
                }
            } else if (exponent_width > 32u) {
                auto int32_min = make_integer_constant(exponent_xir_type, 0xffffffff80000000ull);
                auto int32_max = make_integer_constant(exponent_xir_type, 0x7fffffffull);
                exponent = make_glsl_call(GLSLstd450SClamp, exponent_type, {exponent, int32_min, int32_max});
            }
            if (exponent_width != 32u) {
                auto target_type = exponent_xir_type->is_vector() ?
                                       _builder.makeVectorType(
                                           i32_scalar_type,
                                           exponent_xir_type->dimension()) :
                                       i32_scalar_type;
                exponent = _builder.createUnaryOp(
                    exponent_is_unsigned ? spv::Op::OpUConvert : spv::Op::OpSConvert,
                    target_type, exponent);
            }
            if (!is_scalar && !exponent_xir_type->is_vector()) {
                // GLSL.std.450 Ldexp requires matching component counts.
                auto vector_type = _builder.makeVectorType(
                    i32_scalar_type, inst->type()->dimension());
                exponent = _builder.smearScalar(spv::NoPrecision, exponent, vector_type);
            }
            id = glsl(GLSLstd450Ldexp, operand(0u), exponent);
            break;
        }
                  case xir::ArithmeticOp::EXPECT: {
              // Probability hint: returns operand(0) unchanged. Emit
              // OpExpectKHR only when SPV_KHR_expect_assume is negotiated;
              // otherwise the value passes through verbatim.
              if (_target_features.shader_expect_assume) {
                  _require_target_feature(
                      target_feature::shader_expect_assume, true);
                  _builder.addExtension("SPV_KHR_expect_assume");
                  _builder.addCapability(spv::Capability::ExpectAssumeKHR);
                  id = _builder.createOp(
                      spv::Op::OpExpectKHR, type,
                      std::vector<spv::Id>{operand(0), operand(1)});
              } else {
                  id = operand(0);
              }
              break;
          }
          case xir::ArithmeticOp::SQRT:
            id = glsl(GLSLstd450Sqrt, operand(0));
            break;
        case xir::ArithmeticOp::RSQRT:
            id = glsl(GLSLstd450InverseSqrt, operand(0));
            break;
        case xir::ArithmeticOp::CEIL:
            id = glsl(GLSLstd450Ceil, operand(0));
            break;
        case xir::ArithmeticOp::FLOOR:
            id = glsl(GLSLstd450Floor, operand(0));
            break;
        case xir::ArithmeticOp::FRACT:
            id = glsl(GLSLstd450Fract, operand(0));
            break;
        case xir::ArithmeticOp::TRUNC:
            id = glsl(GLSLstd450Trunc, operand(0));
            break;
        case xir::ArithmeticOp::ROUND: {
            if (_target_features.round_policy ==
                SpirvRoundPolicy::NATIVE_GLSL_ROUND) {
                // Single-instruction form. GLSL.std.450 leaves the tie direction
                // to the implementation, so only a qualified device may select
                // this policy; it needs no target feature and no
                // NoContraction decoration.
                id = glsl(GLSLstd450Round, operand(0));
                break;
            }
            // Portable sequence with the exact XIR contract: halves round away
            // from zero and the original sign bit is copied onto the integral
            // magnitude, so ±0.0 and NaN sign bits survive. Comparing an exactly
            // typed 0.5 fraction against the floor (instead of adding 0.5) keeps
            // the float immediately below 0.5 from rounding up.
            auto value = operand(0);
            auto magnitude = glsl(GLSLstd450FAbs, value);
            auto integral = glsl(GLSLstd450Floor, magnitude);
            auto fraction = _builder.createBinOp(
                spv::Op::OpFSub, type, magnitude, integral);
            auto half = make_float_scalar_constant(elem, 0.5);
            auto one = make_float_scalar_constant(elem, 1.0);
            if (!is_scalar) {
                half = _builder.smearScalar(
                    spv::NoPrecision, half, type);
                one = _builder.smearScalar(
                    spv::NoPrecision, one, type);
            }
            auto bool_type = is_scalar ?
                                 _builder.makeBoolType() :
                                 _builder.makeVectorType(_builder.makeBoolType(), t->dimension());
            auto round_away = _builder.createBinOp(
                spv::Op::OpFOrdGreaterThanEqual, bool_type,
                fraction, half);
            auto next_integral = _builder.createBinOp(
                spv::Op::OpFAdd, type, integral, one);
            auto rounded_magnitude = _builder.createTriOp(
                spv::Op::OpSelect, type, round_away,
                next_integral, integral);
            id = copy_float_sign(rounded_magnitude, value);
            break;
        }
        case xir::ArithmeticOp::RINT:
            id = glsl(GLSLstd450RoundEven, operand(0));
            break;
          case xir::ArithmeticOp::FMA: {
              // Dispatch on the scalar element width: OpCapability FMAKHR is
              // shared by f16/f32/f64, while Vulkan requires the per-width
              // device feature for each OpFmaKHR result type (VUID
              // 10977/10978/10979). BFloat16 is never a legal OpFmaKHR result.
              auto scalar_type = t->is_vector() || t->is_matrix() ?
                                     t->element() :
                                     t;
              auto use_khr_fma = false;
              if (scalar_type->is_float16()) {
                  if (_target_features.shader_fma_float16) {
                      _require_target_feature2(
                          target_feature_v2::shader_fma_float16, true);
                      use_khr_fma = true;
                  }
              } else if (scalar_type->is_float32()) {
                  if (_target_features.shader_fma_float32) {
                      _require_target_feature(
                          target_feature::shader_fma_float32,
                          _target_features.shader_fma_float32);
                      use_khr_fma = true;
                  }
              } else if (scalar_type->is_float64()) {
                  if (_target_features.shader_fma_float64) {
                      _require_target_feature2(
                          target_feature_v2::shader_fma_float64, true);
                      use_khr_fma = true;
                  }
              }
              if (use_khr_fma) {
                  _builder.addExtension("SPV_KHR_fma");
                  _builder.addCapability(spv::Capability::FMAKHR);
                  id = _builder.createTriOp(
                      spv::Op::OpFmaKHR, type,
                      operand(0), operand(1), operand(2));
              } else {
                    // Strict single-rounding software FMA fallback is
                    // deferred; GLSL.std.450 Fma preserves the historical
                    // fast/legacy behaviour for disabled widths.
                  id = glsl(GLSLstd450Fma, operand(0), operand(1), operand(2));
              }
              break;
          }
        case xir::ArithmeticOp::COPYSIGN:
            id = copy_float_sign(operand(0), operand(1));
            break;
        case xir::ArithmeticOp::CROSS:
            id = glsl(GLSLstd450Cross, operand(0), operand(1));
            break;
          case xir::ArithmeticOp::DOT:
              if (native_bfloat16_dot) {
                  _require_target_feature2(
                      target_feature_v2::shader_bfloat16_dot_product, true);
                  _builder.addExtension("SPV_KHR_bfloat16");
                  _builder.addCapability(
                      spv::Capability::BFloat16DotProductKHR);
                  id = _builder.createBinOp(
                      spv::Op::OpDot, type, operand(0), operand(1));
              } else {
                  id = emit_dot(operand(0), operand(1), operand_type(0));
              }
              break;
        case xir::ArithmeticOp::DOT2ADD: {
            // The dialect handoff verified the exact public signature
            // (half2 a, half2 b, float acc) -> float.
            LUISA_ASSERT(
                inst->operand_count() == 3u &&
                    t == Type::of<float>() &&
                    inst->operand(0)->type() == Type::of<half2>() &&
                    inst->operand(1)->type() == Type::of<half2>() &&
                    inst->operand(2)->type() == Type::of<float>(),
                "SPIR-V dot2add requires the exact (half2, half2, float) -> float signature.");
            auto a = operand(0);
            auto b = operand(1);
            auto acc = operand(2);
            if (_target_features.shader_mixed_float_dot_product_float16_acc_float32) {
                // Fused VALVE form: one OpFDot2MixAcc32VALVE with a float
                // result, half2 vectors, and a float accumulator. The
                // requirement is capability-owned (DotProductFloat16AccFloat32VALVE),
                // so it is recorded here and reconciled against the final
                // binary after optimization.
                _require_target_feature(
                    target_feature::shader_mixed_float_dot_product_float16_acc_float32,
                    _target_features.shader_mixed_float_dot_product_float16_acc_float32);
                _builder.addExtension("SPV_VALVE_mixed_float_dot_product");
                _builder.addCapability(
                    spv::Capability::DotProductFloat16AccFloat32VALVE);
                id = _builder.createOp(
                    spv::Op::OpFDot2MixAcc32VALVE, type, {a, b, acc});
            } else {
                // DXC-equivalent unfused semantics: the two products are
                // computed and rounded in half, widened to float2, then
                // accumulated in float with ordered adds (x + y, then + acc).
                // NoContraction on every multiply/add keeps the fallback from
                // silently re-fusing when fast math is off.
                auto half_scalar_type = _builder.makeFloatType(16);
                auto half2_type = _builder.makeVectorType(half_scalar_type, 2);
                auto float2_type = _builder.makeVectorType(type, 2);
                auto products = mark_no_contraction(
                    _builder.createBinOp(spv::Op::OpFMul, half2_type, a, b));
                auto wide = _builder.createUnaryOp(
                    spv::Op::OpFConvert, float2_type, products);
                auto x = _builder.createCompositeExtract(wide, type, 0u);
                auto y = _builder.createCompositeExtract(wide, type, 1u);
                auto sum = mark_no_contraction(
                    _builder.createBinOp(spv::Op::OpFAdd, type, x, y));
                id = mark_no_contraction(
                    _builder.createBinOp(spv::Op::OpFAdd, type, sum, acc));
            }
            break;
        }
        case xir::ArithmeticOp::DOT4X8:
        case xir::ArithmeticOp::DOT4X8_U:
        case xir::ArithmeticOp::DOT4X8_SU: {
            // The dialect handoff verified the exact public shapes:
            //   DOT4X8/DOT4X8_SU: (uint a, uint b, int acc) -> int
            //   DOT4X8_U:         (uint a, uint b, uint acc) -> uint
            // Both operand words carry four 8-bit lanes; the accumulator and
            // the result are one 32-bit word.
            auto unsigned_dot =
                inst->op() == xir::ArithmeticOp::DOT4X8_U;
            auto mixed_dot =
                inst->op() == xir::ArithmeticOp::DOT4X8_SU;
            LUISA_ASSERT(
                inst->operand_count() == 3u &&
                    t == (unsigned_dot ? Type::of<uint>() : Type::of<int>()) &&
                    inst->operand(0u)->type() == Type::of<uint>() &&
                    inst->operand(1u)->type() == Type::of<uint>() &&
                    inst->operand(2u)->type() ==
                        (unsigned_dot ? Type::of<uint>() : Type::of<int>()),
                "SPIR-V integer dot product requires the exact "
                "(uint a, uint b, {int,uint} acc) signature.");
            auto a = operand(0u);
            auto b = operand(1u);
            auto acc = operand(2u);
            auto uint_type = _builder.makeUintType(32);
            auto int_type = _builder.makeIntType(32);
            auto bitcast = [&](spv::Id target_type,
                               spv::Id value) noexcept {
                return value == spv::NoResult ?
                           value :
                           _builder.createUnaryOp(
                               spv::Op::OpBitcast, target_type, value);
            };
            if (_target_features.shader_integer_dot_product) {
                // VK_KHR_shader_integer_dot_product: one hardware DP4A. The
                // requirement is capability-owned (DotProductKHR +
                // DotProductInput4x8BitPackedKHR), so it is recorded here and
                // reconciled against the final binary after optimization.
                _require_target_feature(
                    target_feature::shader_integer_dot_product,
                    _target_features.shader_integer_dot_product);
                _builder.addExtension("SPV_KHR_integer_dot_product");
                _builder.addCapability(spv::Capability::DotProductKHR);
                _builder.addCapability(
                    spv::Capability::DotProductInput4x8BitPackedKHR);
                // OpSDot/OpUDot/OpSUDot take exactly
                // (Vector 1, Vector 2, PackedVectorFormat) and *no*
                // accumulator; the Op*DotAccSat spellings saturate instead of
                // wrapping, so they are not the __dp4a contract. The 32-bit
                // wraparound of the accumulator is therefore a separate
                // OpIAdd, which is bit-exact with int32 accumulation.
                constexpr auto packed_vector_format_4x8_bit = 0u;
                auto dot_op = unsigned_dot ?
                                  spv::Op::OpUDot :
                                  (mixed_dot ? spv::Op::OpSUDot :
                                               spv::Op::OpSDot);
                // Signedness of the operand words: OpSDot takes signed
                // vectors, OpUDot unsigned ones, and OpSUDot a signed Vector 1
                // with an unsigned Vector 2. The packed bit pattern is
                // identical; the bitcasts only state the interpretation.
                auto vector_1 = unsigned_dot ?
                                    a :
                                    bitcast(int_type, a);
                auto vector_2 = (unsigned_dot || mixed_dot) ?
                                    b :
                                    bitcast(int_type, b);
                auto dot_type = unsigned_dot ? uint_type : int_type;
                auto dot = _builder.createOp(
                    dot_op, dot_type,
                    std::vector<spv::IdImmediate>{
                        spv::IdImmediate{true, vector_1},
                        spv::IdImmediate{true, vector_2},
                        spv::IdImmediate{false, packed_vector_format_4x8_bit}});
                id = _builder.createBinOp(spv::Op::OpIAdd, dot_type, acc, dot);
            } else {
                // Portable fallback with no capability at all: extract the four
                // 8-bit lanes with the exact sign/zero extension the opcode
                // implies, multiply them in 32-bit integer arithmetic (the
                // product of two 8-bit lanes always fits, and OpIMul is
                // sign-agnostic at the bit level), and accumulate with wrapping
                // OpIAdd. This reproduces __dp4a bit-exactly on every device,
                // including the signed accumulator wraparound.
                auto signed_word = [&](spv::Id value) noexcept {
                    return bitcast(int_type, value);
                };
                spv::Id accumulator = unsigned_dot ? acc : signed_word(acc);
                auto accumulate = [&](spv::Id lane_a, spv::Id lane_b,
                                      spv::Id result_type,
                                      spv::Id running) noexcept {
                    auto product = _builder.createBinOp(
                        spv::Op::OpIMul, result_type, lane_a, lane_b);
                    return _builder.createBinOp(
                        spv::Op::OpIAdd, result_type, running, product);
                };
                // The lane interpretation follows the opcode exactly: DOT4X8
                // sign-extends both words, DOT4X8_U zero-extends both, and
                // DOT4X8_SU sign-extends only Vector 1 (the __dp4a mixed form).
                auto zero_extend_a = unsigned_dot;
                auto zero_extend_b = unsigned_dot || mixed_dot;
                auto word_a = zero_extend_a ? a : signed_word(a);
                auto word_b = zero_extend_b ? b : signed_word(b);
                auto lane_a_type = zero_extend_a ? uint_type : int_type;
                auto lane_b_type = zero_extend_b ? uint_type : int_type;
                for (auto lane = 0u; lane < 4u; ++lane) {
                    auto offset = _builder.makeIntConstant(
                        _builder.makeUintType(32), lane * 8u, false);
                    auto count = _builder.makeIntConstant(
                        _builder.makeUintType(32), 8u, false);
                    // SExtract sign-extends into the 32-bit word (so
                    // 0x80 becomes -128), UExtract zero-extends it.
                    auto lane_a = _builder.createTriOp(
                        zero_extend_a ? spv::Op::OpBitFieldUExtract :
                                        spv::Op::OpBitFieldSExtract,
                        lane_a_type, word_a, offset, count);
                    auto lane_b = _builder.createTriOp(
                        zero_extend_b ? spv::Op::OpBitFieldUExtract :
                                        spv::Op::OpBitFieldSExtract,
                        lane_b_type, word_b, offset, count);
                    if (mixed_dot) {
                        // Vector 1 is signed and Vector 2 unsigned; the
                        // unsigned lane (0..255) bitcasts losslessly into the
                        // signed accumulator arithmetic.
                        lane_b = bitcast(int_type, lane_b);
                    }
                    accumulator = accumulate(
                        lane_a, lane_b, unsigned_dot ? uint_type : int_type,
                        accumulator);
                }
                id = unsigned_dot ? accumulator : bitcast(int_type, accumulator);
            }
            break;
        }
        case xir::ArithmeticOp::LENGTH: {
            // Lower to native SPIR-V: sqrt(dot(v, v)). The native form lets
            // downstream optimizers CSE the dot product with sibling
            // LENGTH_SQUARED/NORMALIZE/DOT emissions, which an opaque
            // GLSL.std.450 ExtInst would block.
            auto a = operand(0);
            if (inst->operand(0)->type()->is_vector()) {
                auto dot = emit_dot(a, a, operand_type(0));
                id = make_glsl_call(GLSLstd450Sqrt, type, {dot});
            } else {
                id = glsl(GLSLstd450Length, a);
            }
            break;
        }
        case xir::ArithmeticOp::LENGTH_SQUARED: {
            auto a = operand(0);
            id = emit_dot(a, a, operand_type(0));
            break;
        }
        case xir::ArithmeticOp::NORMALIZE: {
            // Lower to native SPIR-V: v * (1 / sqrt(dot(v, v))).
            auto a = operand(0);
            if (t->is_vector()) {
                auto scalar_type = _builder.getScalarTypeId(type);
                auto dot = emit_dot(a, a, t);
                auto len = make_glsl_call(GLSLstd450Sqrt, scalar_type, {dot});
                auto one = make_float_scalar_constant(elem, 1.0);
                auto rcp = _builder.createBinOp(
                    spv::Op::OpFDiv, scalar_type, one, len);
                id = _builder.createBinOp(
                    spv::Op::OpVectorTimesScalar, type, a, rcp);
            } else {
                id = glsl(GLSLstd450Normalize, a);
            }
            break;
        }
        case xir::ArithmeticOp::FACEFORWARD:
            id = glsl(GLSLstd450FaceForward, operand(0), operand(1), operand(2));
            break;
        case xir::ArithmeticOp::REFLECT:
            id = glsl(GLSLstd450Reflect, operand(0), operand(1));
            break;

        // Reductions
        case xir::ArithmeticOp::REDUCE_SUM:
        case xir::ArithmeticOp::REDUCE_PRODUCT:
        case xir::ArithmeticOp::REDUCE_MIN:
        case xir::ArithmeticOp::REDUCE_MAX: {
            auto v = operand(0);
            auto source_type = operand_type(0);
            auto elem_type = source_type->element();
            auto elem_spv_type = _convert_type(elem_type, Usage::READ);
            auto dim = source_type->dimension();
            auto extract = [&](uint32_t i) {
                return _builder.createCompositeExtract(v, elem_spv_type, i);
            };
            id = extract(0);
            for (auto i = 1u; i < dim; ++i) {
                auto comp = extract(i);
                switch (inst->op()) {
                    case xir::ArithmeticOp::REDUCE_SUM:
                        if (elem_type->is_float())
                            id = mark_no_contraction(
                                _builder.createBinOp(
                                    spv::Op::OpFAdd, elem_spv_type,
                                    id, comp));
                        else
                            id = _builder.createBinOp(spv::Op::OpIAdd, elem_spv_type, id, comp);
                        break;
                    case xir::ArithmeticOp::REDUCE_PRODUCT:
                        if (elem_type->is_float())
                            id = mark_no_contraction(
                                _builder.createBinOp(
                                    spv::Op::OpFMul, elem_spv_type,
                                    id, comp));
                        else
                            id = _builder.createBinOp(spv::Op::OpIMul, elem_spv_type, id, comp);
                        break;
                    case xir::ArithmeticOp::REDUCE_MIN:
                        if (elem_type->is_float())
                            id = make_glsl_call(GLSLstd450NMin, elem_spv_type, {id, comp});
                        else if (elem_type->is_int())
                            id = make_glsl_call(GLSLstd450SMin, elem_spv_type, {id, comp});
                        else
                            id = make_glsl_call(GLSLstd450UMin, elem_spv_type, {id, comp});
                        break;
                    case xir::ArithmeticOp::REDUCE_MAX:
                        if (elem_type->is_float())
                            id = make_glsl_call(GLSLstd450NMax, elem_spv_type, {id, comp});
                        else if (elem_type->is_int())
                            id = make_glsl_call(GLSLstd450SMax, elem_spv_type, {id, comp});
                        else
                            id = make_glsl_call(GLSLstd450UMax, elem_spv_type, {id, comp});
                        break;
                    default: break;
                }
            }
            break;
        }

        case xir::ArithmeticOp::OUTER_PRODUCT: {
            auto a = operand(0);
            auto b = operand(1);
            auto a_type = inst->operand(0)->type();
            auto b_type = inst->operand(1)->type();
            if (a_type->is_vector() && b_type->is_vector()) {
                id = mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpOuterProduct, type, a, b));
            } else {
                auto b_t = _builder.createUnaryOp(spv::Op::OpTranspose, type, b);
                id = mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpMatrixTimesMatrix, type, a, b_t));
            }
            break;
        }

        // Matrix operations
        case xir::ArithmeticOp::MATRIX_COMP_NEG: {
            auto mat = operand(0);
            auto rows = t->dimension();
            auto row_type = _builder.makeVectorType(_convert_type(t->element(), Usage::READ), static_cast<int32_t>(rows));
            std::vector<spv::Id> new_rows;
            new_rows.reserve(rows);
            for (uint32_t i = 0u; i < rows; ++i) {
                auto row = _builder.createCompositeExtract(mat, row_type, i);
                new_rows.push_back(_builder.createUnaryOp(spv::Op::OpFNegate, row_type, row));
            }
            id = _builder.createCompositeConstruct(type, new_rows);
            break;
        }
        case xir::ArithmeticOp::MATRIX_COMP_ADD: {
            auto a = operand(0);
            auto b = operand(1);
            auto a_type = inst->operand(0)->type();
            auto b_type = inst->operand(1)->type();
            auto rows = t->dimension();
            auto row_type = _builder.makeVectorType(_convert_type(t->element(), Usage::READ), static_cast<int32_t>(rows));
            std::vector<spv::Id> new_rows;
            new_rows.reserve(rows);
            for (uint32_t i = 0u; i < rows; ++i) {
                spv::Id lhs, rhs;
                if (a_type->is_scalar()) {
                    lhs = _builder.smearScalar(spv::NoPrecision, a, row_type);
                } else {
                    lhs = _builder.createCompositeExtract(a, row_type, i);
                }
                if (b_type->is_scalar()) {
                    rhs = _builder.smearScalar(spv::NoPrecision, b, row_type);
                } else {
                    rhs = _builder.createCompositeExtract(b, row_type, i);
                }
                new_rows.push_back(mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpFAdd, row_type, lhs, rhs)));
            }
            id = _builder.createCompositeConstruct(type, new_rows);
            break;
        }
        case xir::ArithmeticOp::MATRIX_COMP_SUB: {
            auto a = operand(0);
            auto b = operand(1);
            auto a_type = inst->operand(0)->type();
            auto b_type = inst->operand(1)->type();
            auto rows = t->dimension();
            auto row_type = _builder.makeVectorType(_convert_type(t->element(), Usage::READ), static_cast<int32_t>(rows));
            std::vector<spv::Id> new_rows;
            new_rows.reserve(rows);
            for (uint32_t i = 0u; i < rows; ++i) {
                spv::Id lhs, rhs;
                if (a_type->is_scalar()) {
                    lhs = _builder.smearScalar(spv::NoPrecision, a, row_type);
                } else {
                    lhs = _builder.createCompositeExtract(a, row_type, i);
                }
                if (b_type->is_scalar()) {
                    rhs = _builder.smearScalar(spv::NoPrecision, b, row_type);
                } else {
                    rhs = _builder.createCompositeExtract(b, row_type, i);
                }
                new_rows.push_back(mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpFSub, row_type, lhs, rhs)));
            }
            id = _builder.createCompositeConstruct(type, new_rows);
            break;
        }
        case xir::ArithmeticOp::MATRIX_COMP_MUL: {
            auto a = operand(0);
            auto b = operand(1);
            auto a_type = inst->operand(0)->type();
            auto b_type = inst->operand(1)->type();
            if (a_type->is_scalar()) {
                id = mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpMatrixTimesScalar, type, b, a));
            } else if (b_type->is_scalar()) {
                id = mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpMatrixTimesScalar, type, a, b));
            } else {
                auto rows = t->dimension();
                auto row_type = _builder.makeVectorType(_convert_type(t->element(), Usage::READ), static_cast<int32_t>(rows));
                std::vector<spv::Id> new_rows;
                new_rows.reserve(rows);
                for (uint32_t i = 0u; i < rows; ++i) {
                    auto row_a = _builder.createCompositeExtract(a, row_type, i);
                    auto row_b = _builder.createCompositeExtract(b, row_type, i);
                    new_rows.push_back(mark_no_contraction(
                        _builder.createBinOp(
                            spv::Op::OpFMul, row_type, row_a, row_b)));
                }
                id = _builder.createCompositeConstruct(type, new_rows);
            }
            break;
        }
        case xir::ArithmeticOp::MATRIX_COMP_DIV: {
            auto a = operand(0);
            auto b = operand(1);
            auto a_type = inst->operand(0)->type();
            auto b_type = inst->operand(1)->type();
            if (b_type->is_scalar()) {
                auto rows = t->dimension();
                auto row_type = _builder.makeVectorType(_convert_type(t->element(), Usage::READ), static_cast<int32_t>(rows));
                std::vector<spv::Id> new_rows;
                new_rows.reserve(rows);
                for (uint32_t i = 0u; i < rows; ++i) {
                    auto row = _builder.createCompositeExtract(a, row_type, i);
                    auto smeared = _builder.smearScalar(spv::NoPrecision, b, row_type);
                    new_rows.push_back(_builder.createBinOp(spv::Op::OpFDiv, row_type, row, smeared));
                }
                id = _builder.createCompositeConstruct(type, new_rows);
            } else {
                auto rows = t->dimension();
                auto row_type = _builder.makeVectorType(_convert_type(t->element(), Usage::READ), static_cast<int32_t>(rows));
                std::vector<spv::Id> new_rows;
                new_rows.reserve(rows);
                for (uint32_t i = 0u; i < rows; ++i) {
                    auto row_a = a_type->is_scalar() ?
                                     _builder.smearScalar(spv::NoPrecision, a, row_type) :
                                     _builder.createCompositeExtract(a, row_type, i);
                    auto row_b = _builder.createCompositeExtract(b, row_type, i);
                    new_rows.push_back(_builder.createBinOp(spv::Op::OpFDiv, row_type, row_a, row_b));
                }
                id = _builder.createCompositeConstruct(type, new_rows);
            }
            break;
        }
        case xir::ArithmeticOp::MATRIX_LINALG_MUL: {
            auto a_type = inst->operand(0)->type();
            auto b_type = inst->operand(1)->type();
            if (a_type->is_vector() && b_type->is_matrix()) {
                id = mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpVectorTimesMatrix, type,
                        operand(0), operand(1)));
            } else if (a_type->is_matrix() && b_type->is_vector()) {
                id = mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpMatrixTimesVector, type,
                        operand(0), operand(1)));
            } else {
                LUISA_ASSERT(a_type->is_matrix() && b_type->is_matrix(),
                             "SPIR-V dialect validation accepted invalid "
                             "matrix multiplication operands {} and {}.",
                             a_type->description(), b_type->description());
                id = mark_no_contraction(
                    _builder.createBinOp(
                        spv::Op::OpMatrixTimesMatrix, type,
                        operand(0), operand(1)));
            }
            break;
        }
        case xir::ArithmeticOp::MATRIX_DETERMINANT:
            id = glsl(GLSLstd450Determinant, operand(0));
            break;
        case xir::ArithmeticOp::MATRIX_TRANSPOSE:
            id = unary(spv::Op::OpTranspose);
            break;
        case xir::ArithmeticOp::MATRIX_INVERSE:
            id = glsl(GLSLstd450MatrixInverse, operand(0));
            break;

        // Composite operations
        case xir::ArithmeticOp::AGGREGATE: {
            std::vector<spv::Id> components;
            components.reserve(inst->operand_count());
            for (auto i = 0u; i < inst->operand_count(); ++i) {
                components.emplace_back(operand(i));
            }
            id = _builder.createCompositeConstruct(type, components);
            break;
        }
        case xir::ArithmeticOp::SHUFFLE: {
            auto v = operand(0);
            auto dim = t->dimension();
            // Peephole: if all indices are constants, emit OpVectorShuffle directly
            bool all_const = true;
            luisa::vector<uint32_t> shuffle_indices;
            shuffle_indices.reserve(dim);
            for (auto i = 1u; i <= dim; ++i) {
                if (inst->operand(i)->isa<xir::Constant>()) {
                    auto index = decode_constant_index(
                        static_cast<const xir::Constant *>(inst->operand(i)));
                    auto source_type = inst->operand(0)->type();
                    if (index >= source_type->dimension()) {
                        LUISA_ERROR_WITH_LOCATION(
                            "Shuffle index {} is out of bounds for {}.",
                            index, source_type->description());
                    }
                    shuffle_indices.push_back(static_cast<uint32_t>(index));
                } else {
                    all_const = false;
                    break;
                }
            }
            if (all_const) {
                std::vector<uint32_t> std_indices(shuffle_indices.begin(), shuffle_indices.end());
                id = _builder.createRvalueSwizzle(spv::NoPrecision, type, v, std_indices);
            } else {
                std::vector<spv::Id> comps;
                comps.reserve(dim);
                for (uint32_t i = 0u; i < dim; ++i) {
                    auto idx = _emit_value(inst->operand(i + 1u));
                    comps.push_back(_builder.createVectorExtractDynamic(v, _convert_type(t->element(), Usage::READ), idx));
                }
                id = _builder.createCompositeConstruct(type, comps);
            }
            break;
        }
        case xir::ArithmeticOp::INSERT: {
            auto index_plan = make_aggregate_index_plan(
                inst->operand(0)->type(), 2u);
            LUISA_ASSERT(index_plan.indexed_type == inst->operand(1)->type(),
                         "SPIR-V INSERT index plan reaches {}, but the inserted value is {}.",
                         index_plan.indexed_type->description(),
                         inst->operand(1)->type()->description());
            auto v = operand(0);
            auto e = operand(1);
            std::vector<uint32_t> const_indices;
            if (index_plan.all_constant()) {
                const_indices.reserve(index_plan.steps.size());
                for (auto &&step : index_plan.steps) {
                    LUISA_ASSERT(step.constant_index <=
                                     std::numeric_limits<uint32_t>::max(),
                                 "SPIR-V composite-insert literal index is too wide.");
                    const_indices.emplace_back(
                        static_cast<uint32_t>(step.constant_index));
                }
                id = _builder.createCompositeInsert(e, v, type, const_indices);
            } else {
                // INSERT is a pure SSA operation. Never reuse and mutate an alloca
                // that happened to supply the base value: other loads may still
                // need to observe the original aggregate.
                auto temp_var = _builder.createVariable(
                    spv::NoPrecision, spv::StorageClass::Function, type, "insert_tmp");
                _builder.createStore(v, temp_var);
                auto access_indices =
                    _emit_aggregate_access_indices(index_plan);
                auto ptr = _create_access_chain(
                    spv::StorageClass::Function, temp_var, access_indices);
                _builder.createStore(e, ptr);
                id = _builder.createLoad(temp_var, spv::NoPrecision);
            }
            break;
        }
        case xir::ArithmeticOp::EXTRACT: {
            if (_raster && _emit_raster_projection(inst)) { return; }
            auto base_value = inst->operand(0);
            auto base_type = base_value->type();
            auto index_plan = make_aggregate_index_plan(base_type, 1u);
            LUISA_ASSERT(index_plan.indexed_type == inst->type(),
                         "SPIR-V EXTRACT index plan reaches {}, but the result is {}.",
                         index_plan.indexed_type->description(),
                         inst->type()->description());

            // Fast path for UBO-lowered constant arrays: emit a single indexed load
            // through the constant cache instead of materializing the array as an SSA value.
            if (base_value->isa<xir::Constant>()) {
                auto c = static_cast<const xir::Constant *>(base_value);
                if (auto ubo_it = _ubo_constant_member_indices.find(c);
                    ubo_it != _ubo_constant_member_indices.end()) {
                    if (ubo_it->second.packed_scalar_vec4) {
                        auto uint_type = _builder.makeUintType(32);
                        spv::Id vec_idx = spv::NoResult;
                        spv::Id lane_idx = spv::NoResult;
                        if (index_plan.all_constant()) {
                            LUISA_ASSERT(
                                index_plan.steps.size() == 1u &&
                                    index_plan.steps[0].constant_index <=
                                        std::numeric_limits<uint32_t>::max(),
                                "SPIR-V packed UBO scalar extract literal index is out of range.");
                            auto flat_idx = static_cast<uint32_t>(
                                index_plan.steps[0].constant_index);
                            vec_idx = _builder.makeUintConstant(flat_idx >> 2u);
                            lane_idx = _builder.makeUintConstant(flat_idx & 3u);
                        } else {
                            auto aggregate_indices =
                                _emit_aggregate_access_indices(index_plan);
                            LUISA_ASSERT(
                                aggregate_indices.size() == 1u,
                                "SPIR-V packed UBO scalar extract should have one index.");
                            auto elem_idx =
                                _ensure_type(aggregate_indices[0], uint_type);
                            vec_idx = _builder.createBinOp(
                                spv::Op::OpShiftRightLogical, uint_type,
                                elem_idx, _builder.makeUintConstant(2u));
                            lane_idx = _builder.createBinOp(
                                spv::Op::OpBitwiseAnd, uint_type,
                                elem_idx, _builder.makeUintConstant(3u));
                        }
                        std::vector<spv::Id> indices{
                            _builder.makeUintConstant(ubo_it->second.member_index),
                            vec_idx,
                            lane_idx};
                        auto ptr = _create_access_chain(
                            spv::StorageClass::Uniform, _constant_ubo_var, indices);
                        auto raw_u32 = _builder.createLoad(ptr, spv::NoPrecision);
                        id = (type == uint_type) ?
                                 raw_u32 :
                                 _builder.createUnaryOp(
                                     spv::Op::OpBitcast, type, raw_u32);
                    } else {
                        std::vector<spv::Id> indices;
                        indices.reserve(inst->operand_count());
                        indices.push_back(
                            _builder.makeUintConstant(ubo_it->second.member_index));
                        auto aggregate_indices =
                            _emit_aggregate_access_indices(index_plan);
                        indices.insert(indices.end(), aggregate_indices.begin(),
                                       aggregate_indices.end());
                        auto ptr = _create_access_chain(
                            spv::StorageClass::Uniform, _constant_ubo_var, indices);
                        id = _builder.createLoad(ptr, spv::NoPrecision);
                    }
                    break;
                }
            }

            auto v = operand(0);
            std::vector<uint32_t> const_indices;
            if (index_plan.all_constant()) {
                const_indices.reserve(index_plan.steps.size());
                for (auto &&step : index_plan.steps) {
                    LUISA_ASSERT(step.constant_index <=
                                     std::numeric_limits<uint32_t>::max(),
                                 "SPIR-V composite-extract literal index is too wide.");
                    const_indices.emplace_back(
                        static_cast<uint32_t>(step.constant_index));
                }
            }
            if (index_plan.all_constant()) {
                id = _builder.createCompositeExtract(v, type, const_indices);
            } else {
                auto dynamic_indices =
                    _emit_aggregate_access_indices(index_plan);
                if (base_type->is_vector()) {
                    LUISA_ASSERT(
                        dynamic_indices.size() == 1u,
                        "SPIR-V vector extract should have only one index.");
                    id = _builder.createVectorExtractDynamic(
                        v, type, dynamic_indices[0]);
                } else if (base_type->is_array() || base_type->is_matrix()) {
                    // For small arrays/matrices, lower a single dynamic index
                    // to an OpSelect chain. This stays in registers and avoids
                    // a Function-scope memory round-trip on most drivers.
                    auto elem_count = base_type->dimension();
                    if (dynamic_indices.size() == 1u &&
                        elem_count <= 16u) {
                        auto idx = dynamic_indices[0];
                        auto result = _builder.createCompositeExtract(
                            v, type, {0u});
                        for (uint32_t i = 1u; i < elem_count; ++i) {
                            auto elem_i = _builder.createCompositeExtract(
                                v, type, {i});
                            auto cmp = _builder.createBinOp(
                                spv::Op::OpIEqual,
                                _builder.makeBoolType(), idx,
                                make_integer_constant(
                                    inst->operand(1)->type(), i));
                            result = _builder.createTriOp(
                                spv::Op::OpSelect, type, cmp, elem_i,
                                result);
                        }
                        id = result;
                    } else {
                        auto temp_var = _builder.createVariable(
                            spv::NoPrecision,
                            spv::StorageClass::Function,
                            _convert_type(base_type, Usage::READ),
                            "extract_tmp");
                        _builder.createStore(v, temp_var);
                        auto ptr = _create_access_chain(
                            spv::StorageClass::Function, temp_var,
                            dynamic_indices);
                        id = _builder.createLoad(ptr, spv::NoPrecision);
                    }
                } else if (base_type->is_structure()) {
                    auto temp_var = _builder.createVariable(
                        spv::NoPrecision, spv::StorageClass::Function,
                        _convert_type(base_type, Usage::READ),
                        "extract_tmp");
                    _builder.createStore(v, temp_var);
                    auto ptr = _create_access_chain(
                        spv::StorageClass::Function, temp_var,
                        dynamic_indices);
                    id = _builder.createLoad(ptr, spv::NoPrecision);
                } else if (base_type->tag() == Type::Tag::COOPERATIVE_VECTOR) {
                    // cooperative vectors support OpCompositeExtract but not
                    // OpVectorExtractDynamic; round-trip through Function memory
                    auto temp_var = _builder.createVariable(
                        spv::NoPrecision, spv::StorageClass::Function,
                        _convert_type(base_type, Usage::READ),
                        "extract_tmp");
                    _builder.createStore(v, temp_var);
                    auto ptr = _create_access_chain(
                        spv::StorageClass::Function, temp_var,
                        dynamic_indices);
                    id = _builder.createLoad(ptr, spv::NoPrecision);
                } else {
                    LUISA_NOT_IMPLEMENTED(
                        "SPIR-V dynamic extract for type {}.",
                        base_type->description());
                }
            }
            break;
        }

        default:
            LUISA_NOT_IMPLEMENTED("SPIR-V arithmetic op {}.", xir::to_string(inst->op()));
    }
    LUISA_ASSERT(id != spv::NoResult, "Failed to emit arithmetic op.");
    if (!_enable_fast_math && is_float &&
        (inst->op() == xir::ArithmeticOp::BINARY_ADD ||
         inst->op() == xir::ArithmeticOp::BINARY_SUB ||
         inst->op() == xir::ArithmeticOp::BINARY_MUL)) {
        mark_no_contraction(id);
    }
      if (t != inst->type()) {
          if (!_target_features.shader_bfloat16 &&
              spirv_is_bfloat16_scalar_or_vector(inst->type())) {
              id = _float32_to_bfloat16_sw(
                  id, _convert_type(inst->type(), Usage::READ));
          } else {
              id = _ensure_type(id, _convert_type(inst->type(), Usage::READ));
          }
      }
    if (inst->type() != nullptr) {
        _value_map.emplace(inst, id);
    }
}

const SpirvCodegenEntry::KernelResourceBinding &
SpirvCodegenEntry::_kernel_resource_binding(
    const xir::Argument *argument) const noexcept {
    LUISA_ASSERT(_is_kernel_resource_argument(argument),
                 "SPIR-V resource binding lookup requires a resource argument.");
    auto *function = argument->parent_function();
    LUISA_ASSERT(function != nullptr &&
                     (function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL ||
                      (_raster && function == _raster->info.entry)),
                 "SPIR-V global resource binding lookup is only valid for "
                 "kernel arguments. Callable resource accesses requiring a "
                 "second descriptor must be specialized at the call site.");
    auto resource_index = 0u;
    for (auto *candidate : function->arguments()) {
        if (!_is_kernel_resource_argument(candidate)) { continue; }
        if (candidate == argument) {
            LUISA_ASSERT(resource_index < _kernel_resource_bindings.size(),
                         "SPIR-V kernel resource binding {} is out of range ({} planned).",
                         resource_index, _kernel_resource_bindings.size());
            auto &binding = _kernel_resource_bindings[resource_index];
            LUISA_ASSERT(binding.type_tag == argument->type()->tag(),
                         "SPIR-V kernel resource binding {} has type tag {}, expected {}.",
                         resource_index,
                         static_cast<uint32_t>(binding.type_tag),
                         static_cast<uint32_t>(argument->type()->tag()));
            return binding;
        }
        ++resource_index;
    }
    LUISA_ERROR_WITH_LOCATION(
        "SPIR-V resource argument was not found in its kernel.");
}

spv::Id SpirvCodegenEntry::_kernel_resource_property_id(
    size_t property_index) const noexcept {
    LUISA_ASSERT(property_index != invalid_resource_property_index &&
                     property_index < _properties.size(),
                 "SPIR-V kernel resource property index {} is invalid ({} properties).",
                 property_index, _properties.size());
    // `_property_ids[0]` is the push constant, which is deliberately absent
    // from `_properties`. This is the only place where that representation
    // boundary is crossed.
    auto id_index = property_index + 1u;
    LUISA_ASSERT(id_index < _property_ids.size() &&
                     _property_ids[id_index] != spv::NoResult,
                 "SPIR-V kernel resource property {} has no emitted variable.",
                 property_index);
    return _property_ids[id_index];
}

spv::Id SpirvCodegenEntry::_resolve_resource_argument(
    const xir::Argument *arg) noexcept {
    if (auto it = _value_map.find(arg); it != _value_map.end()) {
        return it->second;
    }
    if (auto origin = _unique_resource_origins.find(arg);
        origin != _unique_resource_origins.end()) {
        auto id = _resolve_resource_argument(origin->second);
        _value_map.emplace(arg, id);
        return id;
    }
    auto &binding = _kernel_resource_binding(arg);
    auto property_index =
        binding.read_property_index != invalid_resource_property_index ?
            binding.read_property_index :
            binding.write_property_index;
    LUISA_ASSERT(property_index != invalid_resource_property_index,
                 "SPIR-V resource argument of type '{}' has no primary "
                 "read or write descriptor.",
                 arg->type()->description());
    auto id = _kernel_resource_property_id(property_index);
    auto property_type = _properties[property_index].type;
    if (property_type == ShaderVariableType::UAVTextureHeap) {
        _is_storage_image_map[id] = true;
    } else if (property_type == ShaderVariableType::SRVTextureHeap) {
        _is_storage_image_map[id] = false;
    }
    if (arg->type()->is_buffer() || arg->type()->is_texture()) {
        auto metadata_index = 0u;
        for (auto a : arg->parent_function()->arguments()) {
            if (a == arg) { break; }
            if (a->type()->is_buffer() || a->type()->is_texture()) {
                ++metadata_index;
            }
        }
        if (_raster) { metadata_index = _raster->metadata_indices[metadata_index]; }
        _direct_buffer_metadata_indices.emplace(id, metadata_index);
    } else if (arg->type()->is_bindless_array() &&
               binding.bindless_buffer_metadata_property_index !=
                   invalid_resource_property_index) {
        auto metadata_id = _kernel_resource_property_id(
            binding.bindless_buffer_metadata_property_index);
        _bindless_buffer_metadata_ids.emplace(id, metadata_id);
    }
    _value_map.emplace(arg, id);
    return id;
}

size_t SpirvCodegenEntry::_direct_buffer_bias_alignment(
    const xir::Value *resource) const noexcept {
    if (resource == nullptr || !resource->isa<xir::Argument>()) {
        return 1u;
    }
    auto *argument = static_cast<const xir::Argument *>(resource);
    if (auto iter = _bound_direct_buffer_bias_alignments.find(argument);
        iter != _bound_direct_buffer_bias_alignments.end()) {
        return iter->second;
    }
    if (auto origin = _unique_resource_origins.find(argument);
        origin != _unique_resource_origins.end()) {
        return _direct_buffer_bias_alignment(origin->second);
    }
    return 1u;
}

spv::Id SpirvCodegenEntry::_resolve_writable_resource(
    const xir::Value *resource) noexcept {
    LUISA_ASSERT(resource != nullptr && resource->type() != nullptr &&
                     resource->type()->is_resource(),
                 "SPIR-V writable resource lookup requires a resource value.");
    LUISA_ASSERT(resource->isa<xir::Argument>(),
                 "SPIR-V writable resource was not an argument; resource "
                 "specialization must run before code generation.");
    auto *argument = static_cast<const xir::Argument *>(resource);
    if (auto origin = _unique_resource_origins.find(argument);
        origin != _unique_resource_origins.end()) {
        return _resolve_writable_resource(origin->second);
    }
    auto *function = argument->parent_function();
    if (function != nullptr &&
        (function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL ||
         (_raster && function == _raster->info.entry))) {
        auto &binding = _kernel_resource_binding(argument);
        LUISA_ASSERT(binding.write_property_index !=
                         invalid_resource_property_index,
                     "SPIR-V resource argument of type '{}' has no writable descriptor.",
                     argument->type()->description());
        auto id = _kernel_resource_property_id(binding.write_property_index);
        if (_properties[binding.write_property_index].type ==
            ShaderVariableType::UAVTextureHeap) {
            _is_storage_image_map[id] = true;
        }
        return id;
    }
    auto id = _emit_value(resource);
    if (resource->type()->is_texture()) {
        auto iter = _is_storage_image_map.find(id);
        LUISA_ASSERT(iter != _is_storage_image_map.end() && iter->second,
                     "SPIR-V callable texture write requires a storage-image "
                     "parameter. A callable that both reads/samples and writes "
                     "one texture must be specialized at the call site.");
    }
    return id;
}

spv::Id SpirvCodegenEntry::_resolve_accel_instance_buffer(
    const xir::Value *accel) noexcept {
    LUISA_ASSERT(accel != nullptr && accel->type() != nullptr &&
                     accel->type()->is_accel(),
                 "SPIR-V acceleration-structure instance-buffer lookup "
                 "requires an accel value.");
    LUISA_ASSERT(accel->isa<xir::Argument>(),
                 "SPIR-V accel instance access was not specialized to a "
                 "resource argument before code generation.");
    auto *argument = static_cast<const xir::Argument *>(accel);
    if (auto origin = _unique_resource_origins.find(argument);
        origin != _unique_resource_origins.end()) {
        return _resolve_accel_instance_buffer(origin->second);
    }
    auto &binding = _kernel_resource_binding(argument);
    LUISA_ASSERT(binding.accel_instance_property_index !=
                     invalid_resource_property_index,
                 "SPIR-V accel argument has no instance-buffer descriptor.");
    return _kernel_resource_property_id(
        binding.accel_instance_property_index);
}

spv::Id SpirvCodegenEntry::_emit_float_atomic_cas_loop(
    spv::Id ptr, spv::Id val, spv::Id float_type, spv::Id integer_type,
    xir::AtomicOp op, spv::Id scope, spv::Id load_semantics,
    spv::Id equal_semantics, spv::Id unequal_semantics) noexcept {
    auto uint_type = integer_type;
    auto bool_type = _builder.makeBoolType();
    LUISA_ASSERT((float_type == _builder.makeFloatType(32) &&
                  uint_type == _builder.makeUintType(32)) ||
                     (float_type == _builder.makeFloatType(64) &&
                      uint_type == _builder.makeUintType(64)),
                 "SPIR-V CAS loop requires a same-width integer view of the "
                 "float storage it updates.");

    auto *entry = _builder.getBuildPoint();
    auto *done = _begin_raster_write();
    auto *preheader = _builder.getBuildPoint();
    LUISA_ASSERT(preheader != nullptr && !preheader->isTerminated(),
                 "SPIR-V float atomic CAS loop requires an unterminated preheader.");
    auto initial_uint = _builder.createOp(
        spv::Op::OpAtomicLoad, uint_type,
        {ptr, scope, load_semantics});

    auto *loop_header = _create_physical_block();
    auto *loop_body = _create_physical_block();
    auto *loop_continue = _create_physical_block();
    auto *merge = _create_physical_block();

    _builder.createBranch(false, loop_header);

    _set_current_tail(loop_header);
    auto expected_phi = luisa::make_unique<spv::Instruction>(
        _builder.getUniqueId(), uint_type, spv::Op::OpPhi);
    auto *expected_phi_inst = expected_phi.get();
    auto expected_uint = expected_phi_inst->getResultId();
    expected_phi_inst->reserveOperands(4u);
    expected_phi_inst->addIdOperand(initial_uint);
    expected_phi_inst->addIdOperand(preheader->getId());
    loop_header->addInstruction(to_std_unique_ptr(std::move(expected_phi)));
    _builder.createLoopMerge(merge, loop_continue, spv::LoopControlMask::MaskNone, {});
    _builder.createBranch(false, loop_body);

    _set_current_tail(loop_body);
    auto old_float = _builder.createUnaryOp(
        spv::Op::OpBitcast, float_type, expected_uint);

    // Compute new_float
    spv::Id new_float;
    switch (op) {
        case xir::AtomicOp::FETCH_ADD:
            new_float = _builder.createBinOp(spv::Op::OpFAdd, float_type, old_float, val);
            break;
        case xir::AtomicOp::FETCH_SUB:
            new_float = _builder.createBinOp(spv::Op::OpFSub, float_type, old_float, val);
            break;
        case xir::AtomicOp::FETCH_MAX:
            new_float = _builder.createBuiltinCall(
                float_type, _glsl450, GLSLstd450NMax,
                {old_float, val});
            break;
        case xir::AtomicOp::FETCH_MIN:
            new_float = _builder.createBuiltinCall(
                float_type, _glsl450, GLSLstd450NMin,
                {old_float, val});
            break;
        default:
            LUISA_NOT_IMPLEMENTED("SPIR-V CAS loop for atomic op {}.", xir::to_string(op));
    }

    auto new_uint = _builder.createUnaryOp(spv::Op::OpBitcast, uint_type, new_float);

    auto result = _builder.createOp(spv::Op::OpAtomicCompareExchange, uint_type,
                                    {ptr, scope, equal_semantics,
                                     unequal_semantics, new_uint,
                                     expected_uint});
    auto cmp = _builder.createBinOp(
        spv::Op::OpIEqual, bool_type, result, expected_uint);

    _builder.createConditionalBranch(cmp, merge, loop_continue);

    // Loop continue
    _set_current_tail(loop_continue);
    _builder.createBranch(false, loop_header);
    expected_phi_inst->addIdOperand(result);
    expected_phi_inst->addIdOperand(loop_continue->getId());

    // Merge
    _set_current_tail(merge);

    auto old = _builder.createUnaryOp(spv::Op::OpBitcast, float_type, expected_uint);
    if (!done) { return old; }
    _end_raster_write(done);
    // Helper atomic results are undefined. Skip even the initial atomic load
    // and return a defined value on the edge bypassing the entire loop.
    return _builder.createOp(spv::Op::OpPhi, float_type, {_builder.makeNullConstant(float_type), entry->getId(), old, merge->getId()});
}

void SpirvCodegenEntry::_emit_atomic_inst(const xir::AtomicInst *inst) noexcept {
    auto type = _convert_type(inst->type(), Usage::READ);
    auto t = inst->type();
    if (t->is_float() && !t->is_float32() && !t->is_float64()) {
        LUISA_ERROR_WITH_LOCATION(
            "Vulkan XIR-to-SPIR-V float atomics support float32 and float64 "
            "only; {} is unsupported. Sub-32-bit floats (including float16) "
            "require packed-word or exact native storage lowering.",
            t->description());
    }

    auto base = _emit_value(inst->base());
    spv::Id ptr = base;
    auto indices = inst->index_uses();
    auto base_xir_type = inst->base()->type();
    luisa::vector<const xir::Value *> index_values;
    index_values.reserve(indices.size());
    for (auto index_use : indices) {
        index_values.emplace_back(index_use->value());
    }
    auto index_plan = plan_spirv_aggregate_indices(
        base_xir_type, luisa::span{index_values});
    if (!index_plan) {
        LUISA_ERROR_WITH_LOCATION(
            "Invalid SPIR-V atomic aggregate indices: {}",
            index_plan.diagnostic);
    }
    LUISA_ASSERT(index_plan.indexed_type == t,
                 "SPIR-V atomic index plan reaches {}, but the atomic leaf is {}.",
                 index_plan.indexed_type->description(), t->description());
    bool uses_word_storage_buffer = false;
    if (base_xir_type != nullptr && base_xir_type->is_buffer() && base_xir_type->element() != nullptr) {
        uses_word_storage_buffer = _buffer_uses_word_storage(base_xir_type);
    }
    LUISA_ASSERT(!uses_word_storage_buffer || !indices.empty(),
                 "SPIR-V word-storage atomic requires a buffer element index.");
    if (!indices.empty()) {
        std::vector<spv::Id> idx_ids;
        // Buffer variables are pointers to structs containing a runtime array.
        // Prepend 0 to access the first (and only) struct member.
        auto base_type = _builder.getTypeId(base);
        auto pointee_type = _builder.getContainedTypeId(base_type);
        if (_builder.isStructType(pointee_type)) {
            idx_ids.push_back(_builder.makeUintConstant(0u));
        }

        if (uses_word_storage_buffer) {
            LUISA_ASSERT(base_xir_type != nullptr && base_xir_type->element() != nullptr,
                         "SPIR-V word-storage atomic requires a typed buffer base.");
            LUISA_ASSERT(!index_plan.steps.empty() &&
                             index_plan.steps.front().aggregate_type->is_buffer(),
                         "SPIR-V word-storage atomic index plan must begin at its buffer element.");
            auto uint_type = _builder.makeUintType(32);
            auto address_width = 32u;
            for (auto &&step : index_plan.steps) {
                if (step.kind ==
                    SpirvAggregateIndexKind::STRUCTURE_MEMBER) {
                    // Structure members contribute a compile-time byte offset;
                    // their source index IDs are never part of address math.
                    continue;
                }
                auto index_xir_type = step.index->type();
                address_width = std::max(
                    address_width,
                    static_cast<uint32_t>(index_xir_type->size() * 8u));
            }
            LUISA_ASSERT(address_width == 32u || address_width == 64u,
                         "SPIR-V word-storage atomic indices must be at most 64-bit.");
            auto address_type = address_width == 64u ?
                                    _builder.makeUintType(64) :
                                    uint_type;
            auto element_index = _emit_value(
                index_plan.steps.front().index);
            auto index_type = _builder.getTypeId(element_index);
            LUISA_ASSERT(_builder.isIntType(index_type) || _builder.isUintType(index_type),
                         "SPIR-V word-storage atomic index must be an integer scalar.");
            element_index = _ensure_type(element_index, address_type);
            auto make_address_constant = [&](size_t value) noexcept {
                return address_width == 64u ?
                           _builder.makeUint64Constant(static_cast<uint64_t>(value)) :
                           _builder.makeUintConstant(static_cast<uint32_t>(value));
            };
            auto add_static_offset = [&](spv::Id address, size_t offset) noexcept {
                return offset == 0u ? address :
                                      _builder.createBinOp(
                                          spv::Op::OpIAdd, address_type, address,
                                          make_address_constant(offset));
            };
            auto normalize_index = [&](spv::Id index) noexcept {
                return _ensure_type(index, address_type);
            };

            auto element_type = index_plan.steps.front().indexed_type;
            auto byte_offset = _builder.createBinOp(
                spv::Op::OpIMul, address_type, element_index,
                make_address_constant(element_type->size()));
            auto byte_alignment = std::gcd(element_type->size(), size_t{4u});
            for (size_t i = 1u; i < index_plan.steps.size(); ++i) {
                auto &&step = index_plan.steps[i];
                LUISA_ASSERT(step.aggregate_type == element_type,
                             "SPIR-V atomic index plan lost its aggregate type walk.");
                if (step.kind ==
                    SpirvAggregateIndexKind::STRUCTURE_MEMBER) {
                    auto member_index = static_cast<size_t>(
                        step.constant_index);
                    auto members = step.aggregate_type->members();
                    size_t member_offset = 0u;
                    for (auto j = 0u; j < member_index; ++j) {
                        member_offset = luisa::align(member_offset, members[j]->alignment());
                        member_offset += members[j]->size();
                    }
                    member_offset = luisa::align(member_offset, members[member_index]->alignment());
                    byte_offset = add_static_offset(byte_offset, member_offset);
                    byte_alignment = std::gcd(byte_alignment, member_offset);
                } else {
                    auto dynamic_index = normalize_index(
                        _emit_value(step.index));
                    auto relative_offset = _builder.createBinOp(
                        spv::Op::OpIMul, address_type, dynamic_index,
                        make_address_constant(step.indexed_type->size()));
                    byte_offset = _builder.createBinOp(
                        spv::Op::OpIAdd, address_type, byte_offset, relative_offset);
                    byte_alignment = std::gcd(
                        byte_alignment, step.indexed_type->size());
                }
                element_type = step.indexed_type;
            }
            LUISA_ASSERT(element_type == t,
                         "SPIR-V word-storage atomic target type {} does not match instruction type {}.",
                         element_type->description(), t->description());
            LUISA_ASSERT(t->size() == 4u && byte_alignment >= 4u,
                         "SPIR-V word-storage atomics require a naturally aligned 32-bit scalar target, got {} at byte alignment {}.",
                         t->description(), byte_alignment);
            byte_offset = _add_direct_buffer_bias(base, byte_offset);
            auto word_offset = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type, byte_offset,
                make_address_constant(2u));
            idx_ids.push_back(word_offset);
        } else {
            auto aggregate_indices =
                _emit_aggregate_access_indices(index_plan);
            idx_ids.insert(idx_ids.end(), aggregate_indices.begin(),
                           aggregate_indices.end());
            if (base_xir_type != nullptr && base_xir_type->is_buffer() &&
                base_xir_type->element() != nullptr &&
                _direct_buffer_metadata_indices.contains(base)) {
                LUISA_ASSERT(idx_ids.size() >= 2u,
                             "SPIR-V typed buffer atomic has no element index.");
                auto index_type = _builder.getTypeId(idx_ids[1]);
                LUISA_ASSERT(_builder.isIntType(index_type) ||
                                 _builder.isUintType(index_type),
                             "SPIR-V typed buffer atomic index must be integer.");
                auto address_type = _builder.getScalarTypeWidth(index_type) == 64u ?
                                        _builder.makeUintType(64) :
                                        _builder.makeUintType(32);
                auto element_bias = _load_direct_buffer_element_bias(
                    base, base_xir_type->element()->size(), address_type);
                idx_ids[1] = _builder.createBinOp(
                    spv::Op::OpIAdd, address_type,
                    _ensure_type(idx_ids[1], address_type), element_bias);
            }
        }

        auto storage = _builder.getStorageClass(base);
        ptr = _create_access_chain(storage, base, idx_ids);
    }

    auto pointer_storage = _builder.getStorageClass(ptr);
    auto atomic_scope = pointer_storage == spv::StorageClass::Workgroup ?
                            spv::Scope::Workgroup :
                            spv::Scope::Device;
    auto scope = _builder.makeUintConstant(static_cast<uint32_t>(atomic_scope));
    // XIR atomic instructions guarantee atomicity but expose no memory-order
    // operand. Match the CUDA/HIP Monotonic and fallback Relaxed contract;
    // block synchronization and resource barriers own visibility ordering.
    // Adding AcquireRelease and broad memory-class bits here would silently
    // strengthen every RMW and can serialize otherwise independent atomics.
    auto semantics = _builder.makeUintConstant(
        static_cast<uint32_t>(spv::MemorySemanticsMask::MaskNone));
    auto semantics_equal = semantics;
    auto semantics_unequal = semantics;

    spv::Id id = spv::NoResult;
    auto values = inst->value_uses();
    auto uint_type = _builder.makeUintType(32);
    auto to_word_bits = [&](spv::Id value) noexcept {
        return _builder.getTypeId(value) == uint_type ?
                   value :
                   _builder.createUnaryOp(spv::Op::OpBitcast, uint_type, value);
    };
    auto from_word_bits = [&](spv::Id value) noexcept {
        return type == uint_type ?
                   value :
                   _builder.createUnaryOp(spv::Op::OpBitcast, type, value);
    };
    auto emit_word_atomic = [&](spv::Op op, spv::Id value) noexcept {
        auto result = _builder.createOp(
            op, uint_type, {ptr, scope, semantics, to_word_bits(value)});
        return from_word_bits(result);
    };

    if (t->is_float()) {
        auto bit_width = static_cast<uint32_t>(t->size() * 8u);
        auto storage = [&]() noexcept {
            switch (pointer_storage) {
                case spv::StorageClass::StorageBuffer:
                    if (base_xir_type != nullptr &&
                        base_xir_type->is_buffer()) {
                        return SpirvFloatAtomicStorage::BUFFER;
                    }
                    break;
                case spv::StorageClass::Workgroup:
                    return SpirvFloatAtomicStorage::SHARED;
                default: break;
            }
            LUISA_ERROR_WITH_LOCATION(
                "SPIR-V float atomic {} uses unsupported storage class {}. "
                "Only StorageBuffer and Workgroup are represented by the "
                "float-atomic lowering contract.",
                xir::to_string(inst->op()),
                static_cast<uint32_t>(pointer_storage));
        }();
        auto implementation = plan_spirv_float_atomic(
            inst->op(), bit_width, storage, _target_features);
        if (bit_width == 32u && !uses_word_storage_buffer &&
            storage == SpirvFloatAtomicStorage::BUFFER &&
            implementation == SpirvFloatAtomicImplementation::WORD_CAS) {
            // A vendor preference may request word CAS, but the module-wide
            // buffer plan can retain typed storage when another leaf (notably
            // an int64 atomic) has no word representation. In that case the
            // exact enabled native operation is the only legal lowering.
            auto capability_implementation =
                plan_spirv_float_atomic_capability_driven(
                    inst->op(), bit_width, storage, _target_features);
            if (spirv_float_atomic_implementation_is_native(
                    capability_implementation)) {
                implementation = capability_implementation;
            }
        }
        if (uses_word_storage_buffer && bit_width != 32u) {
            LUISA_ERROR_WITH_LOCATION(
                "Vulkan XIR-to-SPIR-V cannot implement a {}-bit {} on a "
                "Buffer<{}> that uses the uint32 word ABI: a {}-bit float atomic "
                "needs a pointer to the element type, and the word ABI only exposes "
                "uint32 words. Split the atomic leaf into a separate buffer.",
                bit_width, xir::to_string(inst->op()),
                base_xir_type == nullptr || base_xir_type->element() == nullptr ?
                    "<null>" :
                    luisa::string_view{base_xir_type->element()->description()},
                bit_width);
        }
        if (uses_word_storage_buffer && bit_width == 32u) {
            switch (inst->op()) {
                case xir::AtomicOp::EXCHANGE:
                    implementation =
                        SpirvFloatAtomicImplementation::WORD_EXCHANGE;
                    break;
                case xir::AtomicOp::COMPARE_EXCHANGE:
                    implementation = SpirvFloatAtomicImplementation::
                        WORD_COMPARE_EXCHANGE;
                    break;
                case xir::AtomicOp::FETCH_ADD:
                case xir::AtomicOp::FETCH_SUB:
                case xir::AtomicOp::FETCH_MIN:
                case xir::AtomicOp::FETCH_MAX:
                    implementation = SpirvFloatAtomicImplementation::WORD_CAS;
                    break;
                default:
                    implementation = SpirvFloatAtomicImplementation::
                        UNSUPPORTED_OPERATION;
                    break;
            }
        }
        switch (implementation) {
            case SpirvFloatAtomicImplementation::WORD_EXCHANGE: {
                LUISA_ASSERT(uses_word_storage_buffer,
                             "SPIR-V float atomic representation planner "
                             "selected a word exchange for typed storage.");
                id = emit_word_atomic(
                    spv::Op::OpAtomicExchange,
                    _emit_value(values[0]->value()));
                break;
            }
            case SpirvFloatAtomicImplementation::WORD_COMPARE_EXCHANGE: {
                LUISA_ASSERT(uses_word_storage_buffer,
                             "SPIR-V float atomic representation planner "
                             "selected a word compare-exchange for typed storage.");
                auto expected = _emit_value(values[0]->value());
                auto desired = _emit_value(values[1]->value());
                auto result = _builder.createOp(
                    spv::Op::OpAtomicCompareExchange, uint_type,
                    {ptr, scope, semantics_equal, semantics_unequal,
                     to_word_bits(desired), to_word_bits(expected)});
                id = from_word_bits(result);
                break;
            }
            case SpirvFloatAtomicImplementation::WORD_CAS: {
                LUISA_ASSERT(uses_word_storage_buffer,
                             "SPIR-V float atomic representation planner "
                             "selected a word CAS loop for typed storage.");
                id = _emit_float_atomic_cas_loop(
                    ptr, _emit_value(values[0]->value()), type, uint_type,
                    inst->op(), scope, semantics, semantics, semantics);
                break;
            }
            case SpirvFloatAtomicImplementation::NATIVE_EXCHANGE: {
                LUISA_ASSERT(!uses_word_storage_buffer,
                             "SPIR-V native float exchange requires typed storage.");
                auto is_float64 = bit_width == 64u;
                // Float64 exchange is negotiated only for buffers; the planner already
                // rejected shared float64 atomics as an unavailable operation.
                _require_target_feature(
                    is_float64 ?
                        target_feature::shader_buffer_float64_atomics :
                        storage == SpirvFloatAtomicStorage::BUFFER ?
                            target_feature::shader_buffer_float32_atomics :
                            target_feature::shader_shared_float32_atomics,
                    is_float64 ?
                        _target_features.shader_buffer_float64_atomics :
                        storage == SpirvFloatAtomicStorage::BUFFER ?
                            _target_features.shader_buffer_float32_atomics :
                            _target_features.shader_shared_float32_atomics);
                id = _builder.createOp(
                    spv::Op::OpAtomicExchange, type,
                    {ptr, scope, semantics,
                     _emit_value(values[0]->value())});
                break;
            }
            case SpirvFloatAtomicImplementation::NATIVE_ADD: {
                LUISA_ASSERT(!uses_word_storage_buffer,
                             "SPIR-V native float add requires typed storage.");
                auto is_float64 = bit_width == 64u;
                // Float64 add is negotiated only for buffers (shared float64 atomics are
                // rejected by the planner as an unavailable operation).
                _require_target_feature(
                    is_float64 ?
                        target_feature::shader_buffer_float64_atomic_add :
                        storage == SpirvFloatAtomicStorage::BUFFER ?
                            target_feature::shader_buffer_float32_atomic_add :
                            target_feature::shader_shared_float32_atomic_add,
                    is_float64 ?
                        _target_features.shader_buffer_float64_atomic_add :
                        storage == SpirvFloatAtomicStorage::BUFFER ?
                            _target_features.shader_buffer_float32_atomic_add :
                            _target_features.shader_shared_float32_atomic_add);
                auto value = _emit_value(values[0]->value());
                if (inst->op() == xir::AtomicOp::FETCH_SUB) {
                    value = _builder.createUnaryOp(
                        spv::Op::OpFNegate, type, value);
                }
                _builder.addExtension(
                    spv::E_SPV_EXT_shader_atomic_float_add);
                _builder.addCapability(
                    is_float64 ?
                        spv::Capability::AtomicFloat64AddEXT :
                        spv::Capability::AtomicFloat32AddEXT);
                id = _builder.createOp(
                    spv::Op::OpAtomicFAddEXT, type,
                    {ptr, scope, semantics, value});
                break;
            }
            case SpirvFloatAtomicImplementation::NATIVE_MIN_MAX: {
                LUISA_ASSERT(!uses_word_storage_buffer,
                             "SPIR-V native float min/max requires typed storage.");
                _require_target_feature(
                    storage == SpirvFloatAtomicStorage::BUFFER ?
                        target_feature::shader_buffer_float32_atomic_min_max :
                        target_feature::shader_shared_float32_atomic_min_max,
                    storage == SpirvFloatAtomicStorage::BUFFER ?
                        _target_features.shader_buffer_float32_atomic_min_max :
                        _target_features.shader_shared_float32_atomic_min_max);
                _builder.addExtension(
                    spv::E_SPV_EXT_shader_atomic_float_min_max);
                _builder.addCapability(
                    spv::Capability::AtomicFloat32MinMaxEXT);
                auto op = inst->op() == xir::AtomicOp::FETCH_MIN ?
                              spv::Op::OpAtomicFMinEXT :
                              spv::Op::OpAtomicFMaxEXT;
                id = _builder.createOp(
                    op, type,
                    {ptr, scope, semantics,
                     _emit_value(values[0]->value())});
                break;
            }
            case SpirvFloatAtomicImplementation::UNSUPPORTED_WIDTH:
                LUISA_ERROR_WITH_LOCATION(
                    "Vulkan XIR-to-SPIR-V float atomics support float32 and "
                    "float64 only; {}-bit {} is unsupported.",
                    bit_width, xir::to_string(inst->op()));
            case SpirvFloatAtomicImplementation::UNSUPPORTED_OPERATION:
                LUISA_ERROR_WITH_LOCATION(
                    "Unsupported SPIR-V float atomic operation {}.",
                    xir::to_string(inst->op()));
            case SpirvFloatAtomicImplementation::UNSUPPORTED_REPRESENTATION:
                LUISA_ERROR_WITH_LOCATION(
                    "Vulkan XIR-to-SPIR-V cannot implement shared {}-bit "
                    "compare-exchange: OpAtomicCompareExchange accepts integer "
                    "values, and this shared allocation is not represented as "
                    "integer words.",
                    bit_width);
            case SpirvFloatAtomicImplementation::UNSUPPORTED_EXTENSION:
                LUISA_ERROR_WITH_LOCATION(
                    "Vulkan XIR-to-SPIR-V cannot lower float64 atomic {}: "
                    "SPIR-V has no float compare-exchange at any width, and "
                    "Vulkan logical addressing forbids the pointer bit-cast "
                    "that a 64-bit integer alias of a typed float64 element "
                    "would need. The float64 min/max form of "
                    "SPV_EXT_shader_atomic_float_min_max is not negotiated by "
                    "this backend. Use Buffer<uint64_t> with explicit double "
                    "bit-casts, or restructure the reduction.",
                    xir::to_string(inst->op()));
            case SpirvFloatAtomicImplementation::UNSUPPORTED_FEATURE: {
                auto feature = [&]() noexcept -> luisa::string_view {
                    if (bit_width == 64u) {
                        auto buffer_storage =
                            storage == SpirvFloatAtomicStorage::BUFFER;
                        auto add = inst->op() == xir::AtomicOp::FETCH_ADD ||
                                   inst->op() == xir::AtomicOp::FETCH_SUB;
                        return buffer_storage ?
                                   (add ? "shaderBufferFloat64AtomicAdd" :
                                          "shaderBufferFloat64Atomics") :
                                   (add ? "shaderSharedFloat64AtomicAdd" :
                                          "shaderSharedFloat64Atomics");
                    }
                    switch (inst->op()) {
                        case xir::AtomicOp::EXCHANGE:
                            return "shaderSharedFloat32Atomics";
                        case xir::AtomicOp::FETCH_ADD:
                        case xir::AtomicOp::FETCH_SUB:
                            return "shaderSharedFloat32AtomicAdd";
                        case xir::AtomicOp::FETCH_MIN:
                        case xir::AtomicOp::FETCH_MAX:
                            return "shaderSharedFloat32AtomicMinMax";
                        default: return "unknown";
                    }
                }();
                LUISA_ERROR_WITH_LOCATION(
                    "Vulkan {} float{}-bit atomic {} requires the enabled "
                    "{} feature.",
                    storage == SpirvFloatAtomicStorage::BUFFER ? "buffer" : "shared",
                    bit_width, xir::to_string(inst->op()), feature);
            }
        }
        LUISA_ASSERT(id != spv::NoResult,
                     "Failed to emit float atomic op.");
        _value_map.emplace(inst, id);
        return;
    }

    if (t->is_int64() || t->is_uint64()) {
        switch (pointer_storage) {
            case spv::StorageClass::StorageBuffer:
                _require_target_feature(
                    target_feature::shader_buffer_int64_atomics,
                    _target_features.shader_buffer_int64_atomics);
                break;
            case spv::StorageClass::Workgroup:
                _require_target_feature(
                    target_feature::shader_shared_int64_atomics,
                    _target_features.shader_shared_int64_atomics);
                break;
            default:
                LUISA_ERROR_WITH_LOCATION(
                    "SPIR-V int64 atomic {} uses unsupported storage class {}. "
                    "Only StorageBuffer and Workgroup have explicit Vulkan "
                    "feature contracts.",
                    xir::to_string(inst->op()),
                    static_cast<uint32_t>(pointer_storage));
        }
        _builder.addCapability(spv::Capability::Int64Atomics);
    }

    switch (inst->op()) {
        case xir::AtomicOp::EXCHANGE: {
            auto val = _emit_value(values[0]->value());
            if (uses_word_storage_buffer) {
                id = emit_word_atomic(spv::Op::OpAtomicExchange, val);
            } else {
                id = _builder.createOp(spv::Op::OpAtomicExchange, type, {ptr, scope, semantics, val});
            }
            break;
        }
        case xir::AtomicOp::COMPARE_EXCHANGE: {
            auto expected = _emit_value(values[0]->value());
            auto desired = _emit_value(values[1]->value());
            if (uses_word_storage_buffer) {
                auto result = _builder.createOp(
                    spv::Op::OpAtomicCompareExchange, uint_type,
                    {ptr, scope, semantics_equal, semantics_unequal,
                     to_word_bits(desired), to_word_bits(expected)});
                id = from_word_bits(result);
            } else {
                id = _builder.createOp(spv::Op::OpAtomicCompareExchange, type,
                                       {ptr, scope, semantics_equal, semantics_unequal, desired, expected});
            }
            break;
        }
        case xir::AtomicOp::FETCH_ADD: {
            auto val = _emit_value(values[0]->value());
            if (uses_word_storage_buffer) {
                id = emit_word_atomic(spv::Op::OpAtomicIAdd, val);
            } else {
                id = _builder.createOp(spv::Op::OpAtomicIAdd, type, {ptr, scope, semantics, val});
            }
            break;
        }
        case xir::AtomicOp::FETCH_SUB: {
            auto val = _emit_value(values[0]->value());
            if (uses_word_storage_buffer) {
                id = emit_word_atomic(spv::Op::OpAtomicISub, val);
            } else {
                id = _builder.createOp(spv::Op::OpAtomicISub, type, {ptr, scope, semantics, val});
            }
            break;
        }
        case xir::AtomicOp::FETCH_AND: {
            auto val = _emit_value(values[0]->value());
            id = uses_word_storage_buffer ?
                     emit_word_atomic(spv::Op::OpAtomicAnd, val) :
                     _builder.createOp(spv::Op::OpAtomicAnd, type, {ptr, scope, semantics, val});
            break;
        }
        case xir::AtomicOp::FETCH_OR: {
            auto val = _emit_value(values[0]->value());
            id = uses_word_storage_buffer ?
                     emit_word_atomic(spv::Op::OpAtomicOr, val) :
                     _builder.createOp(spv::Op::OpAtomicOr, type, {ptr, scope, semantics, val});
            break;
        }
        case xir::AtomicOp::FETCH_XOR: {
            auto val = _emit_value(values[0]->value());
            id = uses_word_storage_buffer ?
                     emit_word_atomic(spv::Op::OpAtomicXor, val) :
                     _builder.createOp(spv::Op::OpAtomicXor, type, {ptr, scope, semantics, val});
            break;
        }
        case xir::AtomicOp::FETCH_MIN: {
            auto val = _emit_value(values[0]->value());
            if (t->is_int()) {
                id = uses_word_storage_buffer ?
                         emit_word_atomic(spv::Op::OpAtomicSMin, val) :
                         _builder.createOp(spv::Op::OpAtomicSMin, type, {ptr, scope, semantics, val});
            } else if (t->is_uint()) {
                id = uses_word_storage_buffer ?
                         emit_word_atomic(spv::Op::OpAtomicUMin, val) :
                         _builder.createOp(spv::Op::OpAtomicUMin, type, {ptr, scope, semantics, val});
            } else {
                LUISA_NOT_IMPLEMENTED("SPIR-V atomic min for type {}.", t->description());
            }
            break;
        }
        case xir::AtomicOp::FETCH_MAX: {
            auto val = _emit_value(values[0]->value());
            if (t->is_int()) {
                id = uses_word_storage_buffer ?
                         emit_word_atomic(spv::Op::OpAtomicSMax, val) :
                         _builder.createOp(spv::Op::OpAtomicSMax, type, {ptr, scope, semantics, val});
            } else if (t->is_uint()) {
                id = uses_word_storage_buffer ?
                         emit_word_atomic(spv::Op::OpAtomicUMax, val) :
                         _builder.createOp(spv::Op::OpAtomicUMax, type, {ptr, scope, semantics, val});
            } else {
                LUISA_NOT_IMPLEMENTED("SPIR-V atomic max for type {}.", t->description());
            }
            break;
        }
    }
    LUISA_ASSERT(id != spv::NoResult, "Failed to emit atomic op.");
    _value_map.emplace(inst, id);
}

spv::Id SpirvCodegenEntry::_load_texture(spv::Id tex_var) noexcept {
    auto tex_type = _builder.getTypeId(tex_var);
    auto pointee_type = _builder.getContainedTypeId(tex_type);
    if (_builder.isArrayType(pointee_type)) {
        auto image_ptr = _create_access_chain(spv::StorageClass::UniformConstant, tex_var, {_builder.makeUintConstant(0u)});
        return _builder.createLoad(image_ptr, spv::NoPrecision);
    }
    return _builder.createLoad(tex_var, spv::NoPrecision);
}

void SpirvCodegenEntry::_emit_ray_query_traversal_to_completion(
    spv::Id ray_query) noexcept {
    // OpRayQueryProceedKHR returns false only after traversal completes. A
    // committed intersection observed while it still returns true is merely
    // the closest hit recorded so far, not necessarily the final closest hit.
    // Direct surface tracing forces triangles opaque and skips AABBs, so no
    // candidate-side action is required; repeatedly proceeding is sufficient.
    auto *header = _create_physical_block();
    auto *body = _create_physical_block();
    auto *continue_block = _create_physical_block();
    auto *merge = _create_physical_block();
    _builder.createBranch(false, header);

    _set_current_tail(header);
    _builder.createLoopMerge(
        merge, continue_block,
        spv::LoopControlMask::MaskNone, {});
    _builder.createBranch(false, body);

    _set_current_tail(body);
    auto incomplete = _builder.createOp(
        spv::Op::OpRayQueryProceedKHR,
        _builder.makeBoolType(),
        std::vector<spv::Id>{ray_query});
    _builder.createConditionalBranch(
        incomplete, continue_block, merge);

    _set_current_tail(continue_block);
    _builder.createBranch(false, header);
    _set_current_tail(merge);
}

bool SpirvCodegenEntry::_bindless_index_is_nonuniform(
    const xir::Value *index,
    xir::BindlessResourceAccess access) const noexcept {
    // `uniform` is an explicit frontend promise. When it is absent, the
    // analysis may still prove uniformity and avoid descriptor-indexing
    // decorations without changing semantics.
    return !access.uniform && !_uniformity.is_uniform(index);
}

spv::Id SpirvCodegenEntry::_load_bindless_slot_word(
    spv::Id bindless_array, spv::Id slot_index,
    uint32_t stride_words, uint32_t field_word,
    bool nonuniform) noexcept {
    LUISA_ASSERT(stride_words != 0u && field_word < stride_words,
                 "Invalid SPIR-V bindless slot word layout ({}, {}).",
                 stride_words, field_word);
    auto uint_type = _builder.makeUintType(32);
    slot_index = _ensure_type(slot_index, uint_type);
    auto word = slot_index;
    if (stride_words != 1u) {
        word = _builder.createBinOp(
            spv::Op::OpIMul, uint_type, word,
            _builder.makeUintConstant(stride_words));
    }
    if (field_word != 0u) {
        word = _builder.createBinOp(
            spv::Op::OpIAdd, uint_type, word,
            _builder.makeUintConstant(field_word));
    }
    auto ptr = _create_access_chain(
        _builder.getStorageClass(bindless_array), bindless_array,
        {_builder.makeUintConstant(0u), word}, nonuniform);
    auto value = _builder.createLoad(ptr, spv::NoPrecision);
    if (nonuniform) {
        _builder.addDecoration(value, spv::Decoration::NonUniformEXT);
    }
    return value;
}

spv::Id SpirvCodegenEntry::_resolve_bindless_heap_buffer(
    const BindlessBufferBinding &binding,
    BindlessHeapWidth width) noexcept {
    LUISA_ASSERT(binding.descriptor_index != spv::NoResult,
                 "SPIR-V bindless buffer binding has no descriptor index.");
    if (_current_xir_block != nullptr) {
        for (const auto &entry : _block_bindless_heap_access_chains) {
            if (entry.descriptor_index == binding.descriptor_index &&
                entry.width == width &&
                entry.nonuniform == binding.nonuniform) {
                return entry.buffer;
            }
        }
    }
    spv::Id heap = spv::NoResult;
    switch (width) {
        case BindlessHeapWidth::U1:
            LUISA_ASSERT(_buffer_heap_id != spv::NoResult,
                         "SPIR-V buffer heap not bound.");
            heap = _buffer_heap_id;
            break;
        case BindlessHeapWidth::U2:
            heap = _ensure_buffer_heap_u2();
            break;
        case BindlessHeapWidth::U4:
            heap = _ensure_buffer_heap_u4();
            break;
    }
    auto *saved = _builder.getBuildPoint();
    if (binding.heap_access_block) { _builder.setBuildPoint(binding.heap_access_block); }
    auto buffer = _create_access_chain(
        _builder.getStorageClass(heap), heap,
        {binding.descriptor_index}, binding.nonuniform);
    if (binding.heap_access_block) { _builder.setBuildPoint(saved); }
    if (_current_xir_block != nullptr) {
        _block_bindless_heap_access_chains.push_back(
            {binding.descriptor_index, width, binding.nonuniform, buffer});
    }
    return buffer;
}

SpirvCodegenEntry::BindlessBufferBinding
SpirvCodegenEntry::_load_bindless_buffer_binding(
    spv::Id bindless_array, const xir::Value *slot,
    xir::BindlessResourceAccess access) noexcept {
    auto uint_type = _builder.makeUintType(32);
    auto nonuniform = _bindless_index_is_nonuniform(slot, access);
    _require_storage_buffer_array_indexing(nonuniform);
    if (_current_xir_block != nullptr) {
        for (const auto &entry : _block_bindless_buffer_bindings) {
            if (entry.bindless_array == bindless_array &&
                entry.slot == slot &&
                entry.nonuniform == nonuniform) {
                return entry.binding;
            }
        }
    }
    auto slot_index = _ensure_type(_emit_value(slot), uint_type);
    // The descriptor index lives in the *metadata* record, not in the slot
    // record of the indices buffer: that record is 3 words for a MULTIPLE array,
    // 4 for a BUFFER_ONLY one and 1 for a texture-only one, so a single shader
    // access could not serve them all. Reading the index from the metadata makes
    // typed and untyped buffer access - and every array kind - share one layout.
    auto descriptor_index = _load_bindless_buffer_metadata(
        bindless_array, slot_index,
        StorageBufferMetadataField::TYPED_DESCRIPTOR_INDEX,
        uint_type);
    if (nonuniform) {
        _builder.addDecoration(descriptor_index, spv::Decoration::NonUniformEXT);
    }
    BindlessBufferBinding binding{slot_index, descriptor_index, nonuniform};
    if (_current_xir_block != nullptr) {
        _block_bindless_buffer_bindings.push_back(
            {bindless_array, slot, nonuniform, binding});
    }
    return binding;
}

SpirvCodegenEntry::BindlessTextureBinding
SpirvCodegenEntry::_load_bindless_texture_binding(
    spv::Id bindless_array, const xir::Value *slot,
    bool is_2d, xir::BindlessResourceAccess access) noexcept {
    auto uint_type = _builder.makeUintType(32);
    auto slot_index = _ensure_type(_emit_value(slot), uint_type);
    auto nonuniform = _bindless_index_is_nonuniform(slot, access);
    _require_sampled_image_array_indexing(nonuniform);
    auto packed = _load_bindless_slot_word(
        bindless_array, slot_index,
        access.typed ? 1u : 3u,
        access.typed ? 0u : (is_2d ? 1u : 2u),
        nonuniform);
    auto texture_index = _builder.createBinOp(
        spv::Op::OpBitwiseAnd, uint_type, packed,
        _builder.makeUintConstant(0x0fffffffu));
    auto heap = is_2d ? _tex2d_heap_id : _tex3d_heap_id;
    LUISA_ASSERT(heap != spv::NoResult,
                 "SPIR-V {} texture heap not bound.",
                 is_2d ? "2D" : "3D");
    auto texture_ptr = _create_access_chain(
        spv::StorageClass::UniformConstant, heap,
        {texture_index}, nonuniform);
    auto image = _builder.createLoad(texture_ptr, spv::NoPrecision);
    if (nonuniform) {
        _builder.addDecoration(image, spv::Decoration::NonUniformEXT);
    }
    return {image, packed, nonuniform};
}

void SpirvCodegenEntry::_emit_resource_query_inst(const xir::ResourceQueryInst *inst) noexcept {
    auto type = _convert_type(inst->type(), Usage::READ);
    spv::Id id = spv::NoResult;

    struct LoadedSampler {
        spv::Id id;
        bool nonuniform;
    };
    auto load_sampler = [&](spv::Id index, bool dynamically_indexed, bool nonuniform) noexcept -> LoadedSampler {
        LUISA_ASSERT(!_properties.empty() &&
                         _properties.front().type == ShaderVariableType::SamplerHeap &&
                         _property_ids.size() > 1u && _property_ids[1] != spv::NoResult,
                     "SPIR-V fixed 16-entry sampler heap is not bound.");
        if (dynamically_indexed) {
            _require_sampled_image_array_indexing(nonuniform);
        }
        auto sampler_ptr = _create_access_chain(
            spv::StorageClass::UniformConstant, _property_ids[1], {index}, nonuniform);
        auto sampler = _builder.createLoad(sampler_ptr, spv::NoPrecision);
        if (nonuniform) { _builder.addDecoration(sampler, spv::Decoration::NonUniformEXT); }
        return {sampler, nonuniform};
    };
    auto load_configured_sampler = [&](const xir::Value *filter_value,
                                       const xir::Value *address_value) noexcept -> LoadedSampler {
        LUISA_ASSERT(
            filter_value != nullptr &&
                spirv_sampler_selector_type_supported(
                    filter_value->type()),
            "SPIR-V dialect validation failed to reject an invalid texture "
            "sampler filter selector type.");
        LUISA_ASSERT(
            address_value != nullptr &&
                spirv_sampler_selector_type_supported(
                    address_value->type()),
            "SPIR-V dialect validation failed to reject an invalid texture "
            "sampler address selector type.");
        auto filter_decode =
            decode_spirv_sampler_selector_constant(filter_value);
        auto address_decode =
            decode_spirv_sampler_selector_constant(address_value);
        LUISA_ASSERT(filter_decode.succeeded(),
                     "SPIR-V dialect validation failed to reject an invalid "
                     "texture sampler filter selector: {}",
                     filter_decode.diagnostic);
        LUISA_ASSERT(address_decode.succeeded(),
                     "SPIR-V dialect validation failed to reject an invalid "
                     "texture sampler address selector: {}",
                     address_decode.diagnostic);
        auto filter_constant = filter_decode.value;
        auto address_constant = address_decode.value;
        switch (plan_spirv_sampler_filter(
            filter_constant.has_value(), filter_constant.value_or(0u),
            _target_features.sampler_anisotropy)) {
            case SpirvSamplerFilterPlan::SUPPORTED:
                break;
            case SpirvSamplerFilterPlan::INVALID_SELECTOR:
                LUISA_ASSERT(
                    false,
                    "SPIR-V dialect validation failed to reject texture "
                    "sampler filter selector {} outside [0, {}).",
                    *filter_constant,
                    spirv_configured_sampler_selector_count);
            case SpirvSamplerFilterPlan::REQUIRES_ANISOTROPY:
                LUISA_ASSERT(
                    false,
                    "SPIR-V target preflight failed to reject a texture "
                    "sampler filter that may select ANISOTROPIC without "
                    "samplerAnisotropy enabled.");
        }
        if (!filter_constant.has_value() ||
            *filter_constant ==
                spirv_configured_sampler_selector_max) {
            _require_target_feature(
                target_feature::sampler_anisotropy,
                _target_features.sampler_anisotropy);
        }
        if (address_constant &&
            *address_constant >=
                spirv_configured_sampler_selector_count) {
            LUISA_ASSERT(
                false,
                "SPIR-V dialect validation failed to reject texture sampler "
                "address selector {} outside [0, {}).",
                *address_constant,
                spirv_configured_sampler_selector_count);
        }
        if (filter_constant && address_constant) {
            auto index = *address_constant *
                             spirv_configured_sampler_selector_count +
                         *filter_constant;
            LUISA_ASSERT(
                index < spirv_configured_sampler_heap_size,
                "SPIR-V sampler selector planning produced index {} outside "
                "the fixed {}-entry heap.",
                index, spirv_configured_sampler_heap_size);
            return load_sampler(_builder.makeUintConstant(index), false, false);
        }
        auto uint_type = _builder.makeUintType(32);
        auto emit_bounded_selector =
            [&](const xir::Value *value,
                luisa::optional<uint32_t> constant,
                luisa::string_view name) noexcept -> spv::Id {
            if (constant) {
                LUISA_ASSERT(
                    *constant < spirv_configured_sampler_selector_count,
                    "SPIR-V dialect validation failed to reject texture "
                    "sampler {} selector {} outside [0, {}).",
                    name, *constant,
                    spirv_configured_sampler_selector_count);
                return _builder.makeUintConstant(*constant);
            }

            LUISA_ASSERT(
                spirv_sampler_selector_type_supported(value->type()),
                "SPIR-V dialect validation failed to reject an invalid "
                "dynamic texture sampler {} selector type.",
                name);
            auto selector = _emit_value(value);
            auto selector_type = _builder.getTypeId(selector);
            LUISA_ASSERT(
                selector_type == uint_type,
                "SPIR-V sampler {} selector emission is not uint32.",
                name);
            auto maximum = _builder.makeUintConstant(
                spirv_configured_sampler_selector_max);
            auto bool_type = _builder.makeBoolType();
            auto above_maximum = _builder.createBinOp(
                spv::Op::OpUGreaterThan,
                bool_type, selector, maximum);
            return _builder.createTriOp(
                spv::Op::OpSelect, uint_type,
                above_maximum, maximum, selector);
        };
        auto filter = emit_bounded_selector(
            filter_value, filter_constant, "filter");
        auto address = emit_bounded_selector(
            address_value, address_constant, "address");
        // The fixed heap is address-major and filter-minor: 4 x 4 entries.
        auto address_base = _builder.createBinOp(
            spv::Op::OpIMul, uint_type, address,
            _builder.makeUintConstant(
                spirv_configured_sampler_selector_count));
        auto index = _builder.createBinOp(spv::Op::OpIAdd, uint_type, address_base, filter);
        auto nonuniform = !_uniformity.is_uniform(filter_value) ||
                          !_uniformity.is_uniform(address_value);
        return load_sampler(index, true, nonuniform);
    };
    auto emit_texture_sample = [&](spv::Id image, LoadedSampler sampler,
                                   bool image_nonuniform, size_t uv_operand,
                                   SpirvTextureSampleOpInfo info,
                                   spv::Id gradient_scale) noexcept -> spv::Id {
        auto image_type = _builder.getTypeId(image);
        auto sampled_image_type = _builder.makeSampledImageType(image_type, "sampled_image");
        auto sampled_image = _builder.createOp(
            spv::Op::OpSampledImage, sampled_image_type, {image, sampler.id});
        if (image_nonuniform || sampler.nonuniform) {
            _builder.addDecoration(sampled_image, spv::Decoration::NonUniformEXT);
        }
        spv::Builder::TextureParameters params{};
        params.sampler = sampled_image;
        params.coords = _emit_value(inst->operand(uv_operand));
        if (info.explicit_lod) {
            params.lod = _emit_value(inst->operand(uv_operand + 1u));
        } else if (info.gradients) {
            params.gradX = _emit_value(inst->operand(uv_operand + 1u));
            params.gradY = _emit_value(inst->operand(uv_operand + 2u));
            if (gradient_scale != spv::NoResult) {
                params.gradX = _builder.createBinOp(
                    spv::Op::OpVectorTimesScalar,
                    _builder.getTypeId(params.gradX), params.gradX,
                    gradient_scale);
                params.gradY = _builder.createBinOp(
                    spv::Op::OpVectorTimesScalar,
                    _builder.getTypeId(params.gradY), params.gradY,
                    gradient_scale);
            }
            if (info.lod_clamp) {
                _require_target_feature(
                    target_feature::shader_resource_min_lod,
                    _target_features.shader_resource_min_lod);
                params.lodClamp = _emit_value(inst->operand(uv_operand + 3u));
            }
        }
        // Plain samples use implicit derivatives only in the fragment stage.
        // Compute and vertex stages keep explicit LOD zero relative to the view.
        auto no_implicit = !_raster || _raster->info.vertex();
        if (!no_implicit && !info.explicit_lod && !info.gradients && (image_nonuniform || sampler.nonuniform)) {
            // Derive coordinates in the converged quad. The selected image
            // and sampler may differ between lanes, so supply explicit Grad.
            auto coord_type = _builder.getTypeId(params.coords);
            params.gradX = _builder.createUnaryOp(spv::Op::OpDPdx, coord_type, params.coords);
            params.gradY = _builder.createUnaryOp(spv::Op::OpDPdy, coord_type, params.coords);
        }
        return _builder.createTextureCall(
            spv::NoPrecision, type, false, false, false, false, no_implicit,
            params, spv::ImageOperandsMask::MaskNone);
    };

    switch (inst->op()) {
        case xir::ResourceQueryOp::ACCEL_SIZE: {
            auto instance_buffer = _resolve_accel_instance_buffer(inst->operand(0));
            id = _builder.createArrayLength(instance_buffer, 0u, 32u);
            // Native accel instance descriptors use the untyped uint32 word
            // ABI; one MeshInst record occupies 64 bytes (16 words).
            id = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, _builder.makeUintType(32u), id,
                _builder.makeUintConstant(4u));
            if (inst->type()->is_uint64()) {
                id = _builder.createUnaryOp(spv::Op::OpUConvert, type, id);
            }
            break;
        }
        case xir::ResourceQueryOp::BUFFER_SIZE: {
            auto buffer = _emit_value(inst->operand(0));
            if (_direct_buffer_metadata_indices.contains(buffer)) {
                auto bytes = _load_direct_buffer_metadata(
                    buffer, StorageBufferMetadataField::LOGICAL_SIZE_BYTES,
                    type);
                auto element_type = inst->operand(0)->type()->element();
                LUISA_ASSERT(element_type != nullptr && element_type->size() != 0u,
                             "SPIR-V direct buffer size query requires a sized element type.");
                auto stride_bytes = element_type->size();
                if (stride_bytes == 1u) {
                    id = bytes;
                } else if ((stride_bytes & (stride_bytes - 1u)) == 0u) {
                    uint32_t shift = 0u;
                    for (auto s = stride_bytes; s > 1u; s >>= 1u) { ++shift; }
                    auto shift_id = inst->type()->is_uint64() ?
                                        _builder.makeUint64Constant(shift) :
                                        _builder.makeUintConstant(shift);
                    id = _builder.createBinOp(
                        spv::Op::OpShiftRightLogical, type, bytes, shift_id);
                } else {
                    auto stride = inst->type()->is_uint64() ?
                                      _builder.makeUint64Constant(stride_bytes) :
                                      _builder.makeUintConstant(
                                          static_cast<uint32_t>(stride_bytes));
                    id = _builder.createBinOp(
                        spv::Op::OpUDiv, type, bytes, stride);
                }
                break;
            }
            auto len = _builder.createArrayLength(buffer, 0u, 32u);
            if (inst->type()->is_uint64()) {
                len = _builder.createUnaryOp(spv::Op::OpUConvert, type, len);
            }
            auto buffer_type = inst->operand(0)->type();
            if (_buffer_uses_word_storage(buffer_type)) {
                auto element_type = buffer_type->element();
                LUISA_ASSERT(element_type != nullptr && element_type->size() != 0u,
                             "SPIR-V word-storage buffer size query requires a sized element type.");
                auto stride_bytes = element_type->size();
                if ((stride_bytes & (stride_bytes - 1u)) == 0u) {
                    uint32_t stride_shift = 0u;
                    for (auto s = stride_bytes; s > 1u; s >>= 1u) { ++stride_shift; }
                    if (stride_shift == 2u) {
                        id = len;
                    } else if (stride_shift > 2u) {
                        auto shift_id = inst->type()->is_uint64() ?
                                            _builder.makeUint64Constant(stride_shift - 2u) :
                                            _builder.makeUintConstant(stride_shift - 2u);
                        id = _builder.createBinOp(
                            spv::Op::OpShiftRightLogical, type, len, shift_id);
                    } else {
                        auto shift_id = inst->type()->is_uint64() ?
                                            _builder.makeUint64Constant(2u - stride_shift) :
                                            _builder.makeUintConstant(2u - stride_shift);
                        id = _builder.createBinOp(
                            spv::Op::OpShiftLeftLogical, type, len, shift_id);
                    }
                    break;
                }
                auto four = inst->type()->is_uint64() ?
                                _builder.makeUint64Constant(4u) :
                                _builder.makeUintConstant(4u);
                auto stride = inst->type()->is_uint64() ?
                                  _builder.makeUint64Constant(stride_bytes) :
                                  _builder.makeUintConstant(static_cast<uint32_t>(stride_bytes));
                len = _builder.createBinOp(spv::Op::OpIMul, type, len, four);
                len = _builder.createBinOp(spv::Op::OpUDiv, type, len, stride);
            }
            id = len;
            break;
        }
        case xir::ResourceQueryOp::BYTE_BUFFER_SIZE: {
            auto buffer = _emit_value(inst->operand(0));
            if (_direct_buffer_metadata_indices.contains(buffer)) {
                id = _load_direct_buffer_metadata(
                    buffer, StorageBufferMetadataField::LOGICAL_SIZE_BYTES,
                    type);
                break;
            }
            auto len = _builder.createArrayLength(buffer, 0u, 32u);
            if (inst->type()->is_uint64()) {
                len = _builder.createUnaryOp(spv::Op::OpUConvert, type, len);
            }
            auto four = inst->type()->is_uint64() ?
                            _builder.makeUint64Constant(4u) :
                            _builder.makeUintConstant(4u);
            id = _builder.createBinOp(spv::Op::OpIMul, type, len, four);
            break;
        }
        case xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE:
        case xir::ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE: {
            auto bindless_array = _emit_value(inst->operand(0));
            auto slot_index = _emit_value(inst->operand(1));
            if (inst->bindless_access().typed) {
                id = _load_bindless_slot_word(
                    bindless_array, slot_index, 4u, 2u, false);
                id = _ensure_type(id, type);
            } else {
                id = _load_bindless_buffer_metadata(
                    bindless_array, slot_index,
                    StorageBufferMetadataField::LOGICAL_SIZE_BYTES, type);
            }
            if (inst->op() == xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE) {
                auto stride = _ensure_type(_emit_value(inst->operand(2)), type);
                id = _builder.createBinOp(
                    spv::Op::OpUDiv, type, id, stride);
            }
            break;
        }
        case xir::ResourceQueryOp::BUFFER_DEVICE_ADDRESS: {
            LUISA_ASSERT(
                _runtime_target_plan_installed &&
                    _runtime_target_plan.uses_buffer_device_address,
                "SPIR-V buffer device-address query escaped runtime target preflight.");
            _require_target_feature(
                target_feature::buffer_device_address,
                _target_features.buffer_device_address);
            auto buffer = _emit_value(inst->operand(0));
            id = _load_direct_buffer_metadata(
                buffer, StorageBufferMetadataField::DEVICE_ADDRESS, type);
            break;
        }
        case xir::ResourceQueryOp::BINDLESS_BUFFER_DEVICE_ADDRESS: {
            LUISA_ASSERT(
                _runtime_target_plan_installed &&
                    _runtime_target_plan.uses_buffer_device_address,
                "SPIR-V bindless buffer device-address query escaped runtime target preflight.");
            _require_target_feature(
                target_feature::buffer_device_address,
                _target_features.buffer_device_address);
            auto bindless_array = _emit_value(inst->operand(0));
            auto slot_index = _emit_value(inst->operand(1));
            id = _load_bindless_buffer_metadata(
                bindless_array, slot_index,
                StorageBufferMetadataField::DEVICE_ADDRESS, type);
            break;
        }
        case xir::ResourceQueryOp::TEXTURE2D_SIZE:
        case xir::ResourceQueryOp::TEXTURE3D_SIZE: {
            auto tex_array = _emit_value(inst->operand(0));
            auto tex = _load_texture(tex_array);
            _builder.addCapability(spv::Capability::ImageQuery);
            if (_is_storage_image_map.at(tex_array)) {
                id = _builder.createOp(spv::Op::OpImageQuerySize, type, std::vector<spv::Id>{tex});
            } else {
                id = _builder.createOp(spv::Op::OpImageQuerySizeLod, type, {tex, _builder.makeUintConstant(0u)});
            }
            break;
        }
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL: {
            auto is_2d = inst->op() == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE ||
                         inst->op() == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL;
            auto has_level = inst->op() == xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL ||
                             inst->op() == xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL;
            auto bindless_array = _emit_value(inst->operand(0));
            auto binding = _load_bindless_texture_binding(
                bindless_array, inst->operand(1), is_2d,
                inst->bindless_access());
            _builder.addCapability(spv::Capability::ImageQuery);
            auto uint_type = _builder.makeUintType(32);
            spv::Id lod = has_level ? _ensure_type(_emit_value(inst->operand(2)), uint_type) : _builder.makeUintConstant(0u);
            id = _builder.createOp(
                spv::Op::OpImageQuerySizeLod, type,
                {binding.image, lod});
            break;
        }
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE:
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL:
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD:
        case xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL:
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE:
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL:
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD:
        case xir::ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER:
        case xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER: {
            auto info = spirv_texture_sample_op_info(inst->op());
            LUISA_ASSERT(info.valid,
                         "Invalid SPIR-V texture-sampling operation {}.",
                         xir::to_string(inst->op()));
            auto uv_operand = info.direct ? 1u : 2u;
            spv::Id image = spv::NoResult;
            spv::Id gradient_scale = spv::NoResult;
            bool image_nonuniform = false;
            LoadedSampler sampler{};
            if (info.direct) {
                auto texture_type = inst->operand(0)->type();
                LUISA_ASSERT(texture_type != nullptr && texture_type->is_texture() &&
                                 texture_type->dimension() == (info.is_2d ? 2u : 3u),
                             "SPIR-V {} texture sample received resource type {}.",
                             info.is_2d ? "2D" : "3D",
                             texture_type == nullptr ? "<null>" : texture_type->description());
                auto texture = _emit_value(inst->operand(0));
                auto storage = _is_storage_image_map.find(texture);
                LUISA_ASSERT(storage != _is_storage_image_map.end(),
                             "SPIR-V texture binding kind was not recorded before sampling.");
                if (storage->second) {
                    LUISA_ERROR_WITH_LOCATION(
                        "SPIR-V direct texture sampling requires a sampled-image (read-only/SRV) "
                        "binding, but resource specialization selected a storage-image parameter.");
                }
                if (info.gradients) {
                    auto base_level = _load_direct_buffer_metadata(
                        texture, StorageBufferMetadataField::DESCRIPTOR_BIAS_BYTES,
                        _builder.makeUintType(32u));
                    auto base_float = _builder.createUnaryOp(
                        spv::Op::OpConvertUToF, _builder.makeFloatType(32u),
                        base_level);
                    gradient_scale = _builder.createBuiltinCall(
                        _builder.makeFloatType(32u), _glsl450,
                        GLSLstd450Exp2, std::vector<spv::Id>{base_float});
                }
                image = _load_texture(texture);
                sampler = load_configured_sampler(
                    inst->operand(inst->operand_count() - 2u),
                    inst->operand(inst->operand_count() - 1u));
            } else {
                auto uint_type = _builder.makeUintType(32);
                auto bindless_array = _emit_value(inst->operand(0));
                auto binding = _load_bindless_texture_binding(
                    bindless_array, inst->operand(1), info.is_2d,
                    inst->bindless_access());
                image = binding.image;
                image_nonuniform = binding.nonuniform;
                if (info.sampler_operands) {
                    sampler = load_configured_sampler(
                        inst->operand(inst->operand_count() - 2u),
                        inst->operand(inst->operand_count() - 1u));
                } else {
                    auto sampler_index = _builder.createBinOp(
                        spv::Op::OpShiftRightLogical, uint_type,
                        binding.packed,
                        _builder.makeUintConstant(28u));
                    sampler = load_sampler(sampler_index, true, image_nonuniform);
                }
            }
            id = emit_texture_sample(image, sampler, image_nonuniform,
                                     uv_operand, info, gradient_scale);
            break;
        }
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL_MOTION_BLUR:
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY_MOTION_BLUR:
            LUISA_ERROR_WITH_LOCATION(
                "SPIR-V motion-blur ray queries are unsupported: "
                "OpRayQueryInitializeKHR cannot represent the XIR time operand.");
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL:
        case xir::ResourceQueryOp::RAY_TRACING_QUERY_ANY: {
            _require_target_feature(target_feature::ray_query,
                                    _target_features.ray_query);
            _builder.addExtension(spv::E_SPV_KHR_ray_query);
            _builder.addCapability(spv::Capability::RayQueryKHR);
            auto accel_ptr = _emit_value(inst->operand(0));
            auto accel = _builder.createLoad(accel_ptr, spv::NoPrecision);
            auto ray = _emit_value(inst->operand(1));
            auto mask = _emit_value(inst->operand(2));
            auto float_type = _builder.makeFloatType(32);
            auto uint_type = _builder.makeUintType(32);
            auto vec3_type = _builder.makeVectorType(float_type, 3);
            auto extract_vec3_from_array_member = [&](uint32_t member_idx) {
                std::vector<spv::Id> comps;
                comps.reserve(3);
                for (uint32_t i = 0; i < 3; ++i) {
                    comps.push_back(_builder.createCompositeExtract(ray, float_type, std::vector<uint32_t>{member_idx, i}));
                }
                return _builder.createCompositeConstruct(vec3_type, comps);
            };
            auto ray_origin = extract_vec3_from_array_member(0);
            auto ray_t_min = _builder.createCompositeExtract(ray, float_type, 1);
            auto ray_dir = extract_vec3_from_array_member(2);
            auto ray_t_max = _builder.createCompositeExtract(ray, float_type, 3);
            auto rq_type = _builder.makeRayQueryType();
            auto rq_var = _builder.createVariable(spv::NoPrecision, spv::StorageClass::Function, rq_type, "rq");
            auto proceed_state = _builder.createVariable(
                spv::NoPrecision, spv::StorageClass::Function,
                _builder.makeBoolType(), "rq_proceed_state");
            _builder.createStore(_builder.makeBoolConstant(false), proceed_state);
            auto cached_t_max = _builder.createVariable(
                spv::NoPrecision, spv::StorageClass::Function,
                float_type, "rq_cached_tmax");
            _builder.createStore(ray_t_max, cached_t_max);
            auto cached_t_max_valid = _builder.createVariable(
                spv::NoPrecision, spv::StorageClass::Function,
                _builder.makeBoolType(), "rq_cached_tmax_valid");
            _builder.createStore(_builder.makeBoolConstant(true), cached_t_max_valid);
            auto is_query_all = inst->op() == xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL;
            auto ray_flags = _builder.makeUintConstant(
                is_query_all ?
                    static_cast<uint32_t>(spv::RayFlagsMask::MaskNone) :
                    static_cast<uint32_t>(
                        spv::RayFlagsMask::TerminateOnFirstHitKHR));
            _builder.createNoResultOp(spv::Op::OpRayQueryInitializeKHR, std::vector<spv::Id>{
                                                                            rq_var, accel, ray_flags, mask, ray_origin, ray_t_min, ray_dir, ray_t_max});
            auto [_, inserted] = _ray_query_states.emplace(
                rq_var, RayQueryState{ray, proceed_state, cached_t_max, cached_t_max_valid});
            LUISA_ASSERT(inserted,
                         "SPIR-V ray-query initialization state was registered twice.");
            id = rq_var;
            break;
        }
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST_MOTION_BLUR:
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY_MOTION_BLUR:
            LUISA_ERROR_WITH_LOCATION(
                "SPIR-V motion-blur ray tracing is unsupported: "
                "OpRayQueryInitializeKHR cannot represent the XIR time operand.");
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST:
        case xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY: {
            _require_target_feature(target_feature::ray_query,
                                    _target_features.ray_query);
            _builder.addExtension(spv::E_SPV_KHR_ray_query);
            _builder.addCapability(spv::Capability::RayQueryKHR);
            // Surface-only direct tracing uses SkipAABBsKHR. The SPIR-V
            // grammar requires RayTraversalPrimitiveCullingKHR for that flag;
            // in the Vulkan environment, VkPhysicalDeviceRayQueryFeaturesKHR::
            // rayQuery authorizes this capability for ray-query instructions.
            // Keep it local to the direct-trace path: generic traversal does
            // not use a primitive-culling ray flag and must not declare it.
            _builder.addCapability(
                spv::Capability::RayTraversalPrimitiveCullingKHR);
            auto accel_ptr = _emit_value(inst->operand(0));
            auto accel = _builder.createLoad(accel_ptr, spv::NoPrecision);
            auto ray = _emit_value(inst->operand(1));
            auto mask = _emit_value(inst->operand(2));
            auto float_type = _builder.makeFloatType(32);
            auto uint_type = _builder.makeUintType(32);
            auto vec3_type = _builder.makeVectorType(float_type, 3);
            auto extract_vec3_from_array_member = [&](uint32_t member_idx) {
                std::vector<spv::Id> comps;
                comps.reserve(3);
                for (uint32_t i = 0; i < 3; ++i) {
                    comps.push_back(_builder.createCompositeExtract(ray, float_type, std::vector<uint32_t>{member_idx, i}));
                }
                return _builder.createCompositeConstruct(vec3_type, comps);
            };
            auto ray_origin = extract_vec3_from_array_member(0);
            auto ray_t_min = _builder.createCompositeExtract(ray, float_type, 1);
            auto ray_dir = extract_vec3_from_array_member(2);
            auto ray_t_max = _builder.createCompositeExtract(ray, float_type, 3);
            auto rq_type = _builder.makeRayQueryType();
            auto rq_var = _builder.createVariable(spv::NoPrecision, spv::StorageClass::Function, rq_type, "rq");
            auto is_closest = inst->op() == xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST;
            auto surface_flags =
                spv::RayFlagsMask::OpaqueKHR |
                spv::RayFlagsMask::SkipAABBsKHR;
            auto any_hit_flags =
                surface_flags |
                spv::RayFlagsMask::TerminateOnFirstHitKHR |
                spv::RayFlagsMask::SkipClosestHitShaderKHR;
            auto ray_flags = _builder.makeUintConstant(
                static_cast<uint32_t>(is_closest ?
                                          surface_flags :
                                          any_hit_flags));
            _builder.createNoResultOp(spv::Op::OpRayQueryInitializeKHR, std::vector<spv::Id>{
                                                                            rq_var, accel, ray_flags, mask, ray_origin, ray_t_min, ray_dir, ray_t_max});
            if (is_closest) {
                _emit_ray_query_traversal_to_completion(rq_var);
            } else {
                // TerminateOnFirstHitKHR makes one proceed sufficient for the
                // direct any-hit query.
                _builder.createOp(
                    spv::Op::OpRayQueryProceedKHR,
                    _builder.makeBoolType(),
                    std::vector<spv::Id>{rq_var});
            }
            auto committed_intersection = _builder.makeIntConstant(1);
            auto committed_type = _builder.createOp(spv::Op::OpRayQueryGetIntersectionTypeKHR, uint_type,
                                                    std::vector<spv::IdImmediate>{
                                                        {true, rq_var},
                                                        {true, committed_intersection}});
            if (is_closest) {
                auto is_triangle_hit = _builder.createBinOp(spv::Op::OpIEqual, _builder.makeBoolType(),
                                                            committed_type, _builder.makeUintConstant(1u));
                auto result_type = type;
                auto result_var = _builder.createVariable(spv::NoPrecision, spv::StorageClass::Function, result_type, "trace_result");
                auto zero_result = _builder.makeNullConstant(result_type);
                _builder.createStore(zero_result, result_var);
                auto *true_block = _create_physical_block();
                auto *false_block = _create_physical_block();
                auto *merge_block = _create_physical_block();
                auto selection_merge = luisa::make_unique<spv::Instruction>(spv::Op::OpSelectionMerge);
                selection_merge->reserveOperands(2);
                selection_merge->addIdOperand(merge_block->getId());
                selection_merge->addImmediateOperand(spv::SelectionControlMask::MaskNone);
                _builder.getBuildPoint()->addInstruction(to_std_unique_ptr(std::move(selection_merge)));
                _builder.createConditionalBranch(is_triangle_hit, true_block, false_block);
                _set_current_tail(true_block);
                auto inst_idx = _builder.createOp(spv::Op::OpRayQueryGetIntersectionInstanceIdKHR, uint_type,
                                                  std::vector<spv::IdImmediate>{{true, rq_var}, {true, committed_intersection}});
                auto prim_idx = _builder.createOp(spv::Op::OpRayQueryGetIntersectionPrimitiveIndexKHR, uint_type,
                                                  std::vector<spv::IdImmediate>{{true, rq_var}, {true, committed_intersection}});
                auto bary = _builder.createOp(spv::Op::OpRayQueryGetIntersectionBarycentricsKHR, _builder.makeVectorType(float_type, 2),
                                              std::vector<spv::IdImmediate>{{true, rq_var}, {true, committed_intersection}});
                auto ray_t = _builder.createOp(spv::Op::OpRayQueryGetIntersectionTKHR, float_type,
                                               std::vector<spv::IdImmediate>{{true, rq_var}, {true, committed_intersection}});
                auto hit_result = _builder.createCompositeConstruct(result_type, {inst_idx, prim_idx, bary, ray_t});
                _builder.createStore(hit_result, result_var);
                _builder.createBranch(false, merge_block);
                _set_current_tail(false_block);
                auto no_hit_inst = _builder.makeUintConstant(0xFFFFFFFFu);
                auto vec2_type = _builder.makeVectorType(float_type, 2);
                auto no_hit_bary = _builder.createCompositeConstruct(vec2_type, {_builder.makeFloatConstant(0.0f), _builder.makeFloatConstant(0.0f)});
                auto no_hit_result = _builder.createCompositeConstruct(result_type, {no_hit_inst,
                                                                                     _builder.makeUintConstant(0u),
                                                                                     no_hit_bary,
                                                                                     _builder.makeFloatConstant(0.0f)});
                _builder.createStore(no_hit_result, result_var);
                _builder.createBranch(false, merge_block);
                _set_current_tail(merge_block);
                id = _builder.createLoad(result_var, spv::NoPrecision);
            } else {
                id = _builder.createBinOp(spv::Op::OpINotEqual, _builder.makeBoolType(),
                                          committed_type, _builder.makeUintConstant(0u));
            }
            break;
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM: {
            auto instance_buffer =
                _resolve_accel_instance_buffer(inst->operand(0));
            auto uint_type = _builder.makeUintType(32);
            auto instance_index = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            auto float_type = _builder.makeFloatType(32);
            auto float4_type = _builder.makeVectorType(float_type, 4);
            // Runtime instance records use 16 uint32 words (64 bytes) per instance.
            auto byte_offset = _builder.createBinOp(spv::Op::OpIMul, uint_type, instance_index, _builder.makeUintConstant(64u));
            auto float4 = Type::vector(Type::of<float>(), 4);
            auto p0 = _emit_buffer_read_impl(instance_buffer, byte_offset, float4, 4u);
            auto p1_byte_offset = _builder.createBinOp(spv::Op::OpIAdd, uint_type, byte_offset, _builder.makeUintConstant(16u));
            auto p1 = _emit_buffer_read_impl(instance_buffer, p1_byte_offset, float4, 4u);
            auto p2_byte_offset = _builder.createBinOp(spv::Op::OpIAdd, uint_type, byte_offset, _builder.makeUintConstant(32u));
            auto p2 = _emit_buffer_read_impl(instance_buffer, p2_byte_offset, float4, 4u);
            auto p0_x = _builder.createCompositeExtract(p0, float_type, 0);
            auto p0_y = _builder.createCompositeExtract(p0, float_type, 1);
            auto p0_z = _builder.createCompositeExtract(p0, float_type, 2);
            auto p0_w = _builder.createCompositeExtract(p0, float_type, 3);
            auto p1_x = _builder.createCompositeExtract(p1, float_type, 0);
            auto p1_y = _builder.createCompositeExtract(p1, float_type, 1);
            auto p1_z = _builder.createCompositeExtract(p1, float_type, 2);
            auto p1_w = _builder.createCompositeExtract(p1, float_type, 3);
            auto p2_x = _builder.createCompositeExtract(p2, float_type, 0);
            auto p2_y = _builder.createCompositeExtract(p2, float_type, 1);
            auto p2_z = _builder.createCompositeExtract(p2, float_type, 2);
            auto p2_w = _builder.createCompositeExtract(p2, float_type, 3);
            auto zero = _builder.makeFloatConstant(0.0f);
            auto one = _builder.makeFloatConstant(1.0f);
            auto col0 = _builder.createCompositeConstruct(float4_type, {p0_x, p1_x, p2_x, zero});
            auto col1 = _builder.createCompositeConstruct(float4_type, {p0_y, p1_y, p2_y, zero});
            auto col2 = _builder.createCompositeConstruct(float4_type, {p0_z, p1_z, p2_z, zero});
            auto col3 = _builder.createCompositeConstruct(float4_type, {p0_w, p1_w, p2_w, one});
            auto mat_type = _convert_type(inst->type(), Usage::READ);
            id = _builder.createCompositeConstruct(mat_type, {col0, col1, col2, col3});
            break;
        }
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID:
        case xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK: {
            auto instance_buffer =
                _resolve_accel_instance_buffer(inst->operand(0));
            auto uint_type = _builder.makeUintType(32);
            auto instance_index = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            auto byte_offset = _builder.createBinOp(
                spv::Op::OpIMul, uint_type, instance_index,
                _builder.makeUintConstant(64u));
            byte_offset = _builder.createBinOp(
                spv::Op::OpIAdd, uint_type, byte_offset,
                _builder.makeUintConstant(48u));
            auto packed = _emit_buffer_read_impl(
                instance_buffer, byte_offset, Type::of<uint32_t>(), 4u);
            if (inst->op() == xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID) {
                id = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, packed,
                    _builder.makeUintConstant(0x00ffffffu));
            } else {
                id = _builder.createBinOp(
                    spv::Op::OpShiftRightLogical, uint_type, packed,
                    _builder.makeUintConstant(24u));
            }
            break;
        }
        default:
            LUISA_NOT_IMPLEMENTED("SPIR-V resource query op {}.", xir::to_string(inst->op()));
    }
    LUISA_ASSERT(id != spv::NoResult, "Failed to emit resource query.");
    _value_map.emplace(inst, id);
}

spv::Id SpirvCodegenEntry::_load_direct_buffer_metadata(
    spv::Id buffer, StorageBufferMetadataField field,
    spv::Id target_type) noexcept {
    auto metadata = _direct_buffer_metadata_indices.find(buffer);
    LUISA_ASSERT(metadata != _direct_buffer_metadata_indices.end(),
                 "SPIR-V direct buffer {} has no view metadata.", buffer);
    LUISA_ASSERT(_argument_buffer_id != spv::NoResult,
                 "SPIR-V direct buffer metadata requires the argument buffer.");
    LUISA_ASSERT(_builder.isUintType(target_type),
                 "SPIR-V direct buffer metadata target must be unsigned integer.");
    auto target_width = _builder.getScalarTypeWidth(target_type);
    LUISA_ASSERT(target_width == 32u || target_width == 64u,
                 "SPIR-V direct buffer metadata target must be uint32 or uint64.");

    const auto field_id = static_cast<uint32_t>(field);
    if (_hoist_block != nullptr) {
        for (const auto &entry : _cached_direct_buffer_metadata) {
            if (entry.buffer == buffer && entry.field == field_id &&
                entry.target_width == target_width) {
                return entry.value;
            }
        }
    }

    // V2 fast path: buffer descriptor bias lives in the push-constant array
    // (member 2) when the kernel fits the push-constant budget. Texture slots
    // and all other metadata fields stay in the shared `_Global` buffer.
    if (field == StorageBufferMetadataField::DESCRIPTOR_BIAS_BYTES &&
        _uses_push_constant_buffer_bias(buffer)) {
        auto *saved_block = _builder.getBuildPoint();
        if (_hoist_block != nullptr) {
            _builder.setBuildPoint(_hoist_block);
        }
        auto ptr = _create_access_chain(
            spv::StorageClass::PushConstant, _property_ids[0],
            {_builder.makeUintConstant(2u),
             _builder.makeUintConstant(metadata->second)});
        auto raw = _builder.createLoad(ptr, spv::NoPrecision);
        auto result = target_width == 32u ?
                          raw :
                          _builder.createUnaryOp(spv::Op::OpUConvert, target_type, raw);
        if (_hoist_block != nullptr) {
            _builder.setBuildPoint(saved_block);
            _cached_direct_buffer_metadata.push_back(
                {buffer, field_id, static_cast<uint32_t>(target_width), result});
        }
        return result;
    }

    constexpr auto words_per_record =
        sizeof(StorageBufferMetadata) / sizeof(uint32_t);
    auto word = _buffer_metadata_offset / sizeof(uint32_t) +
                static_cast<size_t>(metadata->second) * words_per_record +
                storage_buffer_metadata_field_offset(field) /
                    sizeof(uint32_t);
    LUISA_ASSERT(word <= std::numeric_limits<uint32_t>::max() - 1u,
                 "SPIR-V direct buffer metadata word offset {} exceeds uint32.", word);

    auto *saved_block = _builder.getBuildPoint();
    if (_hoist_block != nullptr) {
        _builder.setBuildPoint(_hoist_block);
    }
    auto load_word = [&](size_t index) noexcept {
        auto ptr = _create_access_chain(
            spv::StorageClass::StorageBuffer, _argument_buffer_id,
            {_builder.makeUintConstant(0u),
             _builder.makeUintConstant(static_cast<uint32_t>(index))});
        return _builder.createLoad(ptr, spv::NoPrecision);
    };
    spv::Id result = spv::NoResult;
    auto low = load_word(word);
    if (target_width == 32u) {
        result = low;
    } else {
        auto high = load_word(word + 1u);
        low = _builder.createUnaryOp(spv::Op::OpUConvert, target_type, low);
        high = _builder.createUnaryOp(spv::Op::OpUConvert, target_type, high);
        high = _builder.createBinOp(
            spv::Op::OpShiftLeftLogical, target_type, high,
            _builder.makeUint64Constant(32u));
        result = _builder.createBinOp(spv::Op::OpBitwiseOr, target_type, low, high);
    }
    if (_hoist_block != nullptr) {
        _builder.setBuildPoint(saved_block);
        _cached_direct_buffer_metadata.push_back(
            {buffer, field_id, static_cast<uint32_t>(target_width), result});
    }
    return result;
}

spv::Id SpirvCodegenEntry::_load_direct_buffer_element_bias(
    spv::Id buffer, uint64_t element_stride,
    spv::Id address_type) noexcept {
    LUISA_ASSERT(element_stride > 0u,
                 "SPIR-V typed direct buffer element stride must be non-zero.");
    auto target_width = _builder.getScalarTypeWidth(address_type);
    if (_hoist_block != nullptr) {
        for (const auto &entry : _cached_direct_buffer_element_bias) {
            if (entry.buffer == buffer &&
                entry.element_stride == element_stride &&
                entry.target_width == target_width) {
                return entry.value;
            }
        }
    }
    auto bias = _load_direct_buffer_metadata(
        buffer, StorageBufferMetadataField::DESCRIPTOR_BIAS_BYTES,
        address_type);
    // On the push-constant fast path the host already divided the bias by the
    // element stride, so no extra shift/UDiv is needed at all.
    if (_uses_push_constant_buffer_bias(buffer)) {
        if (_hoist_block != nullptr) {
            _cached_direct_buffer_element_bias.push_back(
                {buffer, element_stride, static_cast<uint32_t>(target_width), bias});
        }
        return bias;
    }
    auto *saved_block = _builder.getBuildPoint();
    if (_hoist_block != nullptr) {
        _builder.setBuildPoint(_hoist_block);
    }
    spv::Id element_bias = bias;
    if (element_stride != 1u) {
        if ((element_stride & (element_stride - 1u)) == 0u) {
            uint32_t shift = 0u;
            for (auto s = element_stride; s > 1u; s >>= 1u) { ++shift; }
            auto shift_id = target_width == 64u ?
                                _builder.makeUint64Constant(shift) :
                                _builder.makeUintConstant(shift);
            element_bias = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type, bias, shift_id);
        } else {
            auto stride_id = target_width == 64u ?
                                 _builder.makeUint64Constant(element_stride) :
                                 _builder.makeUintConstant(
                                     static_cast<uint32_t>(element_stride));
            element_bias = _builder.createBinOp(
                spv::Op::OpUDiv, address_type, bias, stride_id);
        }
    }
    if (_hoist_block != nullptr) {
        _builder.setBuildPoint(saved_block);
        _cached_direct_buffer_element_bias.push_back(
            {buffer, element_stride, static_cast<uint32_t>(target_width), element_bias});
    }
    return element_bias;
}

spv::Id SpirvCodegenEntry::_load_bindless_buffer_metadata(
    spv::Id bindless_array, spv::Id slot_index,
    StorageBufferMetadataField field,
    spv::Id target_type) noexcept {
    auto metadata = _bindless_buffer_metadata_ids.find(bindless_array);
    LUISA_ASSERT(metadata != _bindless_buffer_metadata_ids.end(),
                 "SPIR-V bindless array {} has no buffer-view metadata binding.",
                 bindless_array);
    LUISA_ASSERT(_builder.isUintType(target_type),
                 "SPIR-V bindless buffer metadata target must be unsigned integer.");
    auto target_width = _builder.getScalarTypeWidth(target_type);
    LUISA_ASSERT(target_width == 32u || target_width == 64u,
                 "SPIR-V bindless buffer metadata target must be uint32 or uint64.");

    auto uint_type = _builder.makeUintType(32);
    slot_index = _ensure_type(slot_index, uint_type);
    const auto field_id = static_cast<uint32_t>(field);
    if (_current_xir_block != nullptr) {
        for (const auto &entry : _block_bindless_buffer_metadata) {
            if (entry.bindless_array == bindless_array &&
                entry.slot_index == slot_index &&
                entry.field == field_id &&
                entry.target_width == target_width) {
                return entry.value;
            }
        }
    }
    spv::Id base_word = spv::NoResult;
    if (_current_xir_block != nullptr) {
        for (const auto &entry : _block_bindless_buffer_slot_words) {
            if (entry.bindless_array == bindless_array &&
                entry.slot_index == slot_index) {
                base_word = entry.base_word;
                break;
            }
        }
    }
    if (base_word == spv::NoResult) {
        base_word = _builder.createBinOp(
            spv::Op::OpIMul, uint_type, slot_index,
            _builder.makeUintConstant(static_cast<uint32_t>(
                sizeof(StorageBufferMetadata) / sizeof(uint32_t))));
        if (_current_xir_block != nullptr) {
            _block_bindless_buffer_slot_words.push_back(
                {bindless_array, slot_index, base_word});
        }
    }
    auto word = base_word;
    auto field_word = storage_buffer_metadata_field_offset(field) /
                      sizeof(uint32_t);
    if (field_word != 0u) {
        word = _builder.createBinOp(
            spv::Op::OpIAdd, uint_type, word,
            _builder.makeUintConstant(
                static_cast<uint32_t>(field_word)));
    }
    auto load_word = [&](spv::Id index) noexcept {
        auto ptr = _create_access_chain(
            spv::StorageClass::StorageBuffer, metadata->second,
            {_builder.makeUintConstant(0u), index});
        return _builder.createLoad(ptr, spv::NoPrecision);
    };
    spv::Id result = spv::NoResult;
    auto low = load_word(word);
    if (target_width == 32u) {
        result = low;
    } else {
        auto high_word = _builder.createBinOp(
            spv::Op::OpIAdd, uint_type, word,
            _builder.makeUintConstant(1u));
        auto high = load_word(high_word);
        low = _builder.createUnaryOp(spv::Op::OpUConvert, target_type, low);
        high = _builder.createUnaryOp(spv::Op::OpUConvert, target_type, high);
        high = _builder.createBinOp(
            spv::Op::OpShiftLeftLogical, target_type, high,
            _builder.makeUint64Constant(32u));
        result = _builder.createBinOp(
            spv::Op::OpBitwiseOr, target_type, low, high);
    }
    if (_current_xir_block != nullptr) {
        _block_bindless_buffer_metadata.push_back(
            {bindless_array, slot_index, field_id,
             static_cast<uint32_t>(target_width), result});
    }
    return result;
}

spv::Id SpirvCodegenEntry::_add_direct_buffer_bias(
    spv::Id buffer, spv::Id byte_offset) noexcept {
    if (!_direct_buffer_metadata_indices.contains(buffer)) { return byte_offset; }
    auto offset_type = _builder.getTypeId(byte_offset);
    LUISA_ASSERT(_builder.isUintType(offset_type),
                 "SPIR-V direct buffer byte offset must be unsigned integer.");
    auto address_type = _builder.getScalarTypeWidth(offset_type) == 64u ?
                            _builder.makeUintType(64) :
                            _builder.makeUintType(32);
    byte_offset = _ensure_type(byte_offset, address_type);
    auto bias = _load_direct_buffer_metadata(
        buffer, StorageBufferMetadataField::DESCRIPTOR_BIAS_BYTES,
        address_type);
    return _builder.createBinOp(
        spv::Op::OpIAdd, address_type, byte_offset, bias);
}

spv::Id SpirvCodegenEntry::_add_bindless_buffer_bias(
    spv::Id bindless_array, spv::Id slot_index,
    spv::Id byte_offset,
    xir::BindlessResourceAccess access) noexcept {
    auto offset_type = _builder.getTypeId(byte_offset);
    LUISA_ASSERT(_builder.isIntType(offset_type) ||
                     _builder.isUintType(offset_type),
                 "SPIR-V bindless buffer byte offset must be an integer scalar.");
    auto address_type = _builder.getScalarTypeWidth(offset_type) > 32u ?
                            _builder.makeUintType(64) :
                            _builder.makeUintType(32);
    byte_offset = _ensure_type(byte_offset, address_type);
    // Typed and untyped buffer access bind the same storage-buffer descriptor,
    // so both take the byte bias from the same metadata record.
    auto bias = _load_bindless_buffer_metadata(
        bindless_array, slot_index,
        StorageBufferMetadataField::DESCRIPTOR_BIAS_BYTES,
        address_type);
    return _builder.createBinOp(
        spv::Op::OpIAdd, address_type, byte_offset, bias);
}

spv::Id SpirvCodegenEntry::_emit_buffer_read_impl(spv::Id buffer, spv::Id byte_offset, const Type *elem_type, size_t byte_alignment, spv::MemoryAccessMask memory_access, const BindlessBufferBinding *bindless_binding) noexcept {
    auto uint_type = _builder.makeUintType(32);
    const bool allow_wide_bindless = bindless_binding != nullptr;
    const bool nonuniform = bindless_binding != nullptr && bindless_binding->nonuniform;
    auto address_type = _builder.getTypeId(byte_offset);
    LUISA_ASSERT(_builder.isUintType(address_type),
                 "SPIR-V word-storage byte offsets must use an unsigned integer type.");
    auto address_width = _builder.getScalarTypeWidth(address_type);
    LUISA_ASSERT(address_width == 32 || address_width == 64,
                 "SPIR-V word-storage byte offsets must be 32- or 64-bit, got {} bits.",
                 address_width);
    auto make_address_constant = [&](size_t value) noexcept {
        return address_width == 64 ?
                   _builder.makeUint64Constant(static_cast<uint64_t>(value)) :
                   _builder.makeUintConstant(static_cast<uint32_t>(value));
    };
    auto add_byte_offset = [&](spv::Id base, size_t offset) noexcept {
        return offset == 0u ? base :
                              _builder.createBinOp(spv::Op::OpIAdd, address_type, base,
                                                   make_address_constant(offset));
    };
    auto offset_alignment = [](size_t base_alignment, size_t offset) noexcept {
        return std::gcd(base_alignment, offset);
    };
    spv::Id u2_type = spv::NoResult;
    auto get_u2_type = [&]() noexcept {
        if (u2_type == spv::NoResult) {
            u2_type = _builder.makeVectorType(uint_type, 2);
        }
        return u2_type;
    };
    spv::Id u4_type = spv::NoResult;
    auto get_u4_type = [&]() noexcept {
        if (u4_type == spv::NoResult) {
            u4_type = _builder.makeVectorType(uint_type, 4);
        }
        return u4_type;
    };
    auto resolve_u1_buffer = [&]() noexcept -> spv::Id {
        if (buffer == spv::NoResult) {
            LUISA_ASSERT(bindless_binding != nullptr,
                         "SPIR-V buffer read has neither a direct buffer nor a bindless binding.");
            buffer = _resolve_bindless_heap_buffer(*bindless_binding, BindlessHeapWidth::U1);
        }
        return buffer;
    };
    spv::Id buffer_u2 = spv::NoResult;
    auto resolve_u2_buffer = [&]() noexcept -> spv::Id {
        LUISA_ASSERT(bindless_binding != nullptr,
                     "SPIR-V 8-byte companion buffer heap requires a bindless binding.");
        if (buffer_u2 == spv::NoResult) {
            buffer_u2 = _resolve_bindless_heap_buffer(*bindless_binding, BindlessHeapWidth::U2);
        }
        return buffer_u2;
    };
    spv::Id buffer_u4 = spv::NoResult;
    auto resolve_u4_buffer = [&]() noexcept -> spv::Id {
        LUISA_ASSERT(bindless_binding != nullptr,
                     "SPIR-V 16-byte companion buffer heap requires a bindless binding.");
        if (buffer_u4 == spv::NoResult) {
            buffer_u4 = _resolve_bindless_heap_buffer(*bindless_binding, BindlessHeapWidth::U4);
        }
        return buffer_u4;
    };
    // When the root byte offset is provably 4/8/16-byte aligned, compute the
    // shifted base index once and address aligned leaves via constant element
    // offsets. This avoids per-lane `(byte_offset + stride*i) >> shift`
    // modulo-2^32 wraparound semantics.
    spv::Id base_word = spv::NoResult;
    auto word_index_at = [&](size_t rel_offset) noexcept -> spv::Id {
        LUISA_ASSERT((byte_alignment % 4u) == 0u && (rel_offset % 4u) == 0u,
                     "SPIR-V base-word addressing requires 4-byte alignment.");
        if (base_word == spv::NoResult) {
            base_word = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type,
                byte_offset, make_address_constant(2u));
        }
        auto word_offset = rel_offset / 4u;
        return word_offset == 0u ?
                   base_word :
                   _builder.createBinOp(
                       spv::Op::OpIAdd, address_type,
                       base_word, make_address_constant(word_offset));
    };
    spv::Id base_vec2 = spv::NoResult;
    auto vec2_index_at = [&](size_t rel_offset) noexcept -> spv::Id {
        LUISA_ASSERT((byte_alignment % 8u) == 0u && (rel_offset % 8u) == 0u,
                     "SPIR-V 8-byte companion heap addressing requires 8-byte alignment.");
        if (base_vec2 == spv::NoResult) {
            base_vec2 = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type,
                byte_offset, make_address_constant(3u));
        }
        auto vec2_offset = rel_offset / 8u;
        return vec2_offset == 0u ?
                   base_vec2 :
                   _builder.createBinOp(
                       spv::Op::OpIAdd, address_type,
                       base_vec2, make_address_constant(vec2_offset));
    };
    spv::Id base_vec4 = spv::NoResult;
    auto vec4_index_at = [&](size_t rel_offset) noexcept -> spv::Id {
        LUISA_ASSERT((byte_alignment % 16u) == 0u && (rel_offset % 16u) == 0u,
                     "SPIR-V 16-byte companion heap addressing requires 16-byte alignment.");
        if (base_vec4 == spv::NoResult) {
            base_vec4 = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type,
                byte_offset, make_address_constant(4u));
        }
        auto vec4_offset = rel_offset / 16u;
        return vec4_offset == 0u ?
                   base_vec4 :
                   _builder.createBinOp(
                       spv::Op::OpIAdd, address_type,
                       base_vec4, make_address_constant(vec4_offset));
    };
    auto load_from_buffer = [&](spv::Id target_buffer, spv::Id elem_index,
                                const SpirvAlignedMemoryAccessPlan &access_plan) noexcept {
        auto ptr = _create_access_chain(
            _builder.getStorageClass(target_buffer), target_buffer,
            {_builder.makeUintConstant(0u), elem_index});
        if (nonuniform) {
            _builder.addDecoration(ptr, spv::Decoration::NonUniformEXT);
        }
        if (access_plan.aligned()) {
            return _builder.createLoad(
                ptr, spv::NoPrecision, access_plan.mask,
                spv::Scope::Max, access_plan.literal);
        }
        return _builder.createLoad(ptr, spv::NoPrecision, access_plan.mask);
    };
    auto load_word = [&](spv::Id word_index,
                         const SpirvAlignedMemoryAccessPlan &access_plan) noexcept {
        return load_from_buffer(resolve_u1_buffer(), word_index, access_plan);
    };
    auto load_vec2 = [&](spv::Id vec2_index,
                         const SpirvAlignedMemoryAccessPlan &access_plan) noexcept {
        return load_from_buffer(resolve_u2_buffer(), vec2_index, access_plan);
    };
    auto load_vec4 = [&](spv::Id vec4_index,
                         const SpirvAlignedMemoryAccessPlan &access_plan) noexcept {
        return load_from_buffer(resolve_u4_buffer(), vec4_index, access_plan);
    };
    auto can_wide_bitcast_scalar = [&](const Type *scalar) noexcept -> bool {
        if (scalar == nullptr || !scalar->is_scalar() || scalar->is_bool()) {
            return false;
        }
        switch (scalar->tag()) {
            case Type::Tag::INT32:
            case Type::Tag::UINT32:
            case Type::Tag::FLOAT32:
            case Type::Tag::INT64:
            case Type::Tag::UINT64:
            case Type::Tag::FLOAT64:
            case Type::Tag::BFLOAT16:
                return true;
            case Type::Tag::FLOAT16:
                return _target_features.shader_float16;
            case Type::Tag::INT16:
            case Type::Tag::UINT16:
                return _target_features.shader_int16;
            default:
                return false;
        }
    };
    auto require_wide_bitcast_scalar = [&](const Type *scalar) noexcept {
        if (scalar->is_float16()) {
            _require_target_feature(target_feature::shader_float16,
                                    _target_features.shader_float16);
            _builder.addCapability(spv::Capability::Float16);
        } else if (scalar->is_int16() || scalar->is_uint16()) {
            _require_target_feature(target_feature::shader_int16,
                                    _target_features.shader_int16);
            _builder.addCapability(spv::Capability::Int16);
        }
    };

    auto emit_read = [&](auto &&self, const Type *cur_type, size_t rel_offset) noexcept -> spv::Id {
        auto spv_type = _convert_type(cur_type, Usage::READ);
        if (cur_type->is_vector()) {
            auto component_type = cur_type->element();
            auto dim = cur_type->dimension();
            auto comp_size = component_type->size();
            auto active_bytes = comp_size * static_cast<size_t>(dim);
            auto cur_alignment = offset_alignment(byte_alignment, rel_offset);
            if (allow_wide_bindless && can_wide_bitcast_scalar(component_type)) {
                if (active_bytes == 16u) {
                    if ((cur_alignment % 16u) == 0u) {
                        require_wide_bitcast_scalar(component_type);
                        auto access_plan = plan_spirv_aligned_word_access(
                            memory_access, cur_alignment, 16u);
                        auto raw = load_vec4(vec4_index_at(rel_offset), access_plan);
                        auto u4 = get_u4_type();
                        return spv_type == u4 ?
                                   raw :
                                   _builder.createUnaryOp(spv::Op::OpBitcast, spv_type, raw);
                    }
                    if ((cur_alignment % 8u) == 0u && comp_size == 4u) {
                        auto half_type = Type::vector(component_type, 2u);
                        auto lo = self(self, half_type, rel_offset);
                        auto hi = self(self, half_type, rel_offset + 8u);
                        auto comp_spv = _convert_type(component_type, Usage::READ);
                        return _builder.createCompositeConstruct(
                            spv_type,
                            {_builder.createCompositeExtract(lo, comp_spv, 0u),
                             _builder.createCompositeExtract(lo, comp_spv, 1u),
                             _builder.createCompositeExtract(hi, comp_spv, 0u),
                             _builder.createCompositeExtract(hi, comp_spv, 1u)});
                    }
                } else if (active_bytes == 8u && (cur_alignment % 8u) == 0u) {
                    require_wide_bitcast_scalar(component_type);
                    auto access_plan = plan_spirv_aligned_word_access(
                        memory_access, cur_alignment, 8u);
                    auto raw = load_vec2(vec2_index_at(rel_offset), access_plan);
                    auto u2 = get_u2_type();
                    return spv_type == u2 ?
                               raw :
                               _builder.createUnaryOp(spv::Op::OpBitcast, spv_type, raw);
                } else if (dim == 3u && comp_size == 4u && (cur_alignment % 8u) == 0u) {
                    // 12-byte active payload (`float3` / `uint3` / `int3`): load
                    // 8B `.xy` via `bdls_u2` + 4B `.z` via `bdls` so a tight 12B
                    // trailing slice is never over-read by 4 bytes.
                    auto xy = self(self, Type::vector(component_type, 2u), rel_offset);
                    auto z = self(self, component_type, rel_offset + 8u);
                    auto comp_spv = _convert_type(component_type, Usage::READ);
                    return _builder.createCompositeConstruct(
                        spv_type,
                        {_builder.createCompositeExtract(xy, comp_spv, 0u),
                         _builder.createCompositeExtract(xy, comp_spv, 1u),
                         z});
                } else if (comp_size == 8u && (dim == 3u || dim == 4u) &&
                           (cur_alignment % 16u) == 0u) {
                    auto half_type = Type::vector(component_type, 2u);
                    auto comp_spv = _convert_type(component_type, Usage::READ);
                    auto lo = self(self, half_type, rel_offset);
                    if (dim == 3u) {
                        auto z = self(self, component_type, rel_offset + 16u);
                        return _builder.createCompositeConstruct(
                            spv_type,
                            {_builder.createCompositeExtract(lo, comp_spv, 0u),
                             _builder.createCompositeExtract(lo, comp_spv, 1u),
                             z});
                    }
                    auto hi = self(self, half_type, rel_offset + 16u);
                    return _builder.createCompositeConstruct(
                        spv_type,
                        {_builder.createCompositeExtract(lo, comp_spv, 0u),
                         _builder.createCompositeExtract(lo, comp_spv, 1u),
                         _builder.createCompositeExtract(hi, comp_spv, 0u),
                         _builder.createCompositeExtract(hi, comp_spv, 1u)});
                }
            }
            std::vector<spv::Id> components;
            components.reserve(dim);
            for (auto i = 0u; i < dim; ++i) {
                components.emplace_back(self(
                    self, component_type,
                    rel_offset + static_cast<size_t>(i) * comp_size));
            }
            return _builder.createCompositeConstruct(spv_type, components);
        }
        if (cur_type->is_cooperative_vector()) {
            auto component_type = cur_type->element();
            std::vector<spv::Id> components;
            components.reserve(cur_type->dimension());
            for (auto i = 0u; i < cur_type->dimension(); ++i) {
                components.emplace_back(self(
                    self, component_type,
                    rel_offset + static_cast<size_t>(i) * component_type->size()));
            }
            return _builder.createCompositeConstruct(spv_type, components);
        }
        if (cur_type->is_matrix()) {
            auto column_type = Type::vector(cur_type->element(), cur_type->dimension());
            std::vector<spv::Id> columns;
            columns.reserve(cur_type->dimension());
            for (auto i = 0u; i < cur_type->dimension(); ++i) {
                columns.emplace_back(self(
                    self, column_type,
                    rel_offset + static_cast<size_t>(i) * column_type->size()));
            }
            return _builder.createCompositeConstruct(spv_type, columns);
        }
        if (cur_type->is_array()) {
            auto element_type = cur_type->element();
            std::vector<spv::Id> elements;
            elements.reserve(cur_type->dimension());
            for (auto i = 0u; i < cur_type->dimension(); ++i) {
                elements.emplace_back(self(
                    self, element_type,
                    rel_offset + static_cast<size_t>(i) * element_type->size()));
            }
            return _builder.createCompositeConstruct(spv_type, elements);
        }
        if (cur_type->is_structure()) {
            std::vector<spv::Id> fields;
            fields.reserve(cur_type->members().size());
            size_t member_offset = 0u;
            for (auto member : cur_type->members()) {
                member_offset = luisa::align(member_offset, member->alignment());
                fields.emplace_back(self(self, member, rel_offset + member_offset));
                member_offset += member->size();
            }
            return _builder.createCompositeConstruct(spv_type, fields);
        }

        LUISA_ASSERT(cur_type->is_scalar(),
                     "SPIR-V word-storage buffer read does not support type {}.",
                     cur_type->description());
        auto scalar_size = cur_type->size();
        LUISA_ASSERT(scalar_size == 1u || scalar_size == 2u || scalar_size == 4u || scalar_size == 8u,
                     "SPIR-V word-storage scalar read requires a 1-, 2-, 4-, or 8-byte type, got {} bytes for {}.",
                     scalar_size, cur_type->description());

        // Freeze this leaf's exact alignment proof once. Every word operand
        // carries the proof established by its own address: the word at
        // `rel_offset` carries `cur_alignment`, while a sibling word four bytes
        // further carries `offset_alignment(byte_alignment, rel_offset + 4u)`.
        auto cur_alignment = offset_alignment(byte_alignment, rel_offset);
        auto aligned_access =
            plan_spirv_aligned_word_access(memory_access, cur_alignment);
        auto shifted_access = plan_spirv_aligned_word_access(
            memory_access, offset_alignment(byte_alignment, rel_offset + 4u));
        auto load_word_window = [&](spv::Id address, size_t byte_count,
                                    bool can_cross_word) noexcept {
            LUISA_ASSERT(byte_count > 0u && byte_count <= 4u,
                         "SPIR-V word window must contain between one and four bytes.");
            auto word_index = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type, address, make_address_constant(2u));
            auto byte_in_word = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, address_type, address, make_address_constant(3u));
            byte_in_word = _ensure_type(byte_in_word, uint_type);
            auto shift = _builder.createBinOp(
                spv::Op::OpIMul, uint_type, byte_in_word, _builder.makeUintConstant(8u));
            auto first = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, uint_type,
                load_word(word_index, aligned_access), shift);
            auto raw = first;
            if (can_cross_word) {
                // Select the first word again when the requested bytes do not cross
                // the boundary. This keeps the speculative second load in bounds
                // without relying on descriptor padding.
                auto crosses = _builder.createBinOp(
                    spv::Op::OpUGreaterThan, _builder.makeBoolType(), byte_in_word,
                    _builder.makeUintConstant(static_cast<uint32_t>(4u - byte_count)));
                auto increment = _builder.createTriOp(
                    spv::Op::OpSelect, address_type, crosses,
                    make_address_constant(1u), make_address_constant(0u));
                auto next_word_index = _builder.createBinOp(
                    spv::Op::OpIAdd, address_type, word_index, increment);
                auto inverse_bytes = _builder.createBinOp(
                    spv::Op::OpISub, uint_type, _builder.makeUintConstant(4u), byte_in_word);
                inverse_bytes = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, inverse_bytes, _builder.makeUintConstant(3u));
                auto inverse_shift = _builder.createBinOp(
                    spv::Op::OpIMul, uint_type, inverse_bytes, _builder.makeUintConstant(8u));
                auto second = _builder.createBinOp(
                    spv::Op::OpShiftLeftLogical, uint_type,
                    load_word(next_word_index, shifted_access), inverse_shift);
                second = _builder.createTriOp(
                    spv::Op::OpSelect, uint_type, crosses, second,
                    _builder.makeUintConstant(0u));
                raw = _builder.createBinOp(
                    spv::Op::OpBitwiseOr, uint_type, first, second);
            }
            if (byte_count < 4u) {
                auto mask = static_cast<uint32_t>((uint64_t{1u} << (byte_count * 8u)) - 1u);
                raw = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, raw, _builder.makeUintConstant(mask));
            }
            return raw;
        };
        auto convert_low_word = [&](spv::Id raw) noexcept {
            if (cur_type->is_bool()) {
                return _builder.createBinOp(
                    spv::Op::OpINotEqual, spv_type, raw, _builder.makeUintConstant(0u));
            }
            if (scalar_size == 4u) {
                return spv_type == uint_type ? raw :
                                               _builder.createUnaryOp(spv::Op::OpBitcast, spv_type, raw);
            }
            auto bit_width = static_cast<int32_t>(scalar_size * 8u);
            auto raw_type = _builder.makeUintType(bit_width);
            auto narrowed = _builder.createUnaryOp(spv::Op::OpUConvert, raw_type, raw);
            return raw_type == spv_type ? narrowed :
                                          _builder.createUnaryOp(spv::Op::OpBitcast, spv_type, narrowed);
        };

        auto word_aligned = (byte_alignment % 4u) == 0u && (rel_offset % 4u) == 0u;
        if (scalar_size <= 4u) {
            spv::Id raw;
            if (scalar_size == 4u && word_aligned) {
                raw = load_word(word_index_at(rel_offset), aligned_access);
            } else {
                raw = load_word_window(
                    add_byte_offset(byte_offset, rel_offset), scalar_size,
                    cur_alignment < scalar_size);
            }
            return convert_low_word(raw);
        }

        if (allow_wide_bindless && (cur_alignment % 8u) == 0u) {
            auto wide_access = plan_spirv_aligned_word_access(
                memory_access, cur_alignment, 8u);
            auto raw = load_vec2(vec2_index_at(rel_offset), wide_access);
            return _builder.createUnaryOp(spv::Op::OpBitcast, spv_type, raw);
        }

        spv::Id low_word;
        spv::Id high_word;
        if (word_aligned) {
            low_word = load_word(word_index_at(rel_offset), aligned_access);
            // The second word starts four bytes later, so it carries the
            // shifted proof.
            high_word = load_word(word_index_at(rel_offset + 4u), shifted_access);
        } else {
            auto cur_address = add_byte_offset(byte_offset, rel_offset);
            low_word = load_word_window(cur_address, 4u, true);
            high_word = load_word_window(add_byte_offset(cur_address, 4u), 4u, true);
        }
        auto raw_type = _builder.makeVectorType(uint_type, 2);
        auto raw = _builder.createCompositeConstruct(raw_type, {low_word, high_word});
        return _builder.createUnaryOp(spv::Op::OpBitcast, spv_type, raw);
    };

    return emit_read(emit_read, elem_type, 0u);
}

spv::Id SpirvCodegenEntry::_emit_buffer_read(spv::Id buffer, spv::Id index, const Type *read_type, const Type *buffer_type, BufferIndexUnit index_unit, spv::MemoryAccessMask memory_access, size_t byte_index_alignment, const BindlessBufferBinding *bindless_binding) noexcept {
    auto typed_buffer = buffer_type != nullptr && buffer_type->is_buffer() &&
                        buffer_type->element() != nullptr && !_buffer_uses_word_storage(buffer_type);
    if (typed_buffer) {
        LUISA_ASSERT(index_unit == BufferIndexUnit::ELEMENT,
                     "SPIR-V byte-addressed access cannot use a typed buffer binding.");
        LUISA_ASSERT(read_type == buffer_type->element(),
                     "SPIR-V typed buffer read type {} does not match buffer element type {}.",
                     read_type->description(), buffer_type->element()->description());
        if (_direct_buffer_metadata_indices.contains(buffer)) {
            auto index_type = _builder.getTypeId(index);
            LUISA_ASSERT(_builder.isIntType(index_type) ||
                             _builder.isUintType(index_type),
                         "SPIR-V typed buffer index must be an integer scalar.");
            auto address_type = _builder.getScalarTypeWidth(index_type) == 64u ?
                                    _builder.makeUintType(64) :
                                    _builder.makeUintType(32);
            auto element_bias = _load_direct_buffer_element_bias(
                buffer, buffer_type->element()->size(), address_type);
            index = _builder.createBinOp(
                spv::Op::OpIAdd, address_type,
                _ensure_type(index, address_type), element_bias);
        }
        auto ptr = _create_access_chain(
            _builder.getStorageClass(buffer), buffer,
            {_builder.makeUintConstant(0u), index});
        // A typed binding addresses whole elements of one statically known type,
        // so the exact Vulkan base alignment of that type is the proof of the
        // access. The plan refuses anything below the largest scalar the element
        // touches, so a `float4` element only ever gets `Aligned 16`.
        auto layout = plan_spirv_typed_buffer_layout(read_type);
        auto aligned_access =
            layout.compatible() ?
                plan_spirv_aligned_word_access(
                    memory_access, layout.base_alignment,
                    largest_storage_scalar_size(read_type)) :
                SpirvAlignedMemoryAccessPlan{.mask = memory_access};
        auto loaded = aligned_access.aligned() ?
                          _builder.createLoad(ptr, spv::NoPrecision,
                                              aligned_access.mask,
                                              spv::Scope::Max,
                                              aligned_access.literal) :
                          _builder.createLoad(ptr, spv::NoPrecision,
                                              aligned_access.mask);
        auto plain_type = _convert_type(read_type, Usage::READ);
        return _builder.getTypeId(loaded) == plain_type ? loaded :
                                                          _builder.createUnaryOp(spv::Op::OpCopyLogical, plain_type, loaded);
    }
    if (buffer_type != nullptr && buffer_type->is_buffer() && buffer_type->element() != nullptr) {
        LUISA_ASSERT(read_type == buffer_type->element(),
                     "SPIR-V word-storage buffer read type {} does not match buffer element type {}.",
                     read_type->description(), buffer_type->element()->description());
    }
    auto index_type = _builder.getTypeId(index);
    LUISA_ASSERT(_builder.isIntType(index_type) || _builder.isUintType(index_type),
                 "SPIR-V word-storage buffer index must be an integer scalar.");
    auto index_width = _builder.getScalarTypeWidth(index_type);
    auto address_type = index_width > 32 ? _builder.makeUintType(64) : _builder.makeUintType(32);
    auto byte_offset = _ensure_type(index, address_type);
    auto byte_alignment = index_unit == BufferIndexUnit::BYTE ?
                              byte_index_alignment :
                              size_t{1u};
    if (index_unit == BufferIndexUnit::ELEMENT) {
        byte_offset = _builder.createBinOp(
            spv::Op::OpIMul, address_type, byte_offset,
            index_width > 32 ?
                _builder.makeUint64Constant(static_cast<uint64_t>(read_type->size())) :
                _builder.makeUintConstant(static_cast<uint32_t>(read_type->size())));
        byte_alignment = std::gcd(read_type->size(), size_t{16u});
    }
    if (buffer != spv::NoResult && _direct_buffer_metadata_indices.contains(buffer)) {
        byte_offset = _add_direct_buffer_bias(buffer, byte_offset);
        // The Vulkan argument preprocessor validates direct typed-buffer
        // offsets and sizes as exact multiples of the logical element stride.
        // The runtime bias is therefore at least as aligned as the element
        // access planned above. Byte-buffer callers combine their XIR offset
        // proof with an independently established descriptor-bias proof; an
        // unbound view contributes alignment one. The host separately proves
        // the padded descriptor tail needed by a cross-word access.
    }
    return _emit_buffer_read_impl(buffer, byte_offset, read_type, byte_alignment, memory_access, bindless_binding);
}

void SpirvCodegenEntry::_emit_buffer_write_word_masked(spv::Id buffer, spv::Id word_index, spv::Id value, spv::Id mask, bool nonuniform) noexcept {
    auto uint_type = _builder.makeUintType(32);
    auto bool_type = _builder.makeBoolType();
    auto ptr = _create_access_chain(
        _builder.getStorageClass(buffer), buffer,
        {_builder.makeUintConstant(0u), word_index});
    if (nonuniform) {
        _builder.addDecoration(ptr, spv::Decoration::NonUniformEXT);
    }
    auto scope = _builder.makeUintConstant(static_cast<uint32_t>(spv::Scope::Device));
    auto semantics = _builder.makeUintConstant(static_cast<uint32_t>(spv::MemorySemanticsMask::MaskNone));
    auto expected_var = _builder.createVariable(
        spv::NoPrecision, spv::StorageClass::Function, uint_type, "masked_write_expected");
    auto *active_merge = _begin_raster_write();
    auto initial = _builder.createOp(spv::Op::OpAtomicLoad, uint_type, {ptr, scope, semantics});
    _builder.createStore(initial, expected_var);

    auto *header = _create_physical_block();
    auto *body = _create_physical_block();
    auto *continue_block = _create_physical_block();
    auto *merge = _create_physical_block();
    _builder.createBranch(false, header);

    _set_current_tail(header);
    _builder.createLoopMerge(merge, continue_block, spv::LoopControlMask::MaskNone, {});
    _builder.createBranch(false, body);

    _set_current_tail(body);
    auto expected = _builder.createLoad(expected_var, spv::NoPrecision);
    auto clear_mask = _builder.createUnaryOp(spv::Op::OpNot, uint_type, mask);
    auto preserved = _builder.createBinOp(spv::Op::OpBitwiseAnd, uint_type, expected, clear_mask);
    auto inserted = _builder.createBinOp(spv::Op::OpBitwiseAnd, uint_type, value, mask);
    auto desired = _builder.createBinOp(spv::Op::OpBitwiseOr, uint_type, preserved, inserted);
    auto observed = _builder.createOp(
        spv::Op::OpAtomicCompareExchange, uint_type,
        {ptr, scope, semantics, semantics, desired, expected});
    _builder.createStore(observed, expected_var);
    auto succeeded = _builder.createBinOp(spv::Op::OpIEqual, bool_type, observed, expected);
    _builder.createConditionalBranch(succeeded, merge, continue_block);

    _set_current_tail(continue_block);
    _builder.createBranch(false, header);
    _set_current_tail(merge);
    _end_raster_write(active_merge);
}

void SpirvCodegenEntry::_emit_buffer_write_impl(spv::Id buffer, spv::Id byte_offset, spv::Id value, const Type *elem_type, size_t byte_alignment, spv::MemoryAccessMask memory_access, const BindlessBufferBinding *bindless_binding) noexcept {
    auto uint_type = _builder.makeUintType(32);
    const bool allow_wide_bindless = bindless_binding != nullptr;
    const bool nonuniform = bindless_binding != nullptr && bindless_binding->nonuniform;
    auto address_type = _builder.getTypeId(byte_offset);
    LUISA_ASSERT(_builder.isUintType(address_type),
                 "SPIR-V word-storage byte offsets must use an unsigned integer type.");
    auto address_width = _builder.getScalarTypeWidth(address_type);
    LUISA_ASSERT(address_width == 32 || address_width == 64,
                 "SPIR-V word-storage byte offsets must be 32- or 64-bit, got {} bits.",
                 address_width);
    auto make_address_constant = [&](size_t offset) noexcept {
        return address_width == 64 ?
                   _builder.makeUint64Constant(static_cast<uint64_t>(offset)) :
                   _builder.makeUintConstant(static_cast<uint32_t>(offset));
    };
    auto add_byte_offset = [&](spv::Id base, size_t offset) noexcept {
        return offset == 0u ? base :
                              _builder.createBinOp(spv::Op::OpIAdd, address_type, base,
                                                   make_address_constant(offset));
    };
    auto offset_alignment = [](size_t base_alignment, size_t offset) noexcept {
        return std::gcd(base_alignment, offset);
    };
    spv::Id u2_type = spv::NoResult;
    auto get_u2_type = [&]() noexcept {
        if (u2_type == spv::NoResult) {
            u2_type = _builder.makeVectorType(uint_type, 2);
        }
        return u2_type;
    };
    spv::Id u4_type = spv::NoResult;
    auto get_u4_type = [&]() noexcept {
        if (u4_type == spv::NoResult) {
            u4_type = _builder.makeVectorType(uint_type, 4);
        }
        return u4_type;
    };
    auto resolve_u1_buffer = [&]() noexcept -> spv::Id {
        if (buffer == spv::NoResult) {
            LUISA_ASSERT(bindless_binding != nullptr,
                         "SPIR-V buffer write has neither a direct buffer nor a bindless binding.");
            buffer = _resolve_bindless_heap_buffer(*bindless_binding, BindlessHeapWidth::U1);
        }
        return buffer;
    };
    spv::Id buffer_u2 = spv::NoResult;
    auto resolve_u2_buffer = [&]() noexcept -> spv::Id {
        LUISA_ASSERT(bindless_binding != nullptr,
                     "SPIR-V 8-byte companion buffer heap requires a bindless binding.");
        if (buffer_u2 == spv::NoResult) {
            buffer_u2 = _resolve_bindless_heap_buffer(*bindless_binding, BindlessHeapWidth::U2);
        }
        return buffer_u2;
    };
    spv::Id buffer_u4 = spv::NoResult;
    auto resolve_u4_buffer = [&]() noexcept -> spv::Id {
        LUISA_ASSERT(bindless_binding != nullptr,
                     "SPIR-V 16-byte companion buffer heap requires a bindless binding.");
        if (buffer_u4 == spv::NoResult) {
            buffer_u4 = _resolve_bindless_heap_buffer(*bindless_binding, BindlessHeapWidth::U4);
        }
        return buffer_u4;
    };
    // Mirror the read path: compute the shifted base index once when the root
    // offset is provably 4/8/16-byte aligned.
    spv::Id base_word = spv::NoResult;
    auto word_index_at = [&](size_t rel_offset) noexcept -> spv::Id {
        LUISA_ASSERT((byte_alignment % 4u) == 0u && (rel_offset % 4u) == 0u,
                     "SPIR-V base-word addressing requires 4-byte alignment.");
        if (base_word == spv::NoResult) {
            base_word = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type,
                byte_offset, make_address_constant(2u));
        }
        auto word_offset = rel_offset / 4u;
        return word_offset == 0u ?
                   base_word :
                   _builder.createBinOp(
                       spv::Op::OpIAdd, address_type,
                       base_word, make_address_constant(word_offset));
    };
    spv::Id base_vec2 = spv::NoResult;
    auto vec2_index_at = [&](size_t rel_offset) noexcept -> spv::Id {
        LUISA_ASSERT((byte_alignment % 8u) == 0u && (rel_offset % 8u) == 0u,
                     "SPIR-V 8-byte companion heap addressing requires 8-byte alignment.");
        if (base_vec2 == spv::NoResult) {
            base_vec2 = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type,
                byte_offset, make_address_constant(3u));
        }
        auto vec2_offset = rel_offset / 8u;
        return vec2_offset == 0u ?
                   base_vec2 :
                   _builder.createBinOp(
                       spv::Op::OpIAdd, address_type,
                       base_vec2, make_address_constant(vec2_offset));
    };
    spv::Id base_vec4 = spv::NoResult;
    auto vec4_index_at = [&](size_t rel_offset) noexcept -> spv::Id {
        LUISA_ASSERT((byte_alignment % 16u) == 0u && (rel_offset % 16u) == 0u,
                     "SPIR-V 16-byte companion heap addressing requires 16-byte alignment.");
        if (base_vec4 == spv::NoResult) {
            base_vec4 = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type,
                byte_offset, make_address_constant(4u));
        }
        auto vec4_offset = rel_offset / 16u;
        return vec4_offset == 0u ?
                   base_vec4 :
                   _builder.createBinOp(
                       spv::Op::OpIAdd, address_type,
                       base_vec4, make_address_constant(vec4_offset));
    };
    auto store_to_buffer = [&](spv::Id target_buffer, spv::Id elem_index, spv::Id elem_val,
                               const SpirvAlignedMemoryAccessPlan &access_plan) noexcept {
        auto ptr = _create_access_chain(
            _builder.getStorageClass(target_buffer), target_buffer,
            {_builder.makeUintConstant(0u), elem_index});
        if (nonuniform) {
            _builder.addDecoration(ptr, spv::Decoration::NonUniformEXT);
        }
        if (access_plan.aligned()) {
            _builder.createStore(elem_val, ptr, access_plan.mask,
                                 spv::Scope::Max, access_plan.literal);
            return;
        }
        _builder.createStore(elem_val, ptr, access_plan.mask);
    };
    auto store_word = [&](spv::Id word_index, spv::Id word,
                          const SpirvAlignedMemoryAccessPlan &access_plan) noexcept {
        store_to_buffer(resolve_u1_buffer(), word_index, word, access_plan);
    };
    auto store_vec2 = [&](spv::Id vec2_index, spv::Id vec2_val,
                          const SpirvAlignedMemoryAccessPlan &access_plan) noexcept {
        store_to_buffer(resolve_u2_buffer(), vec2_index, vec2_val, access_plan);
    };
    auto store_vec4 = [&](spv::Id vec4_index, spv::Id vec4_val,
                          const SpirvAlignedMemoryAccessPlan &access_plan) noexcept {
        store_to_buffer(resolve_u4_buffer(), vec4_index, vec4_val, access_plan);
    };
    auto can_wide_bitcast_scalar = [&](const Type *scalar) noexcept -> bool {
        if (scalar == nullptr || !scalar->is_scalar() || scalar->is_bool()) {
            return false;
        }
        switch (scalar->tag()) {
            case Type::Tag::INT32:
            case Type::Tag::UINT32:
            case Type::Tag::FLOAT32:
            case Type::Tag::INT64:
            case Type::Tag::UINT64:
            case Type::Tag::FLOAT64:
            case Type::Tag::BFLOAT16:
                return true;
            case Type::Tag::FLOAT16:
                return _target_features.shader_float16;
            case Type::Tag::INT16:
            case Type::Tag::UINT16:
                return _target_features.shader_int16;
            default:
                return false;
        }
    };
    auto require_wide_bitcast_scalar = [&](const Type *scalar) noexcept {
        if (scalar->is_float16()) {
            _require_target_feature(target_feature::shader_float16,
                                    _target_features.shader_float16);
            _builder.addCapability(spv::Capability::Float16);
        } else if (scalar->is_int16() || scalar->is_uint16()) {
            _require_target_feature(target_feature::shader_int16,
                                    _target_features.shader_int16);
            _builder.addCapability(spv::Capability::Int16);
        }
    };

    auto emit_write = [&](auto &&self, spv::Id cur_value, const Type *cur_type, size_t rel_offset) noexcept -> void {
        if (cur_type->is_vector()) {
            auto component_type = cur_type->element();
            auto dim = cur_type->dimension();
            auto comp_size = component_type->size();
            auto active_bytes = comp_size * static_cast<size_t>(dim);
            auto cur_alignment = offset_alignment(byte_alignment, rel_offset);
            if (allow_wide_bindless && can_wide_bitcast_scalar(component_type)) {
                if (active_bytes == 16u) {
                    if ((cur_alignment % 16u) == 0u) {
                        require_wide_bitcast_scalar(component_type);
                        auto access_plan = plan_spirv_aligned_word_access(
                            memory_access, cur_alignment, 16u);
                        auto u4 = get_u4_type();
                        auto raw = _builder.getTypeId(cur_value) == u4 ?
                                       cur_value :
                                       _builder.createUnaryOp(spv::Op::OpBitcast, u4, cur_value);
                        store_vec4(vec4_index_at(rel_offset), raw, access_plan);
                        return;
                    }
                    if ((cur_alignment % 8u) == 0u && comp_size == 4u) {
                        auto half_type = Type::vector(component_type, 2u);
                        auto half_spv = _convert_type(half_type, Usage::READ);
                        self(self,
                             _builder.createRvalueSwizzle(spv::NoPrecision, half_spv, cur_value, {0u, 1u}),
                             half_type, rel_offset);
                        self(self,
                             _builder.createRvalueSwizzle(spv::NoPrecision, half_spv, cur_value, {2u, 3u}),
                             half_type, rel_offset + 8u);
                        return;
                    }
                } else if (active_bytes == 8u && (cur_alignment % 8u) == 0u) {
                    require_wide_bitcast_scalar(component_type);
                    auto access_plan = plan_spirv_aligned_word_access(
                        memory_access, cur_alignment, 8u);
                    auto u2 = get_u2_type();
                    auto raw = _builder.getTypeId(cur_value) == u2 ?
                                   cur_value :
                                   _builder.createUnaryOp(spv::Op::OpBitcast, u2, cur_value);
                    store_vec2(vec2_index_at(rel_offset), raw, access_plan);
                    return;
                } else if (dim == 3u && comp_size == 4u && (cur_alignment % 8u) == 0u) {
                    // Write only the 12 active bytes (`.xy` via `bdls_u2` + `.z`
                    // via `bdls`); never clobber the 4-byte trailing padding.
                    auto half_type = Type::vector(component_type, 2u);
                    auto half_spv = _convert_type(half_type, Usage::READ);
                    auto comp_spv = _convert_type(component_type, Usage::READ);
                    self(self,
                         _builder.createRvalueSwizzle(spv::NoPrecision, half_spv, cur_value, {0u, 1u}),
                         half_type, rel_offset);
                    self(self,
                         _builder.createCompositeExtract(cur_value, comp_spv, 2u),
                         component_type, rel_offset + 8u);
                    return;
                } else if (comp_size == 8u && (dim == 3u || dim == 4u) &&
                           (cur_alignment % 16u) == 0u) {
                    auto half_type = Type::vector(component_type, 2u);
                    auto half_spv = _convert_type(half_type, Usage::READ);
                    self(self,
                         _builder.createRvalueSwizzle(spv::NoPrecision, half_spv, cur_value, {0u, 1u}),
                         half_type, rel_offset);
                    if (dim == 3u) {
                        auto comp_spv = _convert_type(component_type, Usage::READ);
                        self(self,
                             _builder.createCompositeExtract(cur_value, comp_spv, 2u),
                             component_type, rel_offset + 16u);
                    } else {
                        self(self,
                             _builder.createRvalueSwizzle(spv::NoPrecision, half_spv, cur_value, {2u, 3u}),
                             half_type, rel_offset + 16u);
                    }
                    return;
                }
            }
            auto component_spv_type = _convert_type(component_type, Usage::READ);
            for (auto i = 0u; i < dim; ++i) {
                auto component = _builder.createCompositeExtract(cur_value, component_spv_type, i);
                self(self, component, component_type,
                     rel_offset + static_cast<size_t>(i) * comp_size);
            }
            return;
        }
        if (cur_type->is_cooperative_vector()) {
            auto component_type = cur_type->element();
            auto component_spv_type = _convert_type(component_type, Usage::READ);
            for (auto i = 0u; i < cur_type->dimension(); ++i) {
                auto component = _builder.createCompositeExtract(cur_value, component_spv_type, i);
                self(self, component, component_type,
                     rel_offset + static_cast<size_t>(i) * component_type->size());
            }
            return;
        }
        if (cur_type->is_matrix()) {
            auto column_type = Type::vector(cur_type->element(), cur_type->dimension());
            auto column_spv_type = _convert_type(column_type, Usage::READ);
            for (auto i = 0u; i < cur_type->dimension(); ++i) {
                auto column = _builder.createCompositeExtract(cur_value, column_spv_type, i);
                self(self, column, column_type,
                     rel_offset + static_cast<size_t>(i) * column_type->size());
            }
            return;
        }
        if (cur_type->is_array()) {
            auto element_type = cur_type->element();
            auto element_spv_type = _convert_type(element_type, Usage::READ);
            for (auto i = 0u; i < cur_type->dimension(); ++i) {
                auto element = _builder.createCompositeExtract(cur_value, element_spv_type, i);
                self(self, element, element_type,
                     rel_offset + static_cast<size_t>(i) * element_type->size());
            }
            return;
        }
        if (cur_type->is_structure()) {
            auto members = cur_type->members();
            size_t member_offset = 0u;
            for (auto i = 0u; i < members.size(); ++i) {
                auto member = members[i];
                member_offset = luisa::align(member_offset, member->alignment());
                auto field = _builder.createCompositeExtract(
                    cur_value, _convert_type(member, Usage::READ), static_cast<uint32_t>(i));
                self(self, field, member, rel_offset + member_offset);
                member_offset += member->size();
            }
            return;
        }

        LUISA_ASSERT(cur_type->is_scalar(),
                     "SPIR-V word-storage buffer write does not support type {}.",
                     cur_type->description());
        auto scalar_size = cur_type->size();
        LUISA_ASSERT(scalar_size == 1u || scalar_size == 2u || scalar_size == 4u || scalar_size == 8u,
                     "SPIR-V word-storage scalar write requires a 1-, 2-, 4-, or 8-byte type, got {} bytes for {}.",
                     scalar_size, cur_type->description());

        // Same frozen proof as the read path: the exact byte alignment of this
        // leaf decides the literal of the word at `rel_offset`, and
        // `offset_alignment(byte_alignment, rel_offset + 4u)` covers any word
        // four bytes further. The masked compare-exchange window keeps its
        // plain atomic path, which the plan never annotates.
        auto cur_alignment = offset_alignment(byte_alignment, rel_offset);
        auto aligned_access =
            plan_spirv_aligned_word_access(memory_access, cur_alignment);
        auto shifted_access = plan_spirv_aligned_word_access(
            memory_access, offset_alignment(byte_alignment, rel_offset + 4u));
        auto scalar_word = [&]() noexcept {
            if (cur_type->is_bool()) {
                return _builder.createOp(
                    spv::Op::OpSelect, uint_type,
                    {cur_value, _builder.makeUintConstant(1u), _builder.makeUintConstant(0u)});
            }
            auto value_type = _builder.getTypeId(cur_value);
            if (scalar_size == 4u) {
                return value_type == uint_type ? cur_value :
                                                 _builder.createUnaryOp(spv::Op::OpBitcast, uint_type, cur_value);
            }
            auto bit_width = static_cast<int32_t>(scalar_size * 8u);
            auto raw_type = _builder.makeUintType(bit_width);
            auto raw = value_type == raw_type ? cur_value :
                                                _builder.createUnaryOp(spv::Op::OpBitcast, raw_type, cur_value);
            return _builder.createUnaryOp(spv::Op::OpUConvert, uint_type, raw);
        };

        auto word_aligned = (byte_alignment % 4u) == 0u && (rel_offset % 4u) == 0u;
        if (scalar_size == 4u && word_aligned) {
            store_word(word_index_at(rel_offset), scalar_word(), aligned_access);
            return;
        }
        if (scalar_size == 8u && allow_wide_bindless && (cur_alignment % 8u) == 0u) {
            auto wide_access = plan_spirv_aligned_word_access(
                memory_access, cur_alignment, 8u);
            auto raw = _builder.createUnaryOp(spv::Op::OpBitcast, get_u2_type(), cur_value);
            store_vec2(vec2_index_at(rel_offset), raw, wide_access);
            return;
        }
        if (scalar_size == 8u && word_aligned) {
            auto raw_type = _builder.makeVectorType(uint_type, 2);
            auto raw = _builder.createUnaryOp(spv::Op::OpBitcast, raw_type, cur_value);
            store_word(word_index_at(rel_offset),
                       _builder.createCompositeExtract(raw, uint_type, 0u),
                       aligned_access);
            // The high word starts four bytes later and carries the shifted proof.
            store_word(word_index_at(rel_offset + 4u),
                       _builder.createCompositeExtract(raw, uint_type, 1u),
                       shifted_access);
            return;
        }

        spv::Id low_word = spv::NoResult;
        spv::Id high_word = spv::NoResult;
        if (scalar_size <= 4u) {
            low_word = scalar_word();
        } else {
            auto raw_type = _builder.makeVectorType(uint_type, 2);
            auto raw = _builder.createUnaryOp(spv::Op::OpBitcast, raw_type, cur_value);
            low_word = _builder.createCompositeExtract(raw, uint_type, 0u);
            high_word = _builder.createCompositeExtract(raw, uint_type, 1u);
        }
        auto write_word_window = [&](spv::Id address, spv::Id raw, size_t byte_count, bool can_cross_word) noexcept {
            LUISA_ASSERT(byte_count > 0u && byte_count <= 4u,
                         "SPIR-V masked word window must contain between one and four bytes.");
            auto target_u1_buffer = resolve_u1_buffer();
            auto word_index = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, address_type, address, make_address_constant(2u));
            auto byte_in_word = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, address_type, address, make_address_constant(3u));
            byte_in_word = _ensure_type(byte_in_word, uint_type);
            auto shift = _builder.createBinOp(
                spv::Op::OpIMul, uint_type, byte_in_word, _builder.makeUintConstant(8u));
            auto raw_mask_value = byte_count == 4u ?
                                      0xffffffffu :
                                      static_cast<uint32_t>((uint64_t{1u} << (byte_count * 8u)) - 1u);
            auto raw_mask = _builder.makeUintConstant(raw_mask_value);
            auto first_mask = _builder.createBinOp(
                spv::Op::OpShiftLeftLogical, uint_type, raw_mask, shift);
            auto first_value = _builder.createBinOp(
                spv::Op::OpShiftLeftLogical, uint_type, raw, shift);
            _emit_buffer_write_word_masked(target_u1_buffer, word_index, first_value, first_mask, nonuniform);
            if (!can_cross_word) { return; }

            auto crosses = _builder.createBinOp(
                spv::Op::OpUGreaterThan, _builder.makeBoolType(), byte_in_word,
                _builder.makeUintConstant(static_cast<uint32_t>(4u - byte_count)));
            auto increment = _builder.createTriOp(
                spv::Op::OpSelect, address_type, crosses,
                make_address_constant(1u), make_address_constant(0u));
            auto next_word_index = _builder.createBinOp(
                spv::Op::OpIAdd, address_type, word_index, increment);
            auto inverse_bytes = _builder.createBinOp(
                spv::Op::OpISub, uint_type, _builder.makeUintConstant(4u), byte_in_word);
            inverse_bytes = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, uint_type, inverse_bytes, _builder.makeUintConstant(3u));
            auto inverse_shift = _builder.createBinOp(
                spv::Op::OpIMul, uint_type, inverse_bytes, _builder.makeUintConstant(8u));
            auto second_mask = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, uint_type, raw_mask, inverse_shift);
            second_mask = _builder.createTriOp(
                spv::Op::OpSelect, uint_type, crosses, second_mask, _builder.makeUintConstant(0u));
            auto second_value = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, uint_type, raw, inverse_shift);
            second_value = _builder.createTriOp(
                spv::Op::OpSelect, uint_type, crosses, second_value, _builder.makeUintConstant(0u));
            _emit_buffer_write_word_masked(target_u1_buffer, next_word_index, second_value, second_mask, nonuniform);
        };
        auto cur_address = add_byte_offset(byte_offset, rel_offset);
        if (scalar_size <= 4u) {
            auto can_cross_word = scalar_size > 1u && cur_alignment < scalar_size;
            write_word_window(cur_address, low_word, scalar_size, can_cross_word);
        } else {
            write_word_window(cur_address, low_word, 4u, true);
            write_word_window(add_byte_offset(cur_address, 4u), high_word, 4u, true);
        }
    };

    emit_write(emit_write, value, elem_type, 0u);
}

void SpirvCodegenEntry::_emit_buffer_write(spv::Id buffer, spv::Id index, spv::Id value, const Type *value_type, const Type *buffer_type, BufferIndexUnit index_unit, spv::MemoryAccessMask memory_access, size_t byte_index_alignment, const BindlessBufferBinding *bindless_binding) noexcept {
    auto typed_buffer = buffer_type != nullptr && buffer_type->is_buffer() &&
                        buffer_type->element() != nullptr && !_buffer_uses_word_storage(buffer_type);
    if (typed_buffer) {
        LUISA_ASSERT(index_unit == BufferIndexUnit::ELEMENT,
                     "SPIR-V byte-addressed access cannot use a typed buffer binding.");
        LUISA_ASSERT(value_type == buffer_type->element(),
                     "SPIR-V typed buffer write type {} does not match buffer element type {}.",
                     value_type->description(), buffer_type->element()->description());
        if (_direct_buffer_metadata_indices.contains(buffer)) {
            auto index_type = _builder.getTypeId(index);
            LUISA_ASSERT(_builder.isIntType(index_type) ||
                             _builder.isUintType(index_type),
                         "SPIR-V typed buffer index must be an integer scalar.");
            auto address_type = _builder.getScalarTypeWidth(index_type) == 64u ?
                                    _builder.makeUintType(64) :
                                    _builder.makeUintType(32);
            auto element_bias = _load_direct_buffer_element_bias(
                buffer, buffer_type->element()->size(), address_type);
            index = _builder.createBinOp(
                spv::Op::OpIAdd, address_type,
                _ensure_type(index, address_type), element_bias);
        }
        auto ptr = _create_access_chain(
            _builder.getStorageClass(buffer), buffer,
            {_builder.makeUintConstant(0u), index});
        auto pointee_type = _builder.getContainedTypeId(_builder.getTypeId(ptr));
        if (_builder.getTypeId(value) != pointee_type) {
            value = _builder.createUnaryOp(spv::Op::OpCopyLogical, pointee_type, value);
        }
        // Mirrors the typed read path: the element's Vulkan base alignment is
        // the exact proof of this access.
        auto layout = plan_spirv_typed_buffer_layout(value_type);
        auto aligned_access =
            layout.compatible() ?
                plan_spirv_aligned_word_access(
                    memory_access, layout.base_alignment,
                    largest_storage_scalar_size(value_type)) :
                SpirvAlignedMemoryAccessPlan{.mask = memory_access};
        if (aligned_access.aligned()) {
            _builder.createStore(value, ptr, aligned_access.mask,
                                 spv::Scope::Max, aligned_access.literal);
        } else {
            _builder.createStore(value, ptr, aligned_access.mask);
        }
        return;
    }
    if (buffer_type != nullptr && buffer_type->is_buffer() && buffer_type->element() != nullptr) {
        LUISA_ASSERT(value_type == buffer_type->element(),
                     "SPIR-V word-storage buffer write type {} does not match buffer element type {}.",
                     value_type->description(), buffer_type->element()->description());
    }
    auto index_type = _builder.getTypeId(index);
    LUISA_ASSERT(_builder.isIntType(index_type) || _builder.isUintType(index_type),
                 "SPIR-V word-storage buffer index must be an integer scalar.");
    auto index_width = _builder.getScalarTypeWidth(index_type);
    auto address_type = index_width > 32 ? _builder.makeUintType(64) : _builder.makeUintType(32);
    auto byte_offset = _ensure_type(index, address_type);
    auto byte_alignment = index_unit == BufferIndexUnit::BYTE ?
                              byte_index_alignment :
                              size_t{1u};
    if (index_unit == BufferIndexUnit::ELEMENT) {
        byte_offset = _builder.createBinOp(
            spv::Op::OpIMul, address_type, byte_offset,
            index_width > 32 ?
                _builder.makeUint64Constant(static_cast<uint64_t>(value_type->size())) :
                _builder.makeUintConstant(static_cast<uint32_t>(value_type->size())));
        byte_alignment = std::gcd(value_type->size(), size_t{16u});
    }
    if (buffer != spv::NoResult && _direct_buffer_metadata_indices.contains(buffer)) {
        byte_offset = _add_direct_buffer_bias(buffer, byte_offset);
        // Direct typed-buffer metadata preserves the logical element-stride
        // alignment proved by storage_buffer_descriptor_range(). Byte-buffer
        // callers have already intersected the index and runtime-bias facts.
    }
    _emit_buffer_write_impl(buffer, byte_offset, value, value_type, byte_alignment, memory_access, bindless_binding);
}

spv::Id SpirvCodegenEntry::_emit_typed_bindless_access(
    spv::Id bindless_array, BindlessBufferBinding binding, spv::Id index,
    const Type *type, spv::Id store_value) noexcept {
    auto index_type = _builder.getTypeId(index);
    LUISA_ASSERT(_builder.isIntType(index_type) || _builder.isUintType(index_type),
                 "SPIR-V bindless buffer element index must be an integer scalar.");
    auto wide = _builder.getScalarTypeWidth(index_type) > 32u;
    auto address_type = _builder.makeUintType(wide ? 64 : 32);
    auto constant = [&](size_t n) noexcept {
        return wide ? _builder.makeUint64Constant(n) :
                      _builder.makeUintConstant(static_cast<uint32_t>(n));
    };
    auto scaled = _builder.createBinOp(spv::Op::OpIMul, address_type,
                                       _ensure_type(index, address_type), constant(type->size()));
    auto bias = _load_bindless_buffer_metadata(
        bindless_array, binding.slot_index,
        StorageBufferMetadataField::DESCRIPTOR_BIAS_BYTES, address_type);
    auto offset = _builder.createBinOp(spv::Op::OpIAdd, address_type, scaled, bias);
    auto emit = [&](size_t alignment) noexcept -> spv::Id {
        if (store_value == spv::NoResult) {
            return _emit_buffer_read_impl(spv::NoResult, offset, type, alignment,
                                          spv::MemoryAccessMask::MaskNone, &binding);
        }
        _emit_buffer_write_impl(spv::NoResult, offset, store_value, type, alignment,
                                spv::MemoryAccessMask::MaskNone, &binding);
        return spv::NoResult;
    };

    // The stride proves alignment only for the scaled index. A slot can be
    // populated with any byte slice, even when accessed through buffer<T>.
    auto alignment = std::gcd(type->size(), std::min<size_t>(type->alignment(), spirv_max_aligned_access));
    if (alignment <= 1u) { return emit(1u); }
    auto low_bits = _builder.createBinOp(spv::Op::OpBitwiseAnd, address_type, bias, constant(alignment - 1u));
    auto aligned = _builder.createBinOp(spv::Op::OpIEqual, _builder.makeBoolType(), low_bits, constant(0u));
    auto *header = _builder.getBuildPoint();
    auto *fast = _create_physical_block();
    auto *slow = _create_physical_block();
    auto *merge = _create_physical_block();

    // Leave the header open for lazy per-width descriptor chains. Only the
    // chosen arm may access memory; the slow arm can contain nested CAS loops.
    binding.heap_access_block = header;
    _set_current_tail(fast);
    auto fast_value = emit(alignment);
    auto *fast_tail = _builder.getBuildPoint();
    _builder.createBranch(false, merge);
    _set_current_tail(slow);
    auto slow_value = emit(1u);
    auto *slow_tail = _builder.getBuildPoint();
    _builder.createBranch(false, merge);

    _set_current_tail(header);
    auto selection = luisa::make_unique<spv::Instruction>(spv::Op::OpSelectionMerge);
    selection->addIdOperand(merge->getId());
    selection->addImmediateOperand(spv::SelectionControlMask::MaskNone);
    header->addInstruction(to_std_unique_ptr(std::move(selection)));
    _builder.createConditionalBranch(aligned, fast, slow);
    _set_current_tail(merge);
    if (store_value != spv::NoResult) { return spv::NoResult; }
    return _builder.createOp(spv::Op::OpPhi, _builder.getTypeId(fast_value),
                             {fast_value, fast_tail->getId(), slow_value, slow_tail->getId()});
}

namespace {

[[nodiscard]] CoopRefVecType spirv_cooperative_interpretation(
    const xir::Value *interp) noexcept {
    uint64_t raw = 0u;
    LUISA_ASSERT(
        interp != nullptr &&
            xir::try_decode_constant_nonnegative_integer(interp, raw) &&
            raw <= std::numeric_limits<uint32_t>::max(),
        "SPIR-V cooperative-vector interpretation must be a uint32 constant.");
    return static_cast<CoopRefVecType>(raw);
}

[[nodiscard]] uint32_t spirv_cooperative_component_byte_size(
    const xir::Value *interp) noexcept {
    switch (spirv_cooperative_interpretation(interp)) {
        case CoopRefVecType::UINT8:
        case CoopRefVecType::INT8:
        case CoopRefVecType::FLOAT8_E4M3:
        case CoopRefVecType::FLOAT8_E5M2: return 1u;
        case CoopRefVecType::FLOAT16: return 2u;
        case CoopRefVecType::UINT32:
        case CoopRefVecType::INT32:
        case CoopRefVecType::FLOAT32: return 4u;
    }
    return 2u;
}

[[nodiscard]] spv::Id spirv_cooperative_component_type_constant(
    spv::Builder &builder, const xir::Value *interp) noexcept {
    uint32_t component = 0u;
    switch (spirv_cooperative_interpretation(interp)) {
        case CoopRefVecType::UINT8: component = 7u; break;
        case CoopRefVecType::INT8: component = 3u; break;
        case CoopRefVecType::UINT32: component = 9u; break;
        case CoopRefVecType::INT32: component = 5u; break;
        case CoopRefVecType::FLOAT16: component = 0u; break;
        case CoopRefVecType::FLOAT32: component = 1u; break;
        case CoopRefVecType::FLOAT8_E4M3: component = 1000491002u; break;
        case CoopRefVecType::FLOAT8_E5M2: component = 1000491003u; break;
    }
    return builder.makeIntConstant(static_cast<int32_t>(component));
}

[[nodiscard]] const Type *spirv_cooperative_ref_element_type(
    const xir::Value *interp) noexcept {
    switch (spirv_cooperative_interpretation(interp)) {
        case CoopRefVecType::UINT8: return Type::of<uint8_t>();
        case CoopRefVecType::INT8: return Type::of<int8_t>();
        case CoopRefVecType::UINT32: return Type::of<uint32_t>();
        case CoopRefVecType::INT32: return Type::of<int32_t>();
        case CoopRefVecType::FLOAT16: return Type::of<half>();
        case CoopRefVecType::FLOAT32: return Type::of<float>();
        case CoopRefVecType::FLOAT8_E4M3: return Type::from("float8e4m3");
        case CoopRefVecType::FLOAT8_E5M2: return Type::from("float8e5m2");
    }
    return Type::of<float>();
}

[[nodiscard]] spv::Id spirv_cooperative_scalar_component_constant(
    spv::Builder &builder, const Type *type) noexcept {
    uint32_t component = 0u;
    switch (type == nullptr ? Type::Tag::CUSTOM : type->tag()) {
        case Type::Tag::FLOAT16: component = 0u; break;
        case Type::Tag::FLOAT32: component = 1u; break;
        case Type::Tag::FLOAT64: component = 2u; break;
        case Type::Tag::INT8: component = 3u; break;
        case Type::Tag::INT16: component = 4u; break;
        case Type::Tag::INT32: component = 5u; break;
        case Type::Tag::INT64: component = 6u; break;
        case Type::Tag::UINT8: component = 7u; break;
        case Type::Tag::UINT16: component = 8u; break;
        case Type::Tag::UINT32: component = 9u; break;
        case Type::Tag::UINT64: component = 10u; break;
        case Type::Tag::FLOAT8_E4M3: component = 1000491002u; break;
        case Type::Tag::FLOAT8_E5M2: component = 1000491003u; break;
        default:
            LUISA_ERROR_WITH_LOCATION(
                "SPIR-V cooperative-vector input component type {} is not "
                "representable.",
                type == nullptr ? "<null>" : type->description());
    }
    return builder.makeIntConstant(static_cast<int32_t>(component));
}

[[nodiscard]] spv::Id spirv_cooperative_matrix_type_ext(
    spv::Builder &builder, const xir::Value *interpretation,
    uint32_t rows, uint32_t columns,
    spv::CooperativeMatrixUse use) noexcept {
    auto component = spirv_cooperative_component_type_constant(
        builder, interpretation);
    auto rows_id = builder.makeIntConstant(static_cast<int32_t>(rows));
    auto columns_id = builder.makeIntConstant(static_cast<int32_t>(columns));
    auto use_id = builder.makeIntConstant(static_cast<int32_t>(use));
    return builder.makeCooperativeVectorMatrixTypeEXT(
        component, rows_id, columns_id, use_id);
}

}// namespace

void SpirvCodegenEntry::_emit_resource_read_inst(const xir::ResourceReadInst *inst) noexcept {
    auto type = _convert_type(inst->type(), Usage::READ);
    spv::Id id = spv::NoResult;
    auto uint_type = _builder.makeUintType(32);

    switch (inst->op()) {
        case xir::ResourceReadOp::BUFFER_READ: {
            auto buffer = _emit_value(inst->operand(0));
            auto index = _emit_value(inst->operand(1));
            id = _emit_buffer_read(buffer, index, inst->type(), inst->operand(0)->type(), BufferIndexUnit::ELEMENT);
            break;
        }
        case xir::ResourceReadOp::BUFFER_VOLATILE_READ: {
            _builder.createMemoryBarrier(spv::Scope::Device,
                                         spv::MemorySemanticsAllMemory |
                                             spv::MemorySemanticsMask::AcquireRelease);
            auto buffer = _emit_value(inst->operand(0));
            auto index = _emit_value(inst->operand(1));
            id = _emit_buffer_read(buffer, index, inst->type(), inst->operand(0)->type(), BufferIndexUnit::ELEMENT, spv::MemoryAccessMask::Volatile);
            break;
        }
        case xir::ResourceReadOp::BYTE_BUFFER_READ: {
            auto buffer = _emit_value(inst->operand(0));
            auto byte_index = _emit_value(inst->operand(1));
            auto byte_alignment = std::gcd(
                xir::integer_value_guaranteed_alignment(
                    inst->operand(1), spirv_max_aligned_access),
                _direct_buffer_bias_alignment(inst->operand(0)));
            id = _emit_buffer_read(
                buffer, byte_index, inst->type(), nullptr,
                BufferIndexUnit::BYTE,
                spv::MemoryAccessMask::MaskNone, byte_alignment);
            break;
        }
        case xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ: {
            _builder.createMemoryBarrier(spv::Scope::Device,
                                         spv::MemorySemanticsAllMemory |
                                             spv::MemorySemanticsMask::AcquireRelease);
            auto buffer = _emit_value(inst->operand(0));
            auto byte_index = _emit_value(inst->operand(1));
            auto byte_alignment = std::gcd(
                xir::integer_value_guaranteed_alignment(
                    inst->operand(1), spirv_max_aligned_access),
                _direct_buffer_bias_alignment(inst->operand(0)));
            id = _emit_buffer_read(
                buffer, byte_index, inst->type(), nullptr,
                BufferIndexUnit::BYTE,
                spv::MemoryAccessMask::Volatile, byte_alignment);
            break;
        }
        case xir::ResourceReadOp::TEXTURE2D_READ:
        case xir::ResourceReadOp::TEXTURE3D_READ: {
            auto tex_array = _emit_value(inst->operand(0));
            auto coord = _emit_value(inst->operand(1));
            auto tex = _load_texture(tex_array);
            if (_is_storage_image_map.at(tex_array)) {
                auto image_type = _builder.getImageType(tex);
                if (_builder.getImageTypeFormat(image_type) == spv::ImageFormat::Unknown) {
                    _require_target_feature(
                        target_feature::storage_image_read_without_format,
                        _target_features.storage_image_read_without_format);
                    _builder.addCapability(spv::Capability::StorageImageReadWithoutFormat);
                }
                id = _builder.createOp(spv::Op::OpImageRead, type, {tex, coord});
            } else {
                std::vector<spv::IdImmediate> operands;
                operands.emplace_back(true, tex);
                operands.emplace_back(true, coord);
                operands.emplace_back(false, spv::ImageOperandsMask::Lod);
                operands.emplace_back(true, _builder.makeUintConstant(0u));
                id = _builder.createOp(spv::Op::OpImageFetch, type, operands);
            }
            break;
        }
        case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ:
        case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ:
        case xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL:
        case xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL: {
            auto op = inst->op();
            auto is_2d = op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ ||
                         op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL;
            auto has_level = op == xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL ||
                             op == xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL;
            auto bindless_array = _emit_value(inst->operand(0));
            auto binding = _load_bindless_texture_binding(
                bindless_array, inst->operand(1), is_2d,
                inst->bindless_access());
            auto coord = _emit_value(inst->operand(2));
            auto lod = has_level ?
                           _ensure_type(_emit_value(inst->operand(3)), uint_type) :
                           _builder.makeUintConstant(0u);
            std::vector<spv::IdImmediate> operands;
            operands.emplace_back(true, binding.image);
            operands.emplace_back(true, coord);
            operands.emplace_back(false, spv::ImageOperandsMask::Lod);
            operands.emplace_back(true, lod);
            id = _builder.createOp(
                spv::Op::OpImageFetch, type, operands);
            break;
        }
        case xir::ResourceReadOp::BINDLESS_BUFFER_READ: {
            auto bindless_array = _emit_value(inst->operand(0));
            auto binding = _load_bindless_buffer_binding(
                bindless_array, inst->operand(1),
                inst->bindless_access());
            id = _emit_typed_bindless_access(
                bindless_array, binding, _emit_value(inst->operand(2)), inst->type());
            break;
        }
        case xir::ResourceReadOp::BINDLESS_BYTE_BUFFER_READ: {
            auto bindless_array = _emit_value(inst->operand(0));
            auto binding = _load_bindless_buffer_binding(
                bindless_array, inst->operand(1),
                inst->bindless_access());
            auto byte_index = _emit_value(inst->operand(2));
            byte_index = _add_bindless_buffer_bias(
                bindless_array, binding.slot_index, byte_index,
                inst->bindless_access());
            id = _emit_buffer_read(
                spv::NoResult, byte_index, inst->type(), nullptr,
                BufferIndexUnit::BYTE,
                spv::MemoryAccessMask::MaskNone,
                1u, &binding);
            break;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOAD:
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD: {
            auto bindless = inst->op() == xir::ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD;
            if (_use_ext_cooperative_vector()) {
                spv::Id buffer = spv::NoResult;
                spv::Id byte_offset;
                size_t byte_alignment = 1u;
                BindlessBufferBinding bindless_binding{};
                if (bindless) {
                    auto bindless_array = _emit_value(inst->operand(0));
                    bindless_binding = _load_bindless_buffer_binding(
                        bindless_array, inst->operand(1), inst->bindless_access());
                    byte_offset = _ensure_type(
                        _emit_value(inst->operand(2)), uint_type);
                    byte_offset = _add_bindless_buffer_bias(
                        bindless_array, bindless_binding.slot_index, byte_offset,
                        inst->bindless_access());
                } else {
                    buffer = _emit_value(inst->operand(0));
                    byte_offset = _ensure_type(
                        _emit_value(inst->operand(1)), uint_type);
                    byte_alignment = std::gcd(
                        xir::integer_value_guaranteed_alignment(
                            inst->operand(1), spirv_max_aligned_access),
                        _direct_buffer_bias_alignment(inst->operand(0)));
                }
                // SPV_EXT_cooperative_vector has no native cooperative-vector
                // buffer load; lower the byte-addressed vector component-wise
                // into an ordinary OpTypeVector value.
                id = _emit_buffer_read(
                    buffer, byte_offset, inst->type(), nullptr,
                    BufferIndexUnit::BYTE,
                    spv::MemoryAccessMask::MaskNone, byte_alignment,
                    bindless ? &bindless_binding : nullptr);
                break;
            }
            spv::Id pointer;
            spv::Id offset;
            if (bindless) {
                auto bindless_array = _emit_value(inst->operand(0));
                auto binding = _load_bindless_buffer_binding(
                    bindless_array, inst->operand(1), inst->bindless_access());
                pointer = _emit_cooperative_array_pointer(
                    _resolve_bindless_heap_buffer(binding));
                offset = _ensure_type(_emit_value(inst->operand(2)), uint_type);
                offset = _add_bindless_buffer_bias(
                    bindless_array, binding.slot_index, offset,
                    inst->bindless_access());
            } else {
                pointer = _emit_cooperative_array_pointer(_emit_value(inst->operand(0)));
                offset = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            }
            std::vector<spv::IdImmediate> operands;
            operands.emplace_back(true, pointer);
            operands.emplace_back(true, offset);
            id = _builder.createOp(spv::Op::OpCooperativeVectorLoadNV, type, operands);
            break;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SPLAT: {
            auto scalar = _emit_value(inst->operand(0));
            auto component = _convert_type(inst->type()->element(), Usage::READ);
            scalar = _ensure_type(scalar, component);
            std::vector<spv::Id> constituents(
                inst->type()->dimension(), scalar);
            id = _builder.createCompositeConstruct(type, constituents);
            break;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_CAST: {
            auto value = _emit_value(inst->operand(0));
            auto component = _convert_type(inst->type()->element(), Usage::READ);
            auto dst_elem = inst->type()->element();
            auto src_elem = inst->operand(0)->type()->element();
            spv::Op op;
            if (dst_elem->is_float32() || dst_elem->is_float16() || dst_elem->is_float64()) {
                op = (src_elem->is_int() || src_elem->is_uint()) ?
                         (src_elem->is_int() ? spv::Op::OpConvertSToF : spv::Op::OpConvertUToF) :
                         spv::Op::OpFConvert;
            } else if (dst_elem->is_int()) {
                op = (src_elem->is_float32() || src_elem->is_float16() || src_elem->is_float64()) ?
                         spv::Op::OpConvertFToS : spv::Op::OpSConvert;
            } else if (dst_elem->is_uint()) {
                op = (src_elem->is_float32() || src_elem->is_float16() || src_elem->is_float64()) ?
                         spv::Op::OpConvertFToU : spv::Op::OpUConvert;
            } else {
                LUISA_ERROR_WITH_LOCATION(
                    "SPIR-V cooperative-vector cast to {} is not supported.",
                    dst_elem->description());
            }
            // build the result component-wise through composite extract/construct
            auto n = inst->type()->dimension();
            std::vector<spv::Id> constituents;
            constituents.reserve(n);
            for (auto i = 0u; i < n; i++) {
                auto elem = _builder.createCompositeExtract(
                    value, _convert_type(src_elem, Usage::READ), {i});
                constituents.emplace_back(
                    _builder.createUnaryOp(op, component, elem));
            }
            id = _builder.createCompositeConstruct(type, constituents);
            break;
        }
        case xir::ResourceReadOp::COOPERATIVE_MUL:
        case xir::ResourceReadOp::COOPERATIVE_MUL_ADD:
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL:
        case xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD: {
            auto bindless = inst->op() == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL ||
                        inst->op() == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD;
            auto mul_add = inst->op() == xir::ResourceReadOp::COOPERATIVE_MUL_ADD ||
                       inst->op() == xir::ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD;
            // canonical operand layout (see ast2xir):
            //   plain:    (matrix_buffer, matrix_offset, [bias_buffer, bias_offset,] input, matrix_interp[, bias_interp])
            //   bindless: (bindless, matrix_slot, matrix_offset, [bias_slot, bias_offset,] input, matrix_interp[, bias_interp])
            auto input_index = bindless ? (mul_add ? 5u : 3u) : (mul_add ? 4u : 2u);
            auto interp_index = input_index + 1u;
            auto input_value = inst->operand(input_index);
            auto input = _emit_value(input_value);
            if (_use_ext_cooperative_vector()) {
                auto matrix_interpretation = inst->operand(interp_index);
                auto interpretation = spirv_cooperative_interpretation(matrix_interpretation);
                if (interpretation == CoopRefVecType::FLOAT8_E4M3 ||
                             interpretation == CoopRefVecType::FLOAT8_E5M2) {
                    LUISA_ERROR_WITH_LOCATION(
                        "SPV_EXT_cooperative_vector matrix load cannot use the "
                        "canonical row-major layout with an FP8 matrix component "
                        "(Vulkan requires InferencingOptimalEXT/TrainingOptimalEXT).");
                }
                spv::Id matrix_buffer;
                spv::Id matrix_byte_offset;
                if (bindless) {
                    auto bindless_array = _emit_value(inst->operand(0));
                    auto binding = _load_bindless_buffer_binding(
                        bindless_array, inst->operand(1), inst->bindless_access());
                    matrix_buffer = _resolve_bindless_heap_buffer(binding);
                    matrix_byte_offset = _ensure_type(_emit_value(inst->operand(2)), uint_type);
                    matrix_byte_offset = _add_bindless_buffer_bias(
                        bindless_array, binding.slot_index, matrix_byte_offset,
                        inst->bindless_access());
                } else {
                    matrix_buffer = _emit_value(inst->operand(0));
                    matrix_byte_offset = _ensure_type(_emit_value(inst->operand(1)), uint_type);
                    matrix_byte_offset = _add_direct_buffer_bias(
                        matrix_buffer, matrix_byte_offset);
                }
                _builder.addExtension(spv::E_SPV_EXT_cooperative_vector);
                _builder.addCapability(spv::Capability::CooperativeVectorEXT);
                auto m_dim = static_cast<uint32_t>(inst->type()->dimension());
                auto k_dim = static_cast<uint32_t>(input_value->type()->dimension());
                auto matrix_type = spirv_cooperative_matrix_type_ext(
                    _builder, matrix_interpretation, m_dim, k_dim,
                    spv::CooperativeMatrixUse::MatrixAKHR);
                auto matrix_pointer = _emit_cooperative_element_pointer_ext(
                    matrix_buffer, matrix_byte_offset);
                auto layout = _builder.makeIntConstant(static_cast<int32_t>(
                    spv::CooperativeVectorMatrixLayout::RowMajorEXT));
                auto transpose = _builder.makeBoolConstant(false);
                auto mat_elem_bytes = spirv_cooperative_component_byte_size(matrix_interpretation);
                auto stride = _builder.makeIntConstant(static_cast<int32_t>(k_dim * mat_elem_bytes));
                auto matrix = _builder.createOp(
                    spv::Op::OpCooperativeVectorMatrixLoadEXT, matrix_type,
                    std::vector<spv::Id>{matrix_pointer, layout, transpose, stride});
                spv::Id bias = spv::NoResult;
                const Type *bias_elem_type = nullptr;
                if (mul_add) {
                    auto bias_interpretation = inst->operand(interp_index + 1u);
                    bias_elem_type = spirv_cooperative_ref_element_type(bias_interpretation);
                    auto bias_type = Type::cooperative_vector(bias_elem_type, m_dim);
                    spv::Id bias_buffer = spv::NoResult;
                    spv::Id bias_byte_offset;
                    size_t bias_byte_alignment = 1u;
                    BindlessBufferBinding bias_bindless_binding{};
                    if (bindless) {
                        auto bindless_array = _emit_value(inst->operand(0));
                        bias_bindless_binding = _load_bindless_buffer_binding(
                            bindless_array, inst->operand(3), inst->bindless_access());
                        bias_byte_offset = _ensure_type(_emit_value(inst->operand(4)), uint_type);
                        bias_byte_offset = _add_bindless_buffer_bias(
                            bindless_array, bias_bindless_binding.slot_index, bias_byte_offset,
                            inst->bindless_access());
                    } else {
                        bias_buffer = _emit_value(inst->operand(2));
                        bias_byte_offset = _ensure_type(_emit_value(inst->operand(3)), uint_type);
                        bias_byte_alignment = std::gcd(
                            xir::integer_value_guaranteed_alignment(
                                inst->operand(3), spirv_max_aligned_access),
                            _direct_buffer_bias_alignment(inst->operand(2)));
                    }
                    bias = _emit_buffer_read(
                        bias_buffer, bias_byte_offset, bias_type, nullptr,
                        BufferIndexUnit::BYTE,
                        spv::MemoryAccessMask::MaskNone, bias_byte_alignment,
                        bindless ? &bias_bindless_binding : nullptr);
                }
                auto input_interpretation = spirv_cooperative_scalar_component_constant(
                    _builder, input_value->type()->element());
                uint32_t matrix_operands = 0u;
                if (input_value->type()->element()->is_int()) {
                    matrix_operands |= static_cast<uint32_t>(
                        spv::CooperativeMatrixOperandsMask::MatrixBSignedComponentsKHR);
                }
                if (mul_add && bias_elem_type->is_int()) {
                    matrix_operands |= static_cast<uint32_t>(
                        spv::CooperativeMatrixOperandsMask::MatrixCSignedComponentsKHR);
                }
                if (inst->type()->element()->is_int()) {
                    matrix_operands |= static_cast<uint32_t>(
                        spv::CooperativeMatrixOperandsMask::MatrixResultSignedComponentsKHR);
                }
                std::vector<spv::IdImmediate> operands;
                operands.emplace_back(true, matrix);
                operands.emplace_back(true, input);
                operands.emplace_back(true, input_interpretation);
                if (mul_add) { operands.emplace_back(true, bias); }
                if (matrix_operands != 0u) {
                    operands.emplace_back(false, matrix_operands);
                }
                id = _builder.createOp(
                    mul_add ? spv::Op::OpCooperativeVectorMatrixMulAddEXT :
                    spv::Op::OpCooperativeVectorMatrixMulEXT,
                    type, operands);
                break;
            }
            std::vector<spv::IdImmediate> operands;
            operands.emplace_back(true, input);
            operands.emplace_back(
                true, spirv_cooperative_scalar_component_constant(
                            _builder, input_value->type()->element()));
            spv::Id matrix_pointer;
            spv::Id matrix_offset;
            if (bindless) {
                auto bindless_array = _emit_value(inst->operand(0));
                auto binding = _load_bindless_buffer_binding(
                    bindless_array, inst->operand(1), inst->bindless_access());
                matrix_pointer = _emit_cooperative_array_pointer(
                    _resolve_bindless_heap_buffer(binding));
                matrix_offset = _ensure_type(_emit_value(inst->operand(2)), uint_type);
                matrix_offset = _add_bindless_buffer_bias(
                    bindless_array, binding.slot_index, matrix_offset,
                    inst->bindless_access());
            } else {
                matrix_pointer = _emit_cooperative_array_pointer(_emit_value(inst->operand(0)));
                matrix_offset = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            }
            operands.emplace_back(true, matrix_pointer);
            operands.emplace_back(true, matrix_offset);
            operands.emplace_back(
                true, spirv_cooperative_component_type_constant(
                            _builder, inst->operand(interp_index)));
            if (mul_add) {
                spv::Id bias_pointer;
                spv::Id bias_offset;
                if (bindless) {
                    auto bindless_array = _emit_value(inst->operand(0));
                    auto binding = _load_bindless_buffer_binding(
                        bindless_array, inst->operand(3), inst->bindless_access());
                    bias_pointer = _emit_cooperative_array_pointer(
                        _resolve_bindless_heap_buffer(binding));
                    bias_offset = _ensure_type(_emit_value(inst->operand(4)), uint_type);
                    bias_offset = _add_bindless_buffer_bias(
                        bindless_array, binding.slot_index, bias_offset,
                        inst->bindless_access());
                } else {
                    bias_pointer = _emit_cooperative_array_pointer(_emit_value(inst->operand(2)));
                    bias_offset = _ensure_type(_emit_value(inst->operand(3)), uint_type);
                }
                operands.emplace_back(true, bias_pointer);
                operands.emplace_back(true, bias_offset);
                operands.emplace_back(
                    true, spirv_cooperative_component_type_constant(
                                _builder, inst->operand(interp_index + 1u)));
            }
            auto m_dim = static_cast<uint32_t>(inst->type()->dimension());
            auto k_dim = static_cast<uint32_t>(input_value->type()->dimension());
            auto mat_elem_bytes = spirv_cooperative_component_byte_size(inst->operand(interp_index));
            operands.emplace_back(
                true, _builder.makeIntConstant(static_cast<int32_t>(m_dim)));// M
            operands.emplace_back(
                true, _builder.makeIntConstant(static_cast<int32_t>(k_dim)));// K
            operands.emplace_back(
                true, _builder.makeIntConstant(0));// RowMajorNV
            operands.emplace_back(true, _builder.makeBoolConstant(false));
            operands.emplace_back(
                true, _builder.makeUintConstant(k_dim * mat_elem_bytes));// MatrixStride (bytes)
            id = _builder.createOp(
                mul_add ? spv::Op::OpCooperativeVectorMatrixMulAddNV :
                             spv::Op::OpCooperativeVectorMatrixMulNV,
                type, operands);
            break;
        }
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD: {
            auto pointer = _emit_value(inst->operand(0));
            auto offset = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            if (_use_ext_cooperative_vector()) {
                // SPV_EXT_cooperative_vector has no workgroup load opcode. The
                // shared allocation is an OpTypeArray<component, N>; read each
                // component at index + i into an ordinary OpTypeVector value.
                auto component_type = _convert_type(inst->type()->element(), Usage::READ);
                auto pointer_type = _builder.getTypeId(pointer);
                LUISA_ASSERT(_builder.isPointerType(pointer_type),
                            "SPIR-V cooperative-vector workgroup load requires a pointer.");
                auto pointee_type = _builder.getContainedTypeId(pointer_type);
                LUISA_ASSERT(_builder.isArrayType(pointee_type),
                            "SPIR-V cooperative-vector workgroup load pointer must point to an array.");
                auto storage_element_type = _builder.getContainedTypeId(pointee_type);
                auto storage_class = _builder.getStorageClass(pointer);
                if (_builder.getScalarTypeWidth(storage_element_type) !=
                    _builder.getScalarTypeWidth(component_type)) {
                    LUISA_ERROR_WITH_LOCATION(
                        "SPIR-V cooperative-vector workgroup load storage element width "
                        "does not match component width.");
                }
                auto n = static_cast<uint32_t>(inst->type()->dimension());
                std::vector<spv::Id> constituents;
                constituents.reserve(n);
                for (auto i = 0u; i < n; ++i) {
                    auto index = _builder.createBinOp(
                        spv::Op::OpIAdd, uint_type, offset,
                        _builder.makeUintConstant(i));
                    auto element_pointer = _create_access_chain(
                        storage_class, pointer, {index});
                    auto loaded = _builder.createLoad(element_pointer, spv::NoPrecision);
                    if (_builder.getTypeId(loaded) != component_type) {
                        loaded = _builder.createUnaryOp(
                            spv::Op::OpBitcast, component_type, loaded);
                    }
                    constituents.emplace_back(loaded);
                }
                id = _builder.createCompositeConstruct(type, constituents);
                break;
            }
            // OpCooperativeVectorLoadNV accepts Workgroup pointers (the shared
            // allocation is already an OpTypeArray), so a cooperative-vector
            // workgroup load lowers to the same NV load instruction.
            std::vector<spv::IdImmediate> operands;
            operands.emplace_back(true, pointer);
            operands.emplace_back(true, offset);
            id = _builder.createOp(spv::Op::OpCooperativeVectorLoadNV, type, operands);
            break;
        }
        // The remaining cooperative-vector element-wise operations have no
        // builtin SPIR-V instruction in the vendored SPIRV-Tools grammar: only
        // load/store, matrix multiply/add, outer-product accumulate, and
        // reduce-sum accumulate exist. Keep them fail-closed until a native
        // cooperative-vector per-element instruction is available.
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_DOT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ABS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SIGN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_FLOOR:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_CEIL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_FRACT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_TRUNC:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ROUND:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_RINT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SQRT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_RSQRT:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EXP2:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EXP10:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOG2:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LOG10:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SATURATE:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ISINF:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ISNAN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SIN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_COS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_TAN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ASIN:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ACOS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SINH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_COSH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ASINH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ACOSH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ATANH:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_MIX:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LERP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_POW:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_STEP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SMOOTHSTEP:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_ADD:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_SUB:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_MUL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_DIV:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LESS:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_LESS_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_GREATER:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_GREATER_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_EQUAL:
        case xir::ResourceReadOp::COOPERATIVE_VECTOR_NOT_EQUAL:
            LUISA_ASSERT(
                false,
                "Cooperative-vector element-wise operation '{}' has no builtin "
                "SPIR-V instruction support and is not implemented in the "
                "native XIR-to-SPIR-V backend.",
                xir::to_string(inst->op()));
            break;
    }
    LUISA_ASSERT(id != spv::NoResult, "Failed to emit resource read.");
    _value_map.emplace(inst, id);
}

spv::Id SpirvCodegenEntry::_emit_cooperative_array_pointer(spv::Id buffer) noexcept {
    // Cooperative-vector NV instructions take a pointer to the scalar
    // array inside the buffer block struct (member 0).
    return _create_access_chain(_builder.getStorageClass(buffer), buffer,
                                    {_builder.makeUintConstant(0u)});
}

spv::Id SpirvCodegenEntry::_emit_cooperative_element_pointer_ext(spv::Id buffer, spv::Id byte_offset) noexcept {
    auto storage_class = _builder.getStorageClass(buffer);
    auto offset_type = _builder.getTypeId(byte_offset);
    LUISA_ASSERT(_builder.isIntType(offset_type) || _builder.isUintType(offset_type),
                    "SPIR-V cooperative-vector byte offset must be an integer scalar.");
    auto address_type = _builder.getScalarTypeWidth(offset_type) > 32 ?
                            _builder.makeUintType(64) :
                            _builder.makeUintType(32);
    byte_offset = _ensure_type(byte_offset, address_type);
    auto buffer_type = _builder.getTypeId(buffer);
    LUISA_ASSERT(_builder.isPointerType(buffer_type),
                    "SPIR-V cooperative-vector buffer operand must be a pointer.");
    auto block_type = _builder.getContainedTypeId(buffer_type);
    LUISA_ASSERT(_builder.isStructType(block_type),
                    "SPIR-V cooperative-vector buffer must point to a Block struct.");
    auto array_type = _builder.getContainedTypeId(block_type, 0);
    LUISA_ASSERT(_builder.getTypeClass(array_type) == spv::Op::OpTypeRuntimeArray,
                    "SPIR-V cooperative-vector buffer member 0 must be a runtime array.");
    auto element_type = _builder.getContainedTypeId(array_type);
    uint32_t element_bytes = 0u;
    if (_builder.isIntType(element_type) || _builder.isUintType(element_type) ||
                _builder.isFloatType(element_type)) {
        element_bytes = static_cast<uint32_t>(_builder.getScalarTypeWidth(element_type)) / 8u;
    } else if (_builder.isVectorType(element_type)) {
        auto count = _builder.getNumTypeConstituents(element_type);
        // Luisa's StorageBuffer ArrayStride pads 3-component vectors to 4 scalars.
        auto stride_count = count == 3u ? 4u : count;
        element_bytes = stride_count *
                        (static_cast<uint32_t>(_builder.getScalarTypeWidth(element_type)) / 8u);
    }
    if (element_bytes == 0u) {
        LUISA_ERROR_WITH_LOCATION(
            "SPIR-V cooperative-vector buffer element type is not a supported scalar or vector.");
    }
    spv::Id element_index = byte_offset;
    if (element_bytes > 1u) {
        auto divisor = address_type == _builder.makeUintType(32) ?
                        _builder.makeUintConstant(element_bytes) :
                        _builder.makeUint64Constant(static_cast<uint64_t>(element_bytes));
        element_index = _builder.createBinOp(
            spv::Op::OpUDiv, address_type, byte_offset, divisor);
    }
    return _create_access_chain(
        storage_class, buffer,
        {_builder.makeUintConstant(0u), element_index});
}

void SpirvCodegenEntry::_emit_resource_write_inst(const xir::ResourceWriteInst *inst) noexcept {
    auto uint_type = _builder.makeUintType(32);

    switch (inst->op()) {
        case xir::ResourceWriteOp::BUFFER_WRITE: {
            auto buffer = _emit_value(inst->operand(0));
            auto index = _emit_value(inst->operand(1));
            auto value = _emit_value(inst->operand(2));
            _emit_buffer_write(buffer, index, value, inst->operand(2)->type(), inst->operand(0)->type(), BufferIndexUnit::ELEMENT);
            break;
        }
        case xir::ResourceWriteOp::BUFFER_VOLATILE_WRITE: {
            auto buffer = _emit_value(inst->operand(0));
            auto index = _emit_value(inst->operand(1));
            auto value = _emit_value(inst->operand(2));
            _emit_buffer_write(buffer, index, value, inst->operand(2)->type(), inst->operand(0)->type(), BufferIndexUnit::ELEMENT, spv::MemoryAccessMask::Volatile);
            _builder.createMemoryBarrier(spv::Scope::Device,
                                         spv::MemorySemanticsAllMemory |
                                             spv::MemorySemanticsMask::AcquireRelease);
            break;
        }
        case xir::ResourceWriteOp::BYTE_BUFFER_WRITE: {
            auto buffer = _emit_value(inst->operand(0));
            auto byte_index = _emit_value(inst->operand(1));
            auto value = _emit_value(inst->operand(2));
            auto value_type = inst->operand(2)->type();
            auto byte_alignment = std::gcd(
                xir::integer_value_guaranteed_alignment(
                    inst->operand(1), spirv_max_aligned_access),
                _direct_buffer_bias_alignment(inst->operand(0)));
            _emit_buffer_write(
                buffer, byte_index, value, value_type, nullptr,
                BufferIndexUnit::BYTE,
                spv::MemoryAccessMask::MaskNone, byte_alignment);
            break;
        }
        case xir::ResourceWriteOp::BYTE_BUFFER_VOLATILE_WRITE: {
            auto buffer = _emit_value(inst->operand(0));
            auto byte_index = _emit_value(inst->operand(1));
            auto value = _emit_value(inst->operand(2));
            auto value_type = inst->operand(2)->type();
            auto byte_alignment = std::gcd(
                xir::integer_value_guaranteed_alignment(
                    inst->operand(1), spirv_max_aligned_access),
                _direct_buffer_bias_alignment(inst->operand(0)));
            _emit_buffer_write(
                buffer, byte_index, value, value_type, nullptr,
                BufferIndexUnit::BYTE,
                spv::MemoryAccessMask::Volatile, byte_alignment);
            _builder.createMemoryBarrier(spv::Scope::Device,
                                         spv::MemorySemanticsAllMemory |
                                             spv::MemorySemanticsMask::AcquireRelease);
            break;
        }
        case xir::ResourceWriteOp::TEXTURE2D_WRITE:
        case xir::ResourceWriteOp::TEXTURE3D_WRITE: {
            auto tex_array = _resolve_writable_resource(inst->operand(0));
            auto coord = _emit_value(inst->operand(1));
            auto value = _emit_value(inst->operand(2));
            auto value_type = _builder.getTypeId(value);
            auto value_component_count = _builder.getNumTypeComponents(value_type);
            LUISA_ASSERT(
                value_component_count == 4u,
                "SPIR-V texture writes require the verified four-component "
                "texel value, got {} component(s).",
                value_component_count);
            auto tex = _load_texture(tex_array);
            auto image_type = _builder.getImageType(tex);
            if (_builder.getImageTypeFormat(image_type) == spv::ImageFormat::Unknown) {
                _require_target_feature(
                    target_feature::storage_image_write_without_format,
                    _target_features.storage_image_write_without_format);
                _builder.addCapability(spv::Capability::StorageImageWriteWithoutFormat);
            }
            _builder.createNoResultOp(spv::Op::OpImageWrite, {tex, coord, value});
            break;
        }
        case xir::ResourceWriteOp::BINDLESS_BUFFER_WRITE: {
            auto bindless_array = _emit_value(inst->operand(0));
            auto binding = _load_bindless_buffer_binding(
                bindless_array, inst->operand(1),
                inst->bindless_access());
            auto elem_index = _emit_value(inst->operand(2));
            auto value = _emit_value(inst->operand(3));
            _emit_typed_bindless_access(
                bindless_array, binding, elem_index, inst->operand(3)->type(), value);
            break;
        }
        case xir::ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE: {
            auto bindless_array = _emit_value(inst->operand(0));
            auto binding = _load_bindless_buffer_binding(
                bindless_array, inst->operand(1),
                inst->bindless_access());
            auto byte_index = _emit_value(inst->operand(2));
            auto value = _emit_value(inst->operand(3));
            auto value_type = inst->operand(3)->type();
            byte_index = _add_bindless_buffer_bias(
                bindless_array, binding.slot_index, byte_index,
                inst->bindless_access());
            _emit_buffer_write(
                spv::NoResult, byte_index, value, value_type, nullptr,
                BufferIndexUnit::BYTE,
                spv::MemoryAccessMask::MaskNone,
                1u, &binding);
            break;
        }
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_STORE:
        case xir::ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE: {
            auto bindless = inst->op() == xir::ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE;
            if (_use_ext_cooperative_vector()) {
                spv::Id buffer = spv::NoResult;
                spv::Id byte_offset;
                spv::Id object;
                const Type *object_type;
                size_t byte_alignment = 1u;
                BindlessBufferBinding bindless_binding{};
                if (bindless) {
                    auto bindless_array = _emit_value(inst->operand(0));
                    bindless_binding = _load_bindless_buffer_binding(
                        bindless_array, inst->operand(1), inst->bindless_access());
                    byte_offset = _ensure_type(
                        _emit_value(inst->operand(2)), uint_type);
                    byte_offset = _add_bindless_buffer_bias(
                        bindless_array, bindless_binding.slot_index, byte_offset,
                        inst->bindless_access());
                    object = _emit_value(inst->operand(3));
                    object_type = inst->operand(3)->type();
                } else {
                    buffer = _emit_value(inst->operand(0));
                    byte_offset = _ensure_type(
                        _emit_value(inst->operand(1)), uint_type);
                    byte_alignment = std::gcd(
                        xir::integer_value_guaranteed_alignment(
                            inst->operand(1), spirv_max_aligned_access),
                        _direct_buffer_bias_alignment(inst->operand(0)));
                    object = _emit_value(inst->operand(2));
                    object_type = inst->operand(2)->type();
                }
                // SPV_EXT_cooperative_vector has no native cooperative-vector
                // buffer store; lower the byte-addressed vector component-wise.
                _emit_buffer_write(
                    buffer, byte_offset, object, object_type, nullptr,
                    BufferIndexUnit::BYTE,
                    spv::MemoryAccessMask::MaskNone, byte_alignment,
                    bindless ? &bindless_binding : nullptr);
                break;
            }
            spv::Id pointer;
            spv::Id offset;
            spv::Id object;
            if (bindless) {
                auto bindless_array = _emit_value(inst->operand(0));
                auto binding = _load_bindless_buffer_binding(
                    bindless_array, inst->operand(1), inst->bindless_access());
                pointer = _emit_cooperative_array_pointer(
                    _resolve_bindless_heap_buffer(binding));
                offset = _ensure_type(_emit_value(inst->operand(2)), uint_type);
                offset = _add_bindless_buffer_bias(
                    bindless_array, binding.slot_index, offset,
                    inst->bindless_access());
                object = _emit_value(inst->operand(3));
            } else {
                pointer = _emit_cooperative_array_pointer(_emit_value(inst->operand(0)));
                offset = _ensure_type(_emit_value(inst->operand(1)), uint_type);
                object = _emit_value(inst->operand(2));
            }
            std::vector<spv::IdImmediate> operands;
            operands.emplace_back(true, pointer);
            operands.emplace_back(true, offset);
            operands.emplace_back(true, object);
            _builder.createNoResultOp(spv::Op::OpCooperativeVectorStoreNV, operands);
            break;
        }
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_ACCUMULATE: {
            if (_use_ext_cooperative_vector()) {
                // SPV_EXT_cooperative_vector has no reduce-sum-accumulate
                // instruction; never emit the NV form under the EXT capability.
                LUISA_ERROR_WITH_LOCATION(
                    "SPV_EXT_cooperative_vector lowering does not support "
                    "cooperative_vector_accumulate (no EXT reduce-sum-accumulate "
                    "instruction).");
            }
            _builder.addCapability(spv::Capability::CooperativeVectorTrainingNV);
            auto pointer = _emit_cooperative_array_pointer(_emit_value(inst->operand(0)));
            auto offset = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            auto value = _emit_value(inst->operand(2));
            std::vector<spv::IdImmediate> operands;
            operands.emplace_back(true, pointer);
            operands.emplace_back(true, offset);
            operands.emplace_back(true, value);
            _builder.createNoResultOp(
                spv::Op::OpCooperativeVectorReduceSumAccumulateNV, operands);
            break;
        }
        case xir::ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE: {
            auto pointer = _emit_value(inst->operand(0));
            auto offset = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            auto object = _emit_value(inst->operand(2));
            if (_use_ext_cooperative_vector()) {
                // SPV_EXT_cooperative_vector has no workgroup store opcode. The
                // shared allocation is an OpTypeArray<component, N>; store each
                // extracted component at index + i.
                auto object_type = inst->operand(2)->type();
                auto component_type = _convert_type(object_type->element(), Usage::READ);
                auto pointer_type = _builder.getTypeId(pointer);
                LUISA_ASSERT(_builder.isPointerType(pointer_type),
                            "SPIR-V cooperative-vector workgroup store requires a pointer.");
                auto pointee_type = _builder.getContainedTypeId(pointer_type);
                LUISA_ASSERT(_builder.isArrayType(pointee_type),
                            "SPIR-V cooperative-vector workgroup store pointer must point to an array.");
                auto storage_element_type = _builder.getContainedTypeId(pointee_type);
                auto storage_class = _builder.getStorageClass(pointer);
                if (_builder.getScalarTypeWidth(storage_element_type) !=
                    _builder.getScalarTypeWidth(component_type)) {
                    LUISA_ERROR_WITH_LOCATION(
                        "SPIR-V cooperative-vector workgroup store storage element width "
                        "does not match component width.");
                }
                auto n = static_cast<uint32_t>(object_type->dimension());
                for (auto i = 0u; i < n; ++i) {
                    auto component = _builder.createCompositeExtract(
                        object, component_type, std::vector<unsigned>{i});
                    if (_builder.getTypeId(component) != storage_element_type) {
                        component = _builder.createUnaryOp(
                            spv::Op::OpBitcast, storage_element_type, component);
                    }
                    auto index = _builder.createBinOp(
                        spv::Op::OpIAdd, uint_type, offset,
                        _builder.makeUintConstant(i));
                    auto element_pointer = _create_access_chain(
                        storage_class, pointer, {index});
                    _builder.createStore(component, element_pointer);
                }
                break;
            }
            // OpCooperativeVectorStoreNV accepts Workgroup pointers, so a
            // cooperative-vector workgroup store lowers to the same NV store.
            std::vector<spv::IdImmediate> operands;
            operands.emplace_back(true, pointer);
            operands.emplace_back(true, offset);
            operands.emplace_back(true, object);
            _builder.createNoResultOp(spv::Op::OpCooperativeVectorStoreNV, operands);
            break;
        }
        case xir::ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE: {
            auto matrix_buffer = _emit_value(inst->operand(0));
            auto matrix_byte_offset = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            auto a_value = inst->operand(2);
            auto b_value = inst->operand(3);
            auto a = _emit_value(a_value);
            auto b = _emit_value(b_value);
            if (_use_ext_cooperative_vector()) {
                auto matrix_interpretation = inst->operand(4);
                auto matrix_kind = spirv_cooperative_interpretation(matrix_interpretation);
                if (!a_value->type()->element()->is_float16() ||
                    !b_value->type()->element()->is_float16() ||
                    (matrix_kind != CoopRefVecType::FLOAT16 &&
                    matrix_kind != CoopRefVecType::FLOAT32)) {
                    LUISA_ERROR_WITH_LOCATION(
                        "SPV_EXT_cooperative_vector outer product requires Float16 A/B "
                        "vectors and a Float16/Float32 accumulator matrix.");
                }
                matrix_byte_offset = _add_direct_buffer_bias(
                    matrix_buffer, matrix_byte_offset);
                _builder.addExtension(spv::E_SPV_EXT_cooperative_vector);
                _builder.addCapability(spv::Capability::CooperativeVectorEXT);
                _builder.addCapability(spv::Capability::CooperativeVectorTrainingEXT);
                auto rows = static_cast<uint32_t>(a_value->type()->dimension());
                auto columns = static_cast<uint32_t>(b_value->type()->dimension());
                auto matrix_type = spirv_cooperative_matrix_type_ext(
                    _builder, matrix_interpretation, rows, columns,
                    spv::CooperativeMatrixUse::MatrixAccumulatorKHR);
                auto outer = _builder.createOp(
                    spv::Op::OpCooperativeVectorOuterProductEXT, matrix_type,
                    std::vector<spv::Id>{a, b});
                auto pointer = _emit_cooperative_element_pointer_ext(
                    matrix_buffer, matrix_byte_offset);
                auto layout = _builder.makeIntConstant(static_cast<int32_t>(
                    spv::CooperativeVectorMatrixLayout::TrainingOptimalEXT));
                _builder.createNoResultOp(
                    spv::Op::OpCooperativeVectorMatrixAccumulateEXT,
                    std::vector<spv::Id>{pointer, outer, layout});
                break;
            }
            // ResultMatrix += A * transpose(B); training-only NV instruction.
            _builder.addCapability(spv::Capability::CooperativeVectorTrainingNV);
            auto pointer = _emit_cooperative_array_pointer(matrix_buffer);
            auto offset = matrix_byte_offset;
            std::vector<spv::IdImmediate> operands;
            operands.emplace_back(true, pointer);
            operands.emplace_back(true, offset);
            operands.emplace_back(true, a);
            operands.emplace_back(true, b);
            // RowMajorNV (0) with explicit byte stride = N * elem_size so weights
            // and gradients share canonical row-major layout with Adam/CUDA/DX.
            auto n_dim = static_cast<uint32_t>(b_value->type()->dimension());
            auto mat_elem_bytes = spirv_cooperative_component_byte_size(inst->operand(4));
            operands.emplace_back(
                true, _builder.makeIntConstant(0));// RowMajorNV
            operands.emplace_back(
                true, spirv_cooperative_component_type_constant(
                            _builder, inst->operand(4)));
            operands.emplace_back(
                true, _builder.makeUintConstant(n_dim * mat_elem_bytes));// MatrixStride (bytes)
            _builder.createNoResultOp(
                spv::Op::OpCooperativeVectorOuterProductAccumulateNV, operands);
            break;
        }
        case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT: {
            LUISA_ASSERT(
                inst->operand_count() == 2u &&
                    _is_indirect_dispatch_type(inst->operand(0)->type()) &&
                    inst->operand(1)->type() == Type::of<uint32_t>(),
                "SPIR-V indirect-dispatch count write expects "
                "(LC_IndirectDispatchBuffer, uint), got {} operands.",
                inst->operand_count());
            auto buffer = _emit_value(inst->operand(0));
            auto count = _ensure_type(
                _emit_value(inst->operand(1)), uint_type);
            auto word_count = _builder.createArrayLength(buffer, 0u, 32u);
            auto capacity_words = _builder.createBinOp(
                spv::Op::OpISub, uint_type, word_count,
                _builder.makeUintConstant(
                    IndirectDispatchLayout::header_word_count));
            auto capacity = _builder.createBinOp(
                spv::Op::OpUDiv, uint_type, capacity_words,
                _builder.makeUintConstant(
                    IndirectDispatchLayout::record_word_count));
            auto exceeds_capacity = _builder.createBinOp(
                spv::Op::OpUGreaterThan, _builder.makeBoolType(),
                count, capacity);
            count = _builder.createOp(
                spv::Op::OpSelect, uint_type,
                {exceeds_capacity, capacity, count});
            auto count_ptr = _create_access_chain(
                spv::StorageClass::StorageBuffer, buffer,
                {_builder.makeUintConstant(0u),
                 _builder.makeUintConstant(0u)});
            _builder.createStore(count, count_ptr);
            break;
        }
        case xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL: {
            LUISA_ASSERT(
                inst->operand_count() == 5u &&
                    _is_indirect_dispatch_type(inst->operand(0)->type()) &&
                    inst->operand(1)->type() == Type::of<uint32_t>() &&
                    inst->operand(2)->type() == Type::of<uint3>() &&
                    inst->operand(3)->type() == Type::of<uint3>() &&
                    inst->operand(4)->type() == Type::of<uint32_t>(),
                "SPIR-V indirect-dispatch record write expects "
                "(LC_IndirectDispatchBuffer, uint, uint3, uint3, uint), "
                "got {} operands.",
                inst->operand_count());
            auto buffer = _emit_value(inst->operand(0));
            auto index = _ensure_type(
                _emit_value(inst->operand(1)), uint_type);
            auto block_size = _emit_value(inst->operand(2));
            auto logical_size = _emit_value(inst->operand(3));
            auto kernel_id = _ensure_type(
                _emit_value(inst->operand(4)), uint_type);
            auto bool_type = _builder.makeBoolType();
            auto word_count = _builder.createArrayLength(buffer, 0u, 32u);
            auto capacity_words = _builder.createBinOp(
                spv::Op::OpISub, uint_type, word_count,
                _builder.makeUintConstant(
                    IndirectDispatchLayout::header_word_count));
            auto capacity = _builder.createBinOp(
                spv::Op::OpUDiv, uint_type, capacity_words,
                _builder.makeUintConstant(
                    IndirectDispatchLayout::record_word_count));
            auto valid_index = _builder.createBinOp(
                spv::Op::OpULessThan, bool_type, index, capacity);
            auto valid_block = _builder.makeBoolConstant(true);
            for (auto component = 0u; component < 3u; ++component) {
                auto block_component = _builder.createCompositeExtract(
                    block_size, uint_type, component);
                auto nonzero = _builder.createBinOp(
                    spv::Op::OpINotEqual, bool_type, block_component,
                    _builder.makeUintConstant(0u));
                valid_block = _builder.createBinOp(
                    spv::Op::OpLogicalAnd, bool_type,
                    valid_block, nonzero);
            }

            auto *write_block = _create_physical_block();
            auto *merge_block = _create_physical_block();
            auto selection_merge = luisa::make_unique<spv::Instruction>(
                spv::Op::OpSelectionMerge);
            selection_merge->reserveOperands(2u);
            selection_merge->addIdOperand(merge_block->getId());
            selection_merge->addImmediateOperand(
                spv::SelectionControlMask::MaskNone);
            _builder.getBuildPoint()->addInstruction(
                to_std_unique_ptr(std::move(selection_merge)));
            _builder.createConditionalBranch(
                valid_index, write_block, merge_block);

            _set_current_tail(write_block);
            auto record_word = _builder.createBinOp(
                spv::Op::OpIMul, uint_type, index,
                _builder.makeUintConstant(
                    IndirectDispatchLayout::record_word_count));
            record_word = _builder.createBinOp(
                spv::Op::OpIAdd, uint_type, record_word,
                _builder.makeUintConstant(
                    IndirectDispatchLayout::header_word_count));
            auto store_word = [&](uint32_t word_offset,
                                  spv::Id value) noexcept {
                auto word = word_offset == 0u ? record_word :
                                                _builder.createBinOp(
                                                    spv::Op::OpIAdd,
                                                    uint_type, record_word,
                                                    _builder.makeUintConstant(
                                                        word_offset));
                auto ptr = _create_access_chain(
                    spv::StorageClass::StorageBuffer, buffer,
                    {_builder.makeUintConstant(0u), word});
                _builder.createStore(value, ptr);
            };
            for (auto component = 0u; component < 3u; ++component) {
                auto logical_component = _builder.createCompositeExtract(
                    logical_size, uint_type, component);
                auto block_component = _builder.createCompositeExtract(
                    block_size, uint_type, component);
                auto safe_block_component = _builder.createOp(
                    spv::Op::OpSelect, uint_type,
                    {valid_block, block_component,
                     _builder.makeUintConstant(1u)});
                store_word(
                    IndirectDispatchLayout::logical_size_word + component,
                    logical_component);
                auto quotient = _builder.createBinOp(
                    spv::Op::OpUDiv, uint_type, logical_component,
                    safe_block_component);
                auto remainder = _builder.createBinOp(
                    spv::Op::OpUMod, uint_type, logical_component,
                    safe_block_component);
                auto has_remainder = _builder.createBinOp(
                    spv::Op::OpINotEqual, bool_type, remainder,
                    _builder.makeUintConstant(0u));
                auto round_up = _builder.createOp(
                    spv::Op::OpSelect, uint_type,
                    {has_remainder,
                     _builder.makeUintConstant(1u),
                     _builder.makeUintConstant(0u)});
                auto group_count = _builder.createBinOp(
                    spv::Op::OpIAdd, uint_type, quotient, round_up);
                group_count = _builder.createOp(
                    spv::Op::OpSelect, uint_type,
                    {valid_block, group_count,
                     _builder.makeUintConstant(0u)});
                store_word(
                    IndirectDispatchLayout::group_count_word + component,
                    group_count);
            }
            store_word(
                IndirectDispatchLayout::kernel_id_word, kernel_id);
            _builder.createBranch(false, merge_block);
            _set_current_tail(merge_block);
            break;
        }
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM:
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK:
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY:
        case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID: {
            auto buffer = _resolve_accel_instance_buffer(inst->operand(0));
            auto index = _ensure_type(_emit_value(inst->operand(1)), uint_type);
            auto base_word_offset = _builder.createBinOp(spv::Op::OpIMul, uint_type, index, _builder.makeUintConstant(16u));
            auto base_byte_offset = _builder.createBinOp(spv::Op::OpIMul, uint_type, index, _builder.makeUintConstant(64u));
            switch (inst->op()) {
                case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM: {
                    auto mat = _emit_value(inst->operand(2));
                    auto float_type = _builder.makeFloatType(32);
                    auto vec4_type = _builder.makeVectorType(float_type, 4);
                    auto f32v4 = Type::vector(Type::of<float>(), 4);
                    for (auto row = 0u; row < 3u; ++row) {
                        std::vector<spv::Id> comps;
                        comps.reserve(4);
                        for (auto col = 0u; col < 4u; ++col) {
                            auto col_vec = _builder.createCompositeExtract(mat, vec4_type, col);
                            auto comp = _builder.createCompositeExtract(col_vec, float_type, row);
                            comps.push_back(comp);
                        }
                        auto row_vec = _builder.createCompositeConstruct(vec4_type, comps);
                        auto byte_offset = _builder.createBinOp(spv::Op::OpIAdd, uint_type, base_byte_offset,
                                                                _builder.makeUintConstant(row * 16u));
                        _emit_buffer_write_impl(buffer, byte_offset, row_vec, f32v4, 4u);
                    }
                    break;
                }
                case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK: {
                    auto value = _ensure_type(_emit_value(inst->operand(2)), uint_type);
                    value = _builder.createBinOp(
                        spv::Op::OpBitwiseAnd, uint_type, value,
                        _builder.makeUintConstant(0xffu));
                    value = _builder.createBinOp(
                        spv::Op::OpShiftLeftLogical, uint_type, value,
                        _builder.makeUintConstant(24u));
                    auto word_offset = _builder.createBinOp(
                        spv::Op::OpIAdd, uint_type, base_word_offset,
                        _builder.makeUintConstant(12u));
                    _emit_buffer_write_word_masked(
                        buffer, word_offset, value,
                        _builder.makeUintConstant(0xff000000u));
                    break;
                }
                case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID: {
                    auto value = _ensure_type(_emit_value(inst->operand(2)), uint_type);
                    value = _builder.createBinOp(
                        spv::Op::OpBitwiseAnd, uint_type, value,
                        _builder.makeUintConstant(0x00ffffffu));
                    auto word_offset = _builder.createBinOp(
                        spv::Op::OpIAdd, uint_type, base_word_offset,
                        _builder.makeUintConstant(12u));
                    _emit_buffer_write_word_masked(
                        buffer, word_offset, value,
                        _builder.makeUintConstant(0x00ffffffu));
                    break;
                }
                case xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY: {
                    auto opaque = _emit_value(inst->operand(2));
                    auto value = _builder.createOp(spv::Op::OpSelect, uint_type, {opaque, _builder.makeUintConstant(4u), _builder.makeUintConstant(8u)});
                    value = _builder.createBinOp(
                        spv::Op::OpShiftLeftLogical, uint_type, value,
                        _builder.makeUintConstant(24u));
                    auto word_offset = _builder.createBinOp(
                        spv::Op::OpIAdd, uint_type, base_word_offset,
                        _builder.makeUintConstant(13u));
                    _emit_buffer_write_word_masked(
                        buffer, word_offset, value,
                        _builder.makeUintConstant(0xff000000u));
                    break;
                }
                default: break;
            }
            break;
        }
        default:
            LUISA_NOT_IMPLEMENTED("SPIR-V resource write op {}.", xir::to_string(inst->op()));
    }
}

void SpirvCodegenEntry::_emit_thread_group_inst(const xir::ThreadGroupInst *inst) noexcept {
    spv::Id id = spv::NoResult;
    auto subgroup_scope = _builder.makeUintConstant(static_cast<uint32_t>(spv::Scope::Subgroup));
    auto group_op_reduce = static_cast<uint32_t>(spv::GroupOperation::Reduce);
    auto group_op_exclusive_scan = static_cast<uint32_t>(spv::GroupOperation::ExclusiveScan);
    auto group_op_inclusive_scan = static_cast<uint32_t>(spv::GroupOperation::InclusiveScan);
    auto group_op_clustered_reduce = static_cast<uint32_t>(spv::GroupOperation::ClusteredReduce);
    auto group_op_partitioned_exclusive_scan =
        static_cast<uint32_t>(spv::GroupOperation::PartitionedExclusiveScanEXT);
    auto enable_subgroup_basic = [this]() noexcept {
        _require_target_feature(
            target_feature::subgroup_basic,
            _target_features.subgroup_basic);
        _builder.addCapability(spv::Capability::GroupNonUniform);
    };
    auto enable_subgroup_vote = [this, &enable_subgroup_basic]() noexcept {
        enable_subgroup_basic();
        _require_target_feature(
            target_feature::subgroup_vote,
            _target_features.subgroup_vote);
        _builder.addCapability(spv::Capability::GroupNonUniformVote);
    };
    auto enable_subgroup_arithmetic = [this, &enable_subgroup_basic]() noexcept {
        enable_subgroup_basic();
        _require_target_feature(
            target_feature::subgroup_arithmetic,
            _target_features.subgroup_arithmetic);
        _builder.addCapability(spv::Capability::GroupNonUniformArithmetic);
    };
    auto enable_subgroup_ballot = [this, &enable_subgroup_basic]() noexcept {
        enable_subgroup_basic();
        _require_target_feature(
            target_feature::subgroup_ballot,
            _target_features.subgroup_ballot);
        _builder.addCapability(spv::Capability::GroupNonUniformBallot);
    };
    auto enable_subgroup_shuffle = [this, &enable_subgroup_basic]() noexcept {
        enable_subgroup_basic();
        _require_target_feature(
            target_feature::subgroup_shuffle,
            _target_features.subgroup_shuffle);
        _builder.addCapability(spv::Capability::GroupNonUniformShuffle);
    };
    auto enable_subgroup_shuffle_relative = [this, &enable_subgroup_basic]() noexcept {
        enable_subgroup_basic();
        _require_target_feature2(
            target_feature_v2::subgroup_shuffle_relative,
            _target_features.subgroup_shuffle_relative);
        _builder.addCapability(
            spv::Capability::GroupNonUniformShuffleRelative);
    };
    auto enable_subgroup_clustered = [this, &enable_subgroup_basic]() noexcept {
        enable_subgroup_basic();
        _require_target_feature2(
            target_feature_v2::subgroup_clustered,
            _target_features.subgroup_clustered);
        _builder.addCapability(spv::Capability::GroupNonUniformClustered);
    };
    auto enable_subgroup_quad = [this, &enable_subgroup_basic]() noexcept {
        enable_subgroup_basic();
        _require_target_feature2(
            target_feature_v2::subgroup_quad,
            _target_features.subgroup_quad);
        _builder.addCapability(spv::Capability::GroupNonUniformQuad);
    };
    auto enable_subgroup_rotate = [this, &enable_subgroup_basic](
                                      bool clustered) noexcept {
        enable_subgroup_basic();
        _require_target_feature2(
            target_feature_v2::subgroup_rotate,
            _target_features.subgroup_rotate);
        if (clustered) {
            _require_target_feature2(
                target_feature_v2::subgroup_rotate_clustered,
                _target_features.subgroup_rotate_clustered);
        }
        _builder.addExtension("SPV_KHR_subgroup_rotate");
        _builder.addCapability(spv::Capability::GroupNonUniformRotateKHR);
    };
    auto enable_subgroup_quad_control =
        [this, &enable_subgroup_basic]() noexcept {
            enable_subgroup_basic();
            _require_target_feature2(
                target_feature_v2::subgroup_quad_control,
                _target_features.subgroup_quad_control);
            _builder.addExtension("SPV_KHR_quad_control");
            _builder.addCapability(spv::Capability::QuadControlKHR);
        };
    auto enable_subgroup_partitioned =
        [this, &enable_subgroup_basic]() noexcept {
            enable_subgroup_basic();
            _require_target_feature(
                target_feature::shader_subgroup_partitioned,
                _target_features.shader_subgroup_partitioned);
            if (_target_features.subgroup_partitioned_ext) {
                _require_target_feature2(
                    target_feature_v2::subgroup_partitioned_ext,
                    _target_features.subgroup_partitioned_ext);
                _builder.addExtension(
                    "SPV_EXT_shader_subgroup_partitioned");
                _builder.addCapability(
                    spv::Capability::GroupNonUniformPartitionedEXT);
            } else {
                _builder.addExtension(
                    "SPV_NV_shader_subgroup_partitioned");
                _builder.addCapability(
                    spv::Capability::GroupNonUniformPartitionedNV);
            }
        };
    auto is_bfloat16_value_type = [](const Type *type) noexcept {
        return type != nullptr &&
               (type->is_bfloat16() ||
                (type->is_vector() && type->element() != nullptr &&
                 type->element()->is_bfloat16()));
    };
    auto bf16_widened_type = [&](const Type *type) noexcept -> const Type * {
        if (!is_bfloat16_value_type(type)) { return type; }
        return type->is_vector() ?
                   Type::vector(Type::of<float>(), type->dimension()) :
                   Type::of<float>();
    };
    auto bf16_bits_type = [&](const Type *type) noexcept -> const Type * {
        if (!is_bfloat16_value_type(type)) { return type; }
        return type->is_vector() ?
                   Type::vector(Type::of<int16_t>(), type->dimension()) :
                   Type::of<int16_t>();
    };
    auto require_bf16_bitshuffle_extended_types = [this]() noexcept {
        LUISA_ASSERT(
            _runtime_target_plan_installed &&
                _runtime_target_plan.uses_subgroup_extended_types,
            "SPIR-V bfloat16 subgroup bit operation escaped runtime target preflight.");
        _require_target_feature(target_feature::subgroup_extended_types,
                                _target_features.subgroup_extended_types);
        _require_target_feature(target_feature::shader_int16,
                                _target_features.shader_int16);
        _builder.addCapability(spv::Capability::Int16);
    };
      auto widen_bf16 = [&](spv::Id value, const Type *type) noexcept -> spv::Id {
          if (!is_bfloat16_value_type(type)) { return value; }
          if (!_target_features.shader_bfloat16) {
              return _bfloat16_to_float32_sw(value);
          }
          return _ensure_type(
              value, _convert_type(bf16_widened_type(type), Usage::READ));
      };
      auto narrow_bf16 = [&](spv::Id value, const Type *type) noexcept -> spv::Id {
          if (!is_bfloat16_value_type(type)) { return value; }
          auto target_type = _convert_type(type, Usage::READ);
          if (!_target_features.shader_bfloat16) {
              return _float32_to_bfloat16_sw(value, target_type);
          }
          return _ensure_type(value, target_type);
      };
    auto bf16_to_bits = [&](spv::Id value, const Type *type) noexcept -> spv::Id {
        if (!is_bfloat16_value_type(type)) { return value; }
        require_bf16_bitshuffle_extended_types();
        return _builder.createUnaryOp(
            spv::Op::OpBitcast,
            _convert_type(bf16_bits_type(type), Usage::READ), value);
    };
    auto bits_to_bf16 = [&](spv::Id value, const Type *type) noexcept -> spv::Id {
        if (!is_bfloat16_value_type(type)) { return value; }
        return _builder.createUnaryOp(
            spv::Op::OpBitcast,
            _convert_type(type, Usage::READ), value);
    };
    // Applies a leaf subgroup operation to every scalar/vector leaf of a
    // value. SPIR-V group instructions admit only scalar/vector result types,
    // so a matrix is decomposed into columns and reconstructed.
    auto emit_shaped_value = [this](auto &&self, const Type *type,
                                    spv::Id value,
                                    const auto &leaf) noexcept -> spv::Id {
        if (type->is_matrix()) {
            auto column_type = Type::vector(type->element(), type->dimension());
            auto column_spv_type = _convert_type(column_type, Usage::READ);
            std::vector<spv::Id> columns;
            columns.reserve(type->dimension());
            for (auto i = 0u; i < type->dimension(); ++i) {
                auto column = _builder.createCompositeExtract(
                    value, column_spv_type, i);
                columns.emplace_back(self(self, column_type, column, leaf));
            }
            return _builder.createCompositeConstruct(
                _convert_type(type, Usage::READ), columns);
        }
        LUISA_ASSERT(type->is_scalar() || type->is_vector(),
                     "SPIR-V subgroup value operation does not support XIR type {}.",
                     type->description());
        return leaf(value, type);
    };
    auto emit_bitshuffle_leaf =
        [&](spv::Id value, const Type *leaf_type, spv::Op spv_op,
            const std::vector<spv::Id> &extra) noexcept -> spv::Id {
        auto bits = is_bfloat16_value_type(leaf_type);
        auto op_type = bits ? bf16_bits_type(leaf_type) : leaf_type;
        auto result_type = _convert_type(op_type, Usage::READ);
        auto input = bits ? bf16_to_bits(value, leaf_type) : value;
        std::vector<spv::Id> operands;
        operands.reserve(2u + extra.size());
        operands.push_back(subgroup_scope);
        operands.push_back(input);
        operands.insert(operands.end(), extra.begin(), extra.end());
        auto result = _builder.createOp(spv_op, result_type, operands);
        return bits ? bits_to_bf16(result, leaf_type) : result;
    };
    auto make_scalar_int_constant = [this](spv::Id scalar_type,
                                           uint64_t bits) noexcept -> spv::Id {
        auto width = _builder.getScalarTypeWidth(scalar_type);
        if (width == 64u) {
            return _builder.makeInt64Constant(scalar_type, bits, false);
        }
        return _builder.makeIntConstant(
            scalar_type, static_cast<uint32_t>(bits), false);
    };
    auto make_splat_constant = [this](spv::Id composite_type,
                                      spv::Id scalar_value) noexcept -> spv::Id {
        if (!_builder.isVectorType(composite_type)) { return scalar_value; }
        auto dim = static_cast<uint32_t>(
            _builder.getNumTypeComponents(composite_type));
        std::vector<spv::Id> components(dim, scalar_value);
        return _builder.makeCompositeConstant(composite_type, components);
    };
    auto require_value_type = [this, inst]() noexcept {
        _require_subgroup_type(
            inst->operand(0)->type(), xir::to_string(inst->op()));
    };
    auto is_constant_true_bool = [](const xir::Value *value) noexcept {
        if (value == nullptr || !value->isa<xir::Constant>()) { return false; }
        auto *constant = static_cast<const xir::Constant *>(value);
        return constant->type() != nullptr && constant->type()->is_bool() &&
               constant->as<bool>();
    };
    // A ballot of a constantly true predicate followed by a ballot bit count
    // is exactly a subgroup reduction/scan of 1 over the active invocations.
    // Emit the arithmetic form when available: NVIDIA's compiler currently
    // crashes on a live ballot-derived value that feeds an integer div/mul
    // sequence, and the arithmetic form is bit-identical.
    auto emit_constant_true_count_bits = [&](spv::Id result_type,
                                             uint32_t group_op) noexcept {
        enable_subgroup_arithmetic();
        auto one = _builder.makeUintConstant(1u);
        return _builder.createOp(
            spv::Op::OpGroupNonUniformIAdd, result_type,
            std::vector<spv::IdImmediate>{
                {true, subgroup_scope},
                {false, group_op},
                {true, one}});
    };
    // Scalar and vector values lower to exactly one subgroup read. SPIR-V admits
    // only scalar/vector result types for these instructions, so a matrix is
    // decomposed into its column vectors, read one column at a time, and
    // reconstructed. `lane` is ignored by the broadcast-first form.
    auto emit_group_read = [this, subgroup_scope, &is_bfloat16_value_type, &bf16_bits_type, &bf16_to_bits, &bits_to_bf16](
                               auto &&self, spv::Op op, const Type *type,
                               spv::Id value, spv::Id lane) noexcept -> spv::Id {
        if (type->is_matrix()) {
            auto column_type = Type::vector(type->element(), type->dimension());
            auto column_spv_type = _convert_type(column_type, Usage::READ);
            std::vector<spv::Id> columns;
            columns.reserve(type->dimension());
            for (auto i = 0u; i < type->dimension(); ++i) {
                auto column = _builder.createCompositeExtract(
                    value, column_spv_type, i);
                columns.emplace_back(
                    self(self, op, column_type, column, lane));
            }
            return _builder.createCompositeConstruct(
                _convert_type(type, Usage::READ), columns);
        }
        LUISA_ASSERT(type->is_scalar() || type->is_vector(),
                     "SPIR-V subgroup read does not support XIR type {}.",
                     type->description());
        auto bits = is_bfloat16_value_type(type);
        auto op_type = bits ? bf16_bits_type(type) : type;
        auto op_result_type = _convert_type(op_type, Usage::READ);
        auto input = bits ? bf16_to_bits(value, type) : value;
        spv::Id result = spv::NoResult;
        if (op == spv::Op::OpGroupNonUniformShuffle) {
            result = _builder.createOp(op, op_result_type, {subgroup_scope, input, lane});
        } else {
            result = _builder.createOp(op, op_result_type, {subgroup_scope, input});
        }
        return bits ? bits_to_bf16(result, type) : result;
    };
    switch (inst->op()) {
        case xir::ThreadGroupOp::SYNCHRONIZE_BLOCK: {
            // A block barrier must order every memory this module can actually
            // write: workgroup memory, plus uniform/storage-buffer memory and
            // storage-image memory when the module owns a writable resource of
            // that kind. The binding plan already froze which resources are
            // writable (a declared-but-unused buffer argument keeps
            // Usage::NONE and therefore no write access at all), so an unused
            // argument must not widen the barrier's scope: claiming a
            // memory dependency no access can observe is not conservative, it
            // is a false constraint that changes the emitted semantics of a
            // workgroup-only kernel.
            auto is_writable = [](Usage usage) noexcept {
                return (luisa::to_underlying(usage) &
                        luisa::to_underlying(Usage::WRITE)) != 0u;
            };
            auto has_writable_buffer = std::ranges::any_of(
                _kernel_resource_bindings,
                [&](const KernelResourceBinding &binding) noexcept {
                    return (binding.type_tag == Type::Tag::BUFFER ||
                            binding.type_tag == Type::Tag::BINDLESS_ARRAY) &&
                           is_writable(binding.usage);
                });
            auto has_writable_image = std::ranges::any_of(
                _kernel_resource_bindings,
                [&](const KernelResourceBinding &binding) noexcept {
                    return binding.type_tag == Type::Tag::TEXTURE &&
                           is_writable(binding.usage);
                });
            // The global bindless buffer/texture heaps are declared only as
            // properties; a UAV heap is a writable resource of its kind.
            if (!has_writable_buffer) {
                has_writable_buffer = std::ranges::any_of(
                    _properties, [](const Property &property) noexcept {
                        return property.type ==
                               ShaderVariableType::UAVBufferHeap;
                    });
            }
            if (!has_writable_image) {
                has_writable_image = std::ranges::any_of(
                    _properties, [](const Property &property) noexcept {
                        return property.type ==
                               ShaderVariableType::UAVTextureHeap;
                    });
            }
            auto semantics = spv::MemorySemanticsMask::WorkgroupMemory |
                             spv::MemorySemanticsMask::AcquireRelease;
            if (has_writable_buffer) {
                semantics = semantics |
                            spv::MemorySemanticsMask::UniformMemory;
            }
            if (has_writable_image) {
                semantics = semantics |
                            spv::MemorySemanticsMask::ImageMemory;
            }
            _builder.createControlBarrier(spv::Scope::Workgroup, spv::Scope::Workgroup,
                                          semantics);
            break;
        }
        case xir::ThreadGroupOp::SPLIT_BARRIER_ARRIVE:
        case xir::ThreadGroupOp::SPLIT_BARRIER_WAIT: {
            // SPV_EXT_split_barrier: the arrive publishes this invocation's
            // workgroup-memory writes (Release) and the wait acquires the
            // other invocations' published writes (Acquire). Both cover
            // exactly the memory of the classic workgroup barrier above:
            // execution scope Workgroup, memory scope Workgroup, semantics
            // WorkgroupMemory plus the one-sided memory order. Pairing and
            // uniform control flow remain the caller's responsibility.
            // The requirement is capability-owned (SplitBarrierEXT), so it is
            // recorded here and reconciled against the final binary after
            // optimization; a device without the feature fails closed.
            _require_target_feature(
                target_feature::shader_split_barrier,
                _target_features.shader_split_barrier);
            _builder.addExtension("SPV_EXT_split_barrier");
            _builder.addCapability(spv::Capability::SplitBarrierEXT);
            // The dedicated builder helper emits the result-less three-id
            // form (execution scope, memory scope, semantics); the generic
            // createOp path would allocate a result id these ops must not have.
            _builder.createSplitControlBarrier(
                inst->op() == xir::ThreadGroupOp::SPLIT_BARRIER_ARRIVE ?
                    spv::Op::OpControlBarrierArriveEXT :
                    spv::Op::OpControlBarrierWaitEXT,
                spv::Scope::Workgroup, spv::Scope::Workgroup,
                spv::MemorySemanticsMask::WorkgroupMemory |
                    (inst->op() == xir::ThreadGroupOp::SPLIT_BARRIER_ARRIVE ?
                         spv::MemorySemanticsMask::Release :
                         spv::MemorySemanticsMask::Acquire));
            break;
        }
        case xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE: {
            enable_subgroup_basic();
            id = _builder.createOp(spv::Op::OpGroupNonUniformElect, _convert_type(inst->type(), Usage::READ),
                                   std::vector<spv::Id>{subgroup_scope});
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL: {
            enable_subgroup_vote();
            auto val = _emit_value(inst->operand(0));
            id = _builder.createOp(spv::Op::OpGroupNonUniformAll, _convert_type(inst->type(), Usage::READ),
                                   {subgroup_scope, val});
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ANY: {
            enable_subgroup_vote();
            auto val = _emit_value(inst->operand(0));
            id = _builder.createOp(spv::Op::OpGroupNonUniformAny, _convert_type(inst->type(), Usage::READ),
                                   {subgroup_scope, val});
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto val = _emit_value(inst->operand(0));
            id = _builder.createOp(spv::Op::OpGroupNonUniformBitwiseAnd, _convert_type(inst->type(), Usage::READ),
                                   std::vector<spv::IdImmediate>{
                                       {true, subgroup_scope},
                                       {false, group_op_reduce},
                                       {true, val}});
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto val = _emit_value(inst->operand(0));
            id = _builder.createOp(spv::Op::OpGroupNonUniformBitwiseOr, _convert_type(inst->type(), Usage::READ),
                                   std::vector<spv::IdImmediate>{
                                       {true, subgroup_scope},
                                       {false, group_op_reduce},
                                       {true, val}});
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto val = _emit_value(inst->operand(0));
            id = _builder.createOp(spv::Op::OpGroupNonUniformBitwiseXor, _convert_type(inst->type(), Usage::READ),
                                   std::vector<spv::IdImmediate>{
                                       {true, subgroup_scope},
                                       {false, group_op_reduce},
                                       {true, val}});
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_SUM: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = widen_bf16(_emit_value(inst->operand(0)), value_type);
            auto elem_type = inst->operand(0)->type();
            auto scalar_elem = elem_type->is_vector() || elem_type->is_matrix() ? elem_type->element() : elem_type;
            spv::Op op;
            if (scalar_elem->is_float()) {
                op = spv::Op::OpGroupNonUniformFAdd;
            } else {
                op = spv::Op::OpGroupNonUniformIAdd;
            }
            auto result = _builder.createOp(
                op, _convert_type(bf16_widened_type(value_type), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_reduce},
                    {true, val}});
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = widen_bf16(_emit_value(inst->operand(0)), value_type);
            auto elem_type = inst->operand(0)->type();
            auto scalar_elem = elem_type->is_vector() || elem_type->is_matrix() ? elem_type->element() : elem_type;
            spv::Op op;
            if (scalar_elem->is_float()) {
                op = spv::Op::OpGroupNonUniformFMul;
            } else {
                op = spv::Op::OpGroupNonUniformIMul;
            }
            auto result = _builder.createOp(
                op, _convert_type(bf16_widened_type(value_type), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_reduce},
                    {true, val}});
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_MIN: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = widen_bf16(_emit_value(inst->operand(0)), value_type);
            auto elem_type = inst->operand(0)->type();
            auto scalar_elem = elem_type->is_vector() || elem_type->is_matrix() ? elem_type->element() : elem_type;
            spv::Op op;
            if (scalar_elem->is_float()) {
                op = spv::Op::OpGroupNonUniformFMin;
            } else if (scalar_elem->is_uint()) {
                op = spv::Op::OpGroupNonUniformUMin;
            } else {
                op = spv::Op::OpGroupNonUniformSMin;
            }
            auto result = _builder.createOp(
                op, _convert_type(bf16_widened_type(value_type), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_reduce},
                    {true, val}});
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_MAX: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = widen_bf16(_emit_value(inst->operand(0)), value_type);
            auto elem_type = inst->operand(0)->type();
            auto scalar_elem = elem_type->is_vector() || elem_type->is_matrix() ? elem_type->element() : elem_type;
            spv::Op op;
            if (scalar_elem->is_float()) {
                op = spv::Op::OpGroupNonUniformFMax;
            } else if (scalar_elem->is_uint()) {
                op = spv::Op::OpGroupNonUniformUMax;
            } else {
                op = spv::Op::OpGroupNonUniformSMax;
            }
            auto result = _builder.createOp(
                op, _convert_type(bf16_widened_type(value_type), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_reduce},
                    {true, val}});
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL: {
            enable_subgroup_vote();
            require_value_type();
            auto val = _emit_value(inst->operand(0));
            auto value_type = inst->operand(0)->type();
            auto bool_type = _builder.makeBoolType();
            if (value_type->is_scalar()) {
                LUISA_ASSERT(inst->type()->is_bool(),
                             "Scalar XIR warp_active_all_equal must return bool.");
                val = widen_bf16(val, value_type);
                id = _builder.createOp(
                    spv::Op::OpGroupNonUniformAllEqual, bool_type,
                    {subgroup_scope, val});
            } else {
                LUISA_ASSERT(value_type->is_vector() &&
                                 inst->type()->is_vector() &&
                                 inst->type()->element()->is_bool() &&
                                 value_type->dimension() == inst->type()->dimension(),
                             "Vector XIR warp_active_all_equal must return a "
                             "same-width bool vector.");
                  auto element_type = value_type->element();
                  auto compute_element_type = bf16_widened_type(element_type);
                  auto element_spv_type =
                      _convert_type(element_type, Usage::READ);
                  std::vector<spv::Id> equal_components;
                  equal_components.reserve(value_type->dimension());
                  for (auto i = 0u; i < value_type->dimension(); ++i) {
                      auto component = _builder.createCompositeExtract(
                          val, element_spv_type, i);
                      if (compute_element_type != element_type) {
                          component = widen_bf16(component, element_type);
                      }
                      equal_components.emplace_back(_builder.createOp(
                          spv::Op::OpGroupNonUniformAllEqual, bool_type,
                          {subgroup_scope, component}));
                  }
                id = _builder.createCompositeConstruct(
                    _convert_type(inst->type(), Usage::READ),
                    equal_components);
            }
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS: {
            if (_target_features.subgroup_arithmetic &&
                is_constant_true_bool(inst->operand(0))) {
                id = emit_constant_true_count_bits(
                    _convert_type(inst->type(), Usage::READ), group_op_reduce);
                break;
            }
            enable_subgroup_ballot();
            auto val = _emit_value(inst->operand(0));
            auto uint_type = _builder.makeUintType(32);
            // Ballot returns a uvec4 (4 x uint32) in SPIR-V
            auto ballot_type = _builder.makeVectorType(uint_type, 4);
            auto ballot = _builder.createOp(spv::Op::OpGroupNonUniformBallot, ballot_type,
                                            {subgroup_scope, val});
            id = _builder.createOp(spv::Op::OpGroupNonUniformBallotBitCount, uint_type,
                                   std::vector<spv::IdImmediate>{
                                       {true, subgroup_scope},
                                       {false, group_op_reduce},
                                       {true, ballot}});
            break;
        }
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK: {
            enable_subgroup_ballot();
            auto val = _emit_value(inst->operand(0));
            auto uint_type = _builder.makeUintType(32);
            auto ballot_type = _builder.makeVectorType(uint_type, 4);
            id = _builder.createOp(spv::Op::OpGroupNonUniformBallot, ballot_type,
                                   {subgroup_scope, val});
            break;
        }
        case xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE: {
            enable_subgroup_ballot();
            auto uint_type = _builder.makeUintType(32);
            auto ballot_type = _builder.makeVectorType(uint_type, 4);
            auto true_val = _builder.makeBoolConstant(true);
            auto ballot = _builder.createOp(spv::Op::OpGroupNonUniformBallot, ballot_type,
                                            {subgroup_scope, true_val});
            id = _builder.createOp(spv::Op::OpGroupNonUniformBallotFindLSB, _convert_type(inst->type(), Usage::READ),
                                   {subgroup_scope, ballot});
            break;
        }
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS: {
            if (_target_features.subgroup_arithmetic &&
                is_constant_true_bool(inst->operand(0))) {
                id = emit_constant_true_count_bits(
                    _convert_type(inst->type(), Usage::READ),
                    group_op_exclusive_scan);
                break;
            }
            enable_subgroup_ballot();
            auto val = _emit_value(inst->operand(0));
            auto uint_type = _builder.makeUintType(32);
            auto ballot_type = _builder.makeVectorType(uint_type, 4);
            auto ballot = _builder.createOp(spv::Op::OpGroupNonUniformBallot, ballot_type,
                                            {subgroup_scope, val});
            id = _builder.createOp(spv::Op::OpGroupNonUniformBallotBitCount, _convert_type(inst->type(), Usage::READ),
                                   std::vector<spv::IdImmediate>{
                                       {true, subgroup_scope},
                                       {false, group_op_exclusive_scan},
                                       {true, ballot}});
            break;
        }
        case xir::ThreadGroupOp::WARP_PREFIX_SUM: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = widen_bf16(_emit_value(inst->operand(0)), value_type);
            auto elem_type = inst->operand(0)->type();
            auto scalar_elem = elem_type->is_vector() || elem_type->is_matrix() ? elem_type->element() : elem_type;
            spv::Op op = scalar_elem->is_float() ? spv::Op::OpGroupNonUniformFAdd : spv::Op::OpGroupNonUniformIAdd;
            auto result = _builder.createOp(
                op, _convert_type(bf16_widened_type(value_type), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_exclusive_scan},
                    {true, val}});
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = widen_bf16(_emit_value(inst->operand(0)), value_type);
            auto elem_type = inst->operand(0)->type();
            auto scalar_elem = elem_type->is_vector() || elem_type->is_matrix() ? elem_type->element() : elem_type;
            spv::Op op = scalar_elem->is_float() ? spv::Op::OpGroupNonUniformFMul : spv::Op::OpGroupNonUniformIMul;
            auto result = _builder.createOp(
                op, _convert_type(bf16_widened_type(value_type), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_exclusive_scan},
                    {true, val}});
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::WARP_READ_LANE: {
            enable_subgroup_shuffle();
            require_value_type();
            auto val = _emit_value(inst->operand(0));
            auto lane = _emit_value(inst->operand(1));
            id = emit_group_read(
                emit_group_read, spv::Op::OpGroupNonUniformShuffle,
                inst->type(), val, lane);
            break;
        }
        case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE: {
            // OpGroupNonUniformBroadcastFirst reads the value of the first
            // active invocation of the subgroup, which is exactly what a
            // ballot followed by find-LSB and one shuffle per component
            // computed. It needs only GroupNonUniformBallot.
            enable_subgroup_ballot();
            require_value_type();
            auto val = _emit_value(inst->operand(0));
            id = emit_group_read(
                emit_group_read,
                spv::Op::OpGroupNonUniformBroadcastFirst,
                inst->type(), val, spv::NoResult);
            break;
        }
        case xir::ThreadGroupOp::WARP_BROADCAST: {
            // OpGroupNonUniformBroadcast needs only GroupNonUniformBallot, not
            // GroupNonUniformShuffle.
            enable_subgroup_ballot();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = _emit_value(inst->operand(0));
            auto lane = _emit_value(inst->operand(1));
            id = emit_shaped_value(
                emit_shaped_value, value_type, val,
                [&](spv::Id leaf, const Type *leaf_type) noexcept {
                    return emit_bitshuffle_leaf(
                        leaf, leaf_type, spv::Op::OpGroupNonUniformBroadcast,
                        {lane});
                });
            break;
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_XOR: {
            enable_subgroup_shuffle();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = _emit_value(inst->operand(0));
            auto lane_mask = _emit_value(inst->operand(1));
            id = emit_shaped_value(
                emit_shaped_value, value_type, val,
                [&](spv::Id leaf, const Type *leaf_type) noexcept {
                    return emit_bitshuffle_leaf(
                        leaf, leaf_type, spv::Op::OpGroupNonUniformShuffleXor,
                        {lane_mask});
                });
            break;
        }
        case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
        case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN: {
            enable_subgroup_basic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = _emit_value(inst->operand(0));
            auto delta = _emit_value(inst->operand(1));
            auto is_up = inst->op() == xir::ThreadGroupOp::WARP_SHUFFLE_UP;
            if (_target_features.subgroup_shuffle_relative) {
                enable_subgroup_shuffle_relative();
                id = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            is_up ? spv::Op::OpGroupNonUniformShuffleUp :
                                    spv::Op::OpGroupNonUniformShuffleDown,
                            {delta});
                    });
            } else {
                enable_subgroup_shuffle();
                auto uint_type = _builder.makeUintType(32u);
                auto bool_type = _builder.makeBoolType();
                auto lid = _load_builtin(
                    spv::BuiltIn::SubgroupLocalInvocationId, uint_type);
                spv::Id src = spv::NoResult;
                if (is_up) {
                    auto in_bounds = _builder.createBinOp(
                        spv::Op::OpUGreaterThanEqual, bool_type, lid, delta);
                    auto subtracted = _builder.createBinOp(
                        spv::Op::OpISub, uint_type, lid, delta);
                    src = _builder.createTriOp(
                        spv::Op::OpSelect, uint_type, in_bounds, subtracted,
                        lid);
                } else {
                    auto size = _load_builtin(
                        spv::BuiltIn::SubgroupSize, uint_type);
                    auto remaining = _builder.createBinOp(
                        spv::Op::OpISub, uint_type, size, lid);
                    auto in_bounds = _builder.createBinOp(
                        spv::Op::OpULessThan, bool_type, delta, remaining);
                    auto sum = _builder.createBinOp(
                        spv::Op::OpIAdd, uint_type, lid, delta);
                    src = _builder.createTriOp(
                        spv::Op::OpSelect, uint_type, in_bounds, sum, lid);
                }
                id = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            spv::Op::OpGroupNonUniformShuffle, {src});
                    });
            }
            break;
        }
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE: {
            enable_subgroup_ballot();
            auto val = _emit_value(inst->operand(0));
            auto uint_type = _builder.makeUintType(32u);
            auto ballot_type = _builder.makeVectorType(uint_type, 4);
            auto ballot = _builder.createOp(
                spv::Op::OpGroupNonUniformBallot, ballot_type,
                {subgroup_scope, val});
            id = _builder.createOp(
                spv::Op::OpGroupNonUniformBallotBitCount,
                _convert_type(inst->type(), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_inclusive_scan},
                    {true, ballot}});
            break;
        }
        case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE: {
            enable_subgroup_arithmetic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = widen_bf16(_emit_value(inst->operand(0)), value_type);
            auto scalar_elem = value_type->is_vector() || value_type->is_matrix() ?
                                   value_type->element() :
                                   value_type;
            auto is_sum =
                inst->op() == xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE;
            spv::Op op = is_sum ?
                             (scalar_elem->is_float() ?
                                  spv::Op::OpGroupNonUniformFAdd :
                                  spv::Op::OpGroupNonUniformIAdd) :
                             (scalar_elem->is_float() ?
                                  spv::Op::OpGroupNonUniformFMul :
                                  spv::Op::OpGroupNonUniformIMul);
            auto result = _builder.createOp(
                op, _convert_type(bf16_widened_type(value_type), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_inclusive_scan},
                    {true, val}});
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::WARP_LAST_ACTIVE_LANE: {
            enable_subgroup_ballot();
            auto uint_type = _builder.makeUintType(32u);
            auto ballot_type = _builder.makeVectorType(uint_type, 4);
            auto true_val = _builder.makeBoolConstant(true);
            auto ballot = _builder.createOp(
                spv::Op::OpGroupNonUniformBallot, ballot_type,
                {subgroup_scope, true_val});
            id = _builder.createOp(
                spv::Op::OpGroupNonUniformBallotFindMSB,
                _convert_type(inst->type(), Usage::READ),
                {subgroup_scope, ballot});
            break;
        }
        case xir::ThreadGroupOp::WARP_BALLOT_FIND_MSB: {
            // OpGroupNonUniformBallotFindMSB only examines bits < SubgroupSize
            // and is undefined on zero masks; evaluate all 128 bits directly so
            // external uint4 masks match CUDA/DX/HLSL across every subgroup size.
            auto mask = _emit_value(inst->operand(0));
            auto uint_type = _builder.makeUintType(32u);
            auto bool_type = _builder.makeBoolType();
            auto zero = _builder.makeUintConstant(0u);
            auto word_msb = [&](uint32_t word_idx) noexcept -> spv::Id {
                auto w = _builder.createCompositeExtract(mask, uint_type, word_idx);
                auto msb = _builder.createBuiltinCall(
                    uint_type, _glsl450, GLSLstd450FindUMsb,
                    std::vector<spv::Id>{w});
                return word_idx == 0u ?
                           msb :
                           _builder.createBinOp(
                               spv::Op::OpIAdd, uint_type, msb,
                               _builder.makeUintConstant(word_idx * 32u));
            };
            auto w0 = _builder.createCompositeExtract(mask, uint_type, 0u);
            auto w1 = _builder.createCompositeExtract(mask, uint_type, 1u);
            auto w2 = _builder.createCompositeExtract(mask, uint_type, 2u);
            auto w3 = _builder.createCompositeExtract(mask, uint_type, 3u);
            auto nz0 = _builder.createBinOp(spv::Op::OpINotEqual, bool_type, w0, zero);
            auto nz1 = _builder.createBinOp(spv::Op::OpINotEqual, bool_type, w1, zero);
            auto nz2 = _builder.createBinOp(spv::Op::OpINotEqual, bool_type, w2, zero);
            auto nz3 = _builder.createBinOp(spv::Op::OpINotEqual, bool_type, w3, zero);
            auto res = _builder.createTriOp(
                spv::Op::OpSelect, uint_type, nz0, word_msb(0u), zero);
            res = _builder.createTriOp(
                spv::Op::OpSelect, uint_type, nz1, word_msb(1u), res);
            res = _builder.createTriOp(
                spv::Op::OpSelect, uint_type, nz2, word_msb(2u), res);
            id = _builder.createTriOp(
                spv::Op::OpSelect, uint_type, nz3, word_msb(3u), res);
            break;
        }
        case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT: {
            // OpGroupNonUniformBallotBitExtract is undefined for lane >= SubgroupSize;
            // index all 128 bits directly and return false for lane >= 128.
            auto mask = _emit_value(inst->operand(0));
            auto lane = _emit_value(inst->operand(1));
            auto uint_type = _builder.makeUintType(32u);
            auto bool_type = _builder.makeBoolType();
            auto w0 = _builder.createCompositeExtract(mask, uint_type, 0u);
            auto w1 = _builder.createCompositeExtract(mask, uint_type, 1u);
            auto w2 = _builder.createCompositeExtract(mask, uint_type, 2u);
            auto w3 = _builder.createCompositeExtract(mask, uint_type, 3u);
            auto word_idx = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, uint_type, lane,
                _builder.makeUintConstant(5u));
            auto is_w0 = _builder.createBinOp(
                spv::Op::OpIEqual, bool_type, word_idx, _builder.makeUintConstant(0u));
            auto is_w1 = _builder.createBinOp(
                spv::Op::OpIEqual, bool_type, word_idx, _builder.makeUintConstant(1u));
            auto is_w2 = _builder.createBinOp(
                spv::Op::OpIEqual, bool_type, word_idx, _builder.makeUintConstant(2u));
            auto word = _builder.createTriOp(spv::Op::OpSelect, uint_type, is_w2, w2, w3);
            word = _builder.createTriOp(spv::Op::OpSelect, uint_type, is_w1, w1, word);
            word = _builder.createTriOp(spv::Op::OpSelect, uint_type, is_w0, w0, word);
            auto bit_idx = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, uint_type, lane, _builder.makeUintConstant(31u));
            auto shifted = _builder.createBinOp(
                spv::Op::OpShiftRightLogical, uint_type, word, bit_idx);
            auto bit = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, uint_type, shifted, _builder.makeUintConstant(1u));
            auto nonzero = _builder.createBinOp(
                spv::Op::OpINotEqual, bool_type, bit, _builder.makeUintConstant(0u));
            auto in_range = _builder.createBinOp(
                spv::Op::OpULessThan, bool_type, lane, _builder.makeUintConstant(128u));
            id = _builder.createBinOp(spv::Op::OpLogicalAnd, bool_type, in_range, nonzero);
            break;
        }
        case xir::ThreadGroupOp::WARP_INVERSE_BALLOT: {
            enable_subgroup_ballot();
            auto mask = _emit_value(inst->operand(0));
            id = _builder.createOp(
                spv::Op::OpGroupNonUniformInverseBallot,
                _convert_type(inst->type(), Usage::READ),
                {subgroup_scope, mask});
            break;
        }
        case xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP: {
            enable_subgroup_basic();
            auto is_writable = [](Usage usage) noexcept {
                return usage == Usage::WRITE || usage == Usage::READ_WRITE;
            };
            auto has_writable_image = std::ranges::any_of(
                _kernel_resource_bindings,
                [&](const KernelResourceBinding &binding) noexcept {
                    return binding.type_tag == Type::Tag::TEXTURE &&
                           is_writable(binding.usage);
                });
            if (!has_writable_image) {
                has_writable_image = std::ranges::any_of(
                    _properties, [](const Property &property) noexcept {
                        return property.type ==
                               ShaderVariableType::UAVTextureHeap;
                    });
            }
            // VUID-StandaloneSpirv-MemorySemantics-10870: non-relaxed barrier
            // semantics in Vulkan must include at least one Vulkan-supported
            // storage-class bit (UniformMemory/WorkgroupMemory/ImageMemory/
            // OutputMemory), not just SubgroupMemory.
            auto semantics = spv::MemorySemanticsMask::AcquireRelease |
                             spv::MemorySemanticsMask::SubgroupMemory |
                             spv::MemorySemanticsMask::UniformMemory |
                             spv::MemorySemanticsMask::WorkgroupMemory;
            if (has_writable_image) {
                semantics = semantics |
                            spv::MemorySemanticsMask::ImageMemory;
            }
            _builder.createControlBarrier(
                spv::Scope::Subgroup, spv::Scope::Subgroup, semantics);
            break;
        }
        case xir::ThreadGroupOp::WARP_MATCH_ANY: {
            enable_subgroup_basic();
            auto value_type = inst->operand(0)->type();
            auto raw_value = _emit_value(inst->operand(0));
            auto bits = is_bfloat16_value_type(value_type);
            auto op_value_type =
                bits ? bf16_bits_type(value_type) : value_type;
            auto op_spv_type = _convert_type(op_value_type, Usage::READ);
            auto value =
                bits ? bf16_to_bits(raw_value, value_type) : raw_value;
            auto result_type = _convert_type(inst->type(), Usage::READ);
            auto has_bool_leaf = [](const Type *t) noexcept {
                if (t == nullptr) { return false; }
                auto *scalar = t->is_vector() ? t->element() : t;
                return scalar != nullptr && scalar->is_bool();
            };
            if (_target_features.shader_subgroup_partitioned &&
                !has_bool_leaf(op_value_type)) {
                enable_subgroup_partitioned();
                id = _builder.createOp(
                    spv::Op::OpGroupNonUniformPartitionEXT, result_type,
                    std::vector<spv::Id>{value});
                break;
            }
            enable_subgroup_ballot();
            enable_subgroup_shuffle();
            auto bool_type = _builder.makeBoolType();
            auto uint_type = _builder.makeUintType(32u);
            auto ballot_type = _builder.makeVectorType(uint_type, 4u);
            auto size = _load_builtin(spv::BuiltIn::SubgroupSize, uint_type);
            auto lid = _load_builtin(
                spv::BuiltIn::SubgroupLocalInvocationId, uint_type);
            auto true_value = _builder.makeBoolConstant(true);
            auto active_mask = _builder.createOp(
                spv::Op::OpGroupNonUniformBallot, ballot_type,
                {subgroup_scope, true_value});
            auto *preheader = _builder.getBuildPoint();
            LUISA_ASSERT(preheader != nullptr && !preheader->isTerminated(),
                         "SPIR-V warp_match_any fallback requires an unterminated preheader.");
            auto *header = _create_physical_block();
            auto *body = _create_physical_block();
            auto *continue_block = _create_physical_block();
            auto *merge = _create_physical_block();
            _builder.createBranch(false, header);

            _set_current_tail(header);
            auto index_phi_uptr = luisa::make_unique<spv::Instruction>(
                _builder.getUniqueId(), uint_type, spv::Op::OpPhi);
            auto *index_phi_inst = index_phi_uptr.get();
            auto index = index_phi_inst->getResultId();
            index_phi_inst->reserveOperands(4u);
            index_phi_inst->addIdOperand(_builder.makeUintConstant(0u));
            index_phi_inst->addIdOperand(preheader->getId());
            header->addInstruction(
                to_std_unique_ptr(std::move(index_phi_uptr)));
            auto result_phi_uptr = luisa::make_unique<spv::Instruction>(
                _builder.getUniqueId(), ballot_type, spv::Op::OpPhi);
            auto *result_phi_inst = result_phi_uptr.get();
            auto result_phi = result_phi_inst->getResultId();
            result_phi_inst->reserveOperands(4u);
            result_phi_inst->addIdOperand(
                _builder.makeNullConstant(ballot_type));
            result_phi_inst->addIdOperand(preheader->getId());
            header->addInstruction(
                to_std_unique_ptr(std::move(result_phi_uptr)));
            auto in_range = _builder.createBinOp(
                spv::Op::OpULessThan, bool_type, index, size);
            _builder.createLoopMerge(
                merge, continue_block, spv::LoopControlMask::MaskNone, {});
            _builder.createConditionalBranch(in_range, body, merge);

            _set_current_tail(body);
            auto active = _builder.createOp(
                spv::Op::OpGroupNonUniformBallotBitExtract, bool_type,
                std::vector<spv::Id>{subgroup_scope, active_mask, index});
            auto read_lane = _builder.createTriOp(
                spv::Op::OpSelect, uint_type, active, index, lid);
            auto broadcast = _builder.createOp(
                spv::Op::OpGroupNonUniformShuffle, op_spv_type,
                std::vector<spv::Id>{subgroup_scope, value, read_lane});
            auto scalar_compare = [&](spv::Id a, spv::Id b,
                                      const Type *elem) noexcept -> spv::Id {
                if (elem->is_bool()) {
                    return _builder.createBinOp(
                        spv::Op::OpLogicalEqual, bool_type, a, b);
                }
                if (elem->is_float16()) {
                    // Pack into vec2<f16> and bitcast to uint32 so raw-bit
                    // comparison works without requiring Int16 capability.
                    auto f16_type = _convert_type(elem, Usage::READ);
                    auto f16_vec2 = _builder.makeVectorType(f16_type, 2u);
                    auto zero_f16 = _builder.makeNullConstant(f16_type);
                    auto a_pair = _builder.createCompositeConstruct(
                        f16_vec2, {a, zero_f16});
                    auto b_pair = _builder.createCompositeConstruct(
                        f16_vec2, {b, zero_f16});
                    auto a_bits = _builder.createUnaryOp(
                        spv::Op::OpBitcast, uint_type, a_pair);
                    auto b_bits = _builder.createUnaryOp(
                        spv::Op::OpBitcast, uint_type, b_pair);
                    return _builder.createBinOp(
                        spv::Op::OpIEqual, bool_type, a_bits, b_bits);
                }
                if (elem->is_float32() || elem->is_float64()) {
                    // Match operations compare the raw representation so that
                    // signed zeros differ and identical NaN payloads match,
                    // matching the hardware wave-match semantics.
                    auto bits_type = _builder.makeIntType(
                        elem->is_float64() ? 64u : 32u);
                    auto a_bits = _builder.createUnaryOp(
                        spv::Op::OpBitcast, bits_type, a);
                    auto b_bits = _builder.createUnaryOp(
                        spv::Op::OpBitcast, bits_type, b);
                    return _builder.createBinOp(
                        spv::Op::OpIEqual, bool_type, a_bits, b_bits);
                }
                if (elem->is_float()) {
                    return _builder.createBinOp(
                        spv::Op::OpFOrdEqual, bool_type, a, b);
                }
                return _builder.createBinOp(
                    spv::Op::OpIEqual, bool_type, a, b);
            };
            spv::Id equal = spv::NoResult;
            if (op_value_type->is_vector()) {
                auto elem_type = op_value_type->element();
                auto elem_spv_type = _convert_type(elem_type, Usage::READ);
                equal = _builder.makeBoolConstant(true);
                for (auto i = 0u; i < op_value_type->dimension(); ++i) {
                    auto a = _builder.createCompositeExtract(
                        value, elem_spv_type, i);
                    auto b = _builder.createCompositeExtract(
                        broadcast, elem_spv_type, i);
                    auto c = scalar_compare(a, b, elem_type);
                    equal = _builder.createBinOp(
                        spv::Op::OpLogicalAnd, bool_type, equal, c);
                }
            } else {
                equal = scalar_compare(value, broadcast, op_value_type);
            }
            auto take = _builder.createBinOp(
                spv::Op::OpLogicalAnd, bool_type, active, equal);
            auto eq_ballot = _builder.createOp(
                spv::Op::OpGroupNonUniformBallot, ballot_type,
                {subgroup_scope, equal});
            auto combined = _builder.createBinOp(
                spv::Op::OpBitwiseOr, ballot_type, result_phi, eq_ballot);
            auto next_result = _builder.createTriOp(
                spv::Op::OpSelect, ballot_type, take, combined, result_phi);
            _builder.createBranch(false, continue_block);

            _set_current_tail(continue_block);
            auto next_index = _builder.createBinOp(
                spv::Op::OpIAdd, uint_type, index,
                _builder.makeUintConstant(1u));
            _builder.createBranch(false, header);
            index_phi_inst->addIdOperand(next_index);
            index_phi_inst->addIdOperand(continue_block->getId());
            result_phi_inst->addIdOperand(next_result);
            result_phi_inst->addIdOperand(continue_block->getId());
            _set_current_tail(merge);
            id = result_phi;
            break;
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR: {
            enable_subgroup_basic();
            require_value_type();
            auto op = inst->op();
            auto value_type = inst->operand(0)->type();
            auto raw_value = _emit_value(inst->operand(0));
            auto mask = _emit_value(inst->operand(1));
            auto compute_type = bf16_widened_type(value_type);
            auto compute_scalar = compute_type->is_vector() ?
                                      compute_type->element() :
                                      compute_type;
            auto compute_scalar_spv =
                _convert_type(compute_scalar, Usage::READ);
            auto compute_spv_type =
                _convert_type(compute_type, Usage::READ);
            auto value = widen_bf16(raw_value, value_type);
            auto is_float = compute_scalar->is_float();
            auto combine = [&](spv::Id a, spv::Id b) noexcept -> spv::Id {
                spv::Op bin_op = spv::Op::OpNop;
                switch (op) {
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
                        bin_op = is_float ? spv::Op::OpFAdd :
                                            spv::Op::OpIAdd;
                        break;
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
                        bin_op = is_float ? spv::Op::OpFMul :
                                            spv::Op::OpIMul;
                        break;
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
                        bin_op = spv::Op::OpBitwiseAnd;
                        break;
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
                        bin_op = spv::Op::OpBitwiseOr;
                        break;
                    default:
                        bin_op = spv::Op::OpBitwiseXor;
                        break;
                }
                return _builder.createBinOp(
                    bin_op, compute_spv_type, a, b);
            };
            enable_subgroup_ballot();
            auto bool_type = _builder.makeBoolType();
            auto uint_type = _builder.makeUintType(32u);
            auto ballot_type = _builder.makeVectorType(uint_type, 4u);
            auto lid = _load_builtin(
                spv::BuiltIn::SubgroupLocalInvocationId, uint_type);
            auto self_in_mask = _builder.createOp(
                spv::Op::OpGroupNonUniformBallotBitExtract, bool_type,
                std::vector<spv::Id>{subgroup_scope, mask, lid});
            spv::Id identity = spv::NoResult;
            switch (op) {
                case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
                    identity = _builder.makeNullConstant(compute_spv_type);
                    break;
                case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT: {
                    spv::Id scalar_identity = is_float ?
                                                  _builder.makeFpConstant(
                                                      compute_scalar_spv,
                                                      1.0) :
                                                  make_scalar_int_constant(
                                                      compute_scalar_spv,
                                                      1u);
                    identity = make_splat_constant(
                        compute_spv_type, scalar_identity);
                    break;
                }
                case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
                    identity = _builder.createUnaryOp(
                        spv::Op::OpNot, compute_spv_type,
                        _builder.makeNullConstant(compute_spv_type));
                    break;
                default:
                    identity = _builder.makeNullConstant(compute_spv_type);
                    break;
            }
            spv::Id result = spv::NoResult;
            if (_target_features.shader_subgroup_partitioned) {
                enable_subgroup_arithmetic();
                enable_subgroup_partitioned();
                auto lane_mask_eq = _load_builtin(
                    spv::BuiltIn::SubgroupEqMask, ballot_type);
                auto safe_mask = _builder.createTriOp(
                    spv::Op::OpSelect, ballot_type, self_in_mask, mask,
                    lane_mask_eq);
                spv::Op group_op_native = spv::Op::OpNop;
                switch (op) {
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
                        group_op_native =
                            is_float ? spv::Op::OpGroupNonUniformFAdd :
                                       spv::Op::OpGroupNonUniformIAdd;
                        break;
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
                        group_op_native =
                            is_float ? spv::Op::OpGroupNonUniformFMul :
                                       spv::Op::OpGroupNonUniformIMul;
                        break;
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
                        group_op_native =
                            spv::Op::OpGroupNonUniformBitwiseAnd;
                        break;
                    case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
                        group_op_native =
                            spv::Op::OpGroupNonUniformBitwiseOr;
                        break;
                    default:
                        group_op_native =
                            spv::Op::OpGroupNonUniformBitwiseXor;
                        break;
                }
                auto raw_res = _builder.createOp(
                    group_op_native, compute_spv_type,
                    std::vector<spv::IdImmediate>{
                        {true, subgroup_scope},
                        {false, group_op_partitioned_exclusive_scan},
                        {true, value},
                        {true, safe_mask}});
                result = _builder.createTriOp(
                    spv::Op::OpSelect, compute_spv_type, self_in_mask, raw_res,
                    identity);
            } else {
                enable_subgroup_shuffle();
                auto size =
                    _load_builtin(spv::BuiltIn::SubgroupSize, uint_type);
                auto true_value = _builder.makeBoolConstant(true);
                auto active_mask = _builder.createOp(
                    spv::Op::OpGroupNonUniformBallot, ballot_type,
                    {subgroup_scope, true_value});
                auto *preheader = _builder.getBuildPoint();
                LUISA_ASSERT(
                    preheader != nullptr && !preheader->isTerminated(),
                    "SPIR-V warp_multi_prefix fallback requires an unterminated preheader.");
                auto *header = _create_physical_block();
                auto *body = _create_physical_block();
                auto *continue_block = _create_physical_block();
                auto *merge = _create_physical_block();
                _builder.createBranch(false, header);

                _set_current_tail(header);
                auto index_phi_uptr = luisa::make_unique<spv::Instruction>(
                    _builder.getUniqueId(), uint_type, spv::Op::OpPhi);
                auto *index_phi_inst = index_phi_uptr.get();
                auto index = index_phi_inst->getResultId();
                index_phi_inst->reserveOperands(4u);
                index_phi_inst->addIdOperand(_builder.makeUintConstant(0u));
                index_phi_inst->addIdOperand(preheader->getId());
                header->addInstruction(
                    to_std_unique_ptr(std::move(index_phi_uptr)));
                auto acc_phi_uptr = luisa::make_unique<spv::Instruction>(
                    _builder.getUniqueId(), compute_spv_type,
                    spv::Op::OpPhi);
                auto *acc_phi_inst = acc_phi_uptr.get();
                auto acc_phi = acc_phi_inst->getResultId();
                acc_phi_inst->reserveOperands(4u);
                acc_phi_inst->addIdOperand(identity);
                acc_phi_inst->addIdOperand(preheader->getId());
                header->addInstruction(
                    to_std_unique_ptr(std::move(acc_phi_uptr)));
                auto in_range = _builder.createBinOp(
                    spv::Op::OpULessThan, bool_type, index, size);
                _builder.createLoopMerge(
                    merge, continue_block, spv::LoopControlMask::MaskNone, {});
                _builder.createConditionalBranch(in_range, body, merge);

                _set_current_tail(body);
                auto active = _builder.createOp(
                    spv::Op::OpGroupNonUniformBallotBitExtract, bool_type,
                    std::vector<spv::Id>{subgroup_scope, active_mask, index});
                auto in_mask = _builder.createOp(
                    spv::Op::OpGroupNonUniformBallotBitExtract, bool_type,
                    std::vector<spv::Id>{subgroup_scope, mask, index});
                auto before = _builder.createBinOp(
                    spv::Op::OpULessThan, bool_type, index, lid);
                auto take_mask = _builder.createBinOp(
                    spv::Op::OpLogicalAnd, bool_type, active, in_mask);
                auto take_before = _builder.createBinOp(
                    spv::Op::OpLogicalAnd, bool_type, take_mask, before);
                auto take = _builder.createBinOp(
                    spv::Op::OpLogicalAnd, bool_type, take_before, self_in_mask);
                auto read_lane = _builder.createTriOp(
                    spv::Op::OpSelect, uint_type, take, index, lid);
                auto broadcast = _builder.createOp(
                    spv::Op::OpGroupNonUniformShuffle, compute_spv_type,
                    std::vector<spv::Id>{subgroup_scope, value, read_lane});
                auto combined = combine(acc_phi, broadcast);
                auto next_acc = _builder.createTriOp(
                    spv::Op::OpSelect, compute_spv_type, take, combined,
                    acc_phi);
                _builder.createBranch(false, continue_block);

                _set_current_tail(continue_block);
                auto next_index = _builder.createBinOp(
                    spv::Op::OpIAdd, uint_type, index,
                    _builder.makeUintConstant(1u));
                _builder.createBranch(false, header);
                index_phi_inst->addIdOperand(next_index);
                index_phi_inst->addIdOperand(continue_block->getId());
                acc_phi_inst->addIdOperand(next_acc);
                acc_phi_inst->addIdOperand(continue_block->getId());
                _set_current_tail(merge);
                result = acc_phi;
            }
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS: {
            enable_subgroup_ballot();
            auto pred = _emit_value(inst->operand(0));
            auto mask = _emit_value(inst->operand(1));
            auto uint_type = _builder.makeUintType(32u);
            auto ballot_type = _builder.makeVectorType(uint_type, 4u);
            auto ballot = _builder.createOp(
                spv::Op::OpGroupNonUniformBallot, ballot_type,
                {subgroup_scope, pred});
            auto filtered = _builder.createBinOp(
                spv::Op::OpBitwiseAnd, ballot_type, ballot, mask);
            id = _builder.createOp(
                spv::Op::OpGroupNonUniformBallotBitCount,
                _convert_type(inst->type(), Usage::READ),
                std::vector<spv::IdImmediate>{
                    {true, subgroup_scope},
                    {false, group_op_exclusive_scan},
                    {true, filtered}});
            break;
        }
        case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
        case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR: {
            enable_subgroup_basic();
            require_value_type();
            auto op = inst->op();
            auto value_type = inst->operand(0)->type();
            uint64_t cluster_raw = 0u;
            auto decoded = xir::try_decode_constant_nonnegative_integer(
                inst->operand(1), cluster_raw);
            LUISA_ASSERT(
                decoded && cluster_raw >= 1u && cluster_raw <= 128u &&
                    (cluster_raw & (cluster_raw - 1u)) == 0u,
                "SPIR-V clustered subgroup operation requires a literal power-of-two cluster size.");
            auto cluster_size = static_cast<uint32_t>(cluster_raw);
            auto raw_value = _emit_value(inst->operand(0));
            auto compute_type = bf16_widened_type(value_type);
            auto compute_scalar = compute_type->is_vector() ?
                                      compute_type->element() :
                                      compute_type;
            auto compute_spv_type =
                _convert_type(compute_type, Usage::READ);
            auto value = widen_bf16(raw_value, value_type);
            auto is_float = compute_scalar->is_float();
            auto is_unsigned = compute_scalar->is_uint();
            spv::Op group_op_native = spv::Op::OpNop;
            spv::Op binary_op = spv::Op::OpNop;
            switch (op) {
                case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
                    group_op_native = is_float ?
                                          spv::Op::OpGroupNonUniformFAdd :
                                          spv::Op::OpGroupNonUniformIAdd;
                    binary_op = is_float ? spv::Op::OpFAdd : spv::Op::OpIAdd;
                    break;
                case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
                    group_op_native = is_float ?
                                          spv::Op::OpGroupNonUniformFMul :
                                          spv::Op::OpGroupNonUniformIMul;
                    binary_op = is_float ? spv::Op::OpFMul : spv::Op::OpIMul;
                    break;
                case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
                    group_op_native =
                        is_float ? spv::Op::OpGroupNonUniformFMin :
                        (is_unsigned ? spv::Op::OpGroupNonUniformUMin :
                                       spv::Op::OpGroupNonUniformSMin);
                    break;
                case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
                    group_op_native =
                        is_float ? spv::Op::OpGroupNonUniformFMax :
                        (is_unsigned ? spv::Op::OpGroupNonUniformUMax :
                                       spv::Op::OpGroupNonUniformSMax);
                    break;
                case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
                    group_op_native = spv::Op::OpGroupNonUniformBitwiseAnd;
                    binary_op = spv::Op::OpBitwiseAnd;
                    break;
                case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
                    group_op_native = spv::Op::OpGroupNonUniformBitwiseOr;
                    binary_op = spv::Op::OpBitwiseOr;
                    break;
                default:
                    group_op_native = spv::Op::OpGroupNonUniformBitwiseXor;
                    binary_op = spv::Op::OpBitwiseXor;
                    break;
            }
            auto combine = [&](spv::Id a, spv::Id b) noexcept -> spv::Id {
                if (binary_op != spv::Op::OpNop) {
                    return _builder.createBinOp(
                        binary_op, compute_spv_type, a, b);
                }
                int glsl_builtin = 0;
                if (op == xir::ThreadGroupOp::WARP_CLUSTERED_MIN) {
                    glsl_builtin = is_float ? GLSLstd450NMin :
                                   (is_unsigned ? GLSLstd450UMin :
                                                  GLSLstd450SMin);
                } else {
                    glsl_builtin = is_float ? GLSLstd450NMax :
                                   (is_unsigned ? GLSLstd450UMax :
                                                  GLSLstd450SMax);
                }
                return _builder.createBuiltinCall(
                    compute_spv_type, _glsl450, glsl_builtin, {a, b});
            };
            spv::Id result = spv::NoResult;
            if (cluster_size == 1u) {
                result = value;
            } else if (_target_features.subgroup_clustered) {
                enable_subgroup_arithmetic();
                if (cluster_size >= 128u) {
                    result = _builder.createOp(
                        group_op_native, compute_spv_type,
                        std::vector<spv::IdImmediate>{
                            {true, subgroup_scope},
                            {false, group_op_reduce},
                            {true, value}});
                } else {
                    enable_subgroup_clustered();
                    // SPIR-V ClusteredReduce requires ClusterSize <= SubgroupSize.
                    // Dynamically fall back to full-subgroup Reduce when the
                    // requested cluster exceeds the runtime SubgroupSize.
                    auto bool_type = _builder.makeBoolType();
                    auto uint_type = _builder.makeUintType(32u);
                    auto size = _load_builtin(
                        spv::BuiltIn::SubgroupSize, uint_type);
                    auto use_clustered = _builder.createBinOp(
                        spv::Op::OpULessThan, bool_type,
                        _builder.makeUintConstant(cluster_size), size);
                    auto *clustered_block = _create_physical_block();
                    auto *full_block = _create_physical_block();
                    auto *merge = _create_physical_block();
                    auto selection_merge = luisa::make_unique<spv::Instruction>(
                        spv::Op::OpSelectionMerge);
                    selection_merge->reserveOperands(2u);
                    selection_merge->addIdOperand(merge->getId());
                    selection_merge->addImmediateOperand(
                        spv::SelectionControlMask::MaskNone);
                    _builder.getBuildPoint()->addInstruction(
                        to_std_unique_ptr(std::move(selection_merge)));
                    _builder.createConditionalBranch(
                        use_clustered, clustered_block, full_block);
                    _set_current_tail(clustered_block);
                    auto clustered_res = _builder.createOp(
                        group_op_native, compute_spv_type,
                        std::vector<spv::IdImmediate>{
                            {true, subgroup_scope},
                            {false, group_op_clustered_reduce},
                            {true, value},
                            {true, _builder.makeUintConstant(cluster_size)}});
                    _builder.createBranch(false, merge);
                    _set_current_tail(full_block);
                    auto full_res = _builder.createOp(
                        group_op_native, compute_spv_type,
                        std::vector<spv::IdImmediate>{
                            {true, subgroup_scope},
                            {false, group_op_reduce},
                            {true, value}});
                    _builder.createBranch(false, merge);
                    _set_current_tail(merge);
                    auto phi_uptr = luisa::make_unique<spv::Instruction>(
                        _builder.getUniqueId(), compute_spv_type,
                        spv::Op::OpPhi);
                    auto *phi_inst = phi_uptr.get();
                    phi_inst->reserveOperands(4u);
                    phi_inst->addIdOperand(clustered_res);
                    phi_inst->addIdOperand(clustered_block->getId());
                    phi_inst->addIdOperand(full_res);
                    phi_inst->addIdOperand(full_block->getId());
                    result = phi_inst->getResultId();
                    merge->addInstruction(
                        to_std_unique_ptr(std::move(phi_uptr)));
                }
            } else {
                // Portable fallback: fold every active lane in the aligned
                // cluster from the original value using a structured subgroup
                // lockstep loop, so sparse active subsets reduce accurately
                // instead of relying on a disconnected XOR butterfly.
                enable_subgroup_shuffle();
                enable_subgroup_ballot();
                auto bool_type = _builder.makeBoolType();
                auto uint_type = _builder.makeUintType(32u);
                auto ballot_type = _builder.makeVectorType(uint_type, 4u);
                auto lid = _load_builtin(
                    spv::BuiltIn::SubgroupLocalInvocationId, uint_type);
                auto true_value = _builder.makeBoolConstant(true);
                auto active_mask = _builder.createOp(
                    spv::Op::OpGroupNonUniformBallot, ballot_type,
                    {subgroup_scope, true_value});
                auto cluster_base = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, lid,
                    _builder.makeUintConstant(~(cluster_size - 1u)));
                auto *preheader = _builder.getBuildPoint();
                LUISA_ASSERT(
                    preheader != nullptr && !preheader->isTerminated(),
                    "SPIR-V warp_clustered fallback requires an unterminated preheader.");
                auto *header = _create_physical_block();
                auto *body = _create_physical_block();
                auto *continue_block = _create_physical_block();
                auto *merge = _create_physical_block();
                _builder.createBranch(false, header);

                _set_current_tail(header);
                auto index_phi_uptr = luisa::make_unique<spv::Instruction>(
                    _builder.getUniqueId(), uint_type, spv::Op::OpPhi);
                auto *index_phi_inst = index_phi_uptr.get();
                auto index = index_phi_inst->getResultId();
                index_phi_inst->reserveOperands(4u);
                index_phi_inst->addIdOperand(_builder.makeUintConstant(0u));
                index_phi_inst->addIdOperand(preheader->getId());
                header->addInstruction(
                    to_std_unique_ptr(std::move(index_phi_uptr)));
                auto acc_phi_uptr = luisa::make_unique<spv::Instruction>(
                    _builder.getUniqueId(), compute_spv_type,
                    spv::Op::OpPhi);
                auto *acc_phi_inst = acc_phi_uptr.get();
                auto acc_phi = acc_phi_inst->getResultId();
                acc_phi_inst->reserveOperands(4u);
                acc_phi_inst->addIdOperand(value);
                acc_phi_inst->addIdOperand(preheader->getId());
                header->addInstruction(
                    to_std_unique_ptr(std::move(acc_phi_uptr)));
                auto in_range = _builder.createBinOp(
                    spv::Op::OpULessThan, bool_type, index,
                    _builder.makeUintConstant(cluster_size));
                _builder.createLoopMerge(
                    merge, continue_block,
                    spv::LoopControlMask::MaskNone, {});
                _builder.createConditionalBranch(in_range, body, merge);

                _set_current_tail(body);
                auto source_lane = _builder.createBinOp(
                    spv::Op::OpIAdd, uint_type, cluster_base, index);
                auto is_self = _builder.createBinOp(
                    spv::Op::OpIEqual, bool_type, source_lane, lid);
                auto active = _builder.createOp(
                    spv::Op::OpGroupNonUniformBallotBitExtract, bool_type,
                    std::vector<spv::Id>{
                        subgroup_scope, active_mask, source_lane});
                auto not_self = _builder.createUnaryOp(
                    spv::Op::OpLogicalNot, bool_type, is_self);
                auto use = _builder.createBinOp(
                    spv::Op::OpLogicalAnd, bool_type, active, not_self);
                auto read_lane = _builder.createTriOp(
                    spv::Op::OpSelect, uint_type, use, source_lane, lid);
                auto other = _builder.createOp(
                    spv::Op::OpGroupNonUniformShuffle, compute_spv_type,
                    std::vector<spv::Id>{
                        subgroup_scope, value, read_lane});
                auto combined = combine(acc_phi, other);
                auto next_acc = _builder.createTriOp(
                    spv::Op::OpSelect, compute_spv_type, use, combined,
                    acc_phi);
                _builder.createBranch(false, continue_block);

                _set_current_tail(continue_block);
                auto next_index = _builder.createBinOp(
                    spv::Op::OpIAdd, uint_type, index,
                    _builder.makeUintConstant(1u));
                _builder.createBranch(false, header);
                index_phi_inst->addIdOperand(next_index);
                index_phi_inst->addIdOperand(continue_block->getId());
                acc_phi_inst->addIdOperand(next_acc);
                acc_phi_inst->addIdOperand(continue_block->getId());
                _set_current_tail(merge);
                result = acc_phi;
            }
            id = narrow_bf16(result, value_type);
            break;
        }
        case xir::ThreadGroupOp::QUAD_READ_LANE_AT: {
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = _emit_value(inst->operand(0));
            auto lane_in_quad = _emit_value(inst->operand(1));
            if (_target_features.subgroup_quad) {
                enable_subgroup_quad();
                auto uint_type = _builder.makeUintType(32u);
                auto masked_lane = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, lane_in_quad,
                    _builder.makeUintConstant(3u));
                id = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            spv::Op::OpGroupNonUniformQuadBroadcast,
                            {masked_lane});
                    });
            } else {
                enable_subgroup_shuffle();
                auto uint_type = _builder.makeUintType(32u);
                auto lid = _load_builtin(
                    spv::BuiltIn::SubgroupLocalInvocationId, uint_type);
                auto quad_base = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, lid,
                    _builder.makeUintConstant(0xFFFFFFFCu));
                auto quad_offset = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, lane_in_quad,
                    _builder.makeUintConstant(3u));
                auto src = _builder.createBinOp(
                    spv::Op::OpBitwiseOr, uint_type, quad_base, quad_offset);
                id = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            spv::Op::OpGroupNonUniformShuffle, {src});
                    });
            }
            break;
        }
        case xir::ThreadGroupOp::QUAD_SWAP_X:
        case xir::ThreadGroupOp::QUAD_SWAP_Y:
        case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL: {
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = _emit_value(inst->operand(0));
            auto direction = inst->op() == xir::ThreadGroupOp::QUAD_SWAP_X ?
                                 0u :
                                 (inst->op() == xir::ThreadGroupOp::QUAD_SWAP_Y ?
                                      1u :
                                      2u);
            if (_target_features.subgroup_quad) {
                enable_subgroup_quad();
                auto direction_id = _builder.makeUintConstant(direction);
                id = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            spv::Op::OpGroupNonUniformQuadSwap,
                            {direction_id});
                    });
            } else {
                enable_subgroup_shuffle();
                auto xor_mask = _builder.makeUintConstant(direction + 1u);
                id = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            spv::Op::OpGroupNonUniformShuffleXor,
                            {xor_mask});
                    });
            }
            break;
        }
        case xir::ThreadGroupOp::QUAD_ALL:
        case xir::ThreadGroupOp::QUAD_ANY: {
            auto pred = _emit_value(inst->operand(0));
            auto bool_type = _builder.makeBoolType();
            if (_target_features.subgroup_quad_control) {
                enable_subgroup_quad_control();
                id = _builder.createOp(
                    inst->op() == xir::ThreadGroupOp::QUAD_ALL ?
                        spv::Op::OpGroupNonUniformQuadAllKHR :
                        spv::Op::OpGroupNonUniformQuadAnyKHR,
                    _convert_type(inst->type(), Usage::READ),
                    std::vector<spv::Id>{pred});
            } else {
                enable_subgroup_ballot();
                auto uint_type = _builder.makeUintType(32u);
                auto ballot_type = _builder.makeVectorType(uint_type, 4u);
                auto true_value = _builder.makeBoolConstant(true);
                auto active = _builder.createOp(
                    spv::Op::OpGroupNonUniformBallot, ballot_type,
                    {subgroup_scope, true_value});
                auto votes = _builder.createOp(
                    spv::Op::OpGroupNonUniformBallot, ballot_type,
                    {subgroup_scope, pred});
                auto lid = _load_builtin(
                    spv::BuiltIn::SubgroupLocalInvocationId, uint_type);
                auto word_index = _builder.createBinOp(
                    spv::Op::OpShiftRightLogical, uint_type, lid,
                    _builder.makeUintConstant(5u));
                auto bit_offset = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, lid,
                    _builder.makeUintConstant(0x1Cu));
                auto extract_quad_nibble = [&](spv::Id ballot) noexcept {
                    auto word = _builder.createOp(
                        spv::Op::OpVectorExtractDynamic, uint_type,
                        std::vector<spv::Id>{ballot, word_index});
                    auto shifted = _builder.createBinOp(
                        spv::Op::OpShiftRightLogical, uint_type, word,
                        bit_offset);
                    return _builder.createBinOp(
                        spv::Op::OpBitwiseAnd, uint_type, shifted,
                        _builder.makeUintConstant(0xFu));
                };
                auto active_nibble = extract_quad_nibble(active);
                auto vote_nibble = extract_quad_nibble(votes);
                auto active_votes = _builder.createBinOp(
                    spv::Op::OpBitwiseAnd, uint_type, vote_nibble,
                    active_nibble);
                if (inst->op() == xir::ThreadGroupOp::QUAD_ALL) {
                    id = _builder.createBinOp(
                        spv::Op::OpIEqual, bool_type, active_votes,
                        active_nibble);
                } else {
                    id = _builder.createBinOp(
                        spv::Op::OpINotEqual, bool_type, active_votes,
                        _builder.makeUintConstant(0u));
                }
            }
            break;
        }
        case xir::ThreadGroupOp::WARP_ROTATE: {
            enable_subgroup_basic();
            require_value_type();
            auto value_type = inst->operand(0)->type();
            auto val = _emit_value(inst->operand(0));
            auto delta = _emit_value(inst->operand(1));
            uint32_t cluster_size = 0u;
            auto has_cluster = false;
            if (inst->operand_count() == 3u) {
                uint64_t raw = 0u;
                auto decoded =
                    xir::try_decode_constant_nonnegative_integer(
                        inst->operand(2), raw);
                LUISA_ASSERT(decoded && raw <= 128u,
                             "SPIR-V warp_rotate requires a literal uint32 cluster size.");
                cluster_size = static_cast<uint32_t>(raw);
                has_cluster = cluster_size != 0u;
            }
            auto use_native =
                _target_features.subgroup_rotate &&
                (!has_cluster ||
                 cluster_size >= 128u ||
                 _target_features.subgroup_rotate_clustered);
            spv::Id src = spv::NoResult;
            if (use_native) {
                enable_subgroup_rotate(has_cluster && cluster_size < 128u);
            } else {
                enable_subgroup_shuffle();
                auto bool_type = _builder.makeBoolType();
                auto uint_type = _builder.makeUintType(32u);
                auto lid = _load_builtin(
                    spv::BuiltIn::SubgroupLocalInvocationId, uint_type);
                auto size = _load_builtin(
                    spv::BuiltIn::SubgroupSize, uint_type);
                if (has_cluster) {
                    auto cluster_const = _builder.makeUintConstant(cluster_size);
                    auto fits = _builder.createBinOp(
                        spv::Op::OpULessThan, bool_type, cluster_const, size);
                    auto effective_cluster = _builder.createTriOp(
                        spv::Op::OpSelect, uint_type, fits, cluster_const, size);
                    auto cluster_mask = _builder.createBinOp(
                        spv::Op::OpISub, uint_type, effective_cluster,
                        _builder.makeUintConstant(1u));
                    auto inverse_mask = _builder.createUnaryOp(
                        spv::Op::OpNot, uint_type, cluster_mask);
                    auto base = _builder.createBinOp(
                        spv::Op::OpBitwiseAnd, uint_type, lid, inverse_mask);
                    auto local = _builder.createBinOp(
                        spv::Op::OpBitwiseAnd, uint_type, lid, cluster_mask);
                    auto rotated_lane = _builder.createBinOp(
                        spv::Op::OpBitwiseAnd, uint_type,
                        _builder.createBinOp(spv::Op::OpIAdd, uint_type,
                                             local, delta),
                        cluster_mask);
                    src = _builder.createBinOp(
                        spv::Op::OpBitwiseOr, uint_type, base, rotated_lane);
                } else {
                    auto sum = _builder.createBinOp(
                        spv::Op::OpIAdd, uint_type, lid, delta);
                    src = _builder.createBinOp(
                        spv::Op::OpUMod, uint_type, sum, size);
                }
            }
            auto cluster_id = (has_cluster && cluster_size < 128u) ?
                                  _builder.makeUintConstant(cluster_size) :
                                  spv::NoResult;
            if (use_native && has_cluster && cluster_size < 128u) {
                auto bool_type = _builder.makeBoolType();
                auto uint_type = _builder.makeUintType(32u);
                auto size = _load_builtin(
                    spv::BuiltIn::SubgroupSize, uint_type);
                auto use_clustered = _builder.createBinOp(
                    spv::Op::OpULessThan, bool_type, cluster_id, size);
                auto *clustered_block = _create_physical_block();
                auto *full_block = _create_physical_block();
                auto *merge = _create_physical_block();
                auto selection_merge = luisa::make_unique<spv::Instruction>(
                    spv::Op::OpSelectionMerge);
                selection_merge->reserveOperands(2u);
                selection_merge->addIdOperand(merge->getId());
                selection_merge->addImmediateOperand(
                    spv::SelectionControlMask::MaskNone);
                _builder.getBuildPoint()->addInstruction(
                    to_std_unique_ptr(std::move(selection_merge)));
                _builder.createConditionalBranch(
                    use_clustered, clustered_block, full_block);
                _set_current_tail(clustered_block);
                auto clustered_res = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            spv::Op::OpGroupNonUniformRotateKHR,
                            {delta, cluster_id});
                    });
                _builder.createBranch(false, merge);
                _set_current_tail(full_block);
                auto full_res = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            spv::Op::OpGroupNonUniformRotateKHR, {delta});
                    });
                _builder.createBranch(false, merge);
                _set_current_tail(merge);
                auto out_spv_type = _convert_type(value_type, Usage::READ);
                auto phi_uptr = luisa::make_unique<spv::Instruction>(
                    _builder.getUniqueId(), out_spv_type, spv::Op::OpPhi);
                auto *phi_inst = phi_uptr.get();
                phi_inst->reserveOperands(4u);
                phi_inst->addIdOperand(clustered_res);
                phi_inst->addIdOperand(clustered_block->getId());
                phi_inst->addIdOperand(full_res);
                phi_inst->addIdOperand(full_block->getId());
                id = phi_inst->getResultId();
                merge->addInstruction(
                    to_std_unique_ptr(std::move(phi_uptr)));
            } else {
                id = emit_shaped_value(
                    emit_shaped_value, value_type, val,
                    [&](spv::Id leaf, const Type *leaf_type) noexcept {
                        if (use_native) {
                            return emit_bitshuffle_leaf(
                                leaf, leaf_type,
                                spv::Op::OpGroupNonUniformRotateKHR, {delta});
                        }
                        return emit_bitshuffle_leaf(
                            leaf, leaf_type,
                            spv::Op::OpGroupNonUniformShuffle, {src});
                    });
            }
            break;
        }
        case xir::ThreadGroupOp::SHADER_EXECUTION_REORDER:
            // This operation is an optimization-only scheduling hint. Ignoring
            // it preserves all defined shader results, consistent with the
            // fallback, plain-CUDA, HLSL, and Metal no-op implementations.
            break;
        default:
            LUISA_NOT_IMPLEMENTED("SPIR-V thread group op {}.", xir::to_string(inst->op()));
    }
    if (id != spv::NoResult && inst->type() != nullptr) {
        _value_map.emplace(inst, id);
    }
}

void SpirvCodegenEntry::_emit_print_inst(const xir::PrintInst *inst) noexcept {
    LUISA_ASSERT(inst != nullptr, "SPIR-V print emission received a null instruction.");
    auto info_iter = _print_info.find(inst);
    LUISA_ASSERT(info_iter != _print_info.end() &&
                     info_iter->second.type != nullptr &&
                     _print_counter_id != spv::NoResult &&
                     _print_buffer_id != spv::NoResult,
                 "SPIR-V print site has no frozen format or printer descriptors.");
    auto pack_type = info_iter->second.type;
    auto alignment = std::max<size_t>(4u, pack_type->alignment());
    auto record_bytes = (alignment + pack_type->size() + 15ull) & ~15ull;
    constexpr auto printer_capacity = size_t{1024u * 1024u};
    LUISA_ASSERT(record_bytes != 0u && record_bytes <= printer_capacity,
                 "SPIR-V print record size {} exceeds the {} byte payload.",
                 record_bytes, printer_capacity);

    std::vector<spv::Id> operand_values;
    operand_values.reserve(inst->operand_count());
    for (auto operand_use : inst->operand_uses()) {
        operand_values.emplace_back(_emit_value(operand_use->value()));
    }

    auto uint_type = _builder.makeUintType(32u);
    auto zero = _builder.makeUintConstant(0u);
    auto counter_ptr = _create_access_chain(
        spv::StorageClass::StorageBuffer, _print_counter_id, {zero, zero});
    auto scope = _builder.makeUintConstant(
        static_cast<uint32_t>(spv::Scope::Device));
    auto relaxed = _builder.makeUintConstant(
        static_cast<uint32_t>(spv::MemorySemanticsMask::MaskNone));
    auto offset = _builder.createOp(
        spv::Op::OpAtomicIAdd, uint_type,
        {counter_ptr, scope, relaxed,
         _builder.makeUintConstant(static_cast<uint32_t>(record_bytes))});

    // A reservation beyond capacity is deliberately not written. The counter
    // still advances, exactly like the existing DX/Vulkan host ABI.
    auto in_bounds = _builder.createBinOp(
        spv::Op::OpULessThanEqual, _builder.makeBoolType(), offset,
        _builder.makeUintConstant(
            static_cast<uint32_t>(printer_capacity - record_bytes)));
    auto *write_block = _create_physical_block();
    auto *merge_block = _create_physical_block();
    auto selection_merge = luisa::make_unique<spv::Instruction>(
        spv::Op::OpSelectionMerge);
    selection_merge->reserveOperands(2u);
    selection_merge->addIdOperand(merge_block->getId());
    selection_merge->addImmediateOperand(
        spv::SelectionControlMask::MaskNone);
    _builder.getBuildPoint()->addInstruction(
        to_std_unique_ptr(std::move(selection_merge)));
    _builder.createConditionalBranch(in_bounds, write_block, merge_block);
    _set_current_tail(write_block);

    // Clear the complete aligned record so padding is deterministic, then
    // overwrite word zero with the operand-only format-table index.
    //
    // The scanner only ever advances the counter by 16-byte-aligned record
    // sizes, so `offset` is always a multiple of four and a logical shift is
    // exactly the integer division by four (and strictly cheaper).
    auto word_offset = _builder.createBinOp(
        spv::Op::OpShiftRightLogical, uint_type, offset,
        _builder.makeUintConstant(2u));
    auto word_pointer = [&](spv::Id index) noexcept {
        return _create_access_chain(
            spv::StorageClass::StorageBuffer, _print_buffer_id, {zero, index});
    };
    // Word zero holds the format index, so it is written exactly once instead
    // of being zeroed and immediately overwritten.
    _builder.createStore(
        _builder.makeUintConstant(static_cast<uint32_t>(info_iter->second.index)),
        word_pointer(word_offset));
    auto record_words = static_cast<uint32_t>(record_bytes / 4u);
    // Small records stay unrolled: no loop or branch overhead on the common
    // scalar/vector device_log site. Larger records are cleared by one compact
    // structured loop. Unrolled clearing used to emit up to 262,144 inline
    // OpIAdd + OpAccessChain + OpStore triples per print site, which bloats the
    // module, the optimizer input, and the driver compile time while producing
    // no faster code for a record larger than a cache line.
    constexpr auto unrolled_clear_limit_words = uint32_t{16u};
    if (record_words > 1u) {
        if (record_words <= unrolled_clear_limit_words) {
            for (auto word = uint32_t{1u}; word < record_words; ++word) {
                auto index = _builder.createBinOp(
                    spv::Op::OpIAdd, uint_type, word_offset,
                    _builder.makeUintConstant(word));
                _builder.createStore(zero, word_pointer(index));
            }
        } else {
            auto *preheader = _builder.getBuildPoint();
            LUISA_ASSERT(preheader != nullptr && !preheader->isTerminated(),
                         "SPIR-V print clear loop requires an unterminated preheader.");
            auto *clear_header = _create_physical_block();
            auto *clear_body = _create_physical_block();
            auto *clear_continue = _create_physical_block();
            auto *clear_merge = _create_physical_block();

            _builder.createBranch(false, clear_header);

            _set_current_tail(clear_header);
            auto word_phi_inst_uptr = luisa::make_unique<spv::Instruction>(
                _builder.getUniqueId(), uint_type, spv::Op::OpPhi);
            auto *word_phi_inst = word_phi_inst_uptr.get();
            auto word_phi = word_phi_inst->getResultId();
            word_phi_inst->reserveOperands(4u);
            word_phi_inst->addIdOperand(_builder.makeUintConstant(1u));
            word_phi_inst->addIdOperand(preheader->getId());
            clear_header->addInstruction(
                to_std_unique_ptr(std::move(word_phi_inst_uptr)));
            auto in_record = _builder.createBinOp(
                spv::Op::OpULessThan, _builder.makeBoolType(), word_phi,
                _builder.makeUintConstant(record_words));
            _builder.createLoopMerge(
                clear_merge, clear_continue,
                spv::LoopControlMask::MaskNone, {});
            _builder.createConditionalBranch(
                in_record, clear_body, clear_merge);

            _set_current_tail(clear_body);
            auto clear_index = _builder.createBinOp(
                spv::Op::OpIAdd, uint_type, word_offset, word_phi);
            _builder.createStore(zero, word_pointer(clear_index));
            _builder.createBranch(false, clear_continue);

            _set_current_tail(clear_continue);
            auto next_word = _builder.createBinOp(
                spv::Op::OpIAdd, uint_type, word_phi,
                _builder.makeUintConstant(1u));
            _builder.createBranch(false, clear_header);
            word_phi_inst->addIdOperand(next_word);
            word_phi_inst->addIdOperand(clear_continue->getId());

            _set_current_tail(clear_merge);
        }
    }

    if (!operand_values.empty()) {
        auto payload = _builder.createCompositeConstruct(
            _convert_type(pack_type, Usage::READ), operand_values);
        auto payload_offset = _builder.createBinOp(
            spv::Op::OpIAdd, uint_type, offset,
            _builder.makeUintConstant(static_cast<uint32_t>(alignment)));
        _emit_buffer_write_impl(
            _print_buffer_id, payload_offset, payload, pack_type,
            std::gcd(size_t{16u}, alignment));
    }
    if (!_builder.getBuildPoint()->isTerminated()) {
        _builder.createBranch(false, merge_block);
    }
    _set_current_tail(merge_block);
}

void SpirvCodegenEntry::_emit_instruction(const xir::Instruction *inst) noexcept {
    auto set_result = [&](spv::Id id) noexcept {
        if (inst->type() != nullptr) {
            _value_map.emplace(inst, id);
        }
    };
    switch (inst->derived_instruction_tag()) {
        case xir::DerivedInstructionTag::ALLOCA: {
            static_cast<void>(_emit_alloca(static_cast<const xir::AllocaInst *>(inst)));
            break;
        }
        case xir::DerivedInstructionTag::LOAD: {
            auto load = static_cast<const xir::LoadInst *>(inst);
            auto ptr = _emit_value(load->variable());
            auto ptr_type = _builder.getTypeId(ptr);
            auto pointee_type = _builder.getContainedTypeId(ptr_type);
            if (_builder.getTypeClass(pointee_type) == spv::Op::OpTypeRayQueryKHR) {
                set_result(ptr);
            } else {
                auto id = _builder.createLoad(ptr, spv::NoPrecision);
                set_result(id);
            }
            break;
        }
        case xir::DerivedInstructionTag::STORE: {
            auto store = static_cast<const xir::StoreInst *>(inst);
            auto ptr = _emit_value(store->variable());
            auto val = _emit_value(store->value());
            auto ptr_type = _builder.getTypeId(ptr);
            auto pointee_type = _builder.getContainedTypeId(ptr_type);
            auto val_type = _builder.getTypeId(val);
            if (_builder.getTypeClass(pointee_type) == spv::Op::OpTypeRayQueryKHR) {
                // OpCopyMemory on OpTypeRayQueryKHR is forbidden since SPIR-V Rev 15.
                // Lifetime preflight guarantees this is the alloca's single,
                // dominating initializer. Remap it to the initialized opaque
                // object; actual query copies/reassignments are rejected.
                static_cast<void>(_ray_query_state(val));
                _value_map[store->variable()] = val;
            } else {
                LUISA_ASSERT(
                    pointee_type == val_type,
                    "SPIR-V store type mismatch escaped XIR dialect validation.");
                _builder.createStore(val, ptr);
            }
            break;
        }
        case xir::DerivedInstructionTag::GEP: {
            auto gep = static_cast<const xir::GEPInst *>(inst);
            auto base = _emit_value(gep->base());
            luisa::vector<const xir::Value *> index_values;
            index_values.reserve(gep->index_count());
            for (auto index_use : gep->index_uses()) {
                index_values.emplace_back(index_use->value());
            }
            auto index_plan = plan_spirv_aggregate_indices(
                gep->base()->type(), luisa::span{index_values});
            if (!index_plan) {
                LUISA_ERROR_WITH_LOCATION(
                    "Invalid SPIR-V GEP aggregate indices: {}",
                    index_plan.diagnostic);
            }
            LUISA_ASSERT(index_plan.indexed_type == gep->type(),
                         "SPIR-V GEP index plan reaches {}, but the instruction result is {}.",
                         index_plan.indexed_type->description(),
                         gep->type()->description());
            auto indices = _emit_aggregate_access_indices(index_plan);
            auto storage = _builder.getStorageClass(base);
            auto id = _create_access_chain(storage, base, indices);
            set_result(id);
            break;
        }
case xir::DerivedInstructionTag::ARITHMETIC: {
              auto *arithmetic =
                  static_cast<const xir::ArithmeticInst *>(inst);
              if (_enable_fast_math &&
                  is_deferred_fast_math_fma_multiply(arithmetic)) {
                  break;
              }
              // A decode node consumed by a folded `OpBitFieldSExtract` or by a
              // redundant-mask shift has no reader left; emit nothing rather
              // than materializing instructions the fold already replaced.
              if (is_bitfield_peephole_candidate(inst) &&
                  is_folded_bitfield_peephole_node(inst, &_value_map)) {
                  break;
              }
              if (is_folded_shift_extract_node(inst, &_value_map)) {
                  break;
              }
              _emit_arithmetic_inst(arithmetic);
              break;
          }
        case xir::DerivedInstructionTag::CALL: {
            auto call = static_cast<const xir::CallInst *>(inst);
            auto callee = static_cast<const xir::Function *>(call->callee());
            auto callee_func = _function_map.at(callee);
            std::vector<spv::Id> args;
            luisa::vector<const xir::Argument *> callable_arg_list;
            for (auto arg : callee->arguments()) {
                callable_arg_list.emplace_back(arg);
            }
            LUISA_ASSERT(call->argument_count() == callable_arg_list.size(),
                         "SPIR-V call argument count {} does not match callee argument count {}.",
                         call->argument_count(), callable_arg_list.size());
            const luisa::vector<bool> *used_mask = nullptr;
            if (auto it = _callable_arg_used.find(callee);
                it != _callable_arg_used.end()) {
                used_mask = &it->second;
                LUISA_ASSERT(used_mask->size() == callable_arg_list.size(),
                             "SPIR-V callable used-argument mask has {} entries for {} arguments.",
                             used_mask->size(), callable_arg_list.size());
            }
            auto expected_parameter_count = callable_arg_list.size();
            for (auto i = 0u; i < callable_arg_list.size(); ++i) {
                auto callable_arg = callable_arg_list[i];
                if (used_mask != nullptr && !(*used_mask)[i] &&
                    callable_arg->is_resource()) {
                    --expected_parameter_count;
                } else if (callable_arg->is_reference() &&
                           _is_ray_query_type(callable_arg->type())) {
                    expected_parameter_count += 4u;
                }
            }
            auto callee_requires_dispatch_metadata =
                _functions_requiring_dispatch_metadata.contains(callee);
            if (callee_requires_dispatch_metadata) {
                expected_parameter_count++;
            }
            size_t idx = 0u;
            for (auto arg_use : call->argument_uses()) {
                auto callable_arg = callable_arg_list[idx];
                auto skip_unused_resource =
                    used_mask != nullptr && !(*used_mask)[idx] &&
                    callable_arg->is_resource();
                if (!skip_unused_resource) {
                    auto arg_val = [&] {
                        if (callable_arg->is_resource() &&
                            callable_arg->type()->is_texture()) {
                            auto usage = _function_argument_usage_of(
                                callee, callable_arg);
                            if ((luisa::to_underlying(usage) &
                                 luisa::to_underlying(Usage::WRITE)) != 0u) {
                                return _resolve_writable_resource(
                                    arg_use->value());
                            }
                        }
                        return _emit_value(arg_use->value());
                    }();
                    if (callable_arg->is_reference()) {
                        auto opcode = _builder.getOpCode(arg_val);
                        LUISA_ASSERT(
                            opcode == spv::Op::OpVariable ||
                                opcode == spv::Op::OpFunctionParameter,
                            "SPIR-V reference actual {} for callable '{}' was not legalized to "
                            "OpVariable or OpFunctionParameter (got {}).",
                            idx, callee->name().value_or("<unnamed>"),
                            static_cast<uint32_t>(opcode));
                    }
                    args.emplace_back(arg_val);
                    if (callable_arg->is_reference() &&
                        _is_ray_query_type(callable_arg->type())) {
                        auto &state = _ray_query_state(arg_val);
                        args.emplace_back(state.initial_ray);
                        args.emplace_back(state.proceed_state);
                        args.emplace_back(state.cached_t_max);
                        args.emplace_back(state.cached_t_max_valid);
                    }
                }
                ++idx;
            }
            if (callee_requires_dispatch_metadata) {
                LUISA_ASSERT(
                    _dispatch_metadata.packed != spv::NoResult,
                    "SPIR-V caller '{}' has no dispatch metadata to pass to "
                    "callable '{}'.",
                    inst->parent_function()->name().value_or("<unnamed>"),
                    callee->name().value_or("<unnamed>"));
                args.emplace_back(_dispatch_metadata.packed);
            }
            LUISA_ASSERT(idx == callable_arg_list.size() &&
                             args.size() == expected_parameter_count,
                         "SPIR-V callable argument planning produced an inconsistent parameter count.");
            auto id = _builder.createFunctionCall(callee_func, args);
            set_result(id);
            break;
        }
case xir::DerivedInstructionTag::CAST: {
              auto cast = static_cast<const xir::CastInst *>(inst);
              // The uint32-to-int32 reinterpreting cast of a folded signed
              // bitfield decode is consumed by the OpBitFieldSExtract itself.
            if (is_bitfield_peephole_candidate(inst) &&
                is_folded_bitfield_peephole_node(inst, &_value_map)) {
                break;
            }
            auto val = _emit_value(cast->value());
            auto from = cast->value()->type();
            auto to = cast->type();
            auto spv_to = _convert_type(to, Usage::READ);
            spv::Id id = spv::NoResult;
            if (cast->op() == xir::CastOp::BITWISE_CAST) {
                auto from_is_bool = from->is_bool() || from->is_bool_vector();
                auto to_is_bool = to->is_bool() || to->is_bool_vector();
                if (from_is_bool || to_is_bool) {
                    LUISA_NOT_IMPLEMENTED(
                        "SPIR-V bitwise cast involving boolean type: {} -> {}.",
                        from->description(), to->description());
                }
                auto logical_size = [](const Type *type) noexcept {
                    return type->is_vector() ?
                               type->element()->size() * type->dimension() :
                               type->size();
                };
                LUISA_ASSERT(logical_size(from) == logical_size(to),
                             "SPIR-V bitwise cast width mismatch: {} -> {}.",
                             from->description(), to->description());
                id = _builder.createUnaryOp(spv::Op::OpBitcast, spv_to, val);
            } else {
                auto make_scalar_zero_one = [&](const Type *type) noexcept {
                    spv::Id zero = spv::NoResult;
                    spv::Id one = spv::NoResult;
                    if (type->is_int() || type->is_uint()) {
                        auto bit_width = static_cast<int32_t>(type->size() * 8);
                        auto int_type = _builder.makeIntegerType(
                            bit_width, type->is_int());
                        if (bit_width == 64) {
                            zero = _builder.makeInt64Constant(
                                int_type, 0u, false);
                            one = _builder.makeInt64Constant(
                                int_type, 1u, false);
                        } else {
                            zero = _builder.makeIntConstant(
                                int_type, 0u, false);
                            one = _builder.makeIntConstant(
                                int_type, 1u, false);
                        }
                    } else if (type->is_float()) {
                        auto bit_width = static_cast<int32_t>(type->size() * 8);
                        if (bit_width == 8) {
                            if (type->is_float8_e5m2()) {
                                zero = _builder.makeFloatE5M2Constant(0.0f);
                                one = _builder.makeFloatE5M2Constant(1.0f);
                            } else if (type->is_float8_e4m3()) {
                                zero = _builder.makeFloatE4M3Constant(0.0f);
                                one = _builder.makeFloatE4M3Constant(1.0f);
                            }
                        } else if (bit_width == 16) {
                              if (type->is_bfloat16()) {
                                  if (_target_features.shader_bfloat16) {
                                      zero = _builder.makeBFloat16Constant(0.0f);
                                      one = _builder.makeBFloat16Constant(1.0f);
                                  } else {
                                      // Software BF16: 0.0 = 0x0000, 1.0 = 0x3f80.
                                      zero = _builder.makeUint16Constant(0x0000u);
                                      one = _builder.makeUint16Constant(0x3f80u);
                                  }
                              } else {
                                zero = _builder.makeFloat16Constant(0.0f);
                                one = _builder.makeFloat16Constant(1.0f);
                            }
                        } else if (bit_width == 32) {
                            zero = _builder.makeFloatConstant(0.0f);
                            one = _builder.makeFloatConstant(1.0f);
                        } else if (bit_width == 64) {
                            zero = _builder.makeDoubleConstant(0.0);
                            one = _builder.makeDoubleConstant(1.0);
                        }
                    }
                    if (zero == spv::NoResult || one == spv::NoResult) {
                        LUISA_NOT_IMPLEMENTED("SPIR-V scalar cast constant for {}.", type->description());
                    }
                    return std::pair{zero, one};
                };
                  auto static_cast_scalar = [&](spv::Id scalar, const Type *source,
                                                const Type *target) noexcept {
                      auto spv_target = _convert_type(target, Usage::READ);
                      if (source == target) { return scalar; }
                      if (!_target_features.shader_bfloat16 &&
                          (source->is_bfloat16() || target->is_bfloat16())) {
                          if (source->is_bfloat16() && target->is_bfloat16()) {
                              return scalar;
                          }
                          auto f32_type = _builder.makeFloatType(32);
                          auto to_f32 = [&](spv::Id value, const Type *src) noexcept -> spv::Id {
                              if (src->is_bfloat16()) {
                                  return _bfloat16_to_float32_sw(value);
                              }
                              if (src->is_bool()) {
                                  return _builder.createTriOp(
                                      spv::Op::OpSelect, f32_type, value,
                                      _builder.makeFloatConstant(1.0f),
                                      _builder.makeFloatConstant(0.0f));
                              }
                              if (src->is_float()) {
                                  return src->is_float32() ? value :
                                         _builder.createUnaryOp(spv::Op::OpFConvert, f32_type, value);
                              }
                              if (src->is_int()) {
                                  return _builder.createUnaryOp(spv::Op::OpConvertSToF, f32_type, value);
                              }
                              if (src->is_uint()) {
                                  return _builder.createUnaryOp(spv::Op::OpConvertUToF, f32_type, value);
                              }
                              LUISA_NOT_IMPLEMENTED("SPIR-V software BF16 source cast from {}.",
                                                    src->description());
                          };
                          auto f32_value = to_f32(scalar, source);
                          if (target->is_bfloat16()) {
                              return _float32_to_bfloat16_sw(f32_value, spv_target);
                          }
                          if (target->is_bool()) {
                              return _builder.createBinOp(
                                  spv::Op::OpFUnordNotEqual, spv_target, f32_value,
                                  _builder.makeFloatConstant(0.0f));
                          }
                          if (target->is_float()) {
                              return target->is_float32() ? f32_value :
                                     _builder.createUnaryOp(spv::Op::OpFConvert, spv_target, f32_value);
                          }
                          if (target->is_int()) {
                              return _builder.createUnaryOp(spv::Op::OpConvertFToS, spv_target, f32_value);
                          }
                          if (target->is_uint()) {
                              return _builder.createUnaryOp(spv::Op::OpConvertFToU, spv_target, f32_value);
                          }
                          LUISA_NOT_IMPLEMENTED("SPIR-V software BF16 target cast to {}.",
                                                target->description());
                      }
                      if (source->is_bool()) {
                        auto [zero, one] = make_scalar_zero_one(target);
                        return _builder.createTriOp(spv::Op::OpSelect, spv_target,
                                                    scalar, one, zero);
                    }
                    if (target->is_bool()) {
                        // SPV_EXT_float8 permits FP8 values in conversions and
                        // OpSelect, but not in floating-point comparisons.
                        // Preserve C-style truthiness by widening before the
                        // unordered comparison (so NaN remains true).
                        if (source->is_float8() || source->is_bfloat16()) {
                            source = Type::of<float>();
                            scalar = _builder.createUnaryOp(
                                spv::Op::OpFConvert,
                                _convert_type(source, Usage::READ), scalar);
                        }
                        auto [zero, one] = make_scalar_zero_one(source);
                        static_cast<void>(one);
                        return _builder.createBinOp(
                            source->is_float() ? spv::Op::OpFUnordNotEqual :
                                                 spv::Op::OpINotEqual,
                            spv_target, scalar, zero);
                    }
                    if (source->is_float() && target->is_int()) {
                        return _builder.createUnaryOp(spv::Op::OpConvertFToS, spv_target, scalar);
                    }
                    if (source->is_float() && target->is_uint()) {
                        return _builder.createUnaryOp(spv::Op::OpConvertFToU, spv_target, scalar);
                    }
                    if (source->is_int() && target->is_float()) {
                        return _builder.createUnaryOp(spv::Op::OpConvertSToF, spv_target, scalar);
                    }
                    if (source->is_uint() && target->is_float()) {
                        return _builder.createUnaryOp(spv::Op::OpConvertUToF, spv_target, scalar);
                    }
                    if (source->is_float() && target->is_float()) {
                        return _builder.createUnaryOp(spv::Op::OpFConvert, spv_target, scalar);
                    }
                    if ((source->is_int() || source->is_uint()) &&
                        (target->is_int() || target->is_uint())) {
                        if (source->size() == target->size()) {
                            return _builder.createUnaryOp(spv::Op::OpBitcast,
                                                          spv_target, scalar);
                        }
                        if (source->is_int() == target->is_int()) {
                            return _builder.createUnaryOp(
                                source->is_int() ? spv::Op::OpSConvert :
                                                   spv::Op::OpUConvert,
                                spv_target, scalar);
                        }
                        auto temporary_type = _builder.makeIntegerType(
                            static_cast<int32_t>(target->size() * 8),
                            source->is_int());
                        auto converted = _builder.createUnaryOp(
                            source->is_int() ? spv::Op::OpSConvert :
                                               spv::Op::OpUConvert,
                            temporary_type, scalar);
                        return _builder.createUnaryOp(spv::Op::OpBitcast,
                                                      spv_target, converted);
                    }
                    LUISA_NOT_IMPLEMENTED("SPIR-V static cast from {} to {}.",
                                          source->description(), target->description());
                };
                if (from->is_scalar() && to->is_scalar()) {
                    id = static_cast_scalar(val, from, to);
                } else if (from->is_vector() && to->is_vector() &&
                           from->dimension() == to->dimension()) {
                    auto source_element = from->element();
                    auto target_element = to->element();
                    auto spv_source_element = _convert_type(source_element, Usage::READ);
                    std::vector<spv::Id> elements;
                    elements.reserve(from->dimension());
                    for (auto i = 0u; i < from->dimension(); i++) {
                        auto source_value = _builder.createCompositeExtract(
                            val, spv_source_element, i);
                        elements.emplace_back(static_cast_scalar(
                            source_value, source_element, target_element));
                    }
                    id = _builder.createCompositeConstruct(spv_to, elements);
                } else {
                    LUISA_NOT_IMPLEMENTED("SPIR-V static cast from {} to {}.",
                                          from->description(), to->description());
                }
            }
            set_result(id);
            break;
        }
        case xir::DerivedInstructionTag::IF: _emit_if_inst(static_cast<const xir::IfInst *>(inst)); break;
        case xir::DerivedInstructionTag::LOOP: _emit_loop_inst(static_cast<const xir::LoopInst *>(inst)); break;
        case xir::DerivedInstructionTag::SIMPLE_LOOP: _emit_simple_loop_inst(static_cast<const xir::SimpleLoopInst *>(inst)); break;
        case xir::DerivedInstructionTag::SWITCH: _emit_switch_inst(static_cast<const xir::SwitchInst *>(inst)); break;
        case xir::DerivedInstructionTag::INDEXED_BRANCH:
            LUISA_ERROR_WITH_LOCATION(
                "SPIR-V codegen received raw IndexedBranchInst after dialect "
                "validation; run restructure_cfg before codegen.");
        case xir::DerivedInstructionTag::BRANCH: _emit_branch_inst(static_cast<const xir::BranchInst *>(inst)); break;
        case xir::DerivedInstructionTag::CONDITIONAL_BRANCH: _emit_conditional_branch_inst(static_cast<const xir::ConditionalBranchInst *>(inst)); break;
        case xir::DerivedInstructionTag::BREAK: {
            auto br = static_cast<const xir::BreakInst *>(inst);
            auto tgt = br->target_block();
            auto spv_tgt = _resolve_branch_target(tgt);
            _builder.createBranch(false, spv_tgt);
            break;
        }
        case xir::DerivedInstructionTag::CONTINUE: {
            auto cont = static_cast<const xir::ContinueInst *>(inst);
            auto target = cont->target_block();
            _builder.createBranch(false, _resolve_branch_target(target));
            break;
        }
        case xir::DerivedInstructionTag::RETURN: {
            auto ret = static_cast<const xir::ReturnInst *>(inst);
            if (_raster && inst->parent_block()->parent_function() == _raster->info.entry) {
                _emit_raster_return(ret->return_value());
            } else if (ret->return_value()) {
                _builder.makeReturn(false, _emit_value(ret->return_value()));
            } else {
                _builder.makeReturn(false);
            }
            break;
        }
        case xir::DerivedInstructionTag::UNREACHABLE:
            _builder.createNoResultOp(spv::Op::OpUnreachable);
            break;
        case xir::DerivedInstructionTag::ATOMIC: _emit_atomic_inst(static_cast<const xir::AtomicInst *>(inst)); break;
        case xir::DerivedInstructionTag::RESOURCE_QUERY: _emit_resource_query_inst(static_cast<const xir::ResourceQueryInst *>(inst)); break;
        case xir::DerivedInstructionTag::RESOURCE_READ: _emit_resource_read_inst(static_cast<const xir::ResourceReadInst *>(inst)); break;
        case xir::DerivedInstructionTag::RESOURCE_WRITE: {
            _emit_resource_write_inst(static_cast<const xir::ResourceWriteInst *>(inst));
            break;
        }
        case xir::DerivedInstructionTag::THREAD_GROUP:
            if (_raster) {
                _emit_raster_op(static_cast<const xir::ThreadGroupInst *>(inst));
            } else {
                _emit_thread_group_inst(static_cast<const xir::ThreadGroupInst *>(inst));
            }
            break;
        case xir::DerivedInstructionTag::PHI:
            _emit_phi_inst(static_cast<const xir::PhiInst *>(inst));
            break;
        case xir::DerivedInstructionTag::RAY_QUERY_LOOP:
            _emit_ray_query_loop_inst(static_cast<const xir::RayQueryLoopInst *>(inst));
            break;
        case xir::DerivedInstructionTag::RAY_QUERY_DISPATCH:
            _emit_ray_query_dispatch_inst(static_cast<const xir::RayQueryDispatchInst *>(inst));
            break;
        case xir::DerivedInstructionTag::AUTODIFF_SCOPE:
        case xir::DerivedInstructionTag::AUTODIFF_INTRINSIC:
            LUISA_ERROR_WITH_LOCATION("Instruction {} should be eliminated before SPIR-V codegen.",
                                      xir::to_string(inst->derived_instruction_tag()));
        case xir::DerivedInstructionTag::PRINT:
            if (_raster) {
                _emit_raster_print(static_cast<const xir::PrintInst *>(inst));
            } else {
                _emit_print_inst(static_cast<const xir::PrintInst *>(inst));
            }
            break;
        case xir::DerivedInstructionTag::CLOCK: {
            _require_target_feature(
                target_feature::shader_device_clock,
                _target_features.shader_device_clock);
            _builder.addExtension(spv::E_SPV_KHR_shader_clock);
            _builder.addCapability(spv::Capability::ShaderClockKHR);
            auto scope = _builder.makeUintConstant(
                static_cast<uint32_t>(spv::Scope::Device));
            set_result(_builder.createOp(
                spv::Op::OpReadClockKHR,
                _convert_type(inst->type(), Usage::READ),
                std::vector<spv::Id>{scope}));
            break;
        }
          case xir::DerivedInstructionTag::ASSUME: {
              // A false condition already has undefined behavior. Emit
              // OpAssumeTrueKHR only when SPV_KHR_expect_assume is negotiated;
              // otherwise ignoring the hint preserves every defined result.
              if (_target_features.shader_expect_assume) {
                  auto *assume = static_cast<const xir::AssumeInst *>(inst);
                  _require_target_feature(
                      target_feature::shader_expect_assume, true);
                  _builder.addExtension("SPV_KHR_expect_assume");
                  _builder.addCapability(spv::Capability::ExpectAssumeKHR);
                  auto condition = _emit_value(assume->condition());
                  _builder.createNoResultOp(
                      spv::Op::OpAssumeTrueKHR, condition);
              }
              break;
          }
        case xir::DerivedInstructionTag::ASSERT:
            if (!_enable_debug_info) {
                // Match the release-mode contract of the CUDA, HIP, Metal,
                // and HLSL codegens: device assertions are disabled when
                // debug information is not requested.
                break;
            }
            LUISA_ERROR_WITH_LOCATION(
                "SPIR-V codegen received a debug assertion after dialect "
                "validation; native Vulkan has no device-side assertion "
                "reporting contract.");
        case xir::DerivedInstructionTag::RASTER_DISCARD:
            LUISA_ASSERT(_raster && !_raster->info.vertex(), "Discard is only valid in a fragment stage.");
            if (_target_features.shader_demote_to_helper_invocation) {
                _builder.addExtension("SPV_EXT_demote_to_helper_invocation");
                _builder.addCapability(spv::Capability::DemoteToHelperInvocation);
                _builder.createNoResultOp(spv::Op::OpDemoteToHelperInvocation);
                // Demote is not a terminator. Exit without storing stage outputs.
                // An outlined discard returns to the selection's reconvergence point.
                auto function = inst->parent_block()->parent_function();
                if (function != _raster->info.entry && function->type()) {
                    _builder.createNoResultOp(spv::Op::OpUnreachable);
                    return _reject_stage("discard", "A discard helper must return void.");
                }
                _builder.makeReturn(false, spv::NoResult);
            } else {
                _builder.createNoResultOp(spv::Op::OpKill);
            }
            break;
        case xir::DerivedInstructionTag::DEBUG_BREAK:
        case xir::DerivedInstructionTag::OUTLINE:
            LUISA_NOT_IMPLEMENTED("SPIR-V codegen for instruction {}.", xir::to_string(inst->derived_instruction_tag()));
        case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ:
            _emit_ray_query_object_read_inst(static_cast<const xir::RayQueryObjectReadInst *>(inst));
            break;
        case xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE:
            _emit_ray_query_object_write_inst(static_cast<const xir::RayQueryObjectWriteInst *>(inst));
            break;
        case xir::DerivedInstructionTag::RAY_QUERY_PIPELINE:
            LUISA_NOT_IMPLEMENTED("SPIR-V codegen for instruction {}.", xir::to_string(inst->derived_instruction_tag()));
    }
}

void SpirvCodegenEntry::_emit_ray_query_loop_inst(const xir::RayQueryLoopInst *) noexcept {
    LUISA_ERROR_WITH_LOCATION(
        "SPIR-V codegen received RayQueryLoopInst after control-flow planning. "
        "lower_ray_query_to_loop must run before codegen.");
}

void SpirvCodegenEntry::_emit_ray_query_dispatch_inst(const xir::RayQueryDispatchInst *) noexcept {
    LUISA_ERROR_WITH_LOCATION(
        "SPIR-V codegen received RayQueryDispatchInst after control-flow planning. "
        "lower_ray_query_to_loop must run before codegen.");
}

spv::Id SpirvCodegenEntry::_emit_ray_query_current_t_max(spv::Id rq_obj) noexcept {
    auto &state = _ray_query_state(rq_obj);
    auto float_type = _builder.makeFloatType(32);
    auto uint_type = _builder.makeUintType(32);
    auto bool_type = _builder.makeBoolType();

    auto is_valid = _builder.createLoad(state.cached_t_max_valid, spv::NoPrecision);
    auto need_refresh = _builder.createUnaryOp(spv::Op::OpLogicalNot, bool_type, is_valid);

    auto *refresh_block = _create_physical_block();
    auto *merge_block = _create_physical_block();
    auto refresh_merge = luisa::make_unique<spv::Instruction>(spv::Op::OpSelectionMerge);
    refresh_merge->reserveOperands(2u);
    refresh_merge->addIdOperand(merge_block->getId());
    refresh_merge->addImmediateOperand(spv::SelectionControlMask::MaskNone);
    _builder.getBuildPoint()->addInstruction(to_std_unique_ptr(std::move(refresh_merge)));
    _builder.createConditionalBranch(need_refresh, refresh_block, merge_block);

    _set_current_tail(refresh_block);
    auto committed = _builder.makeIntConstant(1);// RayQueryCommittedIntersectionKHR
    auto committed_type = _builder.createOp(
        spv::Op::OpRayQueryGetIntersectionTypeKHR, uint_type,
        std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}});
    auto has_committed = _builder.createBinOp(
        spv::Op::OpINotEqual, bool_type, committed_type,
        _builder.makeUintConstant(0u));

    // SPV_KHR_ray_query makes committed IntersectionT undefined while
    // the committed type is None. Keep it out of that dynamic path;
    // OpSelect would still evaluate the invalid instruction eagerly.
    // Unconditionally storing initial_ray.t_max here makes cached_t_max dead
    // across Proceed(), so ssa-rewrite needs no loop-carried Phi for it.
    auto initial_t_max = _builder.createCompositeExtract(
        state.initial_ray, float_type, 3u);
    _builder.createStore(initial_t_max, state.cached_t_max);
    auto *committed_block = _create_physical_block();
    auto *committed_merge_block = _create_physical_block();
    auto committed_merge = luisa::make_unique<spv::Instruction>(spv::Op::OpSelectionMerge);
    committed_merge->reserveOperands(2u);
    committed_merge->addIdOperand(committed_merge_block->getId());
    committed_merge->addImmediateOperand(spv::SelectionControlMask::MaskNone);
    _builder.getBuildPoint()->addInstruction(to_std_unique_ptr(std::move(committed_merge)));
    _builder.createConditionalBranch(has_committed, committed_block, committed_merge_block);

    _set_current_tail(committed_block);
    auto committed_t_max = _builder.createOp(
        spv::Op::OpRayQueryGetIntersectionTKHR, float_type,
        std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}});
    _builder.createStore(committed_t_max, state.cached_t_max);
    _builder.createBranch(false, committed_merge_block);

    _set_current_tail(committed_merge_block);
    _builder.createStore(_builder.makeBoolConstant(true), state.cached_t_max_valid);
    _builder.createBranch(false, merge_block);

    _set_current_tail(merge_block);
    return _builder.createLoad(state.cached_t_max, spv::NoPrecision);
}

void SpirvCodegenEntry::_emit_ray_query_object_read_inst(const xir::RayQueryObjectReadInst *inst) noexcept {
    auto rq_obj = _emit_value(inst->operand(0));
    auto type = _convert_type(inst->type(), Usage::READ);
    auto float_type = _builder.makeFloatType(32);
    auto uint_type = _builder.makeUintType(32);
    auto bool_type = _builder.makeBoolType();
    auto vec2_type = _builder.makeVectorType(float_type, 2);
    auto vec3_type = _builder.makeVectorType(float_type, 3);
    auto used_fields = ray_query_read_used_fields(inst);
    spv::Id id = spv::NoResult;
    switch (inst->op()) {
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY: {
            auto &state = _ray_query_state(rq_obj);
            const bool need_t_max = (used_fields & (1u << 3u)) != 0u;
            if (!need_t_max && _builder.getTypeId(state.initial_ray) == type) {
                id = state.initial_ray;
            } else {
                auto t_max = need_t_max ?
                                 _emit_ray_query_current_t_max(rq_obj) :
                                 _builder.createCompositeExtract(state.initial_ray, float_type, 3u);
                if (_builder.getTypeId(state.initial_ray) == type) {
                    id = _builder.createCompositeInsert(t_max, state.initial_ray, type, 3u);
                } else {
                    auto ray_type = inst->type();
                    auto origin_array_type = _convert_type(ray_type->members()[0], Usage::READ);
                    auto dir_array_type = _convert_type(ray_type->members()[2], Usage::READ);
                    auto origin_arr = _builder.createCompositeExtract(state.initial_ray, origin_array_type, 0u);
                    auto t_min = _builder.createCompositeExtract(state.initial_ray, float_type, 1u);
                    auto dir_arr = _builder.createCompositeExtract(state.initial_ray, dir_array_type, 2u);
                    id = _builder.createCompositeConstruct(type, {origin_arr, t_min, dir_arr, t_max});
                }
            }
            break;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY: {
            auto &state = _ray_query_state(rq_obj);
            auto candidate = _builder.makeIntConstant(0);// RayQueryCandidateIntersectionKHR
            auto ray_type = inst->type();
            auto origin_array_type = _convert_type(ray_type->members()[0], Usage::READ);
            auto dir_array_type = _convert_type(ray_type->members()[2], Usage::READ);
            auto zero_f = _builder.makeFloatConstant(0.0f);
            spv::Id origin_arr = spv::NoResult;
            if ((used_fields & (1u << 0u)) != 0u) {
                auto origin = _builder.createOp(
                    spv::Op::OpRayQueryGetIntersectionObjectRayOriginKHR,
                    vec3_type,
                    std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}});
                origin_arr = _builder.createCompositeConstruct(
                    origin_array_type,
                    {_builder.createCompositeExtract(origin, float_type, 0),
                     _builder.createCompositeExtract(origin, float_type, 1),
                     _builder.createCompositeExtract(origin, float_type, 2)});
            } else {
                origin_arr = _builder.createCompositeConstruct(origin_array_type, {zero_f, zero_f, zero_f});
            }
            auto t_min = _builder.createCompositeExtract(state.initial_ray, float_type, 1u);
            spv::Id dir_arr = spv::NoResult;
            if ((used_fields & (1u << 2u)) != 0u) {
                auto dir = _builder.createOp(
                    spv::Op::OpRayQueryGetIntersectionObjectRayDirectionKHR,
                    vec3_type,
                    std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}});
                dir_arr = _builder.createCompositeConstruct(
                    dir_array_type,
                    {_builder.createCompositeExtract(dir, float_type, 0),
                     _builder.createCompositeExtract(dir, float_type, 1),
                     _builder.createCompositeExtract(dir, float_type, 2)});
            } else {
                dir_arr = _builder.createCompositeConstruct(dir_array_type, {zero_f, zero_f, zero_f});
            }
            auto t_max = (used_fields & (1u << 3u)) != 0u ?
                             _emit_ray_query_current_t_max(rq_obj) :
                             zero_f;
            id = _builder.createCompositeConstruct(
                type, {origin_arr, t_min, dir_arr, t_max});
            break;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT: {
            auto candidate = _builder.makeIntConstant(0);// RayQueryCandidateIntersectionKHR
            auto zero_u = _builder.makeUintConstant(0u);
            auto zero_f = _builder.makeFloatConstant(0.0f);
            auto inst_idx = (used_fields & (1u << 0u)) != 0u ?
                                _builder.createOp(spv::Op::OpRayQueryGetIntersectionInstanceIdKHR, uint_type,
                                                  std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}}) :
                                zero_u;
            auto prim_idx = (used_fields & (1u << 1u)) != 0u ?
                                _builder.createOp(spv::Op::OpRayQueryGetIntersectionPrimitiveIndexKHR, uint_type,
                                                  std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}}) :
                                zero_u;
            auto bary = (used_fields & (1u << 2u)) != 0u ?
                            _builder.createOp(spv::Op::OpRayQueryGetIntersectionBarycentricsKHR, vec2_type,
                                              std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}}) :
                            _builder.createCompositeConstruct(vec2_type, {zero_f, zero_f});
            auto ray_t = (used_fields & (1u << 3u)) != 0u ?
                             _builder.createOp(spv::Op::OpRayQueryGetIntersectionTKHR, float_type,
                                               std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}}) :
                             zero_f;
            id = _builder.createCompositeConstruct(type, {inst_idx, prim_idx, bary, ray_t});
            break;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT: {
            auto candidate = _builder.makeIntConstant(0);// RayQueryCandidateIntersectionKHR
            auto zero_u = _builder.makeUintConstant(0u);
            auto inst_idx = (used_fields & (1u << 0u)) != 0u ?
                                _builder.createOp(spv::Op::OpRayQueryGetIntersectionInstanceIdKHR, uint_type,
                                                  std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}}) :
                                zero_u;
            auto prim_idx = (used_fields & (1u << 1u)) != 0u ?
                                _builder.createOp(spv::Op::OpRayQueryGetIntersectionPrimitiveIndexKHR, uint_type,
                                                  std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}}) :
                                zero_u;
            id = _builder.createCompositeConstruct(type, {inst_idx, prim_idx});
            break;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT: {
            auto zero_f = _builder.makeFloatConstant(0.0f);
            auto invalid_u = _builder.makeUintConstant(0xFFFFFFFFu);
            auto miss_bary = _builder.createCompositeConstruct(vec2_type, {zero_f, zero_f});
            if (used_fields == 0u) {
                id = _builder.createCompositeConstruct(
                    type, {invalid_u, invalid_u, miss_bary, _builder.makeUintConstant(0u), zero_f});
                break;
            }
            auto committed = _builder.makeIntConstant(1);// RayQueryCommittedIntersectionKHR
            auto committed_type = _builder.createOp(spv::Op::OpRayQueryGetIntersectionTypeKHR, uint_type,
                                                    std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}});
            const bool need_inst = (used_fields & (1u << 0u)) != 0u;
            const bool need_prim = (used_fields & (1u << 1u)) != 0u;
            const bool need_bary = (used_fields & (1u << 2u)) != 0u;
            const bool need_t = (used_fields & (1u << 4u)) != 0u;
            if (!need_inst && !need_prim && !need_bary && !need_t) {
                // Only hit_type is consumed (e.g. hit->miss() / is_surface() / is_procedural()).
                // OpRayQueryGetIntersectionTypeKHR(Committed) yields 0=None, 1=Triangle, 2=Generated,
                // which matches CommittedHit::hit_type directly with zero control flow.
                id = _builder.createCompositeConstruct(
                    type, {invalid_u, invalid_u, miss_bary, committed_type, zero_f});
                break;
            }
            auto result_var = _builder.createVariable(spv::NoPrecision, spv::StorageClass::Function, type, "committed_hit");
            auto miss_result = _builder.createCompositeConstruct(
                type, {invalid_u, invalid_u, miss_bary, _builder.makeUintConstant(0u), zero_f});
            _builder.createStore(miss_result, result_var);
            if (!need_bary) {
                // Without barycentrics, triangle and procedural committed hits read the exact
                // same subset of {inst, prim, t} and both pass committed_type as hit_type.
                auto has_hit = _builder.createBinOp(
                    spv::Op::OpINotEqual, bool_type, committed_type, _builder.makeUintConstant(0u));
                auto *hit_block = _create_physical_block();
                auto *merge_block = _create_physical_block();
                auto selection_merge = luisa::make_unique<spv::Instruction>(spv::Op::OpSelectionMerge);
                selection_merge->reserveOperands(2u);
                selection_merge->addIdOperand(merge_block->getId());
                selection_merge->addImmediateOperand(spv::SelectionControlMask::MaskNone);
                _builder.getBuildPoint()->addInstruction(to_std_unique_ptr(std::move(selection_merge)));
                _builder.createConditionalBranch(has_hit, hit_block, merge_block);
                _set_current_tail(hit_block);
                auto inst_idx = need_inst ?
                                    _builder.createOp(spv::Op::OpRayQueryGetIntersectionInstanceIdKHR, uint_type,
                                                      std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                    invalid_u;
                auto prim_idx = need_prim ?
                                    _builder.createOp(spv::Op::OpRayQueryGetIntersectionPrimitiveIndexKHR, uint_type,
                                                      std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                    invalid_u;
                auto ray_t = need_t ?
                                 _builder.createOp(spv::Op::OpRayQueryGetIntersectionTKHR, float_type,
                                                   std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                 zero_f;
                auto hit = _builder.createCompositeConstruct(type, {inst_idx, prim_idx, miss_bary, committed_type, ray_t});
                _builder.createStore(hit, result_var);
                _builder.createBranch(false, merge_block);
                _set_current_tail(merge_block);
                id = _builder.createLoad(result_var, spv::NoPrecision);
                break;
            }
            auto *tri_block = _create_physical_block();
            auto *proc_block = _create_physical_block();
            auto *merge_block = _create_physical_block();
            auto selection_merge = luisa::make_unique<spv::Instruction>(spv::Op::OpSelectionMerge);
            selection_merge->reserveOperands(2);
            selection_merge->addIdOperand(merge_block->getId());
            selection_merge->addImmediateOperand(spv::SelectionControlMask::MaskNone);
            _builder.getBuildPoint()->addInstruction(to_std_unique_ptr(std::move(selection_merge)));
            auto switch_inst = luisa::make_unique<spv::Instruction>(spv::Op::OpSwitch);
            switch_inst->reserveOperands(6);
            switch_inst->addIdOperand(committed_type);
            switch_inst->addIdOperand(merge_block->getId());// default (none) -> merge
            switch_inst->addImmediateOperand(1u);           // triangle
            switch_inst->addIdOperand(tri_block->getId());
            switch_inst->addImmediateOperand(2u);// procedural
            switch_inst->addIdOperand(proc_block->getId());
            _builder.getBuildPoint()->addInstruction(to_std_unique_ptr(std::move(switch_inst)));
            merge_block->addPredecessor(_builder.getBuildPoint());
            tri_block->addPredecessor(_builder.getBuildPoint());
            proc_block->addPredecessor(_builder.getBuildPoint());
            _set_current_tail(tri_block);
            {
                auto inst_idx = need_inst ?
                                    _builder.createOp(spv::Op::OpRayQueryGetIntersectionInstanceIdKHR, uint_type,
                                                      std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                    invalid_u;
                auto prim_idx = need_prim ?
                                    _builder.createOp(spv::Op::OpRayQueryGetIntersectionPrimitiveIndexKHR, uint_type,
                                                      std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                    invalid_u;
                auto bary = _builder.createOp(spv::Op::OpRayQueryGetIntersectionBarycentricsKHR, vec2_type,
                                              std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}});
                auto ray_t = need_t ?
                                 _builder.createOp(spv::Op::OpRayQueryGetIntersectionTKHR, float_type,
                                                   std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                 zero_f;
                auto hit = _builder.createCompositeConstruct(type, {inst_idx, prim_idx, bary, _builder.makeUintConstant(1u), ray_t});
                _builder.createStore(hit, result_var);
            }
            _builder.createBranch(false, merge_block);
            _set_current_tail(proc_block);
            {
                auto inst_idx = need_inst ?
                                    _builder.createOp(spv::Op::OpRayQueryGetIntersectionInstanceIdKHR, uint_type,
                                                      std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                    invalid_u;
                auto prim_idx = need_prim ?
                                    _builder.createOp(spv::Op::OpRayQueryGetIntersectionPrimitiveIndexKHR, uint_type,
                                                      std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                    invalid_u;
                auto ray_t = need_t ?
                                 _builder.createOp(spv::Op::OpRayQueryGetIntersectionTKHR, float_type,
                                                   std::vector<spv::IdImmediate>{{true, rq_obj}, {true, committed}}) :
                                 zero_f;
                auto hit = _builder.createCompositeConstruct(type, {inst_idx, prim_idx, miss_bary, _builder.makeUintConstant(2u), ray_t});
                _builder.createStore(hit, result_var);
            }
            _builder.createBranch(false, merge_block);
            _set_current_tail(merge_block);
            id = _builder.createLoad(result_var, spv::NoPrecision);
            break;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE: {
            auto candidate = _builder.makeIntConstant(0);// RayQueryCandidateIntersectionKHR
            auto candidate_type = _builder.createOp(spv::Op::OpRayQueryGetIntersectionTypeKHR, uint_type,
                                                    std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}});
            id = _builder.createBinOp(spv::Op::OpIEqual, bool_type, candidate_type, _builder.makeUintConstant(0u));
            break;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_PROCEDURAL_CANDIDATE: {
            auto candidate = _builder.makeIntConstant(0);// RayQueryCandidateIntersectionKHR
            auto candidate_type = _builder.createOp(spv::Op::OpRayQueryGetIntersectionTypeKHR, uint_type,
                                                    std::vector<spv::IdImmediate>{{true, rq_obj}, {true, candidate}});
            id = _builder.createBinOp(spv::Op::OpIEqual, bool_type, candidate_type, _builder.makeUintConstant(1u));
            break;
        }
        case xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED: {
            auto &state = _ray_query_state(rq_obj);
            auto proceed_state = _builder.createLoad(
                state.proceed_state, spv::NoPrecision);
            id = _builder.createUnaryOp(
                spv::Op::OpLogicalNot, bool_type, proceed_state);
            break;
        }
    }
    LUISA_ASSERT(id != spv::NoResult, "Failed to emit ray query object read.");
    _value_map.emplace(inst, id);
}

void SpirvCodegenEntry::_emit_ray_query_object_write_inst(const xir::RayQueryObjectWriteInst *inst) noexcept {
    auto rq_obj = _emit_value(inst->operand(0));
    switch (inst->op()) {
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_TRIANGLE:
            _builder.createNoResultOp(spv::Op::OpRayQueryConfirmIntersectionKHR, {rq_obj});
            _builder.createStore(
                _builder.makeBoolConstant(false),
                _ray_query_state(rq_obj).cached_t_max_valid);
            break;
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_PROCEDURAL: {
            LUISA_DEBUG_ASSERT(inst->operand_count() == 2);
            auto dist = _emit_value(inst->operand(1));
            // The XIR `ProceduralCandidate::commit(t)` contract *rejects* a
            // distance outside the ray's current interval: no committed
            // intersection is created, and both the interval and any previously
            // committed hit stay exactly as they were. Vulkan has no rejecting
            // form of OpRayQueryGenerateIntersectionKHR - its t "must be in the
            // interval [RayTmin, RayTmax]" and the result is undefined otherwise.
            // The range test is therefore emitted here; ordered comparisons reject
            // NaN as well.
            auto &state = _ray_query_state(rq_obj);
            auto float_type = _builder.makeFloatType(32);
            auto bool_type = _builder.makeBoolType();
            auto t_min = _builder.createCompositeExtract(
                state.initial_ray, float_type, 1u);
            auto t_max = _emit_ray_query_current_t_max(rq_obj);
            auto above_min = _builder.createBinOp(
                spv::Op::OpFOrdGreaterThanEqual, bool_type, dist, t_min);
            auto below_max = _builder.createBinOp(
                spv::Op::OpFOrdLessThanEqual, bool_type, dist, t_max);
            auto in_range = _builder.createBinOp(
                spv::Op::OpLogicalAnd, bool_type, above_min, below_max);

            auto *commit_block = _create_physical_block();
            auto *merge_block = _create_physical_block();
            auto range_merge = luisa::make_unique<spv::Instruction>(
                spv::Op::OpSelectionMerge);
            range_merge->reserveOperands(2u);
            range_merge->addIdOperand(merge_block->getId());
            range_merge->addImmediateOperand(
                spv::SelectionControlMask::MaskNone);
            _builder.getBuildPoint()->addInstruction(
                to_std_unique_ptr(std::move(range_merge)));
            _builder.createConditionalBranch(
                in_range, commit_block, merge_block);

            _set_current_tail(commit_block);
            _builder.createNoResultOp(
                spv::Op::OpRayQueryGenerateIntersectionKHR, {rq_obj, dist});
            _builder.createStore(dist, state.cached_t_max);
            _builder.createBranch(false, merge_block);

            _set_current_tail(merge_block);
            break;
        }
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_TERMINATE:
            _builder.createNoResultOp(spv::Op::OpRayQueryTerminateKHR, {rq_obj});
            _builder.createStore(
                _builder.makeBoolConstant(false),
                _ray_query_state(rq_obj).proceed_state);
            break;
        case xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED: {
            auto &state = _ray_query_state(rq_obj);
            auto proceed_result = _builder.createOp(spv::Op::OpRayQueryProceedKHR, _builder.makeBoolType(), std::vector<spv::Id>{rq_obj});
            _builder.createStore(proceed_result, state.proceed_state);
            _builder.createStore(_builder.makeBoolConstant(false), state.cached_t_max_valid);
            break;
        }
    }
}

  spv::Id SpirvCodegenEntry::_bfloat16_to_float32_sw(spv::Id value) noexcept {
      auto value_type = _builder.getTypeId(value);
      auto is_vector = _builder.isVectorType(value_type);
      auto dim = is_vector ? _builder.getNumTypeComponents(value_type) : 1u;
      auto u32_scalar = _builder.makeUintType(32);
      auto u32_type = is_vector ?
                          _builder.makeVectorType(
                              u32_scalar, static_cast<int32_t>(dim)) :
                          u32_scalar;
      auto f32_scalar = _builder.makeFloatType(32);
      auto f32_type = is_vector ?
                          _builder.makeVectorType(
                              f32_scalar, static_cast<int32_t>(dim)) :
                          f32_scalar;
      auto widened = _builder.createUnaryOp(spv::Op::OpUConvert, u32_type, value);
      auto shift_scalar = _builder.makeUintConstant(16u);
      auto shift = is_vector ?
                       _builder.smearScalar(spv::NoPrecision, shift_scalar, u32_type) :
                       shift_scalar;
      auto shifted = _builder.createBinOp(spv::Op::OpShiftLeftLogical,
                                          u32_type, widened, shift);
      return _builder.createUnaryOp(spv::Op::OpBitcast, f32_type, shifted);
  }

  spv::Id SpirvCodegenEntry::_float32_to_bfloat16_sw(spv::Id value,
                                                      spv::Id target_type) noexcept {
      auto value_type = _builder.getTypeId(value);
      auto is_vector = _builder.isVectorType(value_type);
      auto dim = is_vector ? _builder.getNumTypeComponents(value_type) : 1u;
      auto u32_scalar = _builder.makeUintType(32);
      auto u32_type = is_vector ?
                          _builder.makeVectorType(u32_scalar, static_cast<int32_t>(dim)) :
                          u32_scalar;
      auto bool_scalar = _builder.makeBoolType();
      auto bool_type = is_vector ?
                           _builder.makeVectorType(bool_scalar, static_cast<int32_t>(dim)) :
                           bool_scalar;
      auto constant = [&](uint32_t v) noexcept {
          auto scalar = _builder.makeUintConstant(v);
          return is_vector ?
                     _builder.smearScalar(spv::NoPrecision, scalar, u32_type) :
                     scalar;
      };
      auto bits = _builder.createUnaryOp(spv::Op::OpBitcast, u32_type, value);
      auto abs_bits = _builder.createBinOp(
          spv::Op::OpBitwiseAnd, u32_type, bits, constant(0x7fffffffu));
      auto is_nan = _builder.createBinOp(
          spv::Op::OpUGreaterThan, bool_type, abs_bits, constant(0x7f800000u));
      auto shifted16 = _builder.createBinOp(
          spv::Op::OpShiftRightLogical, u32_type, bits, constant(16u));
      auto lsb = _builder.createBinOp(
          spv::Op::OpBitwiseAnd, u32_type, shifted16, constant(1u));
      auto biased = _builder.createBinOp(
          spv::Op::OpIAdd, u32_type, bits, constant(0x7fffu));
      auto rounded_bits = _builder.createBinOp(
          spv::Op::OpIAdd, u32_type, biased, lsb);
      auto truncated = _builder.createBinOp(
          spv::Op::OpShiftRightLogical, u32_type, rounded_bits, constant(16u));
      auto nan_bits = _builder.createBinOp(
          spv::Op::OpBitwiseOr, u32_type, shifted16, constant(0x0040u));
      auto selected = _builder.createTriOp(
          spv::Op::OpSelect, u32_type, is_nan, nan_bits, truncated);
      return _builder.createUnaryOp(spv::Op::OpUConvert, target_type, selected);
  }

  spv::Id SpirvCodegenEntry::_ensure_type(spv::Id value, spv::Id target_type) noexcept {
    auto value_type = _builder.getTypeId(value);
    if (value_type == target_type) { return value; }
    auto value_is_vector = _builder.isVectorType(value_type);
    auto target_is_vector = _builder.isVectorType(target_type);
    LUISA_ASSERT(
        value_is_vector == target_is_vector &&
            (!value_is_vector ||
             _builder.getNumTypeComponents(value_type) ==
                 _builder.getNumTypeComponents(target_type)),
        "SPIR-V numeric type conversion requires equal scalar/vector shapes.");
    auto val_scalar = _builder.getScalarTypeId(value_type);
    auto tgt_scalar = _builder.getScalarTypeId(target_type);
    auto val_class = _builder.getTypeClass(val_scalar);
    auto tgt_class = _builder.getTypeClass(tgt_scalar);
    if (val_class == tgt_class) {
        if (val_class == spv::Op::OpTypeFloat) {
            return _builder.createUnaryOp(spv::Op::OpFConvert, target_type, value);
        }
        if (val_class == spv::Op::OpTypeInt) {
            auto val_signed = _builder.isIntType(val_scalar);
            auto tgt_signed = _builder.isIntType(tgt_scalar);
            auto val_width = _builder.getScalarTypeWidth(val_scalar);
            auto tgt_width = _builder.getScalarTypeWidth(tgt_scalar);
            if (val_width == tgt_width && val_signed == tgt_signed) {
                return value;// No conversion needed
            }
            if (val_signed == tgt_signed) {
                return _builder.createUnaryOp(val_signed ? spv::Op::OpSConvert : spv::Op::OpUConvert, target_type, value);
            }
            if (val_width == tgt_width) {
                return _builder.createUnaryOp(spv::Op::OpBitcast, target_type, value);
            }
            // Cross-signedness with different sizes
            auto tmp_type = _builder.makeIntegerType(tgt_width, val_signed);
            value = _builder.createUnaryOp(val_signed ? spv::Op::OpSConvert : spv::Op::OpUConvert, tmp_type, value);
            return _builder.createUnaryOp(spv::Op::OpBitcast, target_type, value);
        }
    }
    if (val_class == spv::Op::OpTypeFloat && tgt_class == spv::Op::OpTypeInt) {
        return _builder.createUnaryOp(_builder.isIntType(tgt_scalar) ? spv::Op::OpConvertFToS : spv::Op::OpConvertFToU, target_type, value);
    }
    if (val_class == spv::Op::OpTypeInt && tgt_class == spv::Op::OpTypeFloat) {
        return _builder.createUnaryOp(_builder.isIntType(val_scalar) ? spv::Op::OpConvertSToF : spv::Op::OpConvertUToF, target_type, value);
    }
    LUISA_ERROR_WITH_LOCATION(
        "Unsupported implicit SPIR-V numeric conversion from type ID {} to {}.",
        value_type, target_type);
}

}// namespace lc::spirv
