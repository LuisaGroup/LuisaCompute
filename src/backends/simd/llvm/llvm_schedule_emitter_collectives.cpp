#include "llvm_schedule_emitter.h"

#include <algorithm>
#include <array>
#include <cstring>

#include "../../common/env_flag.h"

namespace luisa::compute::simd::detail {

namespace {

[[nodiscard]] bool allows_cohort_uniform_lane_operand(
    xir::ThreadGroupOp op) noexcept {
    switch (op) {
        case xir::ThreadGroupOp::WARP_READ_LANE:
        case xir::ThreadGroupOp::WARP_BROADCAST:
        case xir::ThreadGroupOp::WARP_SHUFFLE_XOR:
        case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
        case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN:
        case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT:
        case xir::ThreadGroupOp::QUAD_READ_LANE_AT:
        case xir::ThreadGroupOp::WARP_ROTATE:
            return true;
        default: return false;
    }
}

[[nodiscard]] WarpReductionKind reduction_kind(
    xir::ThreadGroupOp op, bool clustered) noexcept {
    using Op = xir::ThreadGroupOp;
    if (clustered) {
        switch (op) {
            case Op::WARP_CLUSTERED_SUM: return WarpReductionKind::sum;
            case Op::WARP_CLUSTERED_PRODUCT: return WarpReductionKind::product;
            case Op::WARP_CLUSTERED_MIN: return WarpReductionKind::min;
            case Op::WARP_CLUSTERED_MAX: return WarpReductionKind::max;
            case Op::WARP_CLUSTERED_BIT_AND: return WarpReductionKind::bit_and;
            case Op::WARP_CLUSTERED_BIT_OR: return WarpReductionKind::bit_or;
            default: return WarpReductionKind::bit_xor;
        }
    }
    switch (op) {
        case Op::WARP_MULTI_PREFIX_SUM: return WarpReductionKind::sum;
        case Op::WARP_MULTI_PREFIX_PRODUCT: return WarpReductionKind::product;
        case Op::WARP_MULTI_PREFIX_BIT_AND: return WarpReductionKind::bit_and;
        case Op::WARP_MULTI_PREFIX_BIT_OR: return WarpReductionKind::bit_or;
        default: return WarpReductionKind::bit_xor;
    }
}

}// namespace

[[nodiscard]] ::llvm::Value *ScheduleEmitter::_collective(
    const schedule::Instruction &instruction) {
    if (!instruction.source_op || !instruction.participant_mask) {
        _fail("warp collective is missing operation or participant mask");
        return nullptr;
    }
    auto op = static_cast<xir::ThreadGroupOp>(*instruction.source_op);
    if (op == xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP) {
        // Packet-level subgroup barrier marker. One SIMD packet is one logical
        // subgroup and executes lock-step, so the marker is a no-op and never
        // stalls waiting for other packets.
        if (!instruction.operands.empty()) {
            _fail("subgroup barrier takes no operands");
            return nullptr;
        }
        return nullptr;
    }
    if (!instruction.result) {
        _fail("warp collective is missing a result");
        return nullptr;
    }
    auto *participants = _load_value(*instruction.participant_mask);
    auto *result_value = _source.value(*instruction.result);
    if (participants == nullptr || result_value == nullptr) { return nullptr; }
    std::vector<::llvm::Value *> operands;
    std::vector<const schedule::Value *> operand_values;
    operands.reserve(instruction.operands.size());
    operand_values.reserve(instruction.operands.size());
    for (auto operand_id : instruction.operands) {
        auto *operand = _source.value(operand_id);
        if (operand == nullptr) {
            _fail("warp collective references an invalid operand");
            return nullptr;
        }
        auto *llvm_operand = _as_lane_vector(
            _load_value(operand_id), *operand);
        if (llvm_operand == nullptr) { return nullptr; }
        operands.emplace_back(llvm_operand);
        operand_values.emplace_back(operand);
    }
    auto require = [&](size_t count) {
        if (operands.size() != count) {
            _fail("warp collective has an invalid operand count");
            return false;
        }
        return true;
    };
    if (instruction.cohort_uniform_operand_index &&
        (op == xir::ThreadGroupOp::WARP_READ_LANE ?
             *instruction.cohort_uniform_operand_index != 1u :
             !allows_cohort_uniform_lane_operand(op) ||
                 *instruction.cohort_uniform_operand_index != 1u)) {
        _fail("warp cohort-uniform operand must identify a read-lane source index");
        return nullptr;
    }
    if (instruction.cohort_uniform_operand_index &&
        op != xir::ThreadGroupOp::WARP_READ_LANE) {
        // The source index is equal across this dynamic cohort even though its
        // backing state is varying across loop epochs. Snapshot one active
        // lane's value into a splat before the operation consumes it.
        auto *splat = _splat_data(
            _extract_lane(operands[1u], operand_values[1u]->type,
                          _safe_first_lane(participants)),
            operand_values[1u]->type);
        if (splat == nullptr) { return nullptr; }
        operands[1u] = splat;
    }
    auto cohort_scalar = [&](::llvm::Value *lanes) {
        if (lanes == nullptr || result_value == nullptr ||
            result_value->value_class !=
                schedule::ValueClass::cohort_uniform) {
            return lanes;
        }
        return _extract_lane(
            lanes, result_value->type,
            _safe_first_lane(participants));
    };
    auto scalarize_if_uniform = [&](::llvm::Value *lanes) {
        if (lanes == nullptr || result_value == nullptr) { return lanes; }
        if (result_value->value_class == schedule::ValueClass::varying ||
            result_value->value_class == schedule::ValueClass::mask ||
            result_value->value_class == schedule::ValueClass::token) {
            return lanes;
        }
        return _extract_lane(
            lanes, result_value->type,
            _safe_first_lane(participants));
    };
    auto scalar_result = [&](::llvm::Value *scalar) {
        // Compute the collective once in this cohort, then form the declared
        // value shape. Escaping results need masked lane-wise snapshots, not
        // a scalar reload from the first lane after distinct epochs join.
        if (scalar == nullptr || result_value == nullptr ||
            result_value->value_class != schedule::ValueClass::varying) {
            return scalar;
        }
        // This also handles aggregate reductions and the uint4 ballot value;
        // their uniform representation is not necessarily an LLVM scalar.
        return _splat_data(scalar, result_value->type);
    };
    auto is_bf16 = [](const Type *type) noexcept {
        return type != nullptr && type->is_bfloat16();
    };
    auto widen_bf16 = [&](::llvm::Value *value, const Type *type) -> ::llvm::Value * {
        if (!is_bf16(type)) { return value; }
        return _collectives.bf16_to_f32(_builder, value);
    };
    auto narrow_bf16 = [&](::llvm::Value *value, const Type *type) -> ::llvm::Value * {
        if (!is_bf16(type)) { return value; }
        return _collectives.f32_to_bf16(_builder, value);
    };
    auto reduce_components = [&](const UnaryLeaf &leaf) {
        if (!require(1u) || result_value == nullptr) {
            return static_cast<::llvm::Value *>(nullptr);
        }
        return scalar_result(_componentwise_varying_to_uniform(
            result_value->type, operands[0u],
            operand_values[0u]->type, leaf));
    };
    auto scan_components = [&](const UnaryLeaf &leaf) {
        if (!require(1u) || result_value == nullptr) {
            return static_cast<::llvm::Value *>(nullptr);
        }
        return _componentwise_unary(
            result_value->type, operands[0u],
            operand_values[0u]->type, true, leaf);
    };
    auto mask_words = [&](size_t index) {
        std::array<::llvm::Value *, 4u> words{};
        auto *type = operand_values[index]->type;
        for (auto word = uint32_t{0u}; word < 4u; word++) {
            words[word] = _extract_child(
                operands[index], type, word, true);
        }
        return words;
    };
    auto constant_u32_operand = [&](size_t index) noexcept
        -> luisa::optional<uint32_t> {
        if (index >= operands.size()) { return luisa::nullopt; }
        if (auto decoded = _constant_index(operands[index])) {
            return static_cast<uint32_t>(*decoded);
        }
        auto *value = operand_values[index];
        if (value == nullptr ||
            value->origin != schedule::ValueOrigin::constant ||
            value->type == nullptr || value->type->size() != sizeof(uint32_t)) {
            return luisa::nullopt;
        }
        auto *metadata = std::get_if<schedule::ConstantValueMetadata>(
            &value->metadata);
        if (metadata == nullptr ||
            metadata->bytes.size() < sizeof(uint32_t)) {
            return luisa::nullopt;
        }
        uint32_t decoded = 0u;
        std::memcpy(&decoded, metadata->bytes.data(), sizeof(decoded));
        return decoded;
    };
    auto lane_ids = [&]() noexcept -> ::llvm::Value * {
        return _lane_ids();
    };
    auto splat_u32 = [&](uint32_t value) noexcept -> ::llvm::Value * {
        return _builder.CreateVectorSplat(_width, _builder.getInt32(value));
    };
    switch (op) {
        case xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE:
            if (!require(0u)) { return nullptr; }
            return _collectives.is_first_active_lane(
                _builder, participants);
        case xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE:
            if (!require(0u)) { return nullptr; }
            return scalar_result(_collectives.first_active_lane(
                _builder, participants));
        case xir::ThreadGroupOp::WARP_LAST_ACTIVE_LANE:
            if (!require(0u)) { return nullptr; }
            return scalar_result(_collectives.last_active_lane(
                _builder, participants));
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL:
            return reduce_components(
                [&](::llvm::Value *value, const Type *type) {
                    value = widen_bf16(value, type);
                    if (value == nullptr) { return value; }
                    return _collectives.active_all_equal(
                        _builder, value, participants);
                });
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND:
            return reduce_components(
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.active_bit_and(
                        _builder, value, participants);
                });
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR:
            return reduce_components(
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.active_bit_or(
                        _builder, value, participants);
                });
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR:
            return reduce_components(
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.active_bit_xor(
                        _builder, value, participants);
                });
        case xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS:
            if (!require(1u)) { return nullptr; }
            return scalar_result(_collectives.active_count_bits(
                _builder, operands[0u], participants));
        case xir::ThreadGroupOp::WARP_ACTIVE_MAX:
            return reduce_components(
                [&](::llvm::Value *value, const Type *type) {
                    auto signed_integer = type->is_int();
                    value = widen_bf16(value, type);
                    if (value == nullptr) { return value; }
                    return _collectives.active_max(
                        _builder, value, participants,
                        signed_integer);
                });
        case xir::ThreadGroupOp::WARP_ACTIVE_MIN:
            return reduce_components(
                [&](::llvm::Value *value, const Type *type) {
                    auto signed_integer = type->is_int();
                    value = widen_bf16(value, type);
                    if (value == nullptr) { return value; }
                    return _collectives.active_min(
                        _builder, value, participants,
                        signed_integer);
                });
        case xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT:
            return reduce_components(
                [&](::llvm::Value *value, const Type *type) {
                    value = widen_bf16(value, type);
                    if (value == nullptr) { return value; }
                    auto *reduced = _collectives.active_product(
                        _builder, value, participants);
                    return narrow_bf16(reduced, type);
                });
        case xir::ThreadGroupOp::WARP_ACTIVE_SUM:
            return reduce_components(
                [&](::llvm::Value *value, const Type *type) {
                    value = widen_bf16(value, type);
                    if (value == nullptr) { return value; }
                    auto *reduced = _collectives.active_sum(
                        _builder, value, participants);
                    return narrow_bf16(reduced, type);
                });
        case xir::ThreadGroupOp::WARP_ACTIVE_ALL:
            if (!require(1u)) { return nullptr; }
            return scalar_result(_collectives.active_all(
                _builder, operands[0u], participants));
        case xir::ThreadGroupOp::WARP_ACTIVE_ANY:
            if (!require(1u)) { return nullptr; }
            return scalar_result(_collectives.active_any(
                _builder, operands[0u], participants));
        case xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK:
            if (!require(1u)) { return nullptr; }
            return scalar_result(_collectives.active_bit_mask(
                _builder, operands[0u], participants));
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS:
            if (!require(1u)) { return nullptr; }
            return _collectives.prefix_count_bits(
                _builder, operands[0u], participants);
        case xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS_INCLUSIVE:
            if (!require(1u)) { return nullptr; }
            return _collectives.prefix_count_bits_inclusive(
                _builder, operands[0u], participants);
        case xir::ThreadGroupOp::WARP_PREFIX_SUM:
            return scan_components(
                [&](::llvm::Value *value, const Type *type) {
                    value = widen_bf16(value, type);
                    if (value == nullptr) { return value; }
                    auto *scanned = _collectives.prefix_sum(
                        _builder, value, participants);
                    return narrow_bf16(scanned, type);
                });
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT:
            return scan_components(
                [&](::llvm::Value *value, const Type *type) {
                    value = widen_bf16(value, type);
                    if (value == nullptr) { return value; }
                    auto *scanned = _collectives.prefix_product(
                        _builder, value, participants);
                    return narrow_bf16(scanned, type);
                });
        case xir::ThreadGroupOp::WARP_PREFIX_SUM_INCLUSIVE:
            return scan_components(
                [&](::llvm::Value *value, const Type *type) {
                    return _collectives.prefix_sum_inclusive(
                        _builder, value, type, participants);
                });
        case xir::ThreadGroupOp::WARP_PREFIX_PRODUCT_INCLUSIVE:
            return scan_components(
                [&](::llvm::Value *value, const Type *type) {
                    return _collectives.prefix_product_inclusive(
                        _builder, value, type, participants);
                });
        case xir::ThreadGroupOp::WARP_BROADCAST:
            if (!require(2u) || result_value == nullptr) { return nullptr; }
            return cohort_scalar(_componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.read_lane(
                               _builder, value, operands[1u],
                               participants)
                        .values;
                }));
        case xir::ThreadGroupOp::WARP_SHUFFLE_XOR:
        case xir::ThreadGroupOp::WARP_SHUFFLE_UP:
        case xir::ThreadGroupOp::WARP_SHUFFLE_DOWN: {
            if (!require(2u) || result_value == nullptr) { return nullptr; }
            auto *ids = lane_ids();
            auto *amount = operands[1u];
            ::llvm::Value *source = nullptr;
            if (op == xir::ThreadGroupOp::WARP_SHUFFLE_XOR) {
                source = _builder.CreateXor(ids, amount);
            } else if (op == xir::ThreadGroupOp::WARP_SHUFFLE_UP) {
                auto *in_range = _builder.CreateICmpUGE(ids, amount);
                auto *shifted = _builder.CreateSub(ids, amount);
                source = _builder.CreateSelect(in_range, shifted, ids);
            } else {
                auto *width_vec = splat_u32(_width);
                auto *fits_delta = _builder.CreateICmpULT(amount, width_vec);
                auto *safe_amount = _builder.CreateSelect(
                    fits_delta, amount, width_vec);
                auto *remaining = _builder.CreateSub(width_vec, safe_amount);
                auto *in_range = _builder.CreateAnd(
                    fits_delta, _builder.CreateICmpULT(ids, remaining));
                auto *shifted = _builder.CreateAdd(ids, amount);
                source = _builder.CreateSelect(in_range, shifted, ids);
            }
            return _componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.read_lane(
                               _builder, value, source, participants)
                        .values;
                });
        }
        case xir::ThreadGroupOp::WARP_READ_LANE:
            if (!require(2u) || result_value == nullptr) { return nullptr; }
            if (instruction.cohort_uniform_operand_index == 1u &&
                !luisa::compute::detail::env_flag(
                    "LUISA_SIMD_DISABLE_UNIFORM_READ_LANE")) {
                // Read the saved source index in this use's participant
                // cohort, not the value's defining block or another epoch.
                // An empty mask may leave every source lane poison: discard
                // that extraction before it can become a dynamic index.
                auto *source = _builder.CreateExtractElement(
                    operands[1u], _safe_first_lane(participants));
                source = _builder.CreateSelect(
                    _builder.CreateOrReduce(participants), source,
                    ::llvm::Constant::getNullValue(source->getType()),
                    "warp.source.uniform");
                operands[1u] = _builder.CreateVectorSplat(_width, source);
            }
            return cohort_scalar(_componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.read_lane(
                               _builder, value, operands[1u], participants)
                        .values;
                }));
        case xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE:
            if (!require(1u) || result_value == nullptr) {
                return nullptr;
            }
            return cohort_scalar(_componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.read_first_active_lane(
                               _builder, value, participants)
                        .values;
                }));
        case xir::ThreadGroupOp::WARP_BALLOT_FIND_MSB: {
            if (!require(1u) || result_value == nullptr) { return nullptr; }
            auto words = mask_words(0u);
            auto *lanes = _collectives.ballot_find_msb(
                _builder, words, participants);
            return scalarize_if_uniform(lanes);
        }
        case xir::ThreadGroupOp::WARP_BALLOT_BIT_EXTRACT: {
            if (!require(2u) || result_value == nullptr) { return nullptr; }
            auto words = mask_words(0u);
            auto *bits = _collectives.ballot_bit_extract(
                _builder, words, operands[1u], participants);
            return scalarize_if_uniform(bits);
        }
        case xir::ThreadGroupOp::WARP_INVERSE_BALLOT: {
            if (!require(1u) || result_value == nullptr) { return nullptr; }
            auto words = mask_words(0u);
            return _collectives.inverse_ballot(
                _builder, words, participants);
        }
        case xir::ThreadGroupOp::WARP_MATCH_ANY: {
            if (!require(1u) || result_value == nullptr) { return nullptr; }
            auto match_leaves = [&](auto &&self, ::llvm::Value *lanes,
                                    const Type *type) -> ::llvm::Value * {
                if (_is_scalar_data(type)) {
                    return _collectives.match_any_word(
                        _builder, lanes, type, participants);
                }
                auto count = _child_count(type);
                ::llvm::Value *combined = nullptr;
                for (auto i = uint32_t{0u}; i < count; i++) {
                    auto *child = _extract_child(lanes, type, i, true);
                    auto *leaf_mask = self(
                        self, child, _child_type(type, i));
                    if (leaf_mask == nullptr) { return nullptr; }
                    combined = combined == nullptr ?
                                   leaf_mask :
                                   _builder.CreateAnd(combined, leaf_mask);
                }
                if (combined == nullptr) {
                    _fail("warp match-any operand has no components");
                }
                return combined;
            };
            auto *word0 = match_leaves(
                match_leaves, operands[0u],
                operand_values[0u]->type);
            if (word0 == nullptr) { return nullptr; }
            auto *i32_lanes = ::llvm::FixedVectorType::get(
                _builder.getInt32Ty(), _width);
            auto *zero = ::llvm::Constant::getNullValue(i32_lanes);
            return _assemble(result_value->type, true, [&](uint32_t i) {
                return i == 0u ? word0 : static_cast<::llvm::Value *>(zero);
            });
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_SUM:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_PRODUCT:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_AND:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_OR:
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_BIT_XOR: {
            if (!require(2u) || result_value == nullptr) { return nullptr; }
            auto words = mask_words(1u);
            auto kind = reduction_kind(op, false);
            return _componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *type) {
                    return _collectives.multi_prefix(
                        _builder, value, words[0u], type, kind,
                        participants);
                });
        }
        case xir::ThreadGroupOp::WARP_MULTI_PREFIX_COUNT_BITS: {
            if (!require(2u) || result_value == nullptr) { return nullptr; }
            auto words = mask_words(1u);
            return _collectives.multi_prefix_count_bits(
                _builder, operands[0u], words[0u], participants);
        }
        case xir::ThreadGroupOp::WARP_CLUSTERED_SUM:
        case xir::ThreadGroupOp::WARP_CLUSTERED_PRODUCT:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MIN:
        case xir::ThreadGroupOp::WARP_CLUSTERED_MAX:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_AND:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_OR:
        case xir::ThreadGroupOp::WARP_CLUSTERED_BIT_XOR: {
            if (!require(2u) || result_value == nullptr) { return nullptr; }
            auto cluster_size = constant_u32_operand(1u);
            if (!cluster_size || *cluster_size < 1u ||
                *cluster_size > 128u ||
                (*cluster_size & (*cluster_size - 1u)) != 0u) {
                _fail("clustered warp reduction requires a constant power-of-two cluster size");
                return nullptr;
            }
            auto kind = reduction_kind(op, true);
            return _componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *type) {
                    return _collectives.clustered_reduce(
                        _builder, value, type, kind,
                        *cluster_size, participants);
                });
        }
        case xir::ThreadGroupOp::QUAD_READ_LANE_AT: {
            if (!require(2u) || result_value == nullptr) { return nullptr; }
            auto *ids = lane_ids();
            auto *source = _builder.CreateOr(
                _builder.CreateAnd(ids, splat_u32(~3u)),
                _builder.CreateAnd(operands[1u], splat_u32(3u)));
            return _componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.read_lane(
                               _builder, value, source, participants)
                        .values;
                });
        }
        case xir::ThreadGroupOp::QUAD_SWAP_X:
        case xir::ThreadGroupOp::QUAD_SWAP_Y:
        case xir::ThreadGroupOp::QUAD_SWAP_DIAGONAL: {
            if (!require(1u) || result_value == nullptr) { return nullptr; }
            auto mask = op == xir::ThreadGroupOp::QUAD_SWAP_X ?
                            1u :
                            (op == xir::ThreadGroupOp::QUAD_SWAP_Y ? 2u : 3u);
            auto *source = _builder.CreateXor(lane_ids(), splat_u32(mask));
            return _componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.read_lane(
                               _builder, value, source, participants)
                        .values;
                });
        }
        case xir::ThreadGroupOp::QUAD_ALL:
        case xir::ThreadGroupOp::QUAD_ANY: {
            if (!require(1u) || result_value == nullptr) { return nullptr; }
            return _collectives.quad_vote(
                _builder, operands[0u],
                op == xir::ThreadGroupOp::QUAD_ALL, participants);
        }
        case xir::ThreadGroupOp::WARP_ROTATE: {
            if (operands.size() != 2u && operands.size() != 3u) {
                _fail("warp rotate has an invalid operand count");
                return nullptr;
            }
            if (result_value == nullptr) { return nullptr; }
            uint32_t cluster_size = 0u;
            if (operands.size() == 3u) {
                auto literal = constant_u32_operand(2u);
                if (!literal) {
                    _fail("warp rotate requires a constant cluster size");
                    return nullptr;
                }
                cluster_size = *literal;
            }
            auto cs = cluster_size == 0u ?
                          _width :
                          std::min<uint32_t>(cluster_size, _width);
            if (cs == 0u) {
                _fail("warp rotate has an invalid rotation width");
                return nullptr;
            }
            auto *ids = lane_ids();
            auto *delta = operands[1u];
            ::llvm::Value *source = nullptr;
            if ((cs & (cs - 1u)) == 0u) {
                auto *base = _builder.CreateAnd(ids, splat_u32(~(cs - 1u)));
                auto *rotated = _builder.CreateAnd(
                    _builder.CreateAdd(ids, delta), splat_u32(cs - 1u));
                source = _builder.CreateOr(base, rotated);
            } else {
                // Non-power-of-two width: keep the modulo rotation exact.
                auto *width_vec = splat_u32(cs);
                auto *base = _builder.CreateMul(
                    _builder.CreateUDiv(ids, width_vec), width_vec);
                auto *rotated = _builder.CreateURem(
                    _builder.CreateAdd(ids, delta), width_vec);
                source = _builder.CreateAdd(base, rotated);
            }
            return _componentwise_unary(
                result_value->type, operands[0u],
                operand_values[0u]->type, true,
                [&](::llvm::Value *value, const Type *) {
                    return _collectives.read_lane(
                               _builder, value, source, participants)
                        .values;
                });
        }
        case xir::ThreadGroupOp::SYNCHRONIZE_SUBGROUP:
            return nullptr;
        // CUDA-only thread-group hardware hints: fail closed with a named
        // rejection instead of treating them as warp collectives.
        case xir::ThreadGroupOp::PREFETCH_L2:
        case xir::ThreadGroupOp::SET_MAX_NREG: {
            std::string message = "Thread-group operation '";
            auto name = xir::to_string(op);
            message.append(name.data(), name.size());
            message += "' is CUDA-only and is not supported by the SIMD backend";
            _fail(std::move(message));
            return nullptr;
        }
        default:
            _fail("Phase-2 LLVM packet codegen encountered a non-warp thread-group operation");
            return nullptr;
    }
}

}// namespace luisa::compute::simd::detail
