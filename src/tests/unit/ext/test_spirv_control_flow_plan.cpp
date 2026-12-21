// Tests for the immutable native-XIR to SPIR-V control-flow plan, including
// physical loop boundaries, native OpPhi forwarding, and Switch layout rules.

#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <spirv-tools/libspirv.hpp>

#include <luisa/luisa-compute.h>
#include <luisa/ast/type_registry.h>
#include <luisa/dsl/dispatch_indirect.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/indexed_branch.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/instructions/switch.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/metadata/reg2mem_spill.h>
#include <luisa/xir/metadata/signature_constraint.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/mem2reg.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/verifier.h>
#include <luisa/core/stl/optional.h>

#include "spirv_codegen/argument_usage.h"
#include "spirv_codegen/call_graph_validation.h"
#include "spirv_codegen/control_flow_optimization.h"
#include "spirv_codegen/optimizer.h"
#include "spirv_codegen/control_flow_plan.h"
#include "spirv_codegen/dialect.h"
#include "spirv_codegen/entry.h"
#include "spirv_codegen/structural_closure.h"
#include "spirv_codegen/utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;

namespace {

using AstBuilder = compute::detail::FunctionBuilder;
using AstValue = const Expression *;

template<typename T, typename Record>
[[nodiscard]] auto output_kernel(Record &&record) {
    auto function = AstBuilder::define_kernel([&] {
        auto b = AstBuilder::current();
        b->set_block_size(make_uint3(32u, 1u, 1u));
        auto out = b->buffer(Type::of<Buffer<T>>());
        auto index = dispatch_id().x.expression();
        record(b, index, [&](AstValue offset, AstValue value) {
            b->call(CallOp::BUFFER_WRITE, {out, offset, value});
        });
    });
    return Kernel<1u, Buffer<T>>{static_cast<luisa::shared_ptr<const AstBuilder>>(function)};
}

[[nodiscard]] auto empty_closure_callable() {
    return AstBuilder::define_callable([] {
        auto b = AstBuilder::current();
        auto empty = Type::structure(4u, {});
        auto u = Type::of<uint>();
        static_cast<void>(b->reference(empty));
        auto acc = b->reference(u);
        static_cast<void>(b->argument(empty));
        auto delta = b->argument(u);
        b->assign(acc, b->binary(u, BinaryOp::ADD, acc, delta));
    });
}

[[nodiscard]] AstValue call_empty_closure(const AstBuilder *callable, AstValue x) {
    auto b = AstBuilder::current();
    auto empty = Type::structure(4u, {});
    auto u = Type::of<uint>();
    auto self = b->local(empty);
    auto by_value = b->local(empty);
    auto acc = b->local(u);
    b->assign(acc, x);
    auto odd = b->binary(u, BinaryOp::BIT_AND, x, b->literal(u, 1u));
    auto cond = b->binary(Type::of<bool>(), BinaryOp::NOT_EQUAL, odd, b->literal(u, 0u));
    auto call = [&](AstValue delta) { b->call(callable->function(), {self, acc, by_value, delta}); };
    auto branch = b->if_(cond);
    b->with(branch->true_branch(), [&] { call(b->literal(u, 17u)); });
    b->with(branch->false_branch(), [&] { call(b->literal(u, 5u)); });
    call(b->binary(u, BinaryOp::ADD, x, b->literal(u, 3u)));
    return acc;
}

[[nodiscard]] auto empty_closure_kernel() {
    auto closure = empty_closure_callable();
    return output_kernel<uint>([&](auto, auto x, auto write) { write(x, call_empty_closure(closure.get(), x)); });
}

[[nodiscard]] auto aggregate_loop_kernel() {
    return output_kernel<uint>([](auto b, auto x, auto write) {
        auto u = Type::of<uint>();
        auto f = Type::of<float>();
        auto v = Type::of<float3>();
        auto inner = Type::structure(16u, {v, u});
        auto outer = Type::structure(16u, {inner, inner, u});
        auto state = b->local(outer);
        auto left_y = [&](AstValue s) { return b->swizzle(f, b->member(v, b->member(inner, s, 0u), 0u), 1u, 1u); };
        auto right_step = [&](AstValue s) { return b->member(u, b->member(inner, s, 1u), 1u); };
        auto tag = [&](AstValue s) { return b->member(u, s, 2u); };
        auto uint_value = [](AstValue e) { return Expr<uint>{e}; };
        auto float_value = [](AstValue e) { return Expr<float>{e}; };
        auto make_state = [&](AstValue y, AstValue step, AstValue t) {
            auto s = b->local(outer);
            b->assign(left_y(s), y);
            b->assign(right_step(s), step);
            b->assign(tag(s), t);
            return s;
        };
        b->assign(state, make_state((cast<float>(uint_value(x)) + 1.f).expression(),
                                    (uint_value(x) + 2u).expression(), b->literal(u, 3u)));
        UInt sum = 0u;
        $for (i, 16u) {
            auto y = def(float_value(left_y(state)));
            auto step = def(uint_value(right_step(state)));
            auto t = def(uint_value(tag(state)));
            $if (((i + uint_value(x)) & 2u) != 0u) {
                auto a = make_state((y + 3.f).expression(), (step + i + 1u).expression(), (t + 5u).expression());
                auto c = make_state((y + 7.f).expression(), (step + 2u).expression(), (t + i).expression());
                auto pred = (step & 1u) != 0u;
                auto next = b->call(outer, CallOp::SELECT, {a, c, pred.expression()});
                auto hold = ((i + step) & 3u) == 0u;
                b->assign(state, b->call(outer, CallOp::SELECT, {next, state, hold.expression()}));
            } $else {
                auto a = make_state((y + 2.f).expression(), (step + 3u).expression(), (t + 1u).expression());
                auto c = make_state((y + 5.f).expression(), (step + i).expression(), (t + 9u).expression());
                auto pred = ((t + i) & 1u) != 0u;
                b->assign(state, b->call(outer, CallOp::SELECT, {a, c, pred.expression()}));
            };
            sum += cast<uint>(float_value(left_y(state))) * 3u + uint_value(right_step(state));
            $if ((i & 1u) == 0u) { sum += uint_value(right_step(state)) + cast<uint>(float_value(left_y(state))); };
        };
        write(x, (sum + 7u * cast<uint>(float_value(left_y(state))) +
                  11u * uint_value(right_step(state)) + uint_value(tag(state))).expression());
    });
}

[[nodiscard]] auto loop_exits_kernel() {
    return Kernel1D{[](BufferUInt out) noexcept {
        auto x = dispatch_id().x;
        UInt sum = 0u;
        $for (i, 8u) {
            $if (i < (x & 7u)) { sum += i + 1u; $continue; }
            $else { sum += 2u * i; $break; };
        };
        out.write(2u * x, sum * 7u + x);
        $for (outer, 4u) {
            $for (inner, 5u) {
                $switch ((x + outer + inner) % 3u) {
                    $case (0u) { sum += inner + 1u; $continue; };
                    $case (1u) { sum += 2u * outer + inner; $continue; };
                    $default { $break; };
                };
                // A switch break exits the selection. Continue arms skip this loop break.
                $break;
            };
            sum += outer + 3u;
        };
        out.write(2u * x + 1u, sum);
    }};
}

[[nodiscard]] KernelFunction *build_aggregate_spill(Module &module) {
    auto kernel = module.create_kernel();
    kernel->set_block_size(make_uint3(32u, 1u, 1u));
    auto f = Type::of<float>();
    auto v = Type::of<float4>();
    auto u = Type::of<uint>();
    auto aggregate = Type::structure(16u, {v, u});
    auto out = kernel->create_resource_argument(Type::of<Buffer<float>>());
    auto zero = module.create_constant_zero(u);
    auto one = module.create_constant_one(u);
    auto constant_uint = [&](uint n) { return module.create_constant(u, &n); };
    XIRBuilder b;
    b.set_insertion_point(kernel->create_body_block());
    auto x = b.call(u, ArithmeticOp::EXTRACT, {module.create_dispatch_id(), zero});
    auto parity = b.call(u, ArithmeticOp::BINARY_BIT_AND, {x, one});
    auto condition = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {parity, zero});
    auto slot = b.alloca_local(aggregate);
    slot->create_metadata<Reg2MemSpillMD>()->set_kind(Reg2MemSpillKind::PHI);
    auto branch = b.if_(condition);
    auto merge = branch->create_merge_block();
    for (auto even : {true, false}) {
        b.set_insertion_point(even ? branch->create_true_block() : branch->create_false_block());
        auto elements = make_float4(1.f, 2.f, even ? 16.f : 32.f, 4.f);
        auto xf = b.static_cast_(f, x);
        auto splat = b.call(v, ArithmeticOp::AGGREGATE, {xf, xf, xf, xf});
        auto vec = b.call(v, ArithmeticOp::BINARY_ADD, {splat, module.create_constant(v, &elements)});
        auto tag = b.call(u, ArithmeticOp::BINARY_ADD, {x, constant_uint(even ? 3u : 7u)});
        b.store(slot, b.call(aggregate, ArithmeticOp::AGGREGATE, {vec, tag}));
        b.br(merge);
    }
    b.set_insertion_point(merge);
    auto vector_address = b.gep(v, slot, {zero});
    auto lane_address = b.gep(f, vector_address, {constant_uint(2u)});
    auto lane = b.load(f, lane_address);
    auto tag = b.load(u, b.gep(u, slot, {one}));
    auto sum = b.call(f, ArithmeticOp::BINARY_ADD, {lane, b.static_cast_(f, tag)});
    b.call(ResourceWriteOp::BUFFER_WRITE, {out, x, sum});
    b.return_void();
    return kernel;
}

void set_environment_variable(const char *name,
                              const char *value) noexcept {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

class ScopedEnvironmentVariable {
private:
    const char *_name;
    luisa::optional<std::string> _previous;

public:
    ScopedEnvironmentVariable(const char *name,
                              const char *value) noexcept
        : _name{name} {
        if (auto previous = std::getenv(name)) {
            _previous.emplace(previous);
        }
        set_environment_variable(name, value);
    }
    ~ScopedEnvironmentVariable() noexcept {
        set_environment_variable(
            _name, _previous ? _previous->c_str() : nullptr);
    }
    ScopedEnvironmentVariable(
        const ScopedEnvironmentVariable &) = delete;
    ScopedEnvironmentVariable &operator=(
        const ScopedEnvironmentVariable &) = delete;
};

[[nodiscard]] size_t count_opcode(
    luisa::span<const uint32_t> words, spv::Op expected) noexcept {
    auto count = size_t{0u};
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = words[offset] >> 16u;
        if (word_count == 0u || word_count > words.size() - offset) {
            break;
        }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        count += opcode == expected ? 1u : 0u;
        offset += word_count;
    }
    return count;
}

[[nodiscard]] luisa::optional<spv::Op> opcode_after_first(
    luisa::span<const uint32_t> words, spv::Op expected) noexcept {
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            return luisa::nullopt;
        }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        auto next = offset + word_count;
        if (opcode == expected) {
            if (next >= words.size()) { return luisa::nullopt; }
            auto next_word_count =
                static_cast<size_t>(words[next] >> 16u);
            if (next_word_count == 0u ||
                next_word_count > words.size() - next) {
                return luisa::nullopt;
            }
            return static_cast<spv::Op>(words[next] & 0xffffu);
        }
        offset = next;
    }
    return luisa::nullopt;
}

[[nodiscard]] bool validates(
    luisa::span<const uint32_t> words) noexcept {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    return tools.Validate(words.data(), words.size());
}

struct SpirvReachableInstructions {
    size_t unreachable_count{0u};
    size_t store_count{0u};
    size_t return_count{0u};
};

[[nodiscard]] luisa::optional<SpirvReachableInstructions>
inspect_reachable_instructions(luisa::span<const uint32_t> words) noexcept {
    struct Block {
        uint32_t function_id{0u};
        luisa::vector<uint32_t> successors;
        SpirvReachableInstructions instructions;
    };
    struct State {
        uint32_t function_id{0u};
        uint32_t block_id{0u};
        bool needs_entry{false};
        std::unordered_map<uint32_t, Block> blocks;
        luisa::vector<uint32_t> entries;
    } state;
    auto parse = [](void *user_data, const spv_parsed_instruction_t *instruction) -> spv_result_t {
        auto &state = *static_cast<State *>(user_data);
        auto opcode = static_cast<spv::Op>(instruction->opcode);
        if (opcode == spv::Op::OpFunction) {
            state.function_id = instruction->result_id;
            state.block_id = 0u;
            state.needs_entry = true;
        } else if (opcode == spv::Op::OpFunctionEnd) {
            state.function_id = 0u;
            state.block_id = 0u;
        } else if (opcode == spv::Op::OpLabel) {
            state.block_id = instruction->result_id;
            state.blocks[state.block_id].function_id = state.function_id;
            if (state.needs_entry) {
                state.entries.emplace_back(state.block_id);
                state.needs_entry = false;
            }
        } else if (state.block_id != 0u) {
            auto &block = state.blocks[state.block_id];
            block.instructions.unreachable_count += opcode == spv::Op::OpUnreachable;
            block.instructions.store_count += opcode == spv::Op::OpStore;
            block.instructions.return_count += opcode == spv::Op::OpReturn || opcode == spv::Op::OpReturnValue;
            if (opcode == spv::Op::OpBranch) {
                block.successors.emplace_back(instruction->words[1u]);
            } else if (opcode == spv::Op::OpBranchConditional) {
                block.successors.emplace_back(instruction->words[2u]);
                block.successors.emplace_back(instruction->words[3u]);
            } else if (opcode == spv::Op::OpSwitch) {
                // Parsed operand offsets account for both 32- and 64-bit case
                // literals. Operand 1 is the default, then every other operand
                // is a case target; merge declarations are not CFG edges.
                for (auto i = uint32_t{1u}; i < instruction->num_operands; i += 2u) {
                    block.successors.emplace_back(instruction->words[instruction->operands[i].offset]);
                }
            }
        }
        return SPV_SUCCESS;
    };
    spvtools::Context context{SPV_ENV_VULKAN_1_2};
    if (spvBinaryParse(context.CContext(), &state, words.data(), words.size(),
                       nullptr, parse, nullptr) != SPV_SUCCESS ||
        state.entries.empty()) {
        return luisa::nullopt;
    }
    // Start at every defined function's first block, so an uncalled function
    // cannot hide a reachable OpUnreachable from this test's oracle either.
    auto pending = state.entries;
    std::unordered_set<uint32_t> visited;
    SpirvReachableInstructions result;
    while (!pending.empty()) {
        auto id = pending.back();
        pending.pop_back();
        if (!visited.emplace(id).second) { continue; }
        auto iter = state.blocks.find(id);
        if (iter == state.blocks.end()) { return luisa::nullopt; }
        auto &block = iter->second;
        result.unreachable_count += block.instructions.unreachable_count;
        result.store_count += block.instructions.store_count;
        result.return_count += block.instructions.return_count;
        for (auto successor : block.successors) {
            auto target = state.blocks.find(successor);
            if (target == state.blocks.end() || target->second.function_id != block.function_id) {
                return luisa::nullopt;
            }
            pending.emplace_back(successor);
        }
    }
    return result;
}

struct SpirvPhiRecord {
    uint32_t result_id{0u};
    uint32_t block_id{0u};
    luisa::vector<std::pair<uint32_t, uint32_t>> incomings;
};

struct SimpleLoopPhiRoutingOracle {
    size_t loop_merge_count{0u};
    size_t header_phi_count{0u};
    size_t header_incoming_count{0u};
    bool entry_incoming_is_initial{false};
    bool continue_incoming_found{false};
    bool continue_incoming_resolves_to_carried{false};
    size_t continue_forwarding_phi_depth{0u};
};

// The hand-built XIR shape below cannot be preserved reliably through the AST
// runtime path. Inspect the exact opt0 binary instead, including the physical
// predecessor IDs and every value carried through the synthetic Phi chain.
[[nodiscard]] SimpleLoopPhiRoutingOracle
inspect_simple_loop_phi_routing(
    luisa::span<const uint32_t> words,
    uint32_t initial_literal,
    uint32_t carried_literal) noexcept {
    SimpleLoopPhiRoutingOracle oracle;
    auto uint_type = uint32_t{0u};
    auto initial = uint32_t{0u};
    auto carried = uint32_t{0u};
    auto current_block = uint32_t{0u};
    auto loop_header = uint32_t{0u};
    auto continue_target = uint32_t{0u};
    luisa::vector<SpirvPhiRecord> phis;
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            return {};
        }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        switch (opcode) {
            case spv::Op::OpTypeInt:
                if (word_count == 4u && words[offset + 2u] == 32u &&
                    words[offset + 3u] == 0u) {
                    uint_type = words[offset + 1u];
                }
                break;
            case spv::Op::OpConstant:
                if (word_count == 4u && words[offset + 1u] == uint_type) {
                    if (words[offset + 3u] == initial_literal) {
                        initial = words[offset + 2u];
                    }
                    if (words[offset + 3u] == carried_literal) {
                        carried = words[offset + 2u];
                    }
                }
                break;
            case spv::Op::OpLabel:
                if (word_count == 2u) {
                    current_block = words[offset + 1u];
                }
                break;
            case spv::Op::OpFunctionEnd:
                current_block = 0u;
                break;
            case spv::Op::OpLoopMerge:
                oracle.loop_merge_count++;
                if (oracle.loop_merge_count == 1u && word_count >= 4u) {
                    loop_header = current_block;
                    continue_target = words[offset + 2u];
                }
                break;
            case spv::Op::OpPhi: {
                if (word_count < 5u || (word_count - 3u) % 2u != 0u) {
                    return {};
                }
                SpirvPhiRecord phi{
                    .result_id = words[offset + 2u],
                    .block_id = current_block};
                phi.incomings.reserve((word_count - 3u) / 2u);
                for (auto operand = size_t{3u}; operand < word_count;
                     operand += 2u) {
                    phi.incomings.emplace_back(
                        words[offset + operand],
                        words[offset + operand + 1u]);
                }
                phis.emplace_back(std::move(phi));
                break;
            }
            default: break;
        }
        offset += word_count;
    }

    auto find_phi = [&](uint32_t result_id) noexcept
        -> const SpirvPhiRecord * {
        auto iter = std::find_if(
            phis.begin(), phis.end(),
            [result_id](auto &&phi) noexcept {
                return phi.result_id == result_id;
            });
        return iter == phis.end() ? nullptr : &*iter;
    };
    auto forwarding_depth = [&](auto &&self, uint32_t value,
                                uint32_t expected,
                                luisa::vector<uint32_t> &active)
        -> luisa::optional<size_t> {
        if (value == expected) { return 0u; }
        if (std::find(active.begin(), active.end(), value) != active.end()) {
            return luisa::nullopt;
        }
        auto *phi = find_phi(value);
        if (phi == nullptr || phi->incomings.empty()) {
            return luisa::nullopt;
        }
        active.emplace_back(value);
        auto depth = size_t{0u};
        for (auto &&incoming_pair : phi->incomings) {
            auto incoming_depth = self(
                self, incoming_pair.first, expected, active);
            if (!incoming_depth) {
                active.pop_back();
                return luisa::nullopt;
            }
            depth = std::max(depth, *incoming_depth);
        }
        active.pop_back();
        return depth + 1u;
    };

    if (oracle.loop_merge_count != 1u || loop_header == 0u ||
        continue_target == 0u || initial == 0u || carried == 0u) {
        return oracle;
    }
    for (auto &&phi : phis) {
        if (phi.block_id != loop_header) { continue; }
        oracle.header_phi_count++;
        oracle.header_incoming_count = phi.incomings.size();
        for (auto &&[value, predecessor] : phi.incomings) {
            if (predecessor == continue_target) {
                oracle.continue_incoming_found = true;
                luisa::vector<uint32_t> active;
                if (auto depth = forwarding_depth(
                        forwarding_depth, value, carried, active)) {
                    oracle.continue_incoming_resolves_to_carried = true;
                    oracle.continue_forwarding_phi_depth = *depth;
                }
            } else if (value == initial) {
                oracle.entry_incoming_is_initial = true;
            }
        }
    }
    return oracle;
}

[[nodiscard]] luisa::vector<uint32_t> first_u32_switch_literals(
    luisa::span<const uint32_t> words) noexcept {
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = words[offset] >> 16u;
        if (word_count == 0u || word_count > words.size() - offset) {
            break;
        }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        if (opcode == spv::Op::OpSwitch) {
            luisa::vector<uint32_t> literals;
            for (auto operand = size_t{3u}; operand + 1u < word_count;
                 operand += 2u) {
                literals.emplace_back(words[offset + operand]);
            }
            return literals;
        }
        offset += word_count;
    }
    return {};
}

[[nodiscard]] lc::spirv::SpirvResult compile_exact_xir(
    luisa::compute::Function kernel, const Module *module) {
    ScopedEnvironmentVariable disable_spirv_optimization{
        "LUISA_SPIRV_OPT_LEVEL", "0"};
    ScopedEnvironmentVariable clear_spirv_pass_override{
        "LUISA_SPIRV_OPT_PASSES", nullptr};
    return lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
        kernel, module, ShaderOption{.enable_cache = false});
}

[[nodiscard]] const lc::spirv::ControlFlowPlan::PhiIncomingPlan *
find_incoming(const lc::spirv::ControlFlowPlan::PhiPlan &plan,
              const BasicBlock *predecessor) noexcept {
    auto iter = std::find_if(
        plan.incomings.begin(), plan.incomings.end(),
        [predecessor](auto &&incoming) noexcept {
            return incoming.predecessor == predecessor;
        });
    return iter == plan.incomings.end() ? nullptr : &*iter;
}

void expect_single_trampoline_to(
    const lc::spirv::ControlFlowPlan &plan,
    lc::spirv::ControlFlowPlan::Target target,
    lc::spirv::ControlFlowPlan::Target continuation) {
    expect(target.kind ==
           lc::spirv::ControlFlowPlan::Target::Kind::SYNTHETIC_BLOCK);
    if (target.kind !=
        lc::spirv::ControlFlowPlan::Target::Kind::SYNTHETIC_BLOCK) {
        return;
    }
    expect(target.synthetic_index < plan.synthetic_blocks().size());
    if (target.synthetic_index >= plan.synthetic_blocks().size()) { return; }
    auto &&synthetic = plan.synthetic_blocks()[target.synthetic_index];
    expect(synthetic.kind ==
           lc::spirv::ControlFlowPlan::SyntheticBlockKind::EDGE_TRAMPOLINE);
    expect(synthetic.continuation == continuation);
}

// One canonical counted loop: `for (phi = 0; phi < trip_count; ++phi)`. The
// body only uses pure arithmetic, so the backend proof may duplicate it.
struct CountedLoopFixture {
    Module module;
    KernelFunction *kernel{nullptr};
    LoopInst *loop{nullptr};
    PhiInst *induction{nullptr};
};

[[nodiscard]] luisa::unique_ptr<CountedLoopFixture>
create_counted_loop(uint32_t trip_count) {
    auto fixture = luisa::make_unique<CountedLoopFixture>();
    auto *kernel = fixture->module.create_kernel();
    auto *value_argument =
        kernel->create_value_argument(Type::of<uint32_t>());
    auto *initial =
        fixture->module.create_constant_zero(Type::of<uint32_t>());
    auto bound_value = uint32_t{trip_count};
    auto *bound =
        fixture->module.create_constant(Type::of<uint32_t>(), &bound_value);
    auto *one = fixture->module.create_constant_one(Type::of<uint32_t>());
    auto *entry = kernel->create_body_block();
    XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *loop = builder.loop();
    auto *prepare = loop->create_prepare_block();
    auto *body = loop->create_body_block();
    auto *update = loop->create_update_block();
    auto *loop_merge = loop->create_merge_block();
    builder.set_insertion_point(prepare);
    auto *induction = builder.phi(Type::of<uint32_t>(), {});
    auto *condition = builder.call(
        Type::of<bool>(), ArithmeticOp::BINARY_LESS,
        {induction, bound});
    builder.cond_br(condition, body, loop_merge);
    builder.set_insertion_point(body);
    static_cast<void>(builder.call(
        Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
        {induction, value_argument}));
    builder.br(update);
    builder.set_insertion_point(update);
    auto *next = builder.call(
        Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {induction, one});
    induction->add_incoming(initial, entry);
    induction->add_incoming(next, update);
    builder.br(prepare);
    builder.set_insertion_point(loop_merge);
    builder.return_void();
    fixture->kernel = kernel;
    fixture->loop = loop;
    fixture->induction = induction;
    return fixture;
}

[[nodiscard]] luisa::vector<uint32_t> loop_merge_controls(
    luisa::span<const uint32_t> words) noexcept {
    luisa::vector<uint32_t> controls;
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            return controls;
        }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
            spv::Op::OpLoopMerge) {
            controls.emplace_back(words[offset + 3u]);
        }
        offset += word_count;
    }
    return controls;
}

template<typename T>
[[nodiscard]] luisa::unique_ptr<CountedLoopFixture>
create_typed_counted_loop(T init_value, T bound_value,
                          ArithmeticOp compare_op,
                          ArithmeticOp step_op, T step_value) {
    auto fixture = luisa::make_unique<CountedLoopFixture>();
    auto *type = Type::of<T>();
    auto *kernel = fixture->module.create_kernel();
    auto *value_argument = kernel->create_value_argument(type);
    auto *initial = fixture->module.create_constant(type, &init_value);
    auto *bound = fixture->module.create_constant(type, &bound_value);
    auto *step = fixture->module.create_constant(type, &step_value);
    auto *entry = kernel->create_body_block();
    XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *loop = builder.loop();
    auto *prepare = loop->create_prepare_block();
    auto *body = loop->create_body_block();
    auto *update = loop->create_update_block();
    auto *loop_merge = loop->create_merge_block();
    builder.set_insertion_point(prepare);
    auto *induction = builder.phi(type, {});
    auto *condition =
        builder.call(Type::of<bool>(), compare_op, {induction, bound});
    builder.cond_br(condition, body, loop_merge);
    builder.set_insertion_point(body);
    static_cast<void>(builder.call(
        type, ArithmeticOp::BINARY_ADD, {induction, value_argument}));
    builder.br(update);
    builder.set_insertion_point(update);
    auto *next = builder.call(type, step_op, {induction, step});
    induction->add_incoming(initial, entry);
    induction->add_incoming(next, update);
    builder.br(prepare);
    builder.set_insertion_point(loop_merge);
    builder.return_void();
    fixture->kernel = kernel;
    fixture->loop = loop;
    fixture->induction = induction;
    return fixture;
}

// The canonical single-exit header shapes a `SimpleLoopInst` may present.
enum class SimpleLoopHeaderShape {
    // `cond_br %condition, %continue, %merge`, i.e. `condition` is the continue
    // predicate.
    BRANCH_CONDITIONAL,
    // `if (!(i != bound)) break;`, the `$while` shape with a pealed bit-not.
    IF_NEGATED_NOT_EQUAL,
    // Same `$while` shape after CFG simplification folds the empty false arm
    // directly into `if_merge` (`false_block == if_merge`, `continue body`).
    IF_NEGATED_NOT_EQUAL_FOLDED_MERGE,
    // `if (i == bound) break;`, the `$while` shape with a direct comparison.
    IF_EQUAL,
};

struct SimpleLoopFixture {
    Module module;
    KernelFunction *kernel{nullptr};
    SimpleLoopInst *loop{nullptr};
    PhiInst *induction{nullptr};
    const Type *type{nullptr};
    Value *bound{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *merge{nullptr};
};

// `while (i != bound) { }` as a canonical single-exit `SimpleLoopInst`: the
// induction Phi lives in the loop header block, exactly one latch closes the
// loop, and the only exit is the loop merge. `relation` is the *continue*
// comparison; the header shape decides how it is spelled.
[[nodiscard]] luisa::unique_ptr<SimpleLoopFixture>
create_simple_counted_loop(SimpleLoopHeaderShape shape,
                           ArithmeticOp relation, uint32_t bound_value,
                           bool with_early_exit = false) {
    auto fixture = luisa::make_unique<SimpleLoopFixture>();
    auto *kernel = fixture->module.create_kernel();
    auto *type = Type::of<uint32_t>();
    auto *value_argument = kernel->create_value_argument(type);
    auto *initial = fixture->module.create_constant_zero(type);
    auto *bound = fixture->module.create_constant(type, &bound_value);
    auto *one = fixture->module.create_constant_one(type);
    auto *entry = kernel->create_body_block();
    XIRBuilder builder;
    builder.set_insertion_point(entry);
    auto *loop = builder.simple_loop();
    auto *body = loop->create_body_block();
    auto *merge = loop->create_merge_block();
    builder.set_insertion_point(body);
    auto *induction = builder.phi(type, {});
    Value *condition = nullptr;
    switch (shape) {
        case SimpleLoopHeaderShape::BRANCH_CONDITIONAL:
            condition = builder.call(
                Type::of<bool>(), relation, {induction, bound});
            break;
        case SimpleLoopHeaderShape::IF_NEGATED_NOT_EQUAL:
        case SimpleLoopHeaderShape::IF_NEGATED_NOT_EQUAL_FOLDED_MERGE: {
            // `i != bound` is the continue predicate, so the header branch tests
            // its negation.
            auto *comparison = builder.call(
                Type::of<bool>(), relation, {induction, bound});
            condition = builder.call(
                Type::of<bool>(), ArithmeticOp::UNARY_BIT_NOT, {comparison});
            break;
        }
        case SimpleLoopHeaderShape::IF_EQUAL:
            condition = builder.call(
                Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {induction, bound});
            break;
    }
    BasicBlock *continue_entry = nullptr;
    if (shape == SimpleLoopHeaderShape::BRANCH_CONDITIONAL) {
        continue_entry = kernel->create_basic_block();
        builder.cond_br(condition, continue_entry, merge);
    } else if (shape == SimpleLoopHeaderShape::IF_NEGATED_NOT_EQUAL_FOLDED_MERGE) {
        auto *if_inst = builder.if_(condition);
        auto *exit_arm = if_inst->create_true_block();
        auto *if_merge = if_inst->create_merge_block();
        if_inst->set_false_target(if_merge);
        builder.set_insertion_point(exit_arm);
        builder.break_(merge);
        continue_entry = if_merge;
    } else {
        auto *if_inst = builder.if_(condition);
        auto *exit_arm = if_inst->create_true_block();
        auto *passthrough_arm = if_inst->create_false_block();
        auto *if_merge = if_inst->create_merge_block();
        builder.set_insertion_point(exit_arm);
        builder.break_(merge);
        builder.set_insertion_point(passthrough_arm);
        builder.br(if_merge);
        continue_entry = if_merge;
    }
    builder.set_insertion_point(continue_entry);
    static_cast<void>(builder.call(
        type, ArithmeticOp::BINARY_ADD, {induction, value_argument}));
    BasicBlock *latch = continue_entry;
    if (with_early_exit) {
        // A `if (...) break;` inside the body: legal XIR, but a second way out
        // of the loop that an unrolled body cannot represent.
        auto *exit_stub = kernel->create_basic_block();
        latch = kernel->create_basic_block();
        auto *exit_condition = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {bound, bound});
        builder.cond_br(exit_condition, exit_stub, latch);
        builder.set_insertion_point(exit_stub);
        builder.break_(merge);
        builder.set_insertion_point(latch);
    }
    auto *next = builder.call(
        type, ArithmeticOp::BINARY_ADD, {induction, one});
    induction->add_incoming(initial, entry);
    induction->add_incoming(next, latch);
    builder.br(body);
    builder.set_insertion_point(merge);
    builder.return_void();
    fixture->kernel = kernel;
    fixture->loop = loop;
    fixture->induction = induction;
    fixture->type = type;
    fixture->bound = bound;
    fixture->body = body;
    fixture->merge = merge;
    return fixture;
}

// Named interface variables whose `OpName` starts with `prefix`. Buffer
// properties are named `_buf_<ast-uid>`, so a prefix match keeps these checks
// independent of the exact AST variable numbering of a fixture.
[[nodiscard]] luisa::vector<std::pair<luisa::string, uint32_t>>
spirv_named_variables_with_prefix(
    luisa::span<const uint32_t> words,
    luisa::string_view prefix) noexcept {
    luisa::vector<std::pair<luisa::string, uint32_t>> result;
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            break;
        }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        if (opcode == spv::Op::OpName && word_count >= 3u) {
            auto *bytes = reinterpret_cast<const char *>(
                words.data() + offset + 2u);
            auto capacity = (word_count - 2u) * sizeof(uint32_t);
            auto length = size_t{0u};
            while (length < capacity && bytes[length] != '\0') {
                ++length;
            }
            luisa::string_view name{bytes, length};
            if (name.size() >= prefix.size() &&
                name.substr(0u, prefix.size()) == prefix) {
                result.emplace_back(
                    luisa::string{name}, words[offset + 1u]);
            }
        }
        offset += word_count;
    }
    return result;
}

[[nodiscard]] bool spirv_variable_has_decoration(
    luisa::span<const uint32_t> words, uint32_t id,
    spv::Decoration decoration) noexcept {
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            break;
        }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        if (opcode == spv::Op::OpDecorate && word_count >= 3u &&
            words[offset + 1u] == id &&
            words[offset + 2u] ==
                static_cast<uint32_t>(decoration)) {
            return true;
        }
        offset += word_count;
    }
    return false;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "spirv_plan_function_entry_boundary_is_testable"_test = [] {
        Module valid_module;
        auto *valid_function =
            valid_module.create_callable(Type::of<int32_t>());
        auto *valid_entry = valid_function->create_body_block();
        auto *one = valid_module.create_constant_one(Type::of<int32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(valid_entry);
        builder.return_(one);
        auto valid =
            lc::spirv::ControlFlowPlan::validate_function_entry_boundary(
                valid_function);
        expect(valid.succeeded());
        expect(valid.logical_predecessor_count == 0u);
        expect(valid.phi_count == 0u);
        auto valid_plan =
            lc::spirv::ControlFlowPlan::create(valid_function);
        expect(valid_plan.block(valid_entry).has_role(lc::spirv::ControlFlowPlan::BlockRole::FUNCTION_ENTRY));

        // Generic XIR can represent a cyclic body entry, but the body is bound
        // to the backend-owned first SPIR-V block (or the kernel prologue's
        // continuation), so both the predecessor and OpPhi are illegal at this
        // narrower handoff.
        Module invalid_module;
        auto *invalid_function =
            invalid_module.create_callable(Type::of<int32_t>());
        auto *invalid_entry = invalid_function->create_body_block();
        auto *latch = invalid_function->create_basic_block();
        auto *initial =
            invalid_module.create_constant_one(Type::of<int32_t>());
        builder.set_insertion_point(invalid_entry);
        builder.phi(Type::of<int32_t>(), {{initial, latch}});
        builder.br(latch);
        builder.set_insertion_point(latch);
        builder.br(invalid_entry);
        auto invalid =
            lc::spirv::ControlFlowPlan::validate_function_entry_boundary(
                invalid_function);
        expect(!invalid.succeeded());
        expect(invalid.logical_predecessor_count == 1u);
        expect(invalid.phi_count == 1u);

        // A true orphan is not part of the emitted executable/structural
        // closure. Its dead edge must not make codegen legality depend on an
        // optional DCE pass.
        Module orphan_module;
        auto *orphan_function =
            orphan_module.create_callable(Type::of<int32_t>());
        auto *orphan_entry = orphan_function->create_body_block();
        auto *orphan = orphan_function->create_basic_block();
        auto *orphan_one =
            orphan_module.create_constant_one(Type::of<int32_t>());
        builder.set_insertion_point(orphan_entry);
        builder.return_(orphan_one);
        builder.set_insertion_point(orphan);
        builder.br(orphan_entry);
        expect(xir_verify_module(&orphan_module).succeeded());
        auto orphan_boundary =
            lc::spirv::ControlFlowPlan::validate_function_entry_boundary(
                orphan_function);
        expect(orphan_boundary.succeeded());
        auto orphan_plan =
            lc::spirv::ControlFlowPlan::create(orphan_function);
        expect(orphan_plan.blocks().size() == 1u);
        expect(orphan_plan.blocks().front().block == orphan_entry);
    };

    "spirv_structural_closure_follows_raw_indexed_branch_edges"_test = [] {
        Module module;
        auto *function = module.create_kernel();
        auto *selector =
            function->create_value_argument(Type::of<uint32_t>());
        auto *entry = function->create_body_block();
        auto *default_block = function->create_basic_block();
        auto *case_block = function->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *indexed = builder.indexed_branch(selector);
        indexed->set_default_block(default_block);
        indexed->add_case(7u, case_block);
        builder.set_insertion_point(default_block);
        builder.return_void();
        builder.set_insertion_point(case_block);
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        auto closure =
            lc::spirv::plan_spirv_codegen_structural_closure(function);
        expect(closure.succeeded());
        expect(closure.ordinary_block_count == 3u);
        for (auto *block : {entry, default_block, case_block}) {
            expect(std::find(closure.blocks.begin(), closure.blocks.end(),
                             block) != closure.blocks.end());
        }

        // IndexedBranch is deliberately a raw-CFG instruction. Planning must
        // see its executable edges, while the final native SPIR-V boundary
        // remains fail-closed until restructure_cfg rebuilds a Switch merge.
        expect(!lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                    .succeeded());
    };

    "spirv_raw_conditional_may_exit_directly_to_enclosing_selection_merge"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *output = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *zero =
            module.create_constant_zero(Type::of<uint32_t>());
        auto *one =
            module.create_constant_one(Type::of<uint32_t>());
        const uint32_t two_value = 2u;
        const uint32_t three_value = 3u;
        auto *two = module.create_constant(
            Type::of<uint32_t>(), &two_value);
        auto *three = module.create_constant(
            Type::of<uint32_t>(), &three_value);
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *outer = builder.if_(condition);
        auto *raw_header = outer->create_true_block();
        auto *outer_false = outer->create_false_block();
        auto *outer_merge = outer->create_merge_block();
        auto *nested_header = kernel->create_basic_block();

        builder.set_insertion_point(raw_header);
        auto *raw_guard = builder.cond_br(
            condition, nested_header, outer_merge);
        builder.set_insertion_point(nested_header);
        auto *nested = builder.if_(condition);
        auto *nested_true = nested->create_true_block();
        auto *nested_false = nested->create_false_block();
        auto *nested_merge = nested->create_merge_block();
        builder.set_insertion_point(nested_true);
        builder.call(ResourceWriteOp::BUFFER_WRITE,
                     {output, zero, one});
        builder.br(nested_merge);
        builder.set_insertion_point(nested_false);
        builder.call(ResourceWriteOp::BUFFER_WRITE,
                     {output, zero, two});
        builder.br(nested_merge);
        builder.set_insertion_point(nested_merge);
        builder.br(outer_merge);
        builder.set_insertion_point(outer_false);
        builder.call(ResourceWriteOp::BUFFER_WRITE,
                     {output, zero, three});
        builder.br(outer_merge);
        builder.set_insertion_point(outer_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module,
                   {.require_unique_merge_blocks = true})
                   .succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(
                   &module)
                   .succeeded());
        auto validation = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(kernel);
        expect(validation.succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto &&targets =
            plan.conditional_branch_targets(raw_guard);
        expect(targets[0u] ==
               lc::spirv::ControlFlowPlan::Target::xir(
                   nested_header));
        expect(targets[1u] ==
               lc::spirv::ControlFlowPlan::Target::xir(
                   outer_merge));

        Kernel1D ast_kernel = [](BufferUInt, Bool) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        auto words = luisa::span{compiled.spv_bin};
        expect(validates(words));
        auto selection_merge_count =
            count_opcode(words, spv::Op::OpSelectionMerge);
        auto conditional_branch_count =
            count_opcode(words, spv::Op::OpBranchConditional);
        expect(selection_merge_count >= 2u);
        expect(conditional_branch_count ==
               selection_merge_count + 1u)
            << "the residual parent-boundary guard must emit only "
               "OpBranchConditional, without fabricating a third selection; "
            << "selection merges=" << selection_merge_count
            << ", conditional branches=" << conditional_branch_count;
    };

    "spirv_raw_conditional_cannot_treat_post_merge_role_as_boundary"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *selection = builder.if_(condition);
        auto *true_block = selection->create_true_block();
        auto *false_block = selection->create_false_block();
        auto *merge = selection->create_merge_block();
        auto *post_merge = kernel->create_basic_block();
        auto *exit = kernel->create_basic_block();
        builder.set_insertion_point(true_block);
        builder.br(merge);
        builder.set_insertion_point(false_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.br(post_merge);
        builder.set_insertion_point(post_merge);
        builder.cond_br(condition, merge, exit);
        builder.set_insertion_point(exit);
        builder.return_void();

        expect(xir_verify_module(
                   &module,
                   {.require_unique_merge_blocks = true})
                   .succeeded());
        auto validation = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(kernel);
        expect(!validation.planning_succeeded());
        expect(validation.planning_diagnostic.find(
                   "raw ConditionalBranch") !=
               luisa::string::npos)
            << "a merge role is a boundary only for sources inside its "
               "owner construct, never globally";
    };

    "spirv_plan_physical_loop_boundary_rejects_post_merge_backedge"_test = [] {
        using Facts =
            lc::spirv::ControlFlowPlan::PhysicalLoopPredecessorFacts;
        auto valid_predecessors = std::array{
            Facts{.dominated_by_header = false},
            Facts{.dominated_by_header = true,
                  .dominated_by_continue_target = true,
                  .dominated_by_merge_target = false}};
        auto valid =
            lc::spirv::ControlFlowPlan::validate_physical_loop_boundary(
                luisa::span<const Facts>{valid_predecessors.data(),
                                         valid_predecessors.size()});
        expect(valid.succeeded());
        expect(valid.entry_edge_count == 1u);
        expect(valid.backedge_edge_count == 1u);

        // Merely being dominated by P makes this a natural backedge. It is not
        // a legal SPIR-V backedge when it comes from after the declared merge
        // instead of from the declared continue construct.
        auto post_merge_predecessors = std::array{
            Facts{.dominated_by_header = false},
            Facts{.dominated_by_header = true,
                  .dominated_by_continue_target = false,
                  .dominated_by_merge_target = true}};
        auto post_merge =
            lc::spirv::ControlFlowPlan::validate_physical_loop_boundary(
                luisa::span<const Facts>{post_merge_predecessors.data(),
                                         post_merge_predecessors.size()});
        expect(!post_merge.succeeded());
        expect(post_merge.entry_edge_count == 1u);
        expect(post_merge.backedge_edge_count == 1u);
        expect(!post_merge.backedge_dominated_by_continue_target);
        expect(post_merge.backedge_dominated_by_merge_target);

        // Exercise the same classifier through the planner's resolved physical
        // graph. The declared update flows into the declared merge, and a block
        // after that merge branches back to prepare. This has exactly one
        // natural backedge, but it is outside the SPIR-V continue construct.
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        auto *after_merge = kernel->create_basic_block();
        builder.set_insertion_point(prepare);
        builder.cond_br(condition, body, merge);
        builder.set_insertion_point(body);
        builder.br(update);
        builder.set_insertion_point(update);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.br(after_merge);
        builder.set_insertion_point(after_merge);
        builder.br(prepare);
        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto graph_validation = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(kernel);
        expect(!graph_validation.succeeded());
        expect(graph_validation.loops.size() == 1u);
        if (graph_validation.loops.size() == 1u) {
            auto &&invalid_loop = graph_validation.loops.front();
            expect(!invalid_loop.succeeded());
            expect(invalid_loop.entry_edge_count == 1u);
            expect(invalid_loop.backedge_edge_count == 1u);
            expect(!invalid_loop.backedge_dominated_by_continue_target);
            expect(invalid_loop.backedge_dominated_by_merge_target);
        }
        expect(!lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                    .succeeded());
    };

    "spirv_plan_physical_loop_boundary_reports_missing_explicit_backedge"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        builder.set_insertion_point(prepare);
        builder.cond_br(condition, body, merge);
        builder.set_insertion_point(body);
        builder.break_(merge);
        // The declared continue role exists and is well-formed, but no
        // reachable path enters it. The query must report the missing physical
        // backedge rather than asserting on role reachability.
        builder.set_insertion_point(update);
        builder.br(prepare);
        builder.set_insertion_point(merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module,
                   {.require_unique_merge_blocks = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        auto validation = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(kernel);
        expect(!validation.succeeded());
        expect(validation.loops.size() == 1u);
        if (validation.loops.size() == 1u) {
            auto &&invalid_loop = validation.loops.front();
            expect(!invalid_loop.succeeded());
            expect(invalid_loop.entry_edge_count == 1u);
            expect(invalid_loop.backedge_edge_count == 0u);
            expect(!invalid_loop.backedge_dominated_by_continue_target);
            expect(!invalid_loop.backedge_dominated_by_merge_target);
        }
        auto dialect =
            lc::spirv::validate_spirv_xir_codegen_dialect(&module);
        expect(!dialect.succeeded())
            << "the nonfatal codegen boundary must reject the missing physical backedge before ControlFlowPlan::create";
    };

    "spirv_plan_rejects_global_backedge_without_physical_loop_header"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *entry = kernel->create_body_block();
        auto *header = kernel->create_basic_block();
        auto *latch = kernel->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.br(header);
        builder.set_insertion_point(header);
        builder.br(latch);
        builder.set_insertion_point(latch);
        builder.br(header);

        expect(xir_verify_module(&module).succeeded());
        auto validation = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(kernel);
        expect(!validation.planning_succeeded());
        expect(validation.planning_diagnostic.find(
                   "physical backedge") != luisa::string::npos)
            << "the backend must audit every dominance backedge, including "
               "cycles that are absent from all declared loop predecessor "
               "sets";
    };

    "spirv_plan_simple_loop_boundary_rejects_external_body_entry"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;

        // Both arms eventually execute the logical SimpleLoop body. Only the
        // true arm passes through the SimpleLoop owner; the false arm is an
        // illegal external entry. Physical edge normalization redirects that
        // false-arm edge to the synthetic continue block, so the synthetic
        // loop header has two entry edges and no header-dominated backedge.
        builder.set_insertion_point(entry);
        auto *outer = builder.if_(condition);
        auto *loop_owner = outer->create_true_block();
        auto *bypass = outer->create_false_block();
        auto *outer_merge = outer->create_merge_block();

        builder.set_insertion_point(loop_owner);
        auto *loop = builder.simple_loop();
        auto *body = loop->create_body_block();
        auto *loop_merge = loop->create_merge_block();
        builder.set_insertion_point(body);
        builder.br(loop_merge);
        builder.set_insertion_point(loop_merge);
        builder.br(outer_merge);
        builder.set_insertion_point(bypass);
        builder.br(body);
        builder.set_insertion_point(outer_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module,
                   {.require_unique_merge_blocks = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded())
            << "generic XIR permits the external body edge; the SPIR-V "
               "physical-boundary validator must reject it";
        auto validation = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(kernel);
        expect(!validation.succeeded());
        expect(validation.loops.size() == 1u);
        if (validation.loops.size() == 1u) {
            auto &&invalid_loop = validation.loops.front();
            expect(!invalid_loop.succeeded());
            expect(invalid_loop.reachable_predecessor_count == 2u);
            expect(invalid_loop.entry_edge_count == 2u);
            expect(invalid_loop.backedge_edge_count == 0u);
            expect(!invalid_loop.backedge_dominated_by_continue_target);
            expect(!invalid_loop.backedge_dominated_by_merge_target);
        }
        expect(!lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                    .succeeded());
    };

    "spirv_recovers_aggregate_spill_with_nested_geps"_test = [] {
        Module module;
        static_cast<void>(build_aggregate_spill(module));
        expect(xir_verify_module(&module).succeeded());
        expect(audit_reg2mem_spills_on_module(&module).remaining_phi_spill_count == 1u);
        auto pipeline = spirv::create_spirv_codegen_post_restructure_pipeline();
        auto stats = pipeline.run(&module);
        auto recovery = std::ranges::find_if(stats.records, [](auto &record) { return record.name == "recover-aggregate-spills"; });
        expect(recovery != stats.records.end() && recovery->changed);
        expect(audit_reg2mem_spills_on_module(&module).succeeded());
        expect(xir_verify_module(&module).succeeded());
        Kernel1D ast = [](BufferFloat) noexcept { set_block_size(32u); };
        auto compiled = compile_exact_xir(ast.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
        expect(count_opcode(compiled.spv_bin, spv::Op::OpPhi) >= 1u);
    };

    "spirv_if_uses_dead_merge_and_preserves_live_successor"_test = [] {
        using Plan = lc::spirv::ControlFlowPlan;
        Module module;
        auto kernel = module.create_kernel();
        auto u = Type::of<uint>();
        auto out = kernel->create_resource_argument(Type::of<Buffer<uint>>());
        auto cond = kernel->create_value_argument(Type::of<bool>());
        auto input = kernel->create_value_argument(u);
        XIRBuilder b;
        b.set_insertion_point(kernel->create_body_block());
        auto loop = b.loop();
        auto prepare = loop->create_prepare_block();
        auto body = loop->create_body_block();
        auto update = loop->create_update_block();
        auto loop_merge = loop->create_merge_block();
        b.set_insertion_point(prepare);
        b.br(body);
        b.set_insertion_point(update);
        b.br(prepare);
        b.set_insertion_point(body);
        auto branch = b.if_(cond);
        auto live = branch->create_merge_block();
        b.set_insertion_point(branch->create_true_block());
        b.continue_(update);
        b.set_insertion_point(branch->create_false_block());
        b.break_(loop_merge);
        b.set_insertion_point(loop_merge);
        auto exit = b.br(live);
        b.set_insertion_point(live);
        auto scale = 7u;
        auto result = b.call(u, ArithmeticOp::BINARY_MUL, {input, module.create_constant(u, &scale)});
        b.call(ResourceWriteOp::BUFFER_WRITE, {out, module.create_constant_zero(u), result});
        b.return_void();
        expect(xir_verify_module(&module).succeeded());
        auto plan = Plan::create(kernel);
        auto merge = plan.if_region(branch).merge_target;
        expect(merge.kind == Plan::Target::Kind::SYNTHETIC_BLOCK);
        if (merge.kind == Plan::Target::Kind::SYNTHETIC_BLOCK) {
            expect(plan.synthetic_blocks()[merge.synthetic_index].kind == Plan::SyntheticBlockKind::DEAD_SELECTION_MERGE);
        }
        expect(plan.edge_target(exit) == Plan::Target::xir(live));
        Kernel1D ast = [](BufferUInt, Bool, UInt) noexcept {};
        kernel->set_block_size(ast.function()->function().block_size());
        auto compiled = compile_exact_xir(ast.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
        expect(count_opcode(compiled.spv_bin, spv::Op::OpIMul) >= 1u);
        expect(count_opcode(compiled.spv_bin, spv::Op::OpStore) >= 1u);
    };

    "spirv_aggregate_loop_closure_and_nested_exits"_test = [] {
        auto validate = [](const auto &ast) {
            for (auto optimize : {false, true}) {
                ScopedEnvironmentVariable level{"LUISA_SPIRV_OPT_LEVEL", optimize ? "2" : "0"};
                ScopedEnvironmentVariable preset{"LUISA_SPIRV_OPT_PASSES", nullptr};
                auto result = lc::spirv::SpirvCodegenEntry::compile_spirv(
                    ast.function()->function(), ShaderOption{.enable_cache = false, .enable_driver_optimization = optimize});
                expect(validates(luisa::span{result.spv_bin}));
            }
        };
        validate(aggregate_loop_kernel());
        validate(empty_closure_kernel());
        validate(loop_exits_kernel());
    };

    "spirv_switch_uses_dead_merge_when_its_logical_merge_follows_the_loop"_test = [] {
        using Plan = lc::spirv::ControlFlowPlan;
        Module module;
        auto kernel = module.create_kernel();
        auto selector = kernel->create_value_argument(Type::of<uint>());
        XIRBuilder b;
        b.set_insertion_point(kernel->create_body_block());
        auto loop = b.loop();
        auto body = loop->create_body_block();
        auto update = loop->create_update_block();
        auto loop_merge = loop->create_merge_block();
        b.set_insertion_point(loop->create_prepare_block());
        b.br(body);
        b.set_insertion_point(update);
        b.br(loop->prepare_block());
        b.set_insertion_point(body);
        auto selection = b.switch_(selector);
        auto selection_merge = selection->create_merge_block();
        auto continue_case = kernel->create_basic_block();
        selection->add_case(1u, continue_case);
        b.set_insertion_point(continue_case);
        b.continue_(update);
        b.set_insertion_point(selection->create_default_block());
        b.br(loop_merge);
        b.set_insertion_point(loop_merge);
        auto exit = b.br(selection_merge);
        b.set_insertion_point(selection_merge);
        b.return_void();

        expect(xir_verify_module(&module).succeeded());
        auto plan = Plan::create(kernel);
        auto merge_target = plan.switch_region(selection).merge_target;
        expect(merge_target.kind == Plan::Target::Kind::SYNTHETIC_BLOCK);
        expect(plan.synthetic_blocks()[merge_target.synthetic_index].kind == Plan::SyntheticBlockKind::DEAD_SELECTION_MERGE);
        expect(plan.edge_target(exit) == Plan::Target::xir(selection_merge));

        Kernel1D ast_kernel = [](UInt) noexcept {};
        kernel->set_block_size(ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(ast_kernel.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
    };

    "spirv_nested_switch_exits_preserve_outer_continuation"_test = [] {
        using Plan = lc::spirv::ControlFlowPlan;
        Module module;
        auto kernel = module.create_kernel();
        auto u = Type::of<uint>();
        auto out = kernel->create_resource_argument(Type::of<Buffer<uint>>());
        auto selector = kernel->create_value_argument(u);
        auto zero = module.create_constant_zero(u);
        auto one = module.create_constant_one(u);
        XIRBuilder b;
        b.set_insertion_point(kernel->create_body_block());
        auto outer = b.loop();
        auto outer_body = outer->create_body_block();
        auto outer_update = outer->create_update_block();
        auto outer_merge = outer->create_merge_block();
        auto outer_prepare = outer->create_prepare_block();
        b.set_insertion_point(outer_prepare);
        b.br(outer_body);
        b.set_insertion_point(outer_update);
        b.br(outer_prepare);
        b.set_insertion_point(outer_body);
        auto inner = b.loop();
        auto inner_body = inner->create_body_block();
        auto inner_update = inner->create_update_block();
        auto inner_merge = inner->create_merge_block();
        auto inner_prepare = inner->create_prepare_block();
        b.set_insertion_point(inner_prepare);
        b.br(inner_body);
        b.set_insertion_point(inner_update);
        b.br(inner_prepare);
        b.set_insertion_point(inner_body);
        auto sw = b.switch_(selector);
        auto next_outer = sw->create_merge_block();
        auto again = kernel->create_basic_block();
        sw->add_case(1u, again);
        b.set_insertion_point(again);
        b.continue_(inner_update);
        b.set_insertion_point(sw->create_default_block());
        // A BreakInst here names the nearest selection, not the inner loop.
        b.br(inner_merge);
        b.set_insertion_point(inner_merge);
        auto exit = b.br(next_outer);
        b.set_insertion_point(next_outer);
        b.call(ResourceWriteOp::BUFFER_WRITE, {out, zero, b.call(u, ArithmeticOp::BINARY_ADD, {selector, one})});
        auto repeat = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL, {selector, zero});
        b.cond_br(repeat, outer_update, outer_merge);
        b.set_insertion_point(outer_merge);
        b.return_void();

        expect(xir_verify_module(&module).succeeded());
        auto plan = Plan::create(kernel);
        auto merge = plan.switch_region(sw).merge_target;
        expect(merge.kind == Plan::Target::Kind::SYNTHETIC_BLOCK);
        if (merge.kind == Plan::Target::Kind::SYNTHETIC_BLOCK) {
            expect(plan.synthetic_blocks()[merge.synthetic_index].kind == Plan::SyntheticBlockKind::DEAD_SELECTION_MERGE);
        }
        expect(plan.edge_target(exit) == Plan::Target::xir(next_outer));
        Kernel1D ast = [](BufferUInt, UInt) noexcept {};
        kernel->set_block_size(ast.function()->function().block_size());
        auto compiled = compile_exact_xir(ast.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
        expect(count_opcode(compiled.spv_bin, spv::Op::OpLoopMerge) == 2u);
    };

    "spirv_plan_separates_selection_merge_from_loop_update"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition = kernel->create_value_argument(Type::of<bool>());
        auto *lhs = kernel->create_value_argument(Type::of<int32_t>());
        auto *rhs = kernel->create_value_argument(Type::of<int32_t>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *loop_merge = loop->create_merge_block();

        builder.set_insertion_point(prepare);
        builder.cond_br(condition, body, loop_merge);
        builder.set_insertion_point(body);
        auto *selection = builder.if_(condition);
        auto *true_block = selection->create_true_block();
        auto *false_block = selection->create_false_block();
        selection->set_merge_block(update);
        builder.set_insertion_point(true_block);
        auto *true_exit = builder.br(update);
        builder.set_insertion_point(false_block);
        auto *false_exit = builder.br(update);
        builder.set_insertion_point(update);
        auto *phi = builder.phi(
            Type::of<int32_t>(),
            {{lhs, true_block}, {rhs, false_block}});
        builder.br(prepare);
        builder.set_insertion_point(loop_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto update_target =
            lc::spirv::ControlFlowPlan::Target::xir(update);
        auto &&selection_region = plan.if_region(selection);
        expect_single_trampoline_to(
            plan, selection_region.merge_target, update_target);
        expect(plan.edge_target(true_exit) ==
               selection_region.merge_target);
        expect(plan.edge_target(false_exit) ==
               selection_region.merge_target);
        expect(plan.loop_region(loop).continue_target == update_target)
            << "OpLoopMerge must retain the intrinsic update block";
        expect(plan.loop_region(loop).physical_header_predecessor_count == 2u);
        expect(plan.loop_region(loop).physical_boundary.succeeded());
        expect(plan.loop_region(loop)
                   .physical_boundary
                   .backedge_dominated_by_continue_target);
        expect(!plan.loop_region(loop)
                    .physical_boundary
                    .backedge_dominated_by_merge_target);

        auto &&phi_plan = plan.phi_plan(phi);
        expect(phi_plan.result_target == update_target);
        for (auto *predecessor : {true_block, false_block}) {
            auto *incoming = find_incoming(phi_plan, predecessor);
            expect(incoming != nullptr);
            if (incoming != nullptr) {
                expect(incoming->forwarding_synthetic_indices.size() == 1u);
                expect(incoming->forwarding_synthetic_indices.front() ==
                       selection_region.merge_target.synthetic_index);
            }
        }
    };

    "spirv_plan_separates_selection_merge_from_loop_prepare"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition = kernel->create_value_argument(Type::of<bool>());
        auto *initial = kernel->create_value_argument(Type::of<int32_t>());
        auto *lhs = kernel->create_value_argument(Type::of<int32_t>());
        auto *rhs = kernel->create_value_argument(Type::of<int32_t>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *loop_merge = loop->create_merge_block();

        builder.set_insertion_point(prepare);
        auto *phi = builder.phi(
            Type::of<int32_t>(),
            {{initial, entry}});
        builder.cond_br(condition, body, loop_merge);
        builder.set_insertion_point(body);
        builder.br(update);
        builder.set_insertion_point(update);
        auto *selection = builder.if_(condition);
        auto *true_block = selection->create_true_block();
        auto *false_block = selection->create_false_block();
        selection->set_merge_block(prepare);
        builder.set_insertion_point(true_block);
        auto *true_exit = builder.br(prepare);
        builder.set_insertion_point(false_block);
        auto *false_exit = builder.br(prepare);
        phi->add_incoming(lhs, true_block);
        phi->add_incoming(rhs, false_block);
        builder.set_insertion_point(loop_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto prepare_target =
            lc::spirv::ControlFlowPlan::Target::xir(prepare);
        auto &&loop_region = plan.loop_region(loop);
        auto &&selection_region = plan.if_region(selection);
        expect(loop_region.entry_target == prepare_target)
            << "loop entry must not be stolen by a nested selection merge";
        expect(loop_region.physical_header_predecessor_count == 2u)
            << "the structured continue region must coalesce to one backedge";
        expect(loop_region.physical_boundary.succeeded());
        expect_single_trampoline_to(
            plan, selection_region.merge_target, prepare_target);
        expect(plan.edge_target(true_exit) ==
               selection_region.merge_target);
        expect(plan.edge_target(false_exit) ==
               selection_region.merge_target);

        auto &&phi_plan = plan.phi_plan(phi);
        auto *entry_incoming = find_incoming(phi_plan, entry);
        expect(entry_incoming != nullptr);
        if (entry_incoming != nullptr) {
            expect(entry_incoming->forwarding_synthetic_indices.empty());
        }
        for (auto *predecessor : {true_block, false_block}) {
            auto *incoming = find_incoming(phi_plan, predecessor);
            expect(incoming != nullptr);
            if (incoming != nullptr) {
                expect(incoming->forwarding_synthetic_indices.size() == 1u);
                expect(incoming->forwarding_synthetic_indices.front() ==
                       selection_region.merge_target.synthetic_index);
            }
        }
    };

    "spirv_plan_isolates_merge_from_external_bypass_predecessor"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *outer_condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *inner_condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *lhs = kernel->create_value_argument(Type::of<int32_t>());
        auto *rhs = kernel->create_value_argument(Type::of<int32_t>());
        auto *bypass = kernel->create_value_argument(Type::of<int32_t>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *outer = builder.if_(outer_condition);
        auto *inner_header = outer->create_true_block();
        auto *outer_false = outer->create_false_block();
        auto *outer_merge = outer->create_merge_block();
        auto *join = kernel->create_basic_block();

        builder.set_insertion_point(inner_header);
        auto *inner = builder.if_(inner_condition);
        auto *inner_true = inner->create_true_block();
        auto *inner_false = inner->create_false_block();
        inner->set_merge_block(join);
        builder.set_insertion_point(inner_true);
        auto *true_exit = builder.br(join);
        builder.set_insertion_point(inner_false);
        auto *false_exit = builder.br(join);
        builder.set_insertion_point(outer_false);
        auto *bypass_exit = builder.br(join);
        builder.set_insertion_point(join);
        auto *phi = builder.phi(
            Type::of<int32_t>(),
            {{lhs, inner_true},
             {rhs, inner_false},
             {bypass, outer_false}});
        builder.br(outer_merge);
        builder.set_insertion_point(outer_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto join_target =
            lc::spirv::ControlFlowPlan::Target::xir(join);
        auto &&inner_region = plan.if_region(inner);
        expect_single_trampoline_to(
            plan, inner_region.merge_target, join_target);
        expect(plan.edge_target(true_exit) == inner_region.merge_target);
        expect(plan.edge_target(false_exit) == inner_region.merge_target);
        expect(plan.edge_target(bypass_exit) == join_target)
            << "a bypass predecessor must retain the logical merge target";

        auto &&phi_plan = plan.phi_plan(phi);
        for (auto *predecessor : {inner_true, inner_false}) {
            auto *incoming = find_incoming(phi_plan, predecessor);
            expect(incoming != nullptr);
            if (incoming != nullptr) {
                expect(incoming->forwarding_synthetic_indices.size() == 1u);
                expect(incoming->forwarding_synthetic_indices.front() ==
                       inner_region.merge_target.synthetic_index);
            }
        }
        auto *bypass_incoming = find_incoming(phi_plan, outer_false);
        expect(bypass_incoming != nullptr);
        if (bypass_incoming != nullptr) {
            expect(bypass_incoming->forwarding_synthetic_indices.empty());
        }
    };

    "spirv_nested_exit_merge_dependency_stays_reachable"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *outer_condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *inner_condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;

        // The inner true arm is also the enclosing selection's merge. It then
        // flows to the inner merge. glslang's structured traversal used to
        // delay the enclosing merge, misclassify the dominated inner merge as
        // dead, rewrite its live payload to OpUnreachable, and serialize the
        // inner merge before its dominator.
        builder.set_insertion_point(entry);
        auto *outer = builder.if_(outer_condition);
        auto *outer_true = outer->create_true_block();
        auto *outer_false = outer->create_false_block();
        auto *outer_merge = outer->create_merge_block();
        builder.set_insertion_point(outer_true);
        builder.return_void();
        builder.set_insertion_point(outer_false);
        auto *inner = builder.if_(inner_condition);
        inner->set_true_target(outer_merge);
        auto *inner_false = inner->create_false_block();
        auto *inner_merge = inner->create_merge_block();
        builder.set_insertion_point(inner_false);
        builder.return_void();
        builder.set_insertion_point(outer_merge);
        builder.br(inner_merge);
        builder.set_insertion_point(inner_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        expect(plan.nested_selection_merge_rotations().size() == 1u);
        expect(plan.if_region(outer).merge_target ==
               lc::spirv::ControlFlowPlan::Target::xir(inner_merge));
        expect(plan.if_region(inner).merge_target ==
               lc::spirv::ControlFlowPlan::Target::xir(outer_merge));

        Kernel1D ast_kernel = [](Bool, Bool) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        auto words = luisa::span{compiled.spv_bin};
        expect(validates(words));
        expect(count_opcode(words, spv::Op::OpUnreachable) == 0u)
            << "both nested merges are reachable on the inner true path";
    };

    "spirv_nested_exit_through_arm_block_stays_reachable"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *outer_condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *inner_condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;

        // restructure_cfg may preserve a one-way inner arm block before the
        // enclosing selection's merge. This is the normalized shape produced
        // by a nested break in the AST regression below.
        builder.set_insertion_point(entry);
        auto *outer = builder.if_(outer_condition);
        auto *outer_true = outer->create_true_block();
        auto *outer_false = outer->create_false_block();
        auto *outer_merge = outer->create_merge_block();
        builder.set_insertion_point(outer_true);
        builder.return_void();
        builder.set_insertion_point(outer_false);
        auto *inner = builder.if_(inner_condition);
        auto *inner_true = inner->create_true_block();
        auto *inner_false = inner->create_false_block();
        auto *inner_merge = inner->create_merge_block();
        builder.set_insertion_point(inner_true);
        auto *inner_true_exit = builder.br(outer_merge);
        builder.set_insertion_point(inner_false);
        builder.return_void();
        builder.set_insertion_point(outer_merge);
        builder.br(inner_merge);
        builder.set_insertion_point(inner_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        expect(plan.nested_selection_merge_rotations().size() == 1u);
        expect(plan.if_region(outer).merge_target ==
               lc::spirv::ControlFlowPlan::Target::xir(inner_merge));
        expect(plan.if_region(inner).merge_target ==
               lc::spirv::ControlFlowPlan::Target::xir(outer_merge));
        expect(plan.edge_target(inner_true_exit) ==
               lc::spirv::ControlFlowPlan::Target::xir(outer_merge))
            << "the forwarding arm must enter the inner physical merge";

        Kernel1D ast_kernel = [](Bool, Bool) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        auto words = luisa::span{compiled.spv_bin};
        expect(validates(words));
        expect(count_opcode(words, spv::Op::OpUnreachable) == 0u)
            << "both nested merges are reachable through the forwarding arm";
    };

    "spirv_nested_switch_exit_through_arm_chain_preserves_phi"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *outer_condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *selector =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *zero =
            module.create_constant_zero(Type::of<uint32_t>());
        auto *one =
            module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *outer = builder.if_(outer_condition);
        auto *outer_true = outer->create_true_block();
        auto *outer_false = outer->create_false_block();
        auto *outer_merge = outer->create_merge_block();
        builder.set_insertion_point(outer_true);
        builder.return_void();
        builder.set_insertion_point(outer_false);
        auto *inner = builder.switch_(selector);
        auto *case_block = inner->create_case_block(0u);
        auto *default_block = inner->create_default_block();
        auto *inner_merge = inner->create_merge_block();
        auto *forward = kernel->create_basic_block();
        builder.set_insertion_point(case_block);
        auto *case_exit = builder.br(forward);
        builder.set_insertion_point(forward);
        auto *forward_exit = builder.br(outer_merge);
        builder.set_insertion_point(default_block);
        builder.return_void();
        builder.set_insertion_point(outer_merge);
        auto *outer_phi = builder.phi(
            Type::of<uint32_t>(), {{one, forward}});
        builder.br(inner_merge);
        builder.set_insertion_point(inner_merge);
        auto *inner_phi = builder.phi(
            Type::of<uint32_t>(), {{outer_phi, outer_merge}});
        builder.call(
            ResourceWriteOp::BUFFER_WRITE,
            {buffer, zero, inner_phi});
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        expect(plan.nested_selection_merge_rotations().size() == 1u);
        expect(plan.if_region(outer).merge_target ==
               lc::spirv::ControlFlowPlan::Target::xir(inner_merge));
        expect(plan.switch_region(inner).merge_target ==
               lc::spirv::ControlFlowPlan::Target::xir(outer_merge));
        expect(plan.edge_target(case_exit) ==
               lc::spirv::ControlFlowPlan::Target::xir(forward));
        expect(plan.edge_target(forward_exit) ==
               lc::spirv::ControlFlowPlan::Target::xir(outer_merge))
            << "the final arm-chain edge must enter the inner physical merge";

        Kernel1D ast_kernel = [](
                                  BufferUInt, Bool,
                                  UInt) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        auto words = luisa::span{compiled.spv_bin};
        expect(validates(words));
        expect(count_opcode(words, spv::Op::OpPhi) == 3u)
            << "both live merge payloads plus the dispatch-metadata Phi "
               "must be present";
        expect(count_opcode(words, spv::Op::OpUnreachable) == 0u);
    };

    "spirv_nested_exit_multiple_arm_predecessors_are_rejected"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *outer_condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *inner_condition =
            kernel->create_value_argument(Type::of<bool>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *outer = builder.if_(outer_condition);
        auto *outer_true = outer->create_true_block();
        auto *outer_false = outer->create_false_block();
        auto *outer_merge = outer->create_merge_block();
        builder.set_insertion_point(outer_true);
        builder.return_void();
        builder.set_insertion_point(outer_false);
        auto *inner = builder.if_(inner_condition);
        auto *inner_true = inner->create_true_block();
        auto *inner_false = inner->create_false_block();
        auto *inner_merge = inner->create_merge_block();
        builder.set_insertion_point(inner_true);
        builder.br(outer_merge);
        builder.set_insertion_point(inner_false);
        builder.br(outer_merge);
        builder.set_insertion_point(outer_merge);
        builder.br(inner_merge);
        builder.set_insertion_point(inner_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto validation = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(kernel);
        expect(!validation.planning_succeeded());
        expect(validation.planning_diagnostic.find(
                   "additional logical predecessors") !=
               luisa::string::npos);
    };

    "spirv_loop_multiple_breaks_nested_if_and_continue_validates"_test = [] {
        Kernel1D kernel = [](BufferUInt output,
                             Bool a, Bool b, Bool c, Bool d) noexcept {
            $loop {
                $if (a) {
                    $break;
                };
                $if (b) {
                    $if (c) {
                        $break;
                    };
                };
                $if (d) {
                    $continue;
                };
            };
            output.write(0u, 1u);
        };

        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv(
            kernel.function()->function(),
            ShaderOption{.enable_cache = false});
        auto words = luisa::span{compiled.spv_bin};
        expect(validates(words))
            << "multiple loop breaks, a nested selection, and a continue must "
               "produce valid Vulkan 1.2 structured control flow";
        auto reachable = inspect_reachable_instructions(words);
        expect(reachable.has_value());
        if (!reachable) { return; }
        // Both final selection arms may continue, leaving its structural merge
        // inactive. Its OpUnreachable is legal; no executable path may reach it.
        expect(reachable->unreachable_count == 0u)
            << "no loop break or continue path may execute OpUnreachable";
        expect(reachable->store_count > 0u);
        expect(reachable->store_count == count_opcode(words, spv::Op::OpStore))
            << "the post-loop output write must remain entry-reachable";
        expect(reachable->return_count > 0u)
            << "the loop exit must retain a reachable return";
    };

    "spirv_loop_switch_nested_exits_preserve_phi"_test = [] {
        Kernel1D kernel = [](BufferUInt output, UInt selector,
                             UInt seed, Bool a, Bool b,
                             Bool c, Bool d) noexcept {
            UInt value = seed;
            $loop {
                value += 1u;
                $if (a) {
                    $if (b) {
                        value += 2u;
                        $break;
                    }
                    $else {
                        $if (c) {
                            value += 3u;
                            $continue;
                        };
                    };
                };
                $switch (selector) {
                    $case (0u) {
                        value += 4u;
                    };
                    $case (1u) {
                        $if (d) {
                            value += 5u;
                            $continue;
                        };
                    };
                    $default {
                        value += 6u;
                    };
                };
                value += 7u;
                $break;
            };
            output.write(0u, value);
        };

        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv(
            kernel.function()->function(),
            ShaderOption{.enable_cache = false});
        auto words = luisa::span{compiled.spv_bin};
        expect(validates(words));
        expect(count_opcode(words, spv::Op::OpLoopMerge) == 1u);
        expect(count_opcode(words, spv::Op::OpSwitch) == 1u);
        expect(count_opcode(words, spv::Op::OpPhi) >= 1u)
            << "the value crossing break, continue, and switch exits must "
               "remain SSA after CFG restructuring";
    };

    "spirv_nested_loops_alternating_break_continue_preserve_phi"_test = [] {
        Kernel1D kernel = [](BufferUInt output, UInt seed,
                             Bool outer_break, Bool inner_break,
                             Bool inner_continue,
                             Bool outer_continue) noexcept {
            UInt value = seed;
            $loop {
                value += 1u;
                $if (outer_break) {
                    $break;
                };
                $loop {
                    value += 2u;
                    $if (inner_break) {
                        $break;
                    };
                    $if (inner_continue) {
                        value += 3u;
                        $continue;
                    };
                    value += 4u;
                    $break;
                };
                $if (outer_continue) {
                    value += 5u;
                    $continue;
                };
                value += 6u;
                $break;
            };
            output.write(0u, value);
        };

        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv(
            kernel.function()->function(),
            ShaderOption{.enable_cache = false});
        auto words = luisa::span{compiled.spv_bin};
        expect(validates(words));
        expect(count_opcode(words, spv::Op::OpLoopMerge) == 2u);
        expect(count_opcode(words, spv::Op::OpPhi) >= 1u)
            << "values crossing both loop continue constructs must remain SSA";
    };

    "spirv_plan_separates_selection_merge_from_simple_loop_body"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *condition = kernel->create_value_argument(Type::of<bool>());
        auto *initial = kernel->create_value_argument(Type::of<int32_t>());
        auto *lhs = kernel->create_value_argument(Type::of<int32_t>());
        auto *rhs = kernel->create_value_argument(Type::of<int32_t>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.simple_loop();
        auto *body = loop->create_body_block();
        auto *loop_merge = loop->create_merge_block();
        auto *selection_header = kernel->create_basic_block();

        builder.set_insertion_point(body);
        auto *phi = builder.phi(
            Type::of<int32_t>(),
            {{initial, entry}});
        builder.br(selection_header);
        builder.set_insertion_point(selection_header);
        auto *selection = builder.if_(condition);
        auto *true_block = selection->create_true_block();
        auto *false_block = selection->create_false_block();
        selection->set_merge_block(body);
        builder.set_insertion_point(true_block);
        auto *true_exit = builder.br(body);
        builder.set_insertion_point(false_block);
        auto *false_exit = builder.br(body);
        phi->add_incoming(lhs, true_block);
        phi->add_incoming(rhs, false_block);
        builder.set_insertion_point(loop_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto &&loop_region = plan.simple_loop_region(loop);
        auto continue_target =
            lc::spirv::ControlFlowPlan::Target::synthetic(
                loop_region.continue_synthetic_index);
        auto header_target =
            lc::spirv::ControlFlowPlan::Target::synthetic(
                loop_region.header_synthetic_index);
        expect(loop_region.physical_header_predecessor_count == 2u);
        expect(loop_region.physical_boundary.succeeded());
        expect(loop_region.physical_boundary.entry_edge_count == 1u);
        expect(loop_region.physical_boundary.backedge_edge_count == 1u);
        expect(loop_region.physical_boundary
                   .backedge_dominated_by_continue_target);
        expect(!loop_region.physical_boundary
                    .backedge_dominated_by_merge_target);
        auto &&selection_region = plan.if_region(selection);
        expect_single_trampoline_to(
            plan, selection_region.merge_target, continue_target);
        expect(plan.edge_target(true_exit) ==
               selection_region.merge_target);
        expect(plan.edge_target(false_exit) ==
               selection_region.merge_target);

        auto &&phi_plan = plan.phi_plan(phi);
        expect(phi_plan.result_target == header_target);
        auto *entry_incoming = find_incoming(phi_plan, entry);
        expect(entry_incoming != nullptr);
        if (entry_incoming != nullptr) {
            expect(entry_incoming->forwarding_synthetic_indices.empty());
        }
        for (auto *predecessor : {true_block, false_block}) {
            auto *incoming = find_incoming(phi_plan, predecessor);
            expect(incoming != nullptr);
            if (incoming != nullptr) {
                expect(incoming->forwarding_synthetic_indices.size() == 2u);
                expect(incoming->forwarding_synthetic_indices[0u] ==
                       selection_region.merge_target.synthetic_index);
                expect(incoming->forwarding_synthetic_indices[1u] ==
                       loop_region.continue_synthetic_index);
            }
        }
    };

    "spirv_post_restructure_boundary_preserves_constant_loop_prepare"_test = [] {
        for (auto condition_value : std::array{false, true}) {
            Module module;
            auto *function =
                module.create_callable(Type::of<int32_t>());
            auto *initial =
                function->create_value_argument(Type::of<int32_t>());
            auto *entry = function->create_body_block();
            XIRBuilder builder;
            builder.set_insertion_point(entry);
            auto *loop = builder.loop();
            auto *prepare = loop->create_prepare_block();
            auto *body = loop->create_body_block();
            auto *update = loop->create_update_block();
            auto *merge = loop->create_merge_block();
            auto *condition = condition_value ?
                                  module.create_constant_one(Type::of<bool>()) :
                                  module.create_constant_zero(Type::of<bool>());
            builder.set_insertion_point(prepare);
            auto *prepare_branch =
                builder.cond_br(condition, body, merge);
            builder.set_insertion_point(body);
            auto *body_branch = builder.br(update);
            builder.set_insertion_point(update);
            auto *update_branch = builder.br(prepare);
            builder.set_insertion_point(merge);
            auto *merge_return = builder.return_(initial);
            expect(xir_verify_module(
                       &module,
                       {.require_unique_merge_blocks = true,
                        .require_canonical_break_continue_targets = true})
                       .succeeded());

            auto boundary =
                spirv::create_spirv_codegen_post_restructure_pipeline();
            [[maybe_unused]] auto stats = boundary.run(&module);

            expect(entry->terminator() == loop);
            expect(loop->prepare_block() == prepare);
            expect(loop->body_block() == body);
            expect(loop->update_block() == update);
            expect(loop->merge_block() == merge);
            expect(prepare->terminator() == prepare_branch);
            expect(prepare->terminator()->isa<ConditionalBranchInst>());
            expect(body->terminator() == body_branch);
            expect(update->terminator() == update_branch);
            expect(merge->terminator() == merge_return);
            expect(xir_verify_module(
                       &module,
                       {.require_unique_merge_blocks = true,
                        .require_canonical_break_continue_targets = true})
                       .succeeded());

            auto plan =
                lc::spirv::ControlFlowPlan::create(function);
            expect(plan.loop_region(loop).physical_boundary.succeeded());
        }
    };

    "spirv_post_restructure_boundary_lowers_one_shot_loop_with_dead_update"_test = [] {
        Module module;
        auto *function = module.create_callable(Type::of<int32_t>());
        auto *condition =
            function->create_value_argument(Type::of<bool>());
        auto *result =
            function->create_value_argument(Type::of<int32_t>());
        auto *entry = function->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        builder.set_insertion_point(prepare);
        builder.cond_br(condition, body, merge);
        builder.set_insertion_point(body);
        builder.break_(merge);
        // This syntactic backedge belongs to the declared update role, but no
        // executable path reaches update. The physical loop therefore has one
        // entry and zero backedges and cannot be emitted as OpLoopMerge.
        builder.set_insertion_point(update);
        builder.br(prepare);
        builder.set_insertion_point(merge);
        builder.return_(result);

        expect(xir_verify_module(
                   &module,
                   {.require_unique_merge_blocks = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        auto before = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(function);
        expect(!before.succeeded());
        expect(before.loops.size() == 1u);
        if (before.loops.size() == 1u) {
            expect(before.loops.front().entry_edge_count == 1u);
            expect(before.loops.front().backedge_edge_count == 0u);
        }

        auto canonicalized =
            spirv::canonicalize_spirv_codegen_one_shot_loops(
                &module);
        expect(canonicalized.lowered_loop_count == 1u);
        expect(canonicalized.lowered_simple_loop_count == 0u);
        expect(canonicalized.rewritten_break_count == 1u);
        expect(canonicalized.rewritten_continue_count == 0u);
        auto loop_count = size_t{0u};
        function->definition()->traverse_instructions(
            [&](Instruction *instruction) noexcept {
                loop_count += instruction->isa<LoopInst>() ? 1u : 0u;
            });
        expect(loop_count == 0u);
        expect(entry->terminator()->isa<BranchInst>());
        expect(body->terminator()->isa<BranchInst>());
        if (body->terminator()->isa<BranchInst>()) {
            auto *target = static_cast<BranchInst *>(
                               body->terminator())
                               ->target_block();
            luisa::unordered_set<BasicBlock *> visited;
            while (target != merge && target != nullptr &&
                   visited.emplace(target).second &&
                   target->instructions().count_size() == 1u &&
                   target->terminator()->isa<BranchInst>()) {
                target = static_cast<BranchInst *>(
                             target->terminator())
                             ->target_block();
            }
            expect(target == merge)
                << "selection structurization may subdivide the edge but "
                   "must preserve its loop-merge continuation";
        }
        expect(xir_verify_module(
                   &module,
                   {.require_no_unstructured_control_flow = true,
                    .require_unique_merge_blocks = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(
                   &module)
                   .succeeded());

        auto boundary =
            spirv::create_spirv_codegen_post_restructure_pipeline();
        [[maybe_unused]] auto stats = boundary.run(&module);
        expect(update->instructions().count_size() == 1u);
        expect(update->terminator()->isa<UnreachableInst>())
            << "the disconnected former update role must become an ordinary "
               "true orphan after loop ownership is removed";
        auto plan = lc::spirv::ControlFlowPlan::create(function);
        expect(plan.loop_regions().empty());
        expect(plan.simple_loop_regions().empty());
    };

    "spirv_one_shot_simple_loop_lowers_without_fabricating_backedge"_test = [] {
        Module module;
        auto *function = module.create_callable(Type::of<void>());
        auto *entry = function->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.simple_loop();
        auto *body = loop->create_body_block();
        auto *merge = loop->create_merge_block();
        builder.set_insertion_point(body);
        builder.break_(merge);
        builder.set_insertion_point(merge);
        builder.return_void();
        expect(xir_verify_module(
                   &module,
                   {.require_unique_merge_blocks = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());

        auto canonicalized =
            spirv::canonicalize_spirv_codegen_one_shot_loops(
                &module);
        expect(canonicalized.lowered_loop_count == 0u);
        expect(canonicalized.lowered_simple_loop_count == 1u);
        expect(canonicalized.rewritten_break_count == 1u);
        expect(entry->terminator()->isa<BranchInst>());
        expect(body->terminator()->isa<BranchInst>());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(
                   &module)
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(function);
        expect(plan.loop_regions().empty());
        expect(plan.simple_loop_regions().empty());
    };

    "spirv_one_shot_ignores_declarative_merge_cycle"_test = [] {
        Module module;
        auto *function = module.create_callable(Type::of<void>());
        auto *condition =
            function->create_value_argument(Type::of<bool>());
        auto *entry = function->create_body_block();
        auto *true_arm = function->create_basic_block();
        auto *false_arm = function->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.simple_loop();
        auto *body = loop->create_body_block();
        auto *outer_merge = loop->create_merge_block();
        auto *dead_inner_merge = function->create_basic_block();
        builder.set_insertion_point(body);
        auto *selection = builder.if_(condition);
        selection->set_true_target(true_arm);
        selection->set_false_target(false_arm);
        selection->set_merge_block(dead_inner_merge);
        builder.set_insertion_point(true_arm);
        builder.break_(outer_merge);
        builder.set_insertion_point(false_arm);
        builder.break_(outer_merge);
        // This merge is a declarative role of the inner selection, not an
        // executable successor: both arms leave through the outer Break. Its
        // orphan edge back to body therefore cannot witness a second loop
        // iteration.
        builder.set_insertion_point(dead_inner_merge);
        builder.br(body);
        builder.set_insertion_point(outer_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module,
                   {.require_unique_merge_blocks = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        auto canonicalized =
            spirv::canonicalize_spirv_codegen_one_shot_loops(
                &module);
        expect(canonicalized.lowered_simple_loop_count == 1u)
            << "a declarative merge operand is not an executable backedge";
        expect(canonicalized.rewritten_break_count == 2u);
        expect(entry->terminator()->isa<BranchInst>());
    };

    "spirv_one_shot_rejects_external_entry_into_region_interior"_test = [] {
        Module module;
        auto *function = module.create_callable(Type::of<void>());
        auto *condition =
            function->create_value_argument(Type::of<bool>());
        auto *entry = function->create_body_block();
        auto *loop_owner = function->create_basic_block();
        auto *external_entry = function->create_basic_block();
        auto *body = function->create_basic_block();
        auto *merge = function->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.cond_br(condition, loop_owner, external_entry);
        builder.set_insertion_point(loop_owner);
        auto *loop = builder.simple_loop();
        loop->set_body_block(body);
        loop->set_merge_block(merge);
        builder.set_insertion_point(external_entry);
        builder.br(body);
        builder.set_insertion_point(body);
        builder.break_(merge);
        builder.set_insertion_point(merge);
        builder.return_void();

        auto *owner_terminator = loop_owner->terminator();
        auto *body_terminator = body->terminator();
        auto canonicalized =
            spirv::canonicalize_spirv_codegen_one_shot_loops(
                &module);
        expect(!canonicalized.changed());
        expect(loop_owner->terminator() == owner_terminator);
        expect(body->terminator() == body_terminator);
        expect(loop_owner->terminator()->isa<SimpleLoopInst>())
            << "removing loop ownership would change Break semantics on the "
               "second executable entry";
    };

    "spirv_inactive_payload_cleanup_preserves_live_loop_structure"_test = [] {
        Module module;
        auto *function = module.create_callable(Type::of<int32_t>());
        auto *initial = function->create_value_argument(Type::of<int32_t>());
        auto *entry = function->create_body_block();
        auto *orphan = function->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *slot = builder.alloca_local(Type::of<int32_t>());
        builder.store(slot, initial);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        auto *always = module.create_constant_one(Type::of<bool>());
        builder.set_insertion_point(prepare);
        auto *condition = builder.cond_br(always, body, merge);
        builder.set_insertion_point(body);
        builder.br(update);
        builder.set_insertion_point(update);
        builder.br(prepare);
        builder.set_insertion_point(merge);
        auto *result = builder.load(Type::of<int32_t>(), slot);
        builder.return_(result);

        builder.set_insertion_point(orphan);
        auto *dead_load = builder.load(Type::of<int32_t>(), slot);
        builder.store(slot, dead_load);
        builder.unreachable_();
        expect(xir_verify_module(&module).succeeded());

        auto cleared =
            spirv::clear_spirv_codegen_inactive_block_payloads(&module);
        expect(cleared.cleared_block_count == 1u);
        expect(cleared.cleared_true_orphan_block_count == 1u);
        expect(cleared.cleared_disconnected_role_block_count == 0u);
        expect(cleared.removed_instruction_count == 3u);
        expect(prepare->terminator() == condition)
            << "inactive-payload cleanup must not fold the canonical Loop.prepare edge";
        expect(prepare->terminator()->isa<ConditionalBranchInst>());
        expect(loop->body_block() == body);
        expect(loop->update_block() == update);
        expect(loop->merge_block() == merge);
        expect(orphan->instructions().count_size() == 1u);
        expect(orphan->terminator()->isa<UnreachableInst>());

        auto promoted = mem2reg_pass_run_on_function(function);
        expect(promoted.promoted_alloca_count == 1u)
            << "dead true-orphan users must not pin a reg2mem spill slot";
        expect(xir_verify_module(&module).succeeded());
    };

    "spirv_inactive_payload_cleanup_clears_dead_structural_merge_payload"_test = [] {
        Module module;
        auto *function = module.create_callable(Type::of<int32_t>());
        auto *condition =
            function->create_value_argument(Type::of<bool>());
        auto *initial =
            function->create_value_argument(Type::of<int32_t>());
        auto *entry = function->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *slot = builder.alloca_local(Type::of<int32_t>());
        builder.store(slot, initial);
        auto *selection = builder.if_(condition);
        auto *true_block = selection->create_true_block();
        auto *false_block = selection->create_false_block();
        auto *dead_merge = selection->create_merge_block();
        builder.set_insertion_point(true_block);
        auto *true_result = builder.load(Type::of<int32_t>(), slot);
        builder.return_(true_result);
        builder.set_insertion_point(false_block);
        auto *false_result = builder.load(Type::of<int32_t>(), slot);
        builder.return_(false_result);

        // The merge identity is required by IfInst, but both arms return, so
        // this payload has no ordinary predecessor and must not keep the spill
        // slot in memory form.
        builder.set_insertion_point(dead_merge);
        auto *dead_load = builder.load(Type::of<int32_t>(), slot);
        builder.store(slot, dead_load);
        builder.return_(dead_load);
        expect(xir_verify_module(&module).succeeded());

        auto cleared =
            spirv::clear_spirv_codegen_inactive_block_payloads(&module);
        expect(cleared.cleared_block_count == 1u);
        expect(cleared.cleared_true_orphan_block_count == 0u);
        expect(cleared.cleared_disconnected_role_block_count == 1u);
        expect(cleared.removed_instruction_count == 3u);
        expect(selection->merge_block() == dead_merge)
            << "the structural merge block identity must survive pruning";
        expect(dead_merge->instructions().count_size() == 1u);
        expect(dead_merge->terminator()->isa<UnreachableInst>());

        auto promoted = mem2reg_pass_run_on_function(function);
        expect(promoted.promoted_alloca_count == 1u);
        expect(xir_verify_module(&module).succeeded());
    };

    "spirv_post_restructure_cleanup_distinguishes_dead_role_and_true_orphan_payloads"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *zero =
            module.create_constant_zero(Type::of<uint32_t>());
        auto *one =
            module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *selection = builder.if_(condition);
        auto *true_block = selection->create_true_block();
        auto *false_block = selection->create_false_block();
        auto *dead_merge = selection->create_merge_block();
        builder.set_insertion_point(true_block);
        builder.return_void();
        builder.set_insertion_point(false_block);
        builder.return_void();
        builder.set_insertion_point(dead_merge);
        builder.call(ResourceWriteOp::BUFFER_WRITE,
                     {buffer, zero, one});
        builder.return_void();

        auto *true_orphan = kernel->create_basic_block();
        builder.set_insertion_point(true_orphan);
        builder.call(ResourceWriteOp::BUFFER_WRITE,
                     {buffer, zero, one});
        builder.unreachable_();
        expect(xir_verify_module(&module).succeeded());

        auto boundary =
            spirv::create_spirv_codegen_post_restructure_pipeline();
        [[maybe_unused]] auto stats = boundary.run(&module);

        // Both writes are unreachable after restructuring, but the block
        // identities have different backend meanings: the dead merge remains
        // in exact emission's structural closure, while the true orphan does
        // not. Cleanup may erase both payloads, never either identity.
        expect(dead_merge->instructions().count_size() == 1u);
        expect(dead_merge->terminator()->isa<UnreachableInst>());
        expect(true_orphan->instructions().count_size() == 1u);
        expect(true_orphan->terminator()->isa<UnreachableInst>());
        auto closure =
            lc::spirv::plan_spirv_codegen_structural_closure(kernel);
        expect(closure.succeeded());
        expect(std::find(closure.blocks.begin(), closure.blocks.end(),
                         dead_merge) != closure.blocks.end());
        expect(std::find(closure.blocks.begin(), closure.blocks.end(),
                         true_orphan) == closure.blocks.end());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded());
    };

    "spirv_exact_xir_analyzes_dead_structural_payload_before_spirv_canonicalization"_test = [] {
        Module module;
        auto *callable = module.create_callable(Type::of<void>());
        callable->set_name("dead_merge_callee");
        auto *callable_condition =
            callable->create_value_argument(Type::of<bool>());
        auto *dispatch_size = module.create_dispatch_size();
        auto *zero3 = module.create_constant_zero(Type::of<uint3>());
        XIRBuilder builder;
        builder.set_insertion_point(callable->create_body_block());
        auto *callable_selection = builder.if_(callable_condition);
        auto *callable_true = callable_selection->create_true_block();
        auto *callable_false = callable_selection->create_false_block();
        auto *callable_dead_merge =
            callable_selection->create_merge_block();
        builder.set_insertion_point(callable_true);
        builder.return_void();
        builder.set_insertion_point(callable_false);
        builder.return_void();
        builder.set_insertion_point(callable_dead_merge);
        builder.call(Type::of<uint3>(), ArithmeticOp::BINARY_ADD,
                     {dispatch_size, zero3});
        builder.return_void();

        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *zero =
            module.create_constant_zero(Type::of<uint32_t>());
        auto *one =
            module.create_constant_one(Type::of<uint32_t>());
        auto *entry = kernel->create_body_block();
        builder.set_insertion_point(entry);
        auto *selection = builder.if_(condition);
        auto *true_block = selection->create_true_block();
        auto *false_block = selection->create_false_block();
        auto *dead_merge = selection->create_merge_block();
        builder.set_insertion_point(true_block);
        builder.return_void();
        builder.set_insertion_point(false_block);
        builder.return_void();
        builder.set_insertion_point(dead_merge);
        builder.call(nullptr, callable, {condition});
        std::array<Value *, 1u> atomic_indices{zero};
        builder.atomic_fetch_add(
            Type::of<uint32_t>(), buffer,
            luisa::span<Value *const>{atomic_indices}, one);
        builder.return_void();

        expect(xir_verify_module(
                   &module,
                   {.require_unique_merge_blocks = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        auto dialect =
            lc::spirv::validate_spirv_xir_codegen_dialect(&module);
        expect(dialect.succeeded());

        auto closure =
            lc::spirv::plan_spirv_codegen_structural_closure(kernel);
        expect(closure.succeeded());
        auto dead_merge_is_disconnected_role = false;
        for (auto i = closure.ordinary_block_count;
             i < closure.blocks.size(); ++i) {
            dead_merge_is_disconnected_role |=
                closure.blocks[i] == dead_merge;
        }
        expect(dead_merge_is_disconnected_role);

        auto call_graph =
            lc::spirv::validate_spirv_reachable_call_graph(&module);
        expect(call_graph.succeeded());
        expect(eq(call_graph.functions_post_order.size(), 2u));
        if (call_graph.functions_post_order.size() == 2u) {
            expect(call_graph.functions_post_order[0u] == callable);
            expect(call_graph.functions_post_order[1u] == kernel);
        }

        auto argument_usage =
            lc::spirv::analyze_spirv_function_argument_usage(&module);
        expect(lc::spirv::spirv_function_argument_usage_of(
                   argument_usage, kernel, buffer) ==
               Usage::READ_WRITE);

        Kernel1D ast_kernel = [](BufferUInt, Bool) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpFunction) == 2u)
            << "the dead structural call must participate in callable discovery";
        expect(eq(compiled.argument_usages.size(), 2u));
        if (compiled.argument_usages.size() == 2u) {
            expect(compiled.argument_usages.front().second ==
                   Usage::READ_WRITE)
                << "the dead structural atomic must participate in resource-usage planning";
        }
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpFunctionCall) == 0u)
            << "glslang must canonicalize an ordinary-unreachable merge to OpUnreachable";
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpAtomicIAdd) == 0u)
            << "glslang must remove dead structural payload instructions during CFG post-processing";
    };

    "spirv_unconditional_loop_prepare_preserves_phi_and_validates"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        auto *initial =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *carried =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *zero =
            module.create_constant_zero(Type::of<uint32_t>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();

        builder.set_insertion_point(prepare);
        auto *phi = builder.phi(
            Type::of<uint32_t>(),
            {{initial, entry}, {carried, update}});
        auto *prepare_branch = builder.br(body);
        builder.set_insertion_point(body);
        builder.call(ResourceWriteOp::BUFFER_WRITE,
                     {buffer, zero, phi});
        builder.br(update);
        builder.set_insertion_point(update);
        builder.br(prepare);
        builder.set_insertion_point(merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto prepare_plan = lc::spirv::plan_spirv_loop_prepare(loop);
        expect(prepare_plan.succeeded());
        expect(prepare_plan.kind ==
               lc::spirv::SpirvLoopPrepareKind::UNCONDITIONAL);
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto &&region = plan.loop_region(loop);
        expect(region.prepare_kind ==
               lc::spirv::SpirvLoopPrepareKind::UNCONDITIONAL);
        expect(plan.edge_target(prepare_branch) == region.body_target);
        expect(region.physical_header_predecessor_count == 2u);
        expect(region.physical_boundary.succeeded());
        expect(plan.phi_plan(phi).incomings.size() == 2u);

        Kernel1D ast_kernel = [](BufferUInt, UInt, UInt) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        auto words = luisa::span{compiled.spv_bin};
        expect(validates(words));
        expect(count_opcode(words, spv::Op::OpLoopMerge) == 1u);
        expect(opcode_after_first(words, spv::Op::OpLoopMerge) ==
               spv::Op::OpBranch)
            << "an unconditional Loop.prepare must emit OpLoopMerge "
               "immediately followed by OpBranch";
        expect(count_opcode(words, spv::Op::OpPhi) >= 1u)
            << "the loop-carried value must remain native SSA";
    };

    "spirv_unconditional_loop_prepare_wrong_target_is_nonfatal"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *merge = loop->create_merge_block();
        builder.set_insertion_point(prepare);
        builder.br(merge);
        builder.set_insertion_point(body);
        builder.br(update);
        builder.set_insertion_point(update);
        builder.br(prepare);
        builder.set_insertion_point(merge);
        builder.return_void();

        auto validation = lc::spirv::ControlFlowPlan::
            validate_function_physical_loop_boundaries(kernel);
        expect(!validation.planning_succeeded());
        expect(validation.planning_diagnostic.find(
                   "Branch(Loop.body)") != luisa::string::npos);
        expect(validation.loops.empty());
    };

    "spirv_cyclic_switch_preserves_native_phi_and_validates"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *selector =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *initial =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *outer = builder.if_(condition);
        auto *outer_true = outer->create_true_block();
        auto *outer_false = outer->create_false_block();
        auto *header = outer->create_merge_block();
        builder.set_insertion_point(outer_true);
        builder.br(header);
        builder.set_insertion_point(outer_false);
        builder.br(header);

        builder.set_insertion_point(header);
        auto *phi = builder.phi(
            Type::of<uint32_t>(),
            {{initial, outer_true}, {initial, outer_false}});
        auto *switch_inst = builder.switch_(selector);
        switch_inst->add_case(0u, header);
        auto *backedge_case =
            switch_inst->create_case_block(1u);
        auto *default_block =
            switch_inst->create_default_block();
        auto *merge = switch_inst->create_merge_block();
        builder.set_insertion_point(backedge_case);
        builder.br(header);
        phi->add_incoming(initial, header);
        phi->add_incoming(initial, backedge_case);
        builder.set_insertion_point(default_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto &&region = plan.switch_region(switch_inst);
        expect(region.loop_wrapped);
        expect(region.has_header_case_target);
        expect(region.physical_header_predecessor_count == 2u);
        expect(region.physical_boundary.succeeded());
        expect(region.merge_target != region.loop_merge_target);
        auto &&outer_region = plan.if_region(outer);
        expect_single_trampoline_to(
            plan, outer_region.merge_target,
            lc::spirv::ControlFlowPlan::Target::xir(header));
        auto *backedge_incoming =
            find_incoming(plan.phi_plan(phi), backedge_case);
        auto *self_incoming = find_incoming(plan.phi_plan(phi), header);
        expect(backedge_incoming != nullptr);
        expect(self_incoming != nullptr);
        if (backedge_incoming != nullptr) {
            expect(backedge_incoming
                       ->forwarding_synthetic_indices.size() == 1u);
            expect(backedge_incoming
                       ->forwarding_synthetic_indices.front() ==
                   region.continue_synthetic_index);
        }
        if (self_incoming != nullptr) {
            expect(self_incoming
                       ->forwarding_synthetic_indices.size() == 3u);
            expect(self_incoming
                       ->forwarding_synthetic_indices[0u] ==
                   region.dispatch_synthetic_index);
            expect(self_incoming
                       ->forwarding_synthetic_indices[1u] ==
                   region.header_case_synthetic_index);
            expect(self_incoming
                       ->forwarding_synthetic_indices[2u] ==
                   region.continue_synthetic_index);
        }

        Kernel1D ast_kernel = [](UInt, UInt, Bool) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpSwitch) == 1u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpLoopMerge) >= 1u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpPhi) >= 4u)
            << "the header and synthetic forwarding Phis must remain native";
    };

    "spirv_switch_fallthrough_operands_are_reordered_and_validate"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *selector =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *header = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(header);
        auto *switch_inst = builder.switch_(selector);
        auto *case_a = switch_inst->create_case_block(0u);
        auto *case_b = switch_inst->create_case_block(1u);
        auto *case_c = switch_inst->create_case_block(2u);
        auto *default_block =
            switch_inst->create_default_block();
        auto *merge = switch_inst->create_merge_block();
        auto *one =
            module.create_constant_one(Type::of<uint32_t>());
        auto two_value = uint32_t{2u};
        auto *two = module.create_constant(
            Type::of<uint32_t>(), &two_value);

        builder.set_insertion_point(case_a);
        builder.br(case_c);
        builder.set_insertion_point(case_b);
        builder.br(merge);
        builder.set_insertion_point(case_c);
        builder.phi(Type::of<uint32_t>(),
                    {{one, header}, {two, case_a}});
        builder.br(merge);
        builder.set_insertion_point(default_block);
        builder.br(merge);
        builder.set_insertion_point(merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto &&region = plan.switch_region(switch_inst);
        expect(!region.loop_wrapped);
        expect(region.case_operand_order ==
               luisa::vector<size_t>{0u, 2u, 1u});

        Kernel1D ast_kernel = [](UInt) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpSwitch) == 1u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpLoopMerge) == 0u);
        expect(first_u32_switch_literals(
                   luisa::span{compiled.spv_bin}) ==
               luisa::vector<uint32_t>{0u, 2u, 1u});
    };

    "spirv_switch_direct_loop_continue_uses_case_exit_trampoline"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *selector =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *condition =
            kernel->create_value_argument(Type::of<bool>());
        auto *initial =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.loop();
        auto *prepare = loop->create_prepare_block();
        auto *body = loop->create_body_block();
        auto *update = loop->create_update_block();
        auto *loop_merge = loop->create_merge_block();
        builder.set_insertion_point(prepare);
        builder.cond_br(condition, body, loop_merge);

        builder.set_insertion_point(body);
        auto *switch_inst = builder.switch_(selector);
        switch_inst->add_case(0u, update);
        auto *default_block =
            switch_inst->create_default_block();
        auto *switch_merge =
            switch_inst->create_merge_block();
        builder.set_insertion_point(default_block);
        builder.br(switch_merge);
        builder.set_insertion_point(switch_merge);
        builder.br(update);
        builder.set_insertion_point(update);
        auto *phi = builder.phi(
            Type::of<uint32_t>(),
            {{initial, body}, {initial, switch_merge}});
        builder.br(prepare);
        builder.set_insertion_point(loop_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto &&region = plan.switch_region(switch_inst);
        expect(!region.loop_wrapped);
        expect(region.direct_exit_targets.contains(update));
        expect_single_trampoline_to(
            plan, region.case_targets.front(),
            lc::spirv::ControlFlowPlan::Target::xir(update));
        auto *body_incoming = find_incoming(plan.phi_plan(phi), body);
        expect(body_incoming != nullptr);
        if (body_incoming != nullptr) {
            expect(body_incoming
                       ->forwarding_synthetic_indices.size() == 1u);
            expect(body_incoming
                       ->forwarding_synthetic_indices.front() ==
                   region.case_targets.front().synthetic_index);
        }

        Kernel1D ast_kernel = [](UInt, Bool, UInt) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpSwitch) == 1u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpLoopMerge) == 1u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpPhi) >= 2u)
            << "the case-exit forwarding Phi and update Phi must stay native";
    };

    "spirv_switch_direct_simple_loop_body_preserves_phi_boundary"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *selector =
            kernel->create_value_argument(Type::of<uint32_t>());
        constexpr auto initial_value = uint32_t{0x13579bdfu};
        constexpr auto carried_value = uint32_t{0x2468ace0u};
        auto *initial = module.create_constant(
            Type::of<uint32_t>(), &initial_value);
        auto *carried = module.create_constant(
            Type::of<uint32_t>(), &carried_value);
        auto *entry = kernel->create_body_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        auto *loop = builder.simple_loop();
        auto *body = loop->create_body_block();
        auto *loop_merge = loop->create_merge_block();

        builder.set_insertion_point(body);
        auto *phi = builder.phi(
            Type::of<uint32_t>(), {{initial, entry}});
        auto *switch_inst = builder.switch_(selector);
        switch_inst->add_case(0u, body);
        auto *default_block =
            switch_inst->create_default_block();
        auto *switch_merge =
            switch_inst->create_merge_block();
        phi->add_incoming(carried, body);
        builder.set_insertion_point(default_block);
        builder.br(switch_merge);
        builder.set_insertion_point(switch_merge);
        builder.br(loop_merge);
        builder.set_insertion_point(loop_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto &&region = plan.switch_region(switch_inst);
        auto &&loop_region = plan.simple_loop_region(loop);
        auto continue_target =
            lc::spirv::ControlFlowPlan::Target::synthetic(
                loop_region.continue_synthetic_index);
        expect(loop_region.physical_header_predecessor_count == 2u);
        expect(loop_region.physical_boundary.succeeded());
        expect(loop_region.physical_boundary.entry_edge_count == 1u);
        expect(loop_region.physical_boundary.backedge_edge_count == 1u);
        expect(loop_region.physical_boundary
                   .backedge_dominated_by_continue_target);
        expect(!loop_region.physical_boundary
                    .backedge_dominated_by_merge_target);
        expect(!region.loop_wrapped);
        expect(region.direct_exit_targets.contains(body));
        expect_single_trampoline_to(
            plan, region.case_targets.front(), continue_target);
        auto &&phi_plan = plan.phi_plan(phi);
        auto *entry_incoming = find_incoming(phi_plan, entry);
        expect(entry_incoming != nullptr);
        if (entry_incoming != nullptr) {
            expect(entry_incoming->value == initial);
            expect(entry_incoming->forwarding_synthetic_indices.empty());
        }
        auto *self_incoming = find_incoming(phi_plan, body);
        expect(self_incoming != nullptr);
        if (self_incoming != nullptr) {
            expect(self_incoming->value == carried);
            expect(self_incoming
                       ->forwarding_synthetic_indices.size() == 2u);
            expect(self_incoming
                       ->forwarding_synthetic_indices[0u] ==
                   region.case_targets.front().synthetic_index);
            expect(self_incoming
                       ->forwarding_synthetic_indices[1u] ==
                   loop_region.continue_synthetic_index);
        }

        Kernel1D ast_kernel = [](UInt) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}))
            << "accepted SimpleLoop boundary must validate as exact opt0 "
               "Vulkan SPIR-V";
        auto routing = inspect_simple_loop_phi_routing(
            luisa::span{compiled.spv_bin}, initial_value, carried_value);
        expect(routing.loop_merge_count == 1u);
        expect(routing.header_phi_count == 1u);
        expect(routing.header_incoming_count == 2u);
        expect(routing.entry_incoming_is_initial)
            << "the SimpleLoop owner edge must carry the initial value";
        expect(routing.continue_incoming_found)
            << "the SimpleLoop header Phi must name the declared continue block";
        expect(routing.continue_incoming_resolves_to_carried)
            << "the continue-edge forwarding Phi chain must carry the distinct "
               "loop value";
        expect(routing.continue_forwarding_phi_depth == 2u)
            << "the carried value must cross the case-exit and SimpleLoop "
               "continue Phis at opt0";
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpSwitch) == 1u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpLoopMerge) == 1u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpPhi) >= 3u)
            << "the loop-header and case-exit forwarding Phis must stay native";
    };

    "spirv_switch_direct_outer_cyclic_switch_continue_uses_case_exit_trampoline"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *outer_selector =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *inner_selector =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *initial =
            kernel->create_value_argument(Type::of<uint32_t>());
        auto *entry = kernel->create_body_block();
        auto *outer_header = kernel->create_basic_block();
        XIRBuilder builder;
        builder.set_insertion_point(entry);
        builder.br(outer_header);

        builder.set_insertion_point(outer_header);
        auto *phi = builder.phi(
            Type::of<uint32_t>(), {{initial, entry}});
        auto *outer_switch = builder.switch_(outer_selector);
        auto *inner_header =
            outer_switch->create_case_block(0u);
        auto *outer_default =
            outer_switch->create_default_block();
        auto *outer_merge =
            outer_switch->create_merge_block();

        builder.set_insertion_point(inner_header);
        auto *inner_switch = builder.switch_(inner_selector);
        inner_switch->add_case(0u, outer_header);
        auto *inner_default =
            inner_switch->create_default_block();
        auto *inner_merge =
            inner_switch->create_merge_block();
        phi->add_incoming(initial, inner_header);
        builder.set_insertion_point(inner_default);
        builder.br(inner_merge);
        builder.set_insertion_point(inner_merge);
        builder.br(outer_merge);
        builder.set_insertion_point(outer_default);
        builder.br(outer_merge);
        builder.set_insertion_point(outer_merge);
        builder.return_void();

        expect(xir_verify_module(
                   &module, {.require_unique_merge_blocks = true})
                   .succeeded());
        auto plan = lc::spirv::ControlFlowPlan::create(kernel);
        auto &&outer_region = plan.switch_region(outer_switch);
        auto &&inner_region = plan.switch_region(inner_switch);
        expect(outer_region.loop_wrapped);
        expect(!inner_region.loop_wrapped);
        expect(inner_region.direct_exit_targets.contains(outer_header));
        auto outer_continue =
            lc::spirv::ControlFlowPlan::Target::synthetic(
                outer_region.continue_synthetic_index);
        expect_single_trampoline_to(
            plan, inner_region.case_targets.front(), outer_continue);
        auto *backedge_incoming =
            find_incoming(plan.phi_plan(phi), inner_header);
        expect(backedge_incoming != nullptr);
        if (backedge_incoming != nullptr) {
            expect(backedge_incoming
                       ->forwarding_synthetic_indices.size() == 2u);
            expect(backedge_incoming
                       ->forwarding_synthetic_indices[0u] ==
                   inner_region.case_targets.front().synthetic_index);
            expect(backedge_incoming
                       ->forwarding_synthetic_indices[1u] ==
                   outer_region.continue_synthetic_index);
        }

        Kernel1D ast_kernel = [](UInt, UInt, UInt) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &module);
        expect(validates(luisa::span{compiled.spv_bin}));
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpSwitch) == 2u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpLoopMerge) == 1u);
        expect(count_opcode(luisa::span{compiled.spv_bin},
                            spv::Op::OpPhi) >= 3u)
            << "the outer header and nested case-exit forwarding Phis must stay native";
    };

    // ---- backend-provable loop-control literals (4A.2) -------------------
    "spirv_loop_control_accepts_an_exact_counted_loop"_test = [] {
        auto fixture = create_counted_loop(4u);
        expect(xir_verify_module(
                   &fixture->module,
                   {.require_unique_merge_blocks = true})
                   .succeeded());
        auto options = lc::spirv::ControlFlowOptimizationPlan::Options{};
        auto decision =
            lc::spirv::plan_spirv_loop_control(fixture->loop, options);
        expect(decision.unroll()) << decision.reason;
        expect(eq(decision.trip_count, 4u)) << decision.reason;
        expect(decision.expanded_instruction_budget <=
               options.max_expanded_instructions);
        // The frozen decision reaches the physical OpLoopMerge.
        Kernel1D ast_kernel = [](UInt) noexcept {};
        fixture->kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = compile_exact_xir(
            ast_kernel.function()->function(), &fixture->module);
        expect(validates(luisa::span{compiled.spv_bin}));
        auto controls = loop_merge_controls(luisa::span{compiled.spv_bin});
        expect(eq(controls.size(), 1u));
        if (!controls.empty()) {
            expect(eq(controls.front(),
                      static_cast<uint32_t>(spv::LoopControlMask::Unroll)));
        }
        // The compute preset registers its explicit-Unroll pass only for a
        // module that carries the bit, and the result stays valid.
        {
            auto words = compiled.spv_bin;
            lc::spirv::SpirvOptimizerOptions optimizer_options;
            optimizer_options.level = 2;
            auto report = lc::spirv::optimize_spirv(
                words, optimizer_options);
            expect(report.succeeded) << report.diagnostics;
            expect(report.loop_unroll_registered)
                << "an accepted loop must make the unroll pass reachable";
            expect(validates(luisa::span{words}));
        }
        // The same module with the policy switch off keeps MaskNone.
        auto disabled = lc::spirv::plan_spirv_loop_control(
            fixture->loop,
            lc::spirv::ControlFlowOptimizationPlan::Options{
                .enable_loop_unroll = false});
        expect(!disabled.unroll());
    };

    "spirv_loop_control_rejects_header_non_phi_value_used_outside_loop"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto fixture = create_counted_loop(4u);
        auto *prepare = fixture->loop->prepare_block();
        auto *loop_merge = fixture->loop->merge_block();
        auto *condition = static_cast<Instruction *>(
            static_cast<ConditionalBranchInst *>(prepare->terminator())
                ->condition());
        auto *one = fixture->module.create_constant_one(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(condition);
        auto *header_value = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {fixture->induction, one});
        loop_merge->terminator()->remove_self();
        builder.set_insertion_point(loop_merge);
        static_cast<void>(builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
            {header_value, one}));
        builder.return_void();
        expect(xir_verify_module(&fixture->module).succeeded());
        auto decision =
            lc::spirv::plan_spirv_loop_control(fixture->loop, Options{});
        expect(decision.mask == spv::LoopControlMask::MaskNone);
        expect(!decision.unroll());
        expect(!decision.reason.empty());
        auto plan =
            lc::spirv::ControlFlowOptimizationPlan::create(fixture->kernel);
        expect(eq(plan.unrolled_loop_count(), 0u));
    };

    "spirv_loop_control_rejects_every_unproved_shape"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto options = Options{};
        // Over the checked trip-count threshold.
        auto small_budget = create_counted_loop(4u);
        expect(!lc::spirv::plan_spirv_loop_control(
                    small_budget->loop,
                    Options{.max_trip_count = 2u})
                    .unroll());
        // Over the checked expanded-instruction budget.
        expect(!lc::spirv::plan_spirv_loop_control(
                    small_budget->loop,
                    Options{.max_expanded_instructions = 4u})
                    .unroll());
        // A zero-trip loop is never worth unrolling.
        auto empty_loop = create_counted_loop(0u);
        expect(!lc::spirv::plan_spirv_loop_control(empty_loop->loop, options)
                    .unroll());
        // A non-constant bound has no exact trip count.
        {
            auto fixture = create_counted_loop(4u);
            auto *prepare = fixture->loop->prepare_block();
            auto *terminator = prepare->terminator();
            auto *compare = static_cast<ConditionalBranchInst *>(terminator);
            auto *condition =
                static_cast<ArithmeticInst *>(compare->condition());
            condition->set_operand(
                1u, fixture->kernel->arguments().front());
            expect(xir_verify_module(&fixture->module).succeeded());
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, options);
            expect(!decision.unroll()) << decision.reason;
            // A rejected loop must never reach the unroll pass.
            Kernel1D ast_kernel = [](UInt) noexcept {};
            fixture->kernel->set_block_size(
                ast_kernel.function()->function().block_size());
            auto compiled = compile_exact_xir(
                ast_kernel.function()->function(), &fixture->module);
            expect(validates(luisa::span{compiled.spv_bin}));
            auto controls =
                loop_merge_controls(luisa::span{compiled.spv_bin});
            expect(eq(controls.size(), 1u));
            if (!controls.empty()) {
                expect(eq(controls.front(),
                          static_cast<uint32_t>(
                              spv::LoopControlMask::MaskNone)));
            }
            auto words = compiled.spv_bin;
            lc::spirv::SpirvOptimizerOptions optimizer_options;
            optimizer_options.level = 2;
            auto report = lc::spirv::optimize_spirv(
                words, optimizer_options);
            expect(report.succeeded) << report.diagnostics;
            expect(!report.loop_unroll_registered)
                << "a MaskNone loop must keep the unroll pass unregistered";
        }
        // An early exit keeps the loop at MaskNone and keeps the CFG intact.
        {
            auto fixture = create_counted_loop(4u);
            auto *body = fixture->loop->body_block();
            auto *update = fixture->loop->update_block();
            auto *loop_merge = fixture->loop->merge_block();
            body->terminator()->remove_self();
            XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.cond_br(
                builder.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                             {fixture->induction,
                              fixture->module.create_constant_one(
                                  Type::of<uint32_t>())}),
                loop_merge, update);
            expect(xir_verify_module(&fixture->module).succeeded());
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, options);
            expect(!decision.unroll()) << decision.reason;
            expect(!decision.reason.empty());
        }
    };

    "spirv_loop_control_rejects_wrapping_and_overflow_bounds"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto options = Options{};
        // Wrapping infinite unsigned loops must never unroll.
        {
            auto f = create_typed_counted_loop<uint32_t>(
                3u, 0u, ArithmeticOp::BINARY_GREATER_EQUAL,
                ArithmeticOp::BINARY_SUB, 1u);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "uint32 i=3; i>=0; --i wraps past 0 and is infinite";
        }
        {
            auto f = create_typed_counted_loop<uint32_t>(
                3u, 0u, ArithmeticOp::BINARY_GREATER,
                ArithmeticOp::BINARY_SUB, 2u);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "uint32 i=3; i>0; i-=2 wraps past 0";
        }
        {
            auto f = create_typed_counted_loop<uint8_t>(
                250u, 255u, ArithmeticOp::BINARY_LESS_EQUAL,
                ArithmeticOp::BINARY_ADD, 2u);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "uint8 i=250; i<=255; i+=2 wraps past 255";
        }
        {
            auto f = create_typed_counted_loop<uint8_t>(
                250u, 255u, ArithmeticOp::BINARY_LESS,
                ArithmeticOp::BINARY_ADD, 4u);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "uint8 i=250; i<255; i+=4 wraps past 255";
        }
        // Wrapping signed induction variables and INT64 extremes must reject cleanly.
        {
            auto f = create_typed_counted_loop<int8_t>(
                124, 127, ArithmeticOp::BINARY_LESS_EQUAL,
                ArithmeticOp::BINARY_ADD, 2);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "int8 i=124; i<=127; i+=2 overflows on update";
        }
        {
            auto f = create_typed_counted_loop<int8_t>(
                124, 127, ArithmeticOp::BINARY_LESS,
                ArithmeticOp::BINARY_ADD, 2);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "int8 i=124; i<127; i+=2 overflows 126+2";
        }
        {
            auto f = create_typed_counted_loop<int8_t>(
                -125, -128, ArithmeticOp::BINARY_GREATER_EQUAL,
                ArithmeticOp::BINARY_SUB, 2);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "int8 i=-125; i>=-128; i-=2 underflows";
        }
        {
            auto max64 = std::numeric_limits<int64_t>::max();
            auto min64 = std::numeric_limits<int64_t>::min();
            auto f1 = create_typed_counted_loop<int64_t>(
                max64 - 1, max64, ArithmeticOp::BINARY_LESS_EQUAL,
                ArithmeticOp::BINARY_ADD, 2);
            expect(!lc::spirv::plan_spirv_loop_control(f1->loop, options).unroll());
            auto f2 = create_typed_counted_loop<int64_t>(
                min64 + 1, max64, ArithmeticOp::BINARY_LESS,
                ArithmeticOp::BINARY_SUB, min64);
            expect(!lc::spirv::plan_spirv_loop_control(f2->loop, options).unroll());
        }
        // Exact non-wrapping boundary cases must still unroll with exact trip counts.
        {
            auto f = create_typed_counted_loop<uint32_t>(
                3u, 0u, ArithmeticOp::BINARY_GREATER,
                ArithmeticOp::BINARY_SUB, 1u);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 3u));
        }
        {
            auto f = create_typed_counted_loop<uint8_t>(
                250u, 255u, ArithmeticOp::BINARY_LESS,
                ArithmeticOp::BINARY_ADD, 1u);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 5u));
        }
        {
            auto f = create_typed_counted_loop<int8_t>(
                124, 126, ArithmeticOp::BINARY_LESS_EQUAL,
                ArithmeticOp::BINARY_ADD, 1);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 3u));
        }
        {
            auto f = create_typed_counted_loop<int8_t>(
                -125, -127, ArithmeticOp::BINARY_GREATER_EQUAL,
                ArithmeticOp::BINARY_SUB, 1);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 3u));
        }
    };

    "spirv_loop_control_accepts_internal_if_within_budget"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto fixture = create_counted_loop(4u);
        auto *body = fixture->loop->body_block();
        auto *update = fixture->loop->update_block();
        body->terminator()->remove_self();
        XIRBuilder b;
        b.set_insertion_point(body);
        auto *cond = b.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                            {fixture->induction,
                             fixture->module.create_constant_zero(
                                 Type::of<uint32_t>())});
        auto *if_inst = b.if_(cond);
        auto *then_block = if_inst->create_true_block();
        auto *else_block = if_inst->create_false_block();
        auto *if_merge = if_inst->create_merge_block();
        b.set_insertion_point(then_block);
        b.br(if_merge);
        b.set_insertion_point(else_block);
        b.br(if_merge);
        b.set_insertion_point(if_merge);
        b.br(update);
        expect(xir_verify_module(&fixture->module).succeeded());
        auto decision = lc::spirv::plan_spirv_loop_control(
            fixture->loop, Options{});
        expect(decision.unroll()) << decision.reason;
        expect(eq(decision.trip_count, 4u));
    };

    "spirv_loop_control_rejects_non_induction_header_phi"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto options = Options{};
        // SPIRV-Tools' LoopUnroller documents single-induction LCSAA headers as
        // a precondition but does not enforce it: unrolling a loop whose header
        // also carries an accumulator Phi drops the loop-carried updates.
        // LoopInst: `for (i = 0, acc = 1; i < 4; ++i, acc += i)`.
        {
            auto fixture = create_counted_loop(4u);
            auto *update = fixture->loop->update_block();
            auto *preheader = fixture->induction->incoming(0u).block;
            auto *initial_acc =
                fixture->module.create_constant_one(Type::of<uint32_t>());
            XIRBuilder b;
            // Insert right after the induction Phi so every header Phi still
            // precedes the loop condition and terminator.
            b.set_insertion_point(fixture->induction);
            auto *acc = b.phi(Type::of<uint32_t>(), {});
            b.set_insertion_point(update->terminator()->prev());
            auto *next_acc = b.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {acc, fixture->induction});
            acc->add_incoming(initial_acc, preheader);
            acc->add_incoming(next_acc, update);
            expect(xir_verify_module(
                       &fixture->module,
                       {.require_unique_merge_blocks = true})
                       .succeeded());
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, options);
            expect(!decision.unroll()) << decision.reason;
            expect(!decision.reason.empty());

            Kernel1D ast_kernel = [](UInt) noexcept {};
            fixture->kernel->set_block_size(
                ast_kernel.function()->function().block_size());
            auto compiled = compile_exact_xir(
                ast_kernel.function()->function(), &fixture->module);
            expect(validates(luisa::span{compiled.spv_bin}));
            expect(count_opcode(luisa::span{compiled.spv_bin},
                                spv::Op::OpPhi) >= 2u);
            auto controls =
                loop_merge_controls(luisa::span{compiled.spv_bin});
            expect(eq(controls.size(), 1u));
            if (!controls.empty()) {
                expect(eq(controls.front(),
                          static_cast<uint32_t>(
                              spv::LoopControlMask::MaskNone)));
            }
            auto words = compiled.spv_bin;
            lc::spirv::SpirvOptimizerOptions optimizer_options;
            optimizer_options.level = 2;
            auto report = lc::spirv::optimize_spirv(
                words, optimizer_options);
            expect(report.succeeded) << report.diagnostics;
            expect(!report.loop_unroll_registered)
                << "a non-induction header Phi must keep the unroll pass unregistered";
            expect(validates(luisa::span{words}));
        }
        // SimpleLoopInst: the same accumulator Phi in the single-exit header
        // (`body_block()`), updated from the latch block.
        {
            auto fixture = create_simple_counted_loop(
                SimpleLoopHeaderShape::BRANCH_CONDITIONAL,
                ArithmeticOp::BINARY_LESS, 4u);
            auto *preheader = fixture->induction->incoming(0u).block;
            auto *latch = fixture->induction->incoming(1u).block;
            auto *initial_acc =
                fixture->module.create_constant_one(Type::of<uint32_t>());
            XIRBuilder b;
            b.set_insertion_point(fixture->induction);
            auto *acc = b.phi(Type::of<uint32_t>(), {});
            b.set_insertion_point(latch->terminator()->prev());
            auto *next_acc = b.call(
                Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD,
                {acc, fixture->induction});
            acc->add_incoming(initial_acc, preheader);
            acc->add_incoming(next_acc, latch);
            expect(xir_verify_module(
                       &fixture->module,
                       {.require_unique_merge_blocks = true,
                        .require_canonical_break_continue_targets = true})
                       .succeeded());
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, options);
            expect(!decision.unroll()) << decision.reason;
            expect(!decision.reason.empty());

            Kernel1D ast_kernel = [](UInt) noexcept {};
            fixture->kernel->set_block_size(
                ast_kernel.function()->function().block_size());
            auto compiled = compile_exact_xir(
                ast_kernel.function()->function(), &fixture->module);
            expect(validates(luisa::span{compiled.spv_bin}));
            expect(count_opcode(luisa::span{compiled.spv_bin},
                                spv::Op::OpPhi) >= 2u);
            auto controls =
                loop_merge_controls(luisa::span{compiled.spv_bin});
            expect(eq(controls.size(), 1u));
            if (!controls.empty()) {
                expect(eq(controls.front(),
                          static_cast<uint32_t>(
                              spv::LoopControlMask::MaskNone)));
            }
            auto words = compiled.spv_bin;
            lc::spirv::SpirvOptimizerOptions optimizer_options;
            optimizer_options.level = 2;
            auto report = lc::spirv::optimize_spirv(
                words, optimizer_options);
            expect(report.succeeded) << report.diagnostics;
            expect(!report.loop_unroll_registered)
                << "a non-induction simple-loop header Phi must keep the unroll pass unregistered";
            expect(validates(luisa::span{words}));
        }
    };

    // ---- Wave 2b / B13: `!=` trip-count proofs and `SimpleLoopInst` -------
    //
    // `i != bound` exits exactly on the bound, so the proof has to show that the
    // distance to the bound is a whole number of steps and that the induction
    // variable cannot wrap around the type before reaching it. The same proof is
    // shared by `LoopInst` (prepare/body/update) and `SimpleLoopInst`
    // (single-exit header), and `SimpleLoopInst` now reaches `OpLoopMerge Unroll`
    // as well.
    "spirv_loop_control_accepts_not_equal_relations"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto options = Options{};
        struct Accepted {
            int64_t trip_count;
            luisa::unique_ptr<CountedLoopFixture> fixture;
        };
        // Positive step.
        {
            auto f = create_typed_counted_loop<uint32_t>(
                0u, 8u, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 1u);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 8u));
        }
        // A stride larger than one keeps the exact quotient.
        {
            auto f = create_typed_counted_loop<uint32_t>(
                0u, 16u, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 2u);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 8u));
        }
        // Negative step.
        {
            auto f = create_typed_counted_loop<int32_t>(
                8, 0, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_SUB, 2);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 4u));
        }
        // Exact unsigned type boundary: 250 + 5 == 255 with no wrap.
        {
            auto f = create_typed_counted_loop<uint8_t>(
                250u, 255u, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 1u);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 5u));
        }
        // Exact signed type boundary: 124 + 3 == 127 with no overflow.
        {
            auto f = create_typed_counted_loop<int8_t>(
                124, 127, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 1);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 3u));
        }
        // `bound != i` (the comparison operands in the other order) flips back
        // to the same relation.
        {
            auto f = create_typed_counted_loop<uint32_t>(
                0u, 8u, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 1u);
            auto *prepare = f->loop->prepare_block();
            auto *condition = static_cast<ArithmeticInst *>(
                static_cast<ConditionalBranchInst *>(prepare->terminator())
                    ->condition());
            auto *lhs = condition->operand(0u);
            auto *rhs = condition->operand(1u);
            condition->set_operand(0u, rhs);
            condition->set_operand(1u, lhs);
            expect(xir_verify_module(&f->module).succeeded());
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(d.unroll()) << d.reason;
            expect(eq(d.trip_count, 8u));
        }
    };

    "spirv_loop_control_rejects_unprovable_not_equal_loops"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto options = Options{};
        // The step does not divide the distance to the bound, so the loop would
        // pass it without ever being equal.
        {
            auto f = create_typed_counted_loop<uint32_t>(
                0u, 5u, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 2u);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(!d.unroll()) << "0 != 5 step 2 never reaches 5";
            expect(d.reason.find("divide") != luisa::string::npos)
                << d.reason.c_str();
        }
        // Wrong direction: `i` moves away from the bound and would wrap first.
        {
            auto f = create_typed_counted_loop<int32_t>(
                10, 5, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 1);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "10 != 5 step +1 wraps around before reaching 5";
        }
        {
            auto f = create_typed_counted_loop<int8_t>(
                126, -128, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 1);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "int8 126 != -128 step +1 wraps at 127";
        }
        // Zero trip: the loop never runs.
        {
            auto f = create_typed_counted_loop<uint32_t>(
                4u, 4u, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 1u);
            auto d = lc::spirv::plan_spirv_loop_control(f->loop, options);
            expect(!d.unroll()) << "4 != 4 is a zero-trip loop";
            expect(!d.reason.empty());
        }
        // A provable but too large trip count stays rejected.
        {
            auto f = create_typed_counted_loop<uint32_t>(
                0u, 32u, ArithmeticOp::BINARY_NOT_EQUAL,
                ArithmeticOp::BINARY_ADD, 1u);
            expect(!lc::spirv::plan_spirv_loop_control(f->loop, options).unroll())
                << "32 iterations exceed the checked trip-count ceiling";
        }
    };

    "spirv_simple_loop_control_accepts_canonical_single_exit_headers"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        struct HeaderCase {
            SimpleLoopHeaderShape shape;
            ArithmeticOp relation;
            const char *label;
        };
        for (auto header_case :
             {HeaderCase{SimpleLoopHeaderShape::BRANCH_CONDITIONAL,
                         ArithmeticOp::BINARY_NOT_EQUAL,
                         "cond_br k != 8"},
              HeaderCase{SimpleLoopHeaderShape::BRANCH_CONDITIONAL,
                         ArithmeticOp::BINARY_LESS,
                         "cond_br k < 8"},
              HeaderCase{SimpleLoopHeaderShape::IF_NEGATED_NOT_EQUAL,
                         ArithmeticOp::BINARY_NOT_EQUAL,
                         "if (!(k != 8)) break"},
              HeaderCase{SimpleLoopHeaderShape::IF_NEGATED_NOT_EQUAL_FOLDED_MERGE,
                         ArithmeticOp::BINARY_NOT_EQUAL,
                         "if (!(k != 8)) break [folded merge]"},
              HeaderCase{SimpleLoopHeaderShape::IF_EQUAL,
                         ArithmeticOp::BINARY_EQUAL,
                         "if (k == 8) break"}}) {
            auto fixture = create_simple_counted_loop(
                header_case.shape, header_case.relation, 8u);
            expect(xir_verify_module(
                       &fixture->module,
                       {.require_unique_merge_blocks = true,
                        .require_canonical_break_continue_targets = true})
                       .succeeded())
                << header_case.label;
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, Options{});
            expect(decision.unroll()) << header_case.label << ": "
                                      << decision.reason.c_str();
            expect(eq(decision.trip_count, 8u)) << header_case.label;
            // The frozen decision reaches the physical `OpLoopMerge`.
            Kernel1D ast_kernel = [](UInt) noexcept {};
            fixture->kernel->set_block_size(
                ast_kernel.function()->function().block_size());
            auto compiled = compile_exact_xir(
                ast_kernel.function()->function(), &fixture->module);
            expect(validates(luisa::span{compiled.spv_bin}))
                << header_case.label;
            auto controls = loop_merge_controls(luisa::span{compiled.spv_bin});
            expect(eq(controls.size(), 1u)) << header_case.label;
            if (!controls.empty()) {
                expect(eq(controls.front(),
                          static_cast<uint32_t>(
                              spv::LoopControlMask::Unroll)))
                    << header_case.label;
            }
            // The per-function plan counts a `SimpleLoopInst` too.
            auto plan = lc::spirv::ControlFlowOptimizationPlan::create(
                fixture->kernel);
            expect(eq(plan.unrolled_loop_count(), 1u)) << header_case.label;
            expect(plan.loop_control(fixture->loop).unroll())
                << header_case.label;
        }
    };

    "spirv_simple_loop_control_rejects_unproved_shapes"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto options = Options{};
        // A secondary early break inside the body is not a single-exit loop.
        {
            auto fixture = create_simple_counted_loop(
                SimpleLoopHeaderShape::BRANCH_CONDITIONAL,
                ArithmeticOp::BINARY_NOT_EQUAL, 8u, /*with_early_exit=*/true);
            expect(xir_verify_module(
                       &fixture->module,
                       {.require_unique_merge_blocks = true,
                        .require_canonical_break_continue_targets = true})
                       .succeeded());
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, options);
            expect(!decision.unroll())
                << "a second way out of the loop must be rejected";
        }
        // Two latches close the same loop: the unrolled body cannot represent
        // both backedges.
        {
            auto fixture = create_simple_counted_loop(
                SimpleLoopHeaderShape::BRANCH_CONDITIONAL,
                ArithmeticOp::BINARY_NOT_EQUAL, 8u);
            auto *body = fixture->body;
            auto *latch = fixture->induction->incoming(1u).block;
            auto *next = fixture->induction->incoming(1u).value;
            latch->terminator()->remove_self();
            XIRBuilder builder;
            builder.set_insertion_point(latch);
            auto *second_latch = fixture->kernel->create_basic_block();
            builder.cond_br(
                builder.call(Type::of<bool>(), ArithmeticOp::BINARY_EQUAL,
                             {fixture->bound, fixture->bound}),
                body, second_latch);
            builder.set_insertion_point(second_latch);
            builder.br(body);
            fixture->induction->add_incoming(next, second_latch);
            expect(xir_verify_module(
                       &fixture->module,
                       {.require_unique_merge_blocks = true})
                       .succeeded());
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, options);
            expect(!decision.unroll()) << "two latches must be rejected";
        }
        // A non-constant bound has no exact trip count.
        {
            auto fixture = create_simple_counted_loop(
                SimpleLoopHeaderShape::BRANCH_CONDITIONAL,
                ArithmeticOp::BINARY_NOT_EQUAL, 8u);
            auto *comparison = static_cast<ArithmeticInst *>(
                static_cast<ConditionalBranchInst *>(
                    fixture->body->terminator())
                    ->condition());
            comparison->set_operand(
                1u, fixture->kernel->arguments().front());
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, options);
            expect(!decision.unroll())
                << "a non-constant bound has no exact trip count";
        }
        // Over the checked code-size budget.
        {
            auto fixture = create_simple_counted_loop(
                SimpleLoopHeaderShape::BRANCH_CONDITIONAL,
                ArithmeticOp::BINARY_NOT_EQUAL, 8u);
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop,
                Options{.max_expanded_instructions = 1u});
            expect(!decision.unroll())
                << "the expanded body must fit the code-size budget";
        }
        // The unroll policy switch keeps every simple loop at MaskNone.
        {
            auto fixture = create_simple_counted_loop(
                SimpleLoopHeaderShape::IF_EQUAL, ArithmeticOp::BINARY_EQUAL, 8u);
            auto decision = lc::spirv::plan_spirv_loop_control(
                fixture->loop, Options{.enable_loop_unroll = false});
            expect(!decision.unroll());
        }
    };

    "spirv_simple_loop_control_rejects_header_non_phi_value_used_outside_loop"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        auto fixture = create_simple_counted_loop(
            SimpleLoopHeaderShape::BRANCH_CONDITIONAL,
            ArithmeticOp::BINARY_NOT_EQUAL, 8u);
        auto *body = fixture->body;
        auto *merge = fixture->merge;
        auto *condition = static_cast<Instruction *>(
            static_cast<ConditionalBranchInst *>(body->terminator())
                ->condition());
        XIRBuilder builder;
        builder.set_insertion_point(condition);
        auto *header_value = builder.call(
            fixture->type, ArithmeticOp::BINARY_ADD,
            {fixture->induction, fixture->bound});
        merge->terminator()->remove_self();
        builder.set_insertion_point(merge);
        static_cast<void>(builder.call(
            fixture->type, ArithmeticOp::BINARY_ADD,
            {header_value, fixture->bound}));
        builder.return_void();
        expect(xir_verify_module(
                   &fixture->module,
                   {.require_unique_merge_blocks = true,
                    .require_canonical_break_continue_targets = true})
                   .succeeded());
        auto decision =
            lc::spirv::plan_spirv_loop_control(fixture->loop, Options{});
        expect(decision.mask == spv::LoopControlMask::MaskNone);
        expect(!decision.unroll());
        expect(!decision.reason.empty());
        auto plan =
            lc::spirv::ControlFlowOptimizationPlan::create(fixture->kernel);
        expect(eq(plan.unrolled_loop_count(), 0u));
    };

    "spirv_loop_control_trip_count_ceiling_and_environment_override"_test = [] {
        using Options = lc::spirv::ControlFlowOptimizationPlan::Options;
        // The default ceiling is 16 exact iterations.
        expect(eq(Options{}.max_trip_count, 16u));
        {
            ScopedEnvironmentVariable clear_hints{"LUISA_SPIRV_LOOP_HINTS",
                                                  nullptr};
            ScopedEnvironmentVariable clear_trip{
                "LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP", nullptr};
            expect(eq(Options::from_environment().max_trip_count, 16u));
            expect(Options::from_environment().enable_loop_unroll);
            // 16 tiny iterations fit, 17 do not.
            auto sixteen = create_counted_loop(16u);
            auto accepted = lc::spirv::plan_spirv_loop_control(
                sixteen->loop, Options{});
            expect(accepted.unroll()) << accepted.reason.c_str();
            expect(eq(accepted.trip_count, 16u));
            auto seventeen = create_counted_loop(17u);
            expect(!lc::spirv::plan_spirv_loop_control(
                        seventeen->loop, Options{})
                        .unroll());
        }
        // A configured ceiling replaces the default.
        {
            ScopedEnvironmentVariable trip{
                "LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP", "4"};
            auto options = Options::from_environment();
            expect(eq(options.max_trip_count, 4u));
            auto eight = create_counted_loop(8u);
            expect(!lc::spirv::plan_spirv_loop_control(eight->loop, options)
                        .unroll())
                << "8 iterations exceed the configured ceiling of 4";
            auto four = create_counted_loop(4u);
            expect(lc::spirv::plan_spirv_loop_control(four->loop, options)
                       .unroll());
        }
        // `0` rejects every loop, which is how the A/B baseline is measured.
        {
            ScopedEnvironmentVariable trip{
                "LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP", "0"};
            auto options = Options::from_environment();
            expect(eq(options.max_trip_count, 0u));
            auto one = create_counted_loop(1u);
            expect(!lc::spirv::plan_spirv_loop_control(one->loop, options)
                        .unroll());
        }
        // Invalid text falls back to the default instead of disabling the guard.
        for (auto invalid : {"", " 8", "8 ", "8x", "-1", "+8", "0x10",
                             "999999999999999999999999"}) {
            ScopedEnvironmentVariable trip{
                "LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP", invalid};
            auto options = Options::from_environment();
            expect(eq(options.max_trip_count, 16u))
                << "the invalid value '" << invalid
                << "' must fall back to the default ceiling";
        }
        // A value above the documented cap is clamped, not rejected.
        {
            ScopedEnvironmentVariable trip{
                "LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP", "100000"};
            expect(eq(Options::from_environment().max_trip_count, 65536u));
        }
        // The A/B switch still disables the whole plan.
        {
            ScopedEnvironmentVariable hints{"LUISA_SPIRV_LOOP_HINTS", "0"};
            expect(!Options::from_environment().enable_loop_unroll);
        }
    };

    "spirv_loop_control_accepts_simple_loop_with_folded_exit_merge"_test = [] {
        // Canonical post-indvar-simplify `$while (k < 8u)` shape produced by
        // `restructure_cfg`: `if (k < 8u)` runs the loop body directly in
        // `then` (ending in `continue header`) while `else == if_merge` holds
        // `break merge`.
        xir::Module module;
        auto *kernel = module.create_kernel();
        auto *entry = kernel->create_body_block();
        xir::XIRBuilder b;
        b.set_insertion_point(entry);
        auto *loop = b.simple_loop();
        auto *header = loop->create_body_block();
        auto *merge = loop->create_merge_block();

        auto zero = uint32_t{0u};
        auto one = uint32_t{1u};
        auto eight = uint32_t{8u};
        auto *c0 = module.create_constant(Type::of<uint32_t>(), &zero);
        auto *c1 = module.create_constant(Type::of<uint32_t>(), &one);
        auto *c8 = module.create_constant(Type::of<uint32_t>(), &eight);

        b.set_insertion_point(header);
        auto *iv = b.phi(Type::of<uint32_t>(), {{c0, entry}});
        auto *cmp = b.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS, {iv, c8});
        auto *if_inst = b.if_(cmp);
        auto *body_arm = if_inst->create_true_block();
        auto *if_merge = if_inst->create_merge_block();
        if_inst->set_false_target(if_merge);

        b.set_insertion_point(body_arm);
        auto *next = b.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD, {iv, c1});
        iv->add_incoming(next, body_arm);
        b.continue_(header);

        b.set_insertion_point(if_merge);
        b.break_(merge);

        b.set_insertion_point(merge);
        b.return_void();

        auto decision = lc::spirv::plan_spirv_loop_control(
            loop, lc::spirv::ControlFlowOptimizationPlan::Options{});
        expect(decision.unroll()) << decision.reason.c_str();
        expect(eq(decision.trip_count, 8u));
        expect(decision.mask == spv::LoopControlMask::Unroll);
    };

    // ---- Wave 3b: A09 (post-restructure dead-arg-elim) ----------------------
    "spirv_post_restructure_dead_arg_elim_drops_inactive_only_callable_arg"_test = [] {
        Module module;
        XIRBuilder builder;
        auto *uint_type = Type::of<uint32_t>();
        auto *zero = module.create_constant_zero(uint_type);

        // `dead_val` is only used by the payload of a structural merge block
        // that both `if` arms return past. Restructure keeps the merge identity
        // (it belongs to the selection), but the payload has no ordinary
        // predecessor, so `clear-spirv-inactive-payloads` deletes the only use
        // of the argument.
        auto *helper = module.create_callable(Type::of<void>());
        helper->set_name("inactive_only_arg_helper");
        auto *live_val = helper->create_value_argument(uint_type);
        auto *dead_val = helper->create_value_argument(uint_type);
        builder.set_insertion_point(helper->create_body_block());
        auto *guard = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL,
            {live_val, zero});
        auto *selection = builder.if_(guard);
        auto *true_arm = selection->create_true_block();
        auto *false_arm = selection->create_false_block();
        auto *dead_merge = selection->create_merge_block();
        builder.set_insertion_point(true_arm);
        builder.return_void();
        builder.set_insertion_point(false_arm);
        builder.return_void();
        builder.set_insertion_point(dead_merge);
        static_cast<void>(builder.call(
            uint_type, ArithmeticOp::BINARY_ADD, {live_val, dead_val}));
        builder.return_void();

        // Signature-constrained definition: both arguments are unused, but the
        // externally fixed ABI keeps every one of them.
        auto *constrained = module.create_callable(Type::of<void>());
        constrained->set_name("signature_constrained_helper");
        static_cast<void>(
            constrained->create_metadata<SignatureConstraintMD>());
        static_cast<void>(
            constrained->create_value_argument(uint_type));
        static_cast<void>(
            constrained->create_value_argument(uint_type));
        builder.set_insertion_point(constrained->create_body_block());
        builder.return_void();

        // Argument-local metadata is part of the preserved ABI, while the
        // unannotated sibling of the same definition is still removable.
        auto *annotated = module.create_callable(Type::of<void>());
        annotated->set_name("argument_metadata_helper");
        auto *annotated_live = annotated->create_value_argument(uint_type);
        auto *annotated_pinned = annotated->create_value_argument(uint_type);
        static_cast<void>(
            annotated->create_value_argument(uint_type));
        annotated_pinned->add_comment("argument-local ABI metadata");
        builder.set_insertion_point(annotated->create_body_block());
        static_cast<void>(builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_NOT_EQUAL,
            {annotated_live, zero}));
        builder.return_void();

        auto *kernel = module.create_kernel();
        auto *live_source = kernel->create_value_argument(uint_type);
        auto *dead_source = kernel->create_value_argument(uint_type);
        builder.set_insertion_point(kernel->create_body_block());
        auto *helper_call = builder.call(
            nullptr, helper, {live_source, dead_source});
        auto *constrained_call = builder.call(
            nullptr, constrained, {live_source, dead_source});
        auto *annotated_call = builder.call(
            nullptr, annotated,
            {live_source, dead_source, dead_source});
        builder.return_void();
        expect(xir_verify_module(&module).succeeded());

        auto boundary =
            spirv::create_spirv_codegen_post_restructure_pipeline();
        [[maybe_unused]] auto stats = boundary.run(&module);

        // A09: one pipeline invocation drops the argument whose only use was
        // inside the cleared inactive payload, from the signature *and* from
        // every call site.
        auto helper_arguments = size_t{0u};
        const xir::Argument *helper_argument = nullptr;
        for (auto *argument : helper->arguments()) {
            helper_argument = argument;
            ++helper_arguments;
        }
        expect(eq(helper_arguments, 1u));
        expect(helper_argument == live_val)
            << "the live argument must survive in its original position";
        expect(eq(helper_call->argument_count(), 1u));
        expect(helper_call->argument(0u) == live_source);

        // Safety guards are preserved: the constrained definition keeps its
        // whole ABI, and an annotated argument is never removed even though an
        // unannotated sibling of the same function is.
        expect(eq(constrained->arguments().count_size(), 2u));
        expect(eq(constrained_call->argument_count(), 2u));
        expect(eq(annotated->arguments().count_size(), 2u));
        expect(eq(annotated_call->argument_count(), 2u));
        auto annotated_arguments = luisa::vector<const xir::Argument *>{};
        for (auto *argument : annotated->arguments()) {
            annotated_arguments.emplace_back(argument);
        }
        expect(eq(annotated_arguments.size(), 2u));
        expect(annotated_arguments.front() == annotated_live);
        expect(annotated_arguments.back() == annotated_pinned)
            << "the annotated argument owns ABI metadata and must be retained";

        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded());
    };

    // ---- Wave 3b: A10 (callable reference-argument usage) -------------------
    "spirv_argument_usage_tracks_callable_reference_arguments"_test = [] {
        Module module;
        XIRBuilder builder;
        auto *uint_type = Type::of<uint32_t>();
        auto *array_type = Type::array(uint_type, 4u);
        auto *zero = module.create_constant_zero(uint_type);

        // Leaf callable: direct (non-GEP) load/store of its own reference
        // parameters.
        auto *c2 = module.create_callable(Type::of<void>());
        c2->set_name("c2");
        auto *c2_ro = c2->create_reference_argument(uint_type);
        auto *c2_rw = c2->create_reference_argument(uint_type);
        builder.set_insertion_point(c2->create_body_block());
        auto *loaded = builder.load(uint_type, c2_ro);
        builder.store(c2_rw, loaded);
        builder.return_void();

        // Relay callable: forwards GEP-derived pointers, so the storage owner
        // usage can only be recovered by resolving the GEP chain.
        auto *c1 = module.create_callable(Type::of<void>());
        c1->set_name("c1");
        auto *c1_ro = c1->create_reference_argument(array_type);
        auto *c1_rw = c1->create_reference_argument(array_type);
        builder.set_insertion_point(c1->create_body_block());
        auto *ro_element = builder.gep(uint_type, c1_ro, {zero});
        auto *rw_element = builder.gep(uint_type, c1_rw, {zero});
        builder.call(nullptr, c2, {ro_element, rw_element});
        builder.return_void();

        // The kernel passes local allocations, which are not arguments of the
        // caller and therefore contribute no caller-side dependency.
        auto *kernel = module.create_kernel();
        builder.set_insertion_point(kernel->create_body_block());
        auto *local_ro = builder.alloca_local(array_type);
        auto *local_rw = builder.alloca_local(array_type);
        builder.call(nullptr, c1, {local_ro, local_rw});
        builder.return_void();
        expect(xir_verify_module(&module).succeeded());

        auto analysis = lc::spirv::analyze_spirv_function_argument_usage(
            &module);
        // `Function`/`Argument` must name the XIR types: the AST also declares
        // `luisa::compute::Function` in this translation unit.
        auto usage_of = [&analysis](
                            const xir::Function *function,
                            const xir::Argument *argument) noexcept {
            return lc::spirv::spirv_function_argument_usage_of(
                analysis, function, argument);
        };
        auto has_usage = [](Usage usage, Usage flag) noexcept {
            return (luisa::to_underlying(usage) &
                    luisa::to_underlying(flag)) != 0u;
        };

        // The leaf callable names its direct reference parameters.
        auto c2_ro_usage = usage_of(c2, c2_ro);
        auto c2_rw_usage = usage_of(c2, c2_rw);
        expect(has_usage(c2_ro_usage, Usage::READ));
        expect(!has_usage(c2_ro_usage, Usage::WRITE))
            << "a reference that is only loaded must never report WRITE";
        expect(has_usage(c2_rw_usage, Usage::WRITE));

        // A10: the write reaches the caller's reference parameter through the
        // GEP actual of the call site, and the read stays read-only there.
        auto c1_ro_usage = usage_of(c1, c1_ro);
        auto c1_rw_usage = usage_of(c1, c1_rw);
        expect(has_usage(c1_ro_usage, Usage::READ))
            << "a GEP-derived read of a reference parameter is a read of the "
               "owning argument";
        expect(!has_usage(c1_ro_usage, Usage::WRITE));
        expect(has_usage(c1_rw_usage, Usage::WRITE))
            << "a GEP-derived store of a reference parameter is a write of the "
               "owning argument";

        // The kernel's local allocations are not arguments, so no kernel
        // argument gains usage.
        for (auto *argument : kernel->arguments()) {
            expect(usage_of(kernel, argument) == Usage::NONE);
        }
    };

    // ---- Wave 3b: A10 (exact-XIR NonWritable) -------------------------------
    "spirv_nonwritable_respects_exact_xir_callable_usage_and_aliasing"_test = [] {
        auto *uint_type = Type::of<uint32_t>();
        auto *buffer_type = Type::buffer(uint_type);
        auto has_usage = [](Usage usage, Usage flag) noexcept {
            return (luisa::to_underlying(usage) &
                    luisa::to_underlying(flag)) != 0u;
        };
        // Public AST usage of one kernel argument (the conservative contract the
        // host synchronization and the descriptor type are derived from).
        auto ast_usage_of = [](luisa::compute::Function ast_kernel, size_t index) noexcept {
            auto arguments = ast_kernel.arguments();
            return ast_kernel.variable_usage(arguments[index].uid());
        };
        auto named_buffers = [](luisa::span<const uint32_t> words) {
            return spirv_named_variables_with_prefix(words, "_buf_");
        };

        // Case A: the AST still contains a store (so the public AST usage is
        // READ_WRITE and the descriptor stays a UAV), while the exact XIR module
        // only reads the buffer inside an outlined callable. The declaration is
        // provably immutable, so it must carry `NonWritable` - and it must keep
        // `Aliased`, because the memory can still be exported elsewhere.
        {
            Module module;
            XIRBuilder builder;
            auto *zero = module.create_constant_zero(uint_type);
            auto *reader = module.create_callable(Type::of<void>());
            reader->set_name("read_only_callee");
            auto *reader_buffer =
                reader->create_resource_argument(buffer_type);
            builder.set_insertion_point(reader->create_body_block());
            static_cast<void>(builder.call(
                uint_type, ResourceReadOp::BUFFER_READ,
                {reader_buffer, zero}));
            builder.return_void();
            auto *kernel = module.create_kernel();
            auto *ro_buf = kernel->create_resource_argument(buffer_type);
            builder.set_insertion_point(kernel->create_body_block());
            builder.call(nullptr, reader, {ro_buf});
            builder.return_void();
            expect(xir_verify_module(&module).succeeded());

            Kernel1D ast_kernel = [](BufferUInt buffer) noexcept {
                // The AST keeps a write that the exact XIR no longer contains.
                buffer.write(0u, 1u);
            };
            expect(has_usage(ast_usage_of(
                                 ast_kernel.function()->function(), 0u),
                             Usage::WRITE))
                << "the fixture premise is an AST usage that still reports a "
                   "write";
            kernel->set_block_size(
                ast_kernel.function()->function().block_size());
            auto compiled = compile_exact_xir(
                ast_kernel.function()->function(), &module);
            auto words = luisa::span{compiled.spv_bin};
            expect(validates(words));
            auto buffers = named_buffers(words);
            expect(eq(buffers.size(), 1u))
                << "the fixture must emit exactly one user buffer descriptor";
            if (buffers.size() == 1u) {
                expect(spirv_variable_has_decoration(
                    words, buffers.front().second,
                    spv::Decoration::NonWritable))
                    << "an exact-XIR read-only user buffer must be emitted as "
                       "NonWritable even when the AST usage kept a dead write";
                expect(spirv_variable_has_decoration(
                    words, buffers.front().second,
                    spv::Decoration::Aliased))
                    << "a read-only user buffer must still be Aliased";
            }
        }

        // Case B: an outlined callable reads `ro_buf` while writing `rw_buf`, so
        // some user resource of the module is writable. Distinct declarations
        // over one Vulkan memory object alias each other, therefore neither
        // buffer may claim `NonWritable`.
        {
            Module module;
            XIRBuilder builder;
            auto *zero = module.create_constant_zero(uint_type);
            auto *mixed = module.create_callable(Type::of<void>());
            mixed->set_name("mixed_callee");
            auto *mixed_ro = mixed->create_resource_argument(buffer_type);
            auto *mixed_rw = mixed->create_resource_argument(buffer_type);
            builder.set_insertion_point(mixed->create_body_block());
            auto *value = builder.call(
                uint_type, ResourceReadOp::BUFFER_READ, {mixed_ro, zero});
            builder.call(ResourceWriteOp::BUFFER_WRITE,
                         {mixed_rw, zero, value});
            builder.return_void();
            auto *kernel = module.create_kernel();
            auto *ro_buf = kernel->create_resource_argument(buffer_type);
            auto *rw_buf = kernel->create_resource_argument(buffer_type);
            builder.set_insertion_point(kernel->create_body_block());
            builder.call(nullptr, mixed, {ro_buf, rw_buf});
            builder.return_void();
            expect(xir_verify_module(&module).succeeded());

            Kernel1D ast_kernel = [](BufferUInt ro, BufferUInt rw) noexcept {
                static_cast<void>(ro.read(0u));
                rw.write(0u, 1u);
            };
            expect(!has_usage(ast_usage_of(
                                  ast_kernel.function()->function(), 0u),
                              Usage::WRITE))
                << "the read-only argument must not be writable in the AST";
            kernel->set_block_size(
                ast_kernel.function()->function().block_size());
            auto compiled = compile_exact_xir(
                ast_kernel.function()->function(), &module);
            auto words = luisa::span{compiled.spv_bin};
            expect(validates(words));
            auto buffers = named_buffers(words);
            expect(eq(buffers.size(), 2u));
            for (auto &&[name, id] : buffers) {
                expect(!spirv_variable_has_decoration(
                    words, id, spv::Decoration::NonWritable))
                    << name.c_str()
                    << " must not be NonWritable while another user resource "
                       "of the same module is written";
                expect(spirv_variable_has_decoration(
                    words, id, spv::Decoration::Aliased))
                    << name.c_str() << " must stay Aliased";
            }
        }

        // Case C: the kernel only reads `ro_buf` directly, but it authors the
        // indirect-dispatch buffer. That authored buffer is a user resource too
        // and may be an imported alias of `ro_buf` (the runtime explicitly
        // supports importing the dispatch buffer as a buffer view), so the exact
        // XIR write must suppress `NonWritable` on the read-only declaration.
        // This is the host-side equivalent of
        // `vk_user_compute_indirect_author_buffer_alias_contract`.
        {
            Module module;
            XIRBuilder builder;
            auto *zero = module.create_constant_zero(uint_type);
            auto *one = module.create_constant_one(uint_type);
            auto *reader = module.create_callable(Type::of<void>());
            reader->set_name("read_only_callee");
            auto *reader_buffer =
                reader->create_resource_argument(buffer_type);
            builder.set_insertion_point(reader->create_body_block());
            static_cast<void>(builder.call(
                uint_type, ResourceReadOp::BUFFER_READ,
                {reader_buffer, zero}));
            builder.return_void();
            auto *kernel = module.create_kernel();
            auto *ro_buf = kernel->create_resource_argument(buffer_type);
            auto *commands = kernel->create_reference_argument(
                Type::of<IndirectDispatchBuffer>());
            builder.set_insertion_point(kernel->create_body_block());
            builder.call(nullptr, reader, {ro_buf});
            builder.call(ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT,
                         {commands, one});
            builder.return_void();
            expect(xir_verify_module(&module).succeeded());

            // The indirect-dispatch buffer is a reference argument, not an
            // `is_resource()` argument, so this write can only be seen through
            // the exact-XIR analysis.
            auto analysis = lc::spirv::analyze_spirv_function_argument_usage(
                &module);
            expect(has_usage(lc::spirv::spirv_function_argument_usage_of(
                                 analysis, kernel, commands),
                             Usage::WRITE))
                << "an authored indirect-dispatch buffer must report WRITE";

            Kernel1D ast_kernel = [](BufferUInt ro,
                                     Var<IndirectDispatchBuffer> commands) noexcept {
                commands.set_dispatch_count(1u);
                static_cast<void>(ro.read(0u));
            };
            kernel->set_block_size(
                ast_kernel.function()->function().block_size());
            auto compiled = compile_exact_xir(
                ast_kernel.function()->function(), &module);
            auto words = luisa::span{compiled.spv_bin};
            expect(validates(words));
            auto buffers = named_buffers(words);
            expect(!buffers.empty());
            for (auto &&[name, id] : buffers) {
                expect(!spirv_variable_has_decoration(
                    words, id, spv::Decoration::NonWritable))
                    << name.c_str()
                    << " must not be NonWritable while the module authors the "
                       "indirect-dispatch buffer";
            }
        }
    };
}
