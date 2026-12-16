// Test for structured Loop.prepare blocks whose SPIR-V lowering expands into
// multiple physical blocks.
// This test covers:
// - plain CFG loops restructured into unconditional/conditional Loop.prepare
//   blocks that hold a word-masked byte-buffer write
// - xir_verify_module and restructure_cfg acceptance of the resulting shape
// - post-restructure mem2reg loop-carried Phis in the split prepare header
// - exact XIR -> SPIR-V emission validation with OpLoopMerge in the loop header

#include "ut/ut.hpp"
#include <cstdlib>
#include <spirv-tools/libspirv.hpp>
#include <luisa/ast/type_registry.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/store.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/mem2reg.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/verifier.h>
#include "spirv_codegen/entry.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void set_environment_variable(const char *name, const char *value) noexcept {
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
    ScopedEnvironmentVariable(const char *name, const char *value) noexcept
        : _name{name} {
        if (auto previous = std::getenv(name)) { _previous.emplace(previous); }
        set_environment_variable(name, value);
    }
    ~ScopedEnvironmentVariable() noexcept {
        set_environment_variable(_name, _previous ? _previous->c_str() : nullptr);
    }
    ScopedEnvironmentVariable(const ScopedEnvironmentVariable &) = delete;
    ScopedEnvironmentVariable &operator=(const ScopedEnvironmentVariable &) = delete;
};

[[nodiscard]] bool validates(luisa::span<const uint32_t> words) noexcept {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    return tools.Validate(words.data(), words.size());
}

[[nodiscard]] size_t count_opcode(luisa::span<const uint32_t> words, spv::Op expected) noexcept {
    auto count = size_t{0u};
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = size_t{words[offset] >> 16u};
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        count += opcode == expected ? 1u : 0u;
        offset += word_count;
    }
    return count;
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

void expect_module_valid(Module &module) noexcept {
    auto verification = xir_verify_module(
        &module, {.require_unique_merge_blocks = true});
    expect(verification.succeeded())
        << (verification.errors.empty() ? "unknown XIR verification error" :
                                          verification.errors.front().message.c_str());
}

void expect_restructures_cleanly(Module &module) noexcept {
    auto info = restructure_cfg_pass_run_on_module(&module);
    expect(info.succeeded());
    expect(info.restructured_loop_count >= 1u);
    expect(info.irreducible_region_count == 0u);
    expect(info.unstructured_branch_count == 0u);
    expect(info.invalid_construct_count == 0u);
}

void expect_emits_valid_spirv(Module &module, KernelFunction *kernel) noexcept {
    Kernel1D ast_kernel = [](ByteBufferVar, UInt, UInt) noexcept {};
    kernel->set_block_size(
        ast_kernel.function()->function().block_size());
    auto compiled = compile_exact_xir(
        ast_kernel.function()->function(), &module);
    auto words = luisa::span{compiled.spv_bin};
    expect(validates(words));
    // The dynamic byte offset forces the word-storage masked compare-exchange
    // lowering, so the module contains the outer loop header plus the inner
    // lowering loops.
    expect(count_opcode(words, spv::Op::OpAtomicCompareExchange) >= 1u);
    expect(count_opcode(words, spv::Op::OpLoopMerge) >= 2u);
    expect(count_opcode(words, spv::Op::OpPhi) >= 1u);
}

struct PlainLoopFixture {
    KernelFunction *kernel{nullptr};
    AllocaInst *counter{nullptr};
    BasicBlock *entry{nullptr};
    BasicBlock *header{nullptr};
    BasicBlock *body{nullptr};
    BasicBlock *merge{nullptr};
};

// entry: counter = alloca; store 0; br header.
// header: load counter; byte_buffer_write(buffer, offset, value); then either
//   unconditional br body (unconditional prepare after restructuring) or
//   conditional br body/merge (conditional prepare after restructuring).
// body: load counter; store counter + 1; br header (or cond_br header/merge).
// merge: return.
PlainLoopFixture make_plain_loop(Module &module, bool conditional_prepare) noexcept {
    PlainLoopFixture fixture;
    auto *kernel = module.create_kernel();
    fixture.kernel = kernel;
    auto *buffer = kernel->create_resource_argument(
        Type::buffer(nullptr));
    auto *offset = kernel->create_value_argument(Type::of<uint32_t>());
    auto *limit = kernel->create_value_argument(Type::of<uint32_t>());
    auto *zero = module.create_constant_zero(Type::of<uint32_t>());
    auto *one = module.create_constant_one(Type::of<uint32_t>());
    fixture.entry = kernel->create_body_block();
    fixture.header = kernel->create_basic_block();
    fixture.body = kernel->create_basic_block();
    fixture.merge = kernel->create_basic_block();
    XIRBuilder builder;
    builder.set_insertion_point(fixture.entry);
    fixture.counter = builder.alloca_local(Type::of<uint32_t>());
    builder.store(fixture.counter, zero);
    builder.br(fixture.header);

    builder.set_insertion_point(fixture.header);
    auto *header_value = builder.load(Type::of<uint32_t>(), fixture.counter);
    builder.call(ResourceWriteOp::BYTE_BUFFER_WRITE, {buffer, offset, header_value});
    if (conditional_prepare) {
        auto *header_condition = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {header_value, limit});
        builder.cond_br(header_condition, fixture.body, fixture.merge);
        builder.set_insertion_point(fixture.body);
        auto *body_value = builder.load(Type::of<uint32_t>(), fixture.counter);
        auto *next = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {body_value, one});
        builder.store(fixture.counter, next);
        builder.br(fixture.header);
    } else {
        builder.br(fixture.body);
        builder.set_insertion_point(fixture.body);
        auto *body_value = builder.load(Type::of<uint32_t>(), fixture.counter);
        auto *next = builder.call(
            Type::of<uint32_t>(), ArithmeticOp::BINARY_ADD, {body_value, one});
        builder.store(fixture.counter, next);
        auto *body_condition = builder.call(
            Type::of<bool>(), ArithmeticOp::BINARY_LESS, {next, limit});
        builder.cond_br(body_condition, fixture.header, fixture.merge);
    }
    builder.set_insertion_point(fixture.merge);
    builder.return_void();
    return fixture;
}

void run_loop_prepare_reproducer(bool conditional_prepare) noexcept {
    Module module;
    auto fixture = make_plain_loop(module, conditional_prepare);
    expect_module_valid(module);
    expect_restructures_cleanly(module);
    expect_module_valid(module);
    static_cast<void>(mem2reg_pass_run_on_module(&module));
    expect_module_valid(module);
    expect_emits_valid_spirv(module, fixture.kernel);
}

}// namespace

void reg_loop_prepare_splitting() {
    "unconditional_loop_prepare_with_split_lowering_validates"_test = [] {
        run_loop_prepare_reproducer(false);
    };
    "conditional_loop_prepare_with_split_lowering_validates"_test = [] {
        run_loop_prepare_reproducer(true);
    };
}

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    reg_loop_prepare_splitting();
    return 0;
}
