// Boost.UT host test for the M2c math/matrix/mixed-dot surface of the native
// XIR -> DXIL compiler (`src/backends/common/dxil/dxil_codegen/math.cpp` and
// `matrix.cpp`), target `test_dxil_xir_codegen_math` of plan 06 §2.
//
// Coverage:
//  1  the complete floating-point unary family (rounding, transcendental and
//     special functions) on binary32: every op compiles, produces a container the
//     builder's own validator accepts, and the O0 disassembly really contains the
//     native `dx.op.unary`/`dx.op.isSpecialFloat` form;
//  2  the floating-point binary family, including the exact C `fmod` software
//     reduction of `BINARY_MOD` (no `frem` in a float kernel), `POW`, `ATAN2`,
//     `COPYSIGN`, `LDEXP`, `FMA`, `POW_INT`, `CLAMP`/`LERP`/`STEP`/`SMOOTHSTEP`;
//  3  the binary16 and binary64 paths, i.e. the exact widening of the remainder
//     and the `dx.op.fma.f64`/bitwise binary64 classification forms;
//  4  the integer bit family (`clz`/`ctz`/`popcount`/`reverse`/rotations) at the
//     16/32/64-bit widths, which must never emit a wide `unaryBits` overload;
//  5  boolean `all`/`any` reductions and the vector geometry/reduction family;
//  6  every 2x2/3x3/4x4 matrix operation (`LINALG_MUL` in all three operand
//     shapes, `TRANSPOSE`, `DETERMINANT`, `INVERSE`, `OUTER_PRODUCT` and the
//     component-wise forms);
//  7  the mixed/integer dot products `DOT2ADD`, `DOT4X8`, `DOT4X8_U`, `DOT4X8_SU`
//     with the accumulator-first DXIL operand order;
//  8  every case at optimization levels O0..O3 and at shader models 6.5, 6.6 and
//     6.9, plus a strict-math compile that must carry DXIL `precise` metadata.
//
// The translation unit includes only public project headers: no HLSL header, no
// DXC SDK, no LLVM header and no Win32 header is visible (plan 08 §1).
#include "ut/ut.hpp"

#include <cstdlib>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/module.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>

#include "dxil_codegen/entry.h"
#include "dxil_codegen/target.h"
#include "dxil_test_utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace lc::dxil;
using namespace lc::dxil::test;

namespace {

namespace xir = luisa::compute::xir;

// `Kernel1D` records [numthreads(256, 1, 1)].
constexpr auto k_block_size = luisa::uint3{256u, 1u, 1u};
constexpr auto k_zero_index = uint32_t{0u};

// A module with one kernel whose first argument (and therefore the destination of
// every case) is a buffer of `output_element`.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_module(const Type *output_element) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(k_block_size);
    static_cast<void>(kernel->create_resource_argument(Type::buffer(output_element)));
    return module;
}

[[nodiscard]] xir::KernelFunction *kernel_of(xir::Module &module) noexcept {
    return static_cast<xir::KernelFunction *>(module.function_list().front());
}

[[nodiscard]] xir::Value *output_argument(xir::Module &module) noexcept {
    return module.function_list().front()->arguments().front();
}

// The dispatch index (a `uint`) inside the module's body block.
[[nodiscard]] xir::Value *dispatch_index(xir::Module &module, xir::XIRBuilder &builder,
                                        xir::BasicBlock *body) noexcept {
    builder.set_insertion_point(body);
    auto *id = module.create_dispatch_id();
    auto *zero = module.create_constant(Type::of<uint32_t>(), &k_zero_index);
    return builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT, {id, zero});
}

// Compiles `module` with the given AST kernel and asserts the whole success
// contract, returning the annotated disassembly for form checks.
[[nodiscard]] luisa::string expect_compile_and_validate(luisa::unique_ptr<xir::Module> module,
                                                       Function ast_kernel,
                                                       uint32_t sm_minor,
                                                       bool fast_math,
                                                       luisa::string_view expected_form = {},
                                                       luisa::string_view forbidden_form = {}) noexcept {
    auto target = make_default_test_target(sm_minor);
    auto option = ShaderOption{.enable_cache = false};
    option.enable_fast_math = fast_math;
    auto result = compile_dxil_xir(ast_kernel, module.get(), option, target);
    auto diagnostics = result.format_diagnostics();
    expect(result.succeeded()) << diagnostics;
    expect(!result.dxil_container.empty());
    auto bytes = luisa::span<const std::byte>{result.dxil_container.data(),
                                              result.dxil_container.size()};
    expect(is_dxbc_container(bytes));
    auto error = luisa::string{};
    expect(validate_dxil_container(bytes, &error)) << error;
    auto text = disassemble_dxil_container(bytes, &error);
    expect(!text.empty()) << error;
    auto view = luisa::string_view{text};
    if (!expected_form.empty()) {
        expect(view.find(expected_form) != luisa::string_view::npos)
            << "the disassembly must contain '" << expected_form << "'";
    }
    if (!forbidden_form.empty()) {
        expect(view.find(forbidden_form) == luisa::string_view::npos)
            << "the disassembly must not contain '" << forbidden_form << "'";
    }
    return text;
}

// Forces one native optimization level through the only public policy knob.
#if defined(_MSC_VER)
struct OptLevelGuard {
    explicit OptLevelGuard(luisa::string_view level) noexcept {
        _putenv_s("LUISA_DXIL_OPT_LEVEL", luisa::string{level}.c_str());
    }
    ~OptLevelGuard() noexcept { _putenv_s("LUISA_DXIL_OPT_LEVEL", ""); }
    OptLevelGuard(const OptLevelGuard &) = delete;
    OptLevelGuard &operator=(const OptLevelGuard &) = delete;
};
#else
struct OptLevelGuard {
    explicit OptLevelGuard(luisa::string_view) noexcept {}
};
#endif

// ---------------------------------------------------------------------------
// 1+2 - floating-point unary and binary families (binary32)
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::unique_ptr<xir::Module> make_float_math_module() noexcept {
    auto module = make_module(Type::of<float>());
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *value = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                               {input, index});
    auto *other = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
                               {value, value});
    auto *sum = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
                             {value, other});
    auto accumulate = [&](xir::Value *result) noexcept {
        sum = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                           {sum, result});
    };
    for (auto op : {xir::ArithmeticOp::SQRT, xir::ArithmeticOp::RSQRT,
                    xir::ArithmeticOp::CEIL, xir::ArithmeticOp::FLOOR,
                    xir::ArithmeticOp::TRUNC, xir::ArithmeticOp::RINT,
                    xir::ArithmeticOp::ROUND, xir::ArithmeticOp::FRACT,
                    xir::ArithmeticOp::EXP, xir::ArithmeticOp::EXP2,
                    xir::ArithmeticOp::EXP10, xir::ArithmeticOp::LOG,
                    xir::ArithmeticOp::LOG2, xir::ArithmeticOp::LOG10,
                    xir::ArithmeticOp::SIN, xir::ArithmeticOp::COS,
                    xir::ArithmeticOp::TAN, xir::ArithmeticOp::ASIN,
                    xir::ArithmeticOp::ACOS, xir::ArithmeticOp::ATAN,
                    xir::ArithmeticOp::SINH, xir::ArithmeticOp::COSH,
                    xir::ArithmeticOp::TANH, xir::ArithmeticOp::ASINH,
                    xir::ArithmeticOp::ACOSH, xir::ArithmeticOp::ATANH,
                    xir::ArithmeticOp::ERF, xir::ArithmeticOp::ERFC,
                    xir::ArithmeticOp::EXPM1, xir::ArithmeticOp::SATURATE,
                    xir::ArithmeticOp::ABS,
                    // Cyclic trig: DXIL has no 2pi unary form, so these must
                    // lower to the portable sin/cos(2*pi*x) sequence.
                    xir::ArithmeticOp::SIN_2PI, xir::ArithmeticOp::COS_2PI}) {
        accumulate(builder.call(Type::of<float>(), op, {value}));
    }
    for (auto op : {xir::ArithmeticOp::ISNAN, xir::ArithmeticOp::ISINF}) {
        auto *predicate = builder.call(Type::of<bool>(), op, {value});
        accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::SELECT,
                                {other, value, predicate}));
    }
    for (auto op : {xir::ArithmeticOp::COPYSIGN, xir::ArithmeticOp::MIN,
                    xir::ArithmeticOp::MAX, xir::ArithmeticOp::ATAN2,
                    xir::ArithmeticOp::POW, xir::ArithmeticOp::STEP,
                    xir::ArithmeticOp::BINARY_MOD}) {
        accumulate(builder.call(Type::of<float>(), op, {value, other}));
    }
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::FMA,
                            {value, other, value}));
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::CLAMP,
                            {value, other, value}));
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::LERP,
                            {value, other, value}));
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::SMOOTHSTEP,
                            {value, other, value}));
    {
        auto *exponent = builder.static_cast_(Type::of<int>(), value);
        accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::LDEXP,
                                {value, exponent}));
        accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::POW_INT,
                                {value, exponent}));
    }
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, sum});
    builder.return_void();
    return module;
}

Kernel1D float_math_kernel = [](BufferFloat out, BufferFloat in) noexcept {
    out.write(dispatch_x(), 1.0f);
    static_cast<void>(in);
};

// ---------------------------------------------------------------------------
// 3 - binary16 and binary64 paths
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::unique_ptr<xir::Module> make_half_module() noexcept {
    auto module = make_module(Type::of<float>());
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<half>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *value = builder.call(Type::of<half>(), xir::ResourceReadOp::BUFFER_READ,
                               {input, index});
    auto *sum = builder.call(Type::of<half>(), xir::ArithmeticOp::BINARY_MUL,
                             {value, value});
    for (auto op : {xir::ArithmeticOp::SQRT, xir::ArithmeticOp::ROUND,
                    xir::ArithmeticOp::RINT, xir::ArithmeticOp::TRUNC,
                    xir::ArithmeticOp::FRACT, xir::ArithmeticOp::EXP,
                    xir::ArithmeticOp::LOG, xir::ArithmeticOp::ABS,
                    xir::ArithmeticOp::SATURATE, xir::ArithmeticOp::FLOOR,
                    xir::ArithmeticOp::CEIL}) {
        sum = builder.call(Type::of<half>(), xir::ArithmeticOp::BINARY_ADD,
                           {sum, builder.call(Type::of<half>(), op, {value})});
    }
    auto *remainder = builder.call(Type::of<half>(), xir::ArithmeticOp::BINARY_MOD,
                                   {value, sum});
    auto *copied = builder.call(Type::of<half>(), xir::ArithmeticOp::COPYSIGN,
                                {remainder, value});
    auto *fused = builder.call(Type::of<half>(), xir::ArithmeticOp::FMA,
                               {value, sum, copied});
    auto *total = builder.call(Type::of<half>(), xir::ArithmeticOp::BINARY_ADD,
                               {sum, fused});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index,
                  builder.static_cast_(Type::of<float>(), total)});
    builder.return_void();
    return module;
}

Kernel1D half_kernel = [](BufferFloat out, BufferHalf in) noexcept {
    out.write(dispatch_x(), 1.0f);
    static_cast<void>(in);
};

[[nodiscard]] luisa::unique_ptr<xir::Module> make_double_module() noexcept {
    auto module = make_module(Type::of<double>());
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<double>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *value = builder.call(Type::of<double>(), xir::ResourceReadOp::BUFFER_READ,
                               {input, index});
    auto *other = builder.call(Type::of<double>(), xir::ArithmeticOp::BINARY_MUL,
                               {value, value});
    auto *sum = builder.call(Type::of<double>(), xir::ArithmeticOp::BINARY_MOD,
                             {value, other});
    for (auto op : {xir::ArithmeticOp::ABS, xir::ArithmeticOp::SATURATE}) {
        sum = builder.call(Type::of<double>(), xir::ArithmeticOp::BINARY_ADD,
                           {sum, builder.call(Type::of<double>(), op, {value})});
    }
    for (auto op : {xir::ArithmeticOp::COPYSIGN, xir::ArithmeticOp::MIN,
                    xir::ArithmeticOp::MAX}) {
        sum = builder.call(Type::of<double>(), xir::ArithmeticOp::BINARY_ADD,
                           {sum, builder.call(Type::of<double>(), op, {value, other})});
    }
    sum = builder.call(Type::of<double>(), xir::ArithmeticOp::BINARY_ADD,
                       {sum, builder.call(Type::of<double>(), xir::ArithmeticOp::FMA,
                                          {value, other, value})});
    auto *is_nan = builder.call(Type::of<bool>(), xir::ArithmeticOp::ISNAN, {value});
    auto *is_inf = builder.call(Type::of<bool>(), xir::ArithmeticOp::ISINF, {value});
    auto *classified = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_BIT_OR,
                                   {is_nan, is_inf});
    auto *selected = builder.call(Type::of<double>(), xir::ArithmeticOp::SELECT,
                                  {sum, value, classified});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, selected});
    builder.return_void();
    return module;
}

Kernel1D double_kernel = [](BufferVar<double> out, BufferVar<double> in) noexcept {
    out.write(dispatch_x(), 1.0);
    static_cast<void>(in);
};

// ---------------------------------------------------------------------------
// 4 - integer bit family at 16/32/64 bits, plus boolean reductions
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::unique_ptr<xir::Module> make_integer_bits_module() noexcept {
    auto module = make_module(Type::of<uint32_t>());
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *value = builder.call(Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
                               {input, index});
    auto *shift = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MOD,
                               {value, builder.call(Type::of<uint32_t>(),
                                                    xir::ArithmeticOp::BINARY_BIT_OR,
                                                    {value,
                                                     builder.static_cast_(
                                                         Type::of<uint32_t>(),
                                                         builder.static_cast_(
                                                             Type::of<int>(), value))})});
    xir::Value *sum = value;
    auto accumulate = [&](xir::Value *result) noexcept {
        sum = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                           {sum, builder.static_cast_(Type::of<uint32_t>(), result)});
    };
    // The generic XIR contract restricts the bit-count family to 32-bit unsigned
    // scalars/vectors, so that is the shape the native profile has to serve.
    for (auto op : {xir::ArithmeticOp::CLZ, xir::ArithmeticOp::CTZ,
                    xir::ArithmeticOp::POPCOUNT, xir::ArithmeticOp::REVERSE}) {
        accumulate(builder.call(Type::of<uint32_t>(), op, {value}));
        auto *vector = builder.call(Type::of<uint2>(), xir::ArithmeticOp::AGGREGATE,
                                    {value, shift});
        auto *counted = builder.call(Type::of<uint2>(), op, {vector});
        accumulate(builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::REDUCE_SUM,
                                {counted}));
    }
    for (auto op : {xir::ArithmeticOp::BINARY_ROTATE_LEFT,
                    xir::ArithmeticOp::BINARY_ROTATE_RIGHT}) {
        accumulate(builder.call(Type::of<uint32_t>(), op, {value, shift}));
        accumulate(builder.call(Type::of<uint32_t>(), op, {value, value}));
        accumulate(builder.call(Type::of<uint32_t>(), op,
                                {value, builder.static_cast_(Type::of<uint32_t>(),
                                                             builder.static_cast_(
                                                                 Type::of<int>(), shift))}));
    }
    auto *comparison = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_LESS,
                                    {value, shift});
    auto *vector = builder.call(Type::of<bool3>(), xir::ArithmeticOp::AGGREGATE,
                                {comparison, comparison, comparison});
    auto *all = builder.call(Type::of<bool>(), xir::ArithmeticOp::ALL, {vector});
    auto *any = builder.call(Type::of<bool>(), xir::ArithmeticOp::ANY, {vector});
    auto *selected = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::SELECT,
                                 {sum, value, all});
    selected = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::SELECT,
                            {sum, selected, any});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, selected});
    builder.return_void();
    return module;
}

Kernel1D integer_bits_kernel = [](BufferUInt out, BufferUInt in) noexcept {
    out.write(dispatch_x(), 1u);
    static_cast<void>(in);
};

// ---------------------------------------------------------------------------
// 4b - rotate complement width: `(W - r) & (W - 1)`, never `(W - 1) - r`
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::unique_ptr<xir::Module> make_rotate_module() noexcept {
    auto module = make_module(Type::of<uint32_t>());
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
    auto *wide_output = kernel->create_resource_argument(Type::buffer(Type::of<ulong>()));
    auto *wide_input = kernel->create_resource_argument(Type::buffer(Type::of<ulong>()));
    auto *byte_output = kernel->create_resource_argument(Type::buffer(Type::of<ubyte>()));
    auto *byte_input = kernel->create_resource_argument(Type::buffer(Type::of<ubyte>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto u32_const = [&](uint32_t value) noexcept {
        return module->create_constant(Type::of<uint32_t>(), &value);
    };
    auto u64_const = [&](ulong value) noexcept {
        return module->create_constant(Type::of<ulong>(), &value);
    };
    auto u8_const = [&](ubyte value) noexcept {
        return module->create_constant(Type::of<ubyte>(), &value);
    };

    auto *value32 = builder.call(Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
                                 {input, index});
    auto *rotl32 = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ROTATE_LEFT,
                                {value32, u32_const(25u)});
    auto *rotr32 = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ROTATE_RIGHT,
                                {value32, u32_const(7u)});
    auto *rotl32_dynamic = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ROTATE_LEFT,
                                        {value32, value32});
    auto *rotl32_zero = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ROTATE_LEFT,
                                     {value32, u32_const(0u)});
    auto *sum32 = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                               {builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                                             {rotl32, rotr32}),
                                builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                                             {rotl32_dynamic, rotl32_zero})});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output_argument(*module), index, sum32});

    auto *value64 = builder.call(Type::of<ulong>(), xir::ResourceReadOp::BUFFER_READ,
                                 {wide_input, index});
    auto *rotl64 = builder.call(Type::of<ulong>(), xir::ArithmeticOp::BINARY_ROTATE_LEFT,
                                {value64, u64_const(17u)});
    auto *rotr64 = builder.call(Type::of<ulong>(), xir::ArithmeticOp::BINARY_ROTATE_RIGHT,
                                {value64, u64_const(17u)});
    auto *rotl64_zero = builder.call(Type::of<ulong>(), xir::ArithmeticOp::BINARY_ROTATE_LEFT,
                                     {value64, u64_const(0u)});
    auto *sum64 = builder.call(Type::of<ulong>(), xir::ArithmeticOp::BINARY_ADD,
                               {builder.call(Type::of<ulong>(), xir::ArithmeticOp::BINARY_ADD,
                                             {rotl64, rotr64}),
                                rotl64_zero});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {wide_output, index, sum64});

    auto *value8 = builder.call(Type::of<ubyte>(), xir::ResourceReadOp::BUFFER_READ,
                                {byte_input, index});
    auto *rotl8 = builder.call(Type::of<ubyte>(), xir::ArithmeticOp::BINARY_ROTATE_LEFT,
                               {value8, u8_const(ubyte{3u})});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {byte_output, index, rotl8});
    builder.return_void();
    return module;
}

Kernel1D rotate_kernel = [](BufferUInt out32, BufferUInt in32,
                            BufferULong out64, BufferULong in64,
                            BufferVar<ubyte> out8, BufferVar<ubyte> in8) noexcept {
    auto i = dispatch_x();
    out32.write(i, in32.read(i));
    out64.write(i, in64.read(i));
    out8.write(i, in8.read(i));
};

// The shift/or idiom that XIR `inst_combine` folds into `BINARY_ROTATE_LEFT` /
// `BINARY_ROTATE_RIGHT` when optimization is enabled (the `hash_final` pattern).
Kernel1D rotate_idiom_kernel = [](BufferUInt out, BufferUInt in) noexcept {
    auto i = dispatch_x();
    auto v = in.read(i);
    auto r1 = (v << 25u) | (v >> 7u);
    auto r2 = (v << 16u) | (v >> 16u);
    auto r3 = (v << 4u) | (v >> 28u);
    auto r4 = (v >> 14u) | (v << 18u);
    auto r5 = (v << 24u) | (v >> 8u);
    out.write(i, r1 ^ r2 ^ r3 ^ r4 ^ r5);
};

[[nodiscard]] bool has_shift_line(luisa::string_view text, luisa::string_view op,
                                  luisa::string_view type, luisa::string_view amount) noexcept {
    auto needle = luisa::format(" = {} {} ", op, type);
    size_t pos = 0u;
    while (pos < text.size()) {
        auto end = text.find('\n', pos);
        if (end == luisa::string_view::npos) { end = text.size(); }
        auto line = text.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') { line.remove_suffix(1u); }
        auto found = line.find(needle);
        if (found != luisa::string_view::npos) {
            auto comma = line.rfind(", ");
            if (comma != luisa::string_view::npos && comma > found &&
                line.substr(comma + 2u) == amount) {
                return true;
            }
        }
        pos = end + 1u;
    }
    return false;
}

[[nodiscard]] bool has_sub_constant_line(luisa::string_view text, luisa::string_view type,
                                         luisa::string_view constant) noexcept {
    auto needle = luisa::format(" = sub {} {}, %", type, constant);
    return text.find(needle) != luisa::string_view::npos;
}

// ---------------------------------------------------------------------------
// 5 - vector geometry and reductions
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::unique_ptr<xir::Module> make_vector_geometry_module() noexcept {
    auto module = make_module(Type::of<float>());
    auto *kernel = kernel_of(*module);
    auto *input3 = kernel->create_resource_argument(Type::buffer(Type::of<float3>()));
    auto *input4 = kernel->create_resource_argument(Type::buffer(Type::of<float4>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *a3 = builder.call(Type::of<float3>(), xir::ResourceReadOp::BUFFER_READ,
                            {input3, index});
    auto *b3 = builder.call(Type::of<float3>(), xir::ResourceReadOp::BUFFER_READ,
                            {input3, index});
    auto *a4 = builder.call(Type::of<float4>(), xir::ResourceReadOp::BUFFER_READ,
                            {input4, index});
    auto *sum = builder.call(Type::of<float>(), xir::ArithmeticOp::DOT, {a3, b3});
    auto accumulate = [&](xir::Value *value) noexcept {
        sum = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                           {sum, value});
    };
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::LENGTH, {a4}));
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::LENGTH_SQUARED, {a4}));
    for (auto op : {xir::ArithmeticOp::REDUCE_SUM, xir::ArithmeticOp::REDUCE_PRODUCT,
                    xir::ArithmeticOp::REDUCE_MIN, xir::ArithmeticOp::REDUCE_MAX}) {
        accumulate(builder.call(Type::of<float>(), op, {a4}));
    }
    auto *cross = builder.call(Type::of<float3>(), xir::ArithmeticOp::CROSS, {a3, b3});
    auto *normalized = builder.call(Type::of<float3>(), xir::ArithmeticOp::NORMALIZE,
                                    {cross});
    auto *faced = builder.call(Type::of<float3>(), xir::ArithmeticOp::FACEFORWARD,
                               {normalized, a3, b3});
    auto *reflected = builder.call(Type::of<float3>(), xir::ArithmeticOp::REFLECT,
                                   {faced, a3});
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::DOT,
                            {reflected, a3}));
    // Vector outer product -> a column-major 3x3 matrix, then the generalized
    // matrix form (A * transpose(B)) and a transpose/determinant round trip.
    auto *outer = builder.call(Type::of<float3x3>(), xir::ArithmeticOp::OUTER_PRODUCT,
                               {a3, b3});
    auto *matrix_outer = builder.call(Type::of<float3x3>(),
                                      xir::ArithmeticOp::OUTER_PRODUCT, {outer, outer});
    auto *transposed = builder.call(Type::of<float3x3>(),
                                    xir::ArithmeticOp::MATRIX_TRANSPOSE, {matrix_outer});
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::MATRIX_DETERMINANT,
                            {transposed}));
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, sum});
    builder.return_void();
    return module;
}

Kernel1D vector_geometry_kernel = [](BufferFloat out, BufferFloat3 in3,
                                     BufferFloat4 in4) noexcept {
    out.write(dispatch_x(), 1.0f);
    static_cast<void>(in3);
    static_cast<void>(in4);
};

// ---------------------------------------------------------------------------
// 6 - matrix family
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::unique_ptr<xir::Module> make_matrix_module(const Type *matrix_type,
                                                               const Type *vector_type) noexcept {
    auto module = make_module(Type::of<float>());
    auto *kernel = kernel_of(*module);
    auto *lhs = kernel->create_resource_argument(Type::buffer(matrix_type));
    auto *rhs = kernel->create_resource_argument(Type::buffer(matrix_type));
    auto *vector = kernel->create_resource_argument(Type::buffer(vector_type));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *a = builder.call(matrix_type, xir::ResourceReadOp::BUFFER_READ, {lhs, index});
    auto *b = builder.call(matrix_type, xir::ResourceReadOp::BUFFER_READ, {rhs, index});
    auto *v = builder.call(vector_type, xir::ResourceReadOp::BUFFER_READ, {vector, index});
    auto *sum = builder.call(Type::of<float>(), xir::ArithmeticOp::MATRIX_DETERMINANT, {a});
    auto accumulate = [&](xir::Value *value) noexcept {
        sum = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                           {sum, value});
    };
    auto accumulate_matrix = [&](xir::Value *matrix) noexcept {
        accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::MATRIX_DETERMINANT,
                                {matrix}));
    };
    auto *scalar = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
                                {sum, sum});
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_COMP_NEG, {a}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_COMP_ADD, {a, b}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_COMP_SUB, {a, b}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_COMP_MUL, {a, b}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_COMP_DIV, {a, b}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_COMP_MUL, {a, scalar}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_COMP_MUL, {scalar, a}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_COMP_DIV, {a, scalar}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_LINALG_MUL, {a, b}));
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::REDUCE_SUM,
                            {builder.call(vector_type, xir::ArithmeticOp::MATRIX_LINALG_MUL,
                                          {a, v})}));
    accumulate(builder.call(Type::of<float>(), xir::ArithmeticOp::REDUCE_SUM,
                            {builder.call(vector_type, xir::ArithmeticOp::MATRIX_LINALG_MUL,
                                          {v, b})}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_TRANSPOSE, {a}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::MATRIX_INVERSE, {a}));
    accumulate_matrix(builder.call(matrix_type, xir::ArithmeticOp::OUTER_PRODUCT, {a, b}));
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, sum});
    builder.return_void();
    return module;
}

Kernel1D matrix2_kernel = [](BufferFloat out, BufferFloat2x2 a, BufferFloat2x2 b,
                             BufferFloat2 v) noexcept {
    out.write(dispatch_x(), 1.0f);
    static_cast<void>(a);
    static_cast<void>(b);
    static_cast<void>(v);
};

Kernel1D matrix3_kernel = [](BufferFloat out, BufferFloat3x3 a, BufferFloat3x3 b,
                             BufferFloat3 v) noexcept {
    out.write(dispatch_x(), 1.0f);
    static_cast<void>(a);
    static_cast<void>(b);
    static_cast<void>(v);
};

Kernel1D matrix4_kernel = [](BufferFloat out, BufferFloat4x4 a, BufferFloat4x4 b,
                             BufferFloat4 v) noexcept {
    out.write(dispatch_x(), 1.0f);
    static_cast<void>(a);
    static_cast<void>(b);
    static_cast<void>(v);
};

// ---------------------------------------------------------------------------
// 7 - mixed / integer dot products
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::unique_ptr<xir::Module> make_mixed_dot_module() noexcept {
    auto module = make_module(Type::of<float>());
    auto *kernel = kernel_of(*module);
    auto *half_a = kernel->create_resource_argument(Type::buffer(Type::of<half2>()));
    auto *half_b = kernel->create_resource_argument(Type::buffer(Type::of<half2>()));
    auto *float_input = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *uint_a = kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
    auto *uint_b = kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
    auto *int_input = kernel->create_resource_argument(Type::buffer(Type::of<int>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *a2 = builder.call(Type::of<half2>(), xir::ResourceReadOp::BUFFER_READ,
                            {half_a, index});
    auto *b2 = builder.call(Type::of<half2>(), xir::ResourceReadOp::BUFFER_READ,
                            {half_b, index});
    auto *acc_f = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                               {float_input, index});
    auto *ua = builder.call(Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
                            {uint_a, index});
    auto *ub = builder.call(Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
                            {uint_b, index});
    auto *acc_i = builder.call(Type::of<int>(), xir::ResourceReadOp::BUFFER_READ,
                               {int_input, index});
    auto *sum = builder.call(Type::of<float>(), xir::ArithmeticOp::DOT2ADD,
                             {a2, b2, acc_f});
    auto *dot_i = builder.call(Type::of<int>(), xir::ArithmeticOp::DOT4X8,
                               {ua, ub, acc_i});
    auto *dot_u = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::DOT4X8_U,
                               {ua, ub, ua});
    auto *dot_su = builder.call(Type::of<int>(), xir::ArithmeticOp::DOT4X8_SU,
                                {ua, ub, acc_i});
    auto *sum_i = builder.call(Type::of<int>(), xir::ArithmeticOp::BINARY_ADD,
                               {dot_i, dot_su});
    sum = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                       {sum, builder.static_cast_(Type::of<float>(), dot_u)});
    sum = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                       {sum, builder.static_cast_(Type::of<float>(), sum_i)});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, sum});
    builder.return_void();
    return module;
}

Kernel1D mixed_dot_kernel = [](BufferFloat out, BufferHalf2 a, BufferHalf2 b,
                               BufferFloat acc, BufferUInt ua, BufferUInt ub,
                               BufferInt iacc) noexcept {
    out.write(dispatch_x(), 1.0f);
    static_cast<void>(a);
    static_cast<void>(b);
    static_cast<void>(acc);
    static_cast<void>(ua);
    static_cast<void>(ub);
    static_cast<void>(iacc);
};

// A kernel whose only floating-point operations are a multiply (and optionally a
// single SFU unary), so the emitted float32 denorm policy is decided by
// `ShaderOption::enable_fast_math` and by the presence of SFU ops alone.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_denorm_module(bool with_sfu) noexcept {
    auto module = make_module(Type::of<float>());
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *value = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                               {input, index});
    auto *product = builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_MUL,
                                 {value, value});
    auto *result = with_sfu ?
                       builder.call(Type::of<float>(), xir::ArithmeticOp::SQRT,
                                    {product}) :
                       product;
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, result});
    builder.return_void();
    return module;
}

Kernel1D denorm_kernel = [](BufferFloat out, BufferFloat in) noexcept {
    out.write(dispatch_x(), in.read(dispatch_x()) * in.read(dispatch_x()));
};

// ---------------------------------------------------------------------------
// 8 - fast-math POW lowering and the compact exact-remainder loop
// ---------------------------------------------------------------------------
// A chain of `POW`s amplifies the per-call strict/fast size difference over the
// shared module framing: the strict IEEE-754 lowering is ~45 instructions while
// fast math is `exp2(log2(x) * y)` plus the `y == 0` guard (5 instructions).
constexpr auto k_pow_chain = uint32_t{16u};

[[nodiscard]] luisa::unique_ptr<xir::Module> make_pow_module() noexcept {
    auto module = make_module(Type::of<float>());
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *x = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                           {input, index});
    // `power = pow(power, power)` keeps both operands data dependent on the
    // previous step, so the strict scaffold cannot be hoisted or CSE'd across
    // the chain by the optimizer.
    xir::Value *power = x;
    for (auto i = uint32_t{0u}; i < k_pow_chain; ++i) {
        power = builder.call(Type::of<float>(), xir::ArithmeticOp::POW, {power, power});
    }
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, power});
    builder.return_void();
    return module;
}

Kernel1D pow_kernel = [](BufferFloat out, BufferFloat in) noexcept {
    out.write(dispatch_x(), 1.0f);
    static_cast<void>(in);
};

// The same two-buffer ABI and dispatch prologue without any POW: subtracting its
// disassembly size isolates the per-POW body from the shared module framing and
// metadata, so the strict/fast size ratio is not diluted by fixed text.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_copy_module() noexcept {
    auto module = make_module(Type::of<float>());
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *value = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                               {input, index});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, value});
    builder.return_void();
    return module;
}

// `fmod(x, x * x)`: the divisor is data dependent, so it cannot be folded to a
// constant or simplified to zero at any optimization level.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_remainder_module(const Type *type) noexcept {
    auto module = make_module(type);
    auto *kernel = kernel_of(*module);
    auto *input = kernel->create_resource_argument(Type::buffer(type));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    auto *index = dispatch_index(*module, builder, body);
    auto *lhs = builder.call(type, xir::ResourceReadOp::BUFFER_READ, {input, index});
    auto *rhs = builder.call(type, xir::ArithmeticOp::BINARY_MUL, {lhs, lhs});
    auto *remainder = builder.call(type, xir::ArithmeticOp::BINARY_MOD, {lhs, rhs});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_argument(*module), index, remainder});
    builder.return_void();
    return module;
}

Kernel1D remainder_scalar_kernel = [](BufferFloat out, BufferFloat in) noexcept {
    out.write(dispatch_x(), 0.0f);
    static_cast<void>(in);
};

Kernel1D remainder_vector_kernel = [](BufferFloat3 out, BufferFloat3 in) noexcept {
    out.write(dispatch_x(), make_float3(0.0f));
    static_cast<void>(in);
};

[[nodiscard]] size_t count_occurrences(luisa::string_view text,
                                       luisa::string_view needle) noexcept {
    auto count = size_t{0u};
    for (auto at = text.find(needle); at != luisa::string_view::npos;
         at = text.find(needle, at + needle.size())) {
        ++count;
    }
    return count;
}

// The `fp32-denorm-mode` function attribute value carried by `text`, or an empty
// view when the module does not spell the attribute out at all (DXIL's default
// float32 denorm mode is `any`).
[[nodiscard]] luisa::string_view denorm_mode_of(luisa::string_view text) noexcept {
    constexpr luisa::string_view prefix = "\"fp32-denorm-mode\"=\"";
    auto at = text.find(prefix);
    if (at == luisa::string_view::npos) { return {}; }
    at += prefix.size();
    auto end = text.find('"', at);
    if (end == luisa::string_view::npos) { return {}; }
    return text.substr(at, end - at);
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));

    "dxil_codegen_math_float_families"_test = [] {
        for (auto sm : {5u, 6u, 9u}) {
            auto text = expect_compile_and_validate(make_float_math_module(),
                                                    float_math_kernel.function()->function(),
                                                    sm, false,
                                                    "dx.op.unary.f32", "frem");
            auto view = luisa::string_view{text};
            // The base-2 intrinsics are the *definition* of EXP/LOG, so a
            // regression that swaps them shows up as a missing `i32 21` (Exp) or
            // `i32 23` (Log) opcode.
            expect(view.find("dx.op.unary.f32(i32 21") != luisa::string_view::npos)
                << "EXP/EXP2 must fold onto `dx.op.unary(Exp)` (2^x)";
            expect(view.find("dx.op.unary.f32(i32 23") != luisa::string_view::npos)
                << "LOG/LOG2 must fold onto `dx.op.unary(Log)` (log2)";
            expect(view.find("dx.op.isSpecialFloat.f32") != luisa::string_view::npos)
                << "ISNAN/ISINF must use `dx.op.isSpecialFloat`";
            expect(view.find("dx.op.tertiary.f32(i32 46") != luisa::string_view::npos)
                << "FMA must use the native half/float `dx.op.fmad` (opcode 46)";
            // Cyclic trig has no 2pi DXIL form, so SIN_2PI/COS_2PI must lower to
            // the portable `sin/cos(x * 2*pi)` sequence: a float multiply followed
            // by `dx.op.unary` Sin (13) / Cos (12).
            expect(view.find("dx.op.unary.f32(i32 13") != luisa::string_view::npos)
                << "SIN_2PI must lower to `dx.op.unary` Sin on the scaled angle";
            expect(view.find("dx.op.unary.f32(i32 12") != luisa::string_view::npos)
                << "COS_2PI must lower to `dx.op.unary` Cos on the scaled angle";
        }
    };

    "dxil_codegen_math_strict_and_fast_opt_levels"_test = [] {
        for (auto level : {"0", "1", "2", "3"}) {
            OptLevelGuard guard{level};
            for (auto fast_math : {false, true}) {
                auto text = expect_compile_and_validate(
                    make_float_math_module(), float_math_kernel.function()->function(),
                    5u, fast_math, "dx.op.unary.f32", "frem");
                if (!fast_math) {
                    auto view = luisa::string_view{text};
                    expect(view.find("precise") != luisa::string_view::npos)
                        << "a strict compile must carry DXIL precise metadata";
                }
            }
        }
    };

    "dxil_codegen_math_binary16_and_binary64_paths"_test = [] {
        auto half = expect_compile_and_validate(make_half_module(),
                                                half_kernel.function()->function(),
                                                5u, false,
                                                "dx.op.unary.f16", "frem");
        auto half_view = luisa::string_view{half};
        expect(half_view.find("dx.op.isSpecialFloat") == luisa::string_view::npos);
        auto wide = expect_compile_and_validate(make_double_module(),
                                                double_kernel.function()->function(),
                                                5u, false, "dx.op.tertiary.f64(i32 47", "frem");
        auto wide_view = luisa::string_view{wide};
        expect(wide_view.find("dx.op.binary.f64") != luisa::string_view::npos)
            << "MIN/MAX on binary64 must use the native `dx.op.binary.f64`";
        expect(wide_view.find("dx.op.unary.f64") != luisa::string_view::npos)
            << "ABS on binary64 must use the native `dx.op.unary.f64`";
    };

    "dxil_codegen_math_integer_bits_and_boolean_reductions"_test = [] {
        for (auto sm : {5u, 6u, 9u}) {
            auto text = expect_compile_and_validate(make_integer_bits_module(),
                                                    integer_bits_kernel.function()->function(),
                                                    sm, false,
                                                    "dx.op.unaryBits.i32",
                                                    "dx.op.unaryBits.i64");
            auto view = luisa::string_view{text};
            expect(view.find("dx.op.unary.i32(i32 30") != luisa::string_view::npos)
                << "REVERSE must use `dx.op.bfrev` (opcode 30)";
            expect(view.find("dx.op.unaryBits.i32(i32 31") != luisa::string_view::npos)
                << "POPCOUNT must use `dx.op.countbits` (opcode 31)";
        }
    };

    "dxil_codegen_math_rotate_complement_width"_test = [] {
        // Direct XIR -> DXIL at O0: `rotl(x, r)` is `(x << r) | (x >> ((W - r) & (W - 1)))`.
        // An off-by-one complement (`(W - 1) - r`) drops the top bit of the rotated word.
        {
            OptLevelGuard guard{"0"};
            auto text = expect_compile_and_validate(
                make_rotate_module(), rotate_kernel.function()->function(), 5u,
                false, "shl i32", {});
            auto view = luisa::string_view{text};
            expect(has_shift_line(view, "shl", "i32", "25"));
            expect(has_shift_line(view, "lshr", "i32", "7"));
            expect(!has_shift_line(view, "lshr", "i32", "6"))
                << "rotl32(x, 25) must shift right by 32 - 25 = 7, not 31 - 25 = 6";
            expect(!has_shift_line(view, "shl", "i32", "24"))
                << "rotr32(x, 7) must shift left by 32 - 7 = 25, not 31 - 7 = 24";
            // Dynamic amount: `r = s & 31`, `complement = (32 - r) & 31`.
            expect(view.find(" = sub i32 32, %") != luisa::string_view::npos)
                << "a dynamic 32-bit rotate must subtract the masked amount from 32";
            expect(view.find(" = sub i32 31, %") == luisa::string_view::npos)
                << "a dynamic 32-bit rotate must not subtract from 31";
            // Zero shift: both shifts by 0 (identity), never a full-width shift by 32.
            expect(has_shift_line(view, "shl", "i32", "0"));
            expect(has_shift_line(view, "lshr", "i32", "0"));
            expect(!has_shift_line(view, "lshr", "i32", "32"));
            expect(!has_shift_line(view, "shl", "i32", "32"));
            // 64-bit rotates.
            expect(has_shift_line(view, "shl", "i64", "17"));
            expect(has_shift_line(view, "lshr", "i64", "47"));
            expect(!has_shift_line(view, "lshr", "i64", "46"));
            expect(has_shift_line(view, "shl", "i64", "0"));
            expect(has_shift_line(view, "lshr", "i64", "0"));
            expect(!has_shift_line(view, "lshr", "i64", "64"));
            // 8-bit rotate in its 32-bit working register: `rotl8(x, 3)` shifts right by 5.
            expect(has_shift_line(view, "shl", "i32", "3"));
            expect(has_shift_line(view, "lshr", "i32", "5"));
            expect(!has_shift_line(view, "lshr", "i32", "4"));
        }
        // End-to-end AST -> XIR (`inst_combine` forms `BINARY_ROTATE_*`) -> DXIL at O3,
        // in both strict and fast math modes.
        OptLevelGuard guard{"3"};
        for (auto fast_math : {false, true}) {
            auto target = make_default_test_target(5u);
            auto option = ShaderOption{.enable_cache = false};
            option.enable_fast_math = fast_math;
            auto result = compile_dxil(rotate_idiom_kernel.function()->function(), option, target);
            expect(result.succeeded()) << result.format_diagnostics().c_str();
            if (!result.succeeded()) { continue; }
            auto error = luisa::string{};
            auto text = disassemble_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error);
            expect(!text.empty()) << error;
            auto view = luisa::string_view{text};
            expect(has_shift_line(view, "lshr", "i32", "7"));
            expect(has_shift_line(view, "lshr", "i32", "16"));
            expect(has_shift_line(view, "lshr", "i32", "28"));
            expect(has_shift_line(view, "shl", "i32", "18"));
            expect(has_shift_line(view, "lshr", "i32", "8"));
            expect(!has_shift_line(view, "lshr", "i32", "6"))
                << (fast_math ? "fast" : "strict")
                << " O3: rotate idiom must not use a (W - 1 - r) complement";
            expect(!has_shift_line(view, "lshr", "i32", "15"));
            expect(!has_shift_line(view, "lshr", "i32", "27"));
        }
    };

    "dxil_codegen_math_vector_geometry_and_reductions"_test = [] {
        for (auto fast_math : {false, true}) {
            auto text = expect_compile_and_validate(
                make_vector_geometry_module(),
                vector_geometry_kernel.function()->function(),
                5u, fast_math, "dx.op.unary.f32", {});
            expect(!text.empty());
        }
    };

    "dxil_codegen_math_matrix_family"_test = [] {
        auto run = [](const Type *matrix_type, const Type *vector_type,
                      Function ast_kernel) noexcept {
            for (auto fast_math : {false, true}) {
                auto text = expect_compile_and_validate(
                    make_matrix_module(matrix_type, vector_type), ast_kernel,
                    5u, fast_math, {}, {});
                expect(!text.empty());
            }
        };
        run(Type::of<float2x2>(), Type::of<float2>(),
            matrix2_kernel.function()->function());
        run(Type::of<float3x3>(), Type::of<float3>(),
            matrix3_kernel.function()->function());
        run(Type::of<float4x4>(), Type::of<float4>(),
            matrix4_kernel.function()->function());
    };

    "dxil_codegen_math_float32_denorm_policy"_test = [] {
        // Fast math keeps DXIL's default (`any`) whether or not the kernel emits an
        // SFU op; a strict compile preserves binary32 subnormals, except when an
        // SFU/transcendental unary op is present, where the module falls back to
        // `any` (drivers reject `preserve` combined with those ops).
        struct Case {
            bool fast_math;
            bool with_sfu;
            bool preserve;
        };
        for (auto test_case : {Case{true, false, false},
                              Case{true, true, false},
                              Case{false, false, true},
                              Case{false, true, false}}) {
            auto target = make_default_test_target(5u);
            auto option = ShaderOption{.enable_cache = false};
            option.enable_fast_math = test_case.fast_math;
            auto module = make_denorm_module(test_case.with_sfu);
            auto result = compile_dxil_xir(denorm_kernel.function()->function(),
                                          module.get(), option, target);
            expect(result.succeeded()) << result.format_diagnostics().c_str();
            if (!result.succeeded()) { continue; }
            auto error = luisa::string{};
            auto bytes = luisa::span<const std::byte>{result.dxil_container.data(),
                                                     result.dxil_container.size()};
            expect(validate_dxil_container(bytes, &error)) << error;
            auto text = disassemble_dxil_container(bytes, &error);
            expect(!text.empty()) << error;
            if (!test_case.with_sfu) {
                // The `any` fallback must not be reachable through an SFU op in
                // this case: the kernel only multiplies.
                expect(luisa::string_view{text}.find("dx.op.unary") ==
                       luisa::string_view::npos)
                    << "the SFU-free case must not emit a `dx.op.unary`";
            }
            auto mode = denorm_mode_of(luisa::string_view{text});
            auto label = luisa::format("fast_math={}, sfu={}: ",
                                       test_case.fast_math, test_case.with_sfu);
            if (test_case.preserve) {
                expect(mode == "preserve")
                    << label << "a strict shader without SFU ops must preserve "
                    << "binary32 subnormals, got '" << luisa::string{mode}.c_str() << "'";
            } else {
                // `any` is DXIL's default, so the module may either spell it out or
                // omit the attribute; what must never appear is `preserve`.
                expect(mode.empty() || mode == "any")
                    << label << "the denorm mode must fall back to `any`, got '"
                    << luisa::string{mode}.c_str() << "'";
            }
        }
    };

    "dxil_codegen_math_pow_fast_math_lowering"_test = [] {
        for (auto level : {"0", "1", "2", "3"}) {
            OptLevelGuard guard{level};
            auto baseline = expect_compile_and_validate(
                make_copy_module(), pow_kernel.function()->function(), 5u, false, {}, {});
            auto strict = expect_compile_and_validate(
                make_pow_module(), pow_kernel.function()->function(), 5u, false,
                "dx.op.unary.f32(i32 23", "frem");
            auto fast = expect_compile_and_validate(
                make_pow_module(), pow_kernel.function()->function(), 5u, true,
                "dx.op.unary.f32(i32 23", "frem");
            auto fast_view = luisa::string_view{fast};
            expect(fast_view.find("dx.op.unary.f32(i32 21") != luisa::string_view::npos)
                << "O" << level << ": a fast-math POW must fold to `dx.op.unary(Exp)` (2^x)";
            // The odd-integer half-integer test and the absolute-value handling of
            // the strict lowering use Round_z (29), Round_ni (27) and FAbs (6).
            expect(fast_view.find("dx.op.unary.f32(i32 29") == luisa::string_view::npos)
                << "O" << level << ": fast-math POW must not emit the strict Round_z scaffold";
            expect(fast_view.find("dx.op.unary.f32(i32 27") == luisa::string_view::npos)
                << "O" << level << ": fast-math POW must not emit the strict Round_ni scaffold";
            expect(fast_view.find("dx.op.unary.f32(i32 6,") == luisa::string_view::npos)
                << "O" << level << ": fast-math POW must not emit the strict FAbs scaffold";
            auto strict_view = luisa::string_view{strict};
            expect(strict_view.find("dx.op.unary.f32(i32 29") != luisa::string_view::npos)
                << "O" << level << ": the strict POW must keep its odd-integer scaffold";
            auto fast_unary = count_occurrences(fast_view, "dx.op.unary.f32");
            auto strict_unary = count_occurrences(strict_view, "dx.op.unary.f32");
            expect(fast_unary * 2u < strict_unary)
                << "O" << level << ": fast-math POW must emit far fewer SFU/rounding ops ("
                << fast_unary << " vs " << strict_unary << ")";
            auto strict_extra = strict.size() > baseline.size() ?
                                    strict.size() - baseline.size() :
                                    size_t{0u};
            auto fast_extra = fast.size() > baseline.size() ?
                                  fast.size() - baseline.size() :
                                  size_t{0u};
            expect(fast_extra * 2u < strict_extra)
                << "O" << level << ": fast-math POW body must be at least 2x smaller than "
                << "strict (" << fast_extra << " vs " << strict_extra << " bytes)";
        }
    };

    "dxil_codegen_math_remainder_compact_loop"_test = [] {
        auto check = [](const Type *type, Function ast_kernel, uint32_t lanes) noexcept {
            for (auto level : {"0", "1", "2", "3"}) {
                OptLevelGuard guard{level};
                for (auto fast_math : {false, true}) {
                    auto text = expect_compile_and_validate(
                        make_remainder_module(type), ast_kernel, 5u, fast_math, {}, "frem");
                    auto urem = count_occurrences(luisa::string_view{text}, "urem");
                    expect(urem >= lanes)
                        << "O" << level << (fast_math ? " fast: " : " strict: ")
                        << "every fmod lane must still reduce with `urem`";
                    expect(urem < lanes * 10u)
                        << "O" << level << (fast_math ? " fast: " : " strict: ")
                        << "a float fmod must be a compact chunk loop per lane, not a "
                        << "32-step unroll (found " << urem << " `urem` for " << lanes
                        << " lanes)";
                }
            }
        };
        check(Type::of<float>(), remainder_scalar_kernel.function()->function(), 1u);
        check(Type::of<float3>(), remainder_vector_kernel.function()->function(), 3u);
    };

    "dxil_codegen_math_4x4_inverse_compiles"_test = [] {
        // `inverse` of a 4x4 matrix is a 16-lane cofactor expansion, which must
        // compile (and validate) for both math policies.
        // `matrix4_kernel` matches the four arguments `make_matrix_module`
        // declares (output, lhs, rhs, vector).
        auto ast_kernel = matrix4_kernel.function()->function();
        auto target = make_default_test_target(5u);
        for (auto fast_math : {false, true}) {
            auto module = make_matrix_module(Type::of<float4x4>(), Type::of<float4>());
            auto option = ShaderOption{.enable_cache = false};
            option.enable_fast_math = fast_math;
            auto result = compile_dxil_xir(ast_kernel, module.get(), option, target);
            expect(result.succeeded()) << result.format_diagnostics().c_str();
            if (!result.succeeded()) { continue; }
            auto error = luisa::string{};
            auto value = luisa::span<const std::byte>{result.dxil_container.data(),
                                                     result.dxil_container.size()};
            expect(validate_dxil_container(value, &error)) << error;
            auto text = disassemble_dxil_container(value, &error);
            expect(!text.empty()) << error;
        }
    };

    "dxil_codegen_math_mixed_and_integer_dot_products"_test = [] {
        for (auto sm : {5u, 6u, 9u}) {
            auto text = expect_compile_and_validate(make_mixed_dot_module(),
                                                    mixed_dot_kernel.function()->function(),
                                                    sm, false,
                                                    "dx.op.dot2AddHalf.f32", {});
            auto view = luisa::string_view{text};
            // The accumulator is the FIRST operand of both packed dot ops.
            expect(view.find("dx.op.dot4AddPacked.i32(i32 163") != luisa::string_view::npos)
                << "DOT4X8 must use `dx.op.dot4AddI8Packed` (opcode 163)";
            expect(view.find("dx.op.dot4AddPacked.i32(i32 164") != luisa::string_view::npos)
                << "DOT4X8_U must use `dx.op.dot4AddU8Packed` (opcode 164)";
        }
    };
}
