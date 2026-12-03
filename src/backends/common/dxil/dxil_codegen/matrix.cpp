// Native XIR -> DXIL: matrix arithmetic, linear-algebra multiply, transpose,
// determinant, inverse and the generalized outer product (M2c, plan 04 §3.3 and
// §3.4).
//
// Luisa matrices are column-major: a `floatNxN` register value is a DXIL
// `[N x <N x float>]` aggregate whose element `c` is column `c`. Every helper
// below therefore works on columns, and the element order of a column type is
// exactly the row order of that column.
//
// Determinant and inverse are emitted inline from the current mathematical
// algorithm (cofactor expansion and the adjugate), never by injecting
// `determinant`/`inverse` source text, and the component-wise operations mirror
// the source operation order so a strict compile keeps the source rounding.
#include "emit.h"

#include <array>

#include <luisa/core/stl/format.h>
#include <luisa/xir/instructions/arithmetic.h>

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

using Value = luisa::dxil::ValueId;
using Builder = luisa::dxil::Builder;
using BinaryOp = luisa::dxil::BinaryOp;
using OpCode = luisa::dxil::DxilOpCode;
using TypeId = luisa::dxil::TypeId;

[[nodiscard]] inline luisa::span<const Value> matrix_span_of(const Value *data, size_t size) noexcept {
    return luisa::span<const Value>{data, size};
}

// A scalar-or-vector floating-point shape: the register type of the whole value
// and of one of its lanes.
struct MatrixFloatShape {
    const Type *element{nullptr};
    uint32_t bits{0u};
    TypeId value_type{};
    TypeId bool_type{};

    [[nodiscard]] bool valid() const noexcept { return element != nullptr && bits != 0u; }
};

[[nodiscard]] MatrixFloatShape make_matrix_float_shape(Builder &builder, const Type *element) noexcept {
    MatrixFloatShape shape{};
    // M4d-2: a `bfloat16` element has no native DXIL type (its register form is
    // `i16`), so a BF16 matrix fails closed here instead of being lowered as binary16.
    if (element == nullptr || !element->is_float() || element->is_bfloat16()) { return shape; }
    shape.element = element;
    shape.bits = element->size() * 8u;
    shape.value_type = builder.make_float_type(shape.bits);
    shape.bool_type = builder.make_bool_type();
    return shape;
}

struct MatrixEmit {
    Builder &b;
    [[nodiscard]] Value bin(BinaryOp op, Value x, Value y) const noexcept {
        return b.create_bin_op(op, x, y);
    }
    [[nodiscard]] Value neg(Value x) const noexcept {
        return b.create_unary_op(luisa::dxil::UnaryOp::FNeg, x);
    }
    [[nodiscard]] Value cmp(luisa::dxil::CmpPred pred, Value x, Value y) const noexcept {
        return b.create_cmp(pred, x, y);
    }
    [[nodiscard]] Value select(Value cond, Value when_true, Value when_false) const noexcept {
        return b.create_select(cond, when_true, when_false);
    }
};

// N column handles of one matrix value.
[[nodiscard]] luisa::vector<Value> matrix_columns(DxilCodegenContext &context, Value matrix,
                                                 uint32_t dimension) noexcept {
    luisa::vector<Value> columns;
    columns.reserve(dimension);
    for (auto i = uint32_t{0u}; i < dimension; ++i) {
        columns.emplace_back(context.extract_value_at(matrix, i));
    }
    return columns;
}

[[nodiscard]] Value assemble_matrix(DxilCodegenContext &context, TypeId matrix_type,
                                    luisa::span<const Value> columns) noexcept {
    auto result = context.builder().make_undef(matrix_type);
    for (auto i = size_t{0u}; i < columns.size(); ++i) {
        result = context.insert_value_at(result, columns[i], static_cast<uint32_t>(i));
        if (!result) { return {}; }
    }
    return result;
}

// One lane of a column vector, or the scalar itself when the operand is not a
// vector (the scalar-fold form of the component-wise matrix operations).
[[nodiscard]] Value matrix_lane_of(DxilCodegenContext &context, Value value, const Type *type,
                            uint32_t index) noexcept {
    if (!value) { return {}; }
    if (dxil_lane_count(type) <= 1u) { return value; }
    return context.builder().create_extract_element(
        value, context.builder().make_int_constant(32u, index));
}

// Luisa type of one matrix column (`vector(element, dimension)`).
[[nodiscard]] const Type *column_type_of(const Type *matrix_type) noexcept {
    return matrix_type == nullptr || !matrix_type->is_matrix() ?
               nullptr :
               Type::vector(matrix_type->element(), matrix_type->dimension());
}

// Divides every lane of one matrix column by `divisor`, the adjugate scaling step
// of `inverse()`.
[[nodiscard]] Value matrix_scale_column(DxilCodegenContext &context, TypeId column_type,
                                 const Type *element, uint32_t dimension,
                                 Value column, Value divisor) noexcept {
    if (!column || !divisor) { return {}; }
    luisa::vector<Value> lanes;
    lanes.reserve(dimension);
    for (auto r = uint32_t{0u}; r < dimension; ++r) {
        auto lane = matrix_lane_of(context, column, element, r);
        if (!lane) { return {}; }
        lanes.emplace_back(context.strict(
            context.builder().create_bin_op(BinaryOp::FDiv, lane, divisor)));
    }
    return context.assemble_lanes(
        column_type, luisa::span<const Value>{lanes.data(), lanes.size()});
}

}// namespace

class MatrixEmitter {

private:
    DxilCodegenContext &_context;
    const xir::ArithmeticInst *_instruction{nullptr};
    const xir::ArithmeticOp _op;
    const Type *_result_type{nullptr};
    luisa::string _error;

    [[nodiscard]] Value operand(size_t index) noexcept {
        return index < _instruction->operand_count() ?
                   _context.emit_value(_instruction->operand(index)) :
                   Value{};
    }
    [[nodiscard]] const Type *operand_type(size_t index) const noexcept {
        return index < _instruction->operand_count() && _instruction->operand(index) != nullptr ?
                   _instruction->operand(index)->type() :
                   nullptr;
    }
    [[nodiscard]] MatrixEmit helper() noexcept { return MatrixEmit{_context.builder()}; }
    [[nodiscard]] Value fail(luisa::string message) noexcept {
        _error = std::move(message);
        return {};
    }
    [[nodiscard]] Value reject(luisa::string_view detail) noexcept {
        return fail(luisa::format("'{}' on '{}' is not supported by the native DXIL "
                                  "profile: {}",
                                  xir::to_string(_op),
                                  _result_type == nullptr ? "<null>" :
                                                            _result_type->description(),
                                  detail));
    }

public:
    MatrixEmitter(DxilCodegenContext &context, const xir::Instruction *instruction) noexcept
        : _context{context},
          _instruction{static_cast<const xir::ArithmeticInst *>(instruction)},
          _op{_instruction->op()},
          _result_type{_instruction->type()} {}

    [[nodiscard]] Value emit() noexcept;
    [[nodiscard]] const luisa::string &error() const noexcept { return _error; }

private:
    [[nodiscard]] Value emit_component(bool unary) noexcept;
    [[nodiscard]] Value emit_linalg_mul() noexcept;
    [[nodiscard]] Value emit_transpose() noexcept;
    [[nodiscard]] Value emit_determinant() noexcept;
    [[nodiscard]] Value emit_inverse() noexcept;
    [[nodiscard]] Value emit_outer_product() noexcept;
};

// --- component-wise neg/add/sub/mul/div -----------------------------------
Value MatrixEmitter::emit_component(bool unary) noexcept {
    auto e = helper();
    auto *matrix_type = _result_type;
    if (matrix_type == nullptr || !matrix_type->is_matrix()) {
        return reject("the result must be a matrix");
    }
    auto dimension = matrix_type->dimension();
    auto column_shape = make_matrix_float_shape(_context.builder(), matrix_type->element());
    if (!column_shape.valid() || dimension < 2u || dimension > 4u) {
        return reject("only 2x2, 3x3 and 4x4 floating-point matrices are supported");
    }
    auto result_type = _context.types().register_type(matrix_type);
    if (!result_type) { return fail("the matrix type has no DXIL representation"); }

    auto lhs = operand(0u);
    auto rhs = unary ? Value{} : operand(1u);
    auto *lhs_type = operand_type(0u);
    auto *rhs_type = unary ? nullptr : operand_type(1u);
    if (!lhs || (!unary && !rhs)) { return fail("the matrix operand is not available"); }
    // Only the `MATRIX_COMP_MUL`/`_DIV` scalar forms are commutative in the
    // operand order; `MATRIX_COMP_SUB` keeps (matrix, scalar) and (scalar, matrix)
    // distinct.
    auto op = _op == xir::ArithmeticOp::MATRIX_COMP_ADD ? BinaryOp::FAdd :
              _op == xir::ArithmeticOp::MATRIX_COMP_SUB ? BinaryOp::FSub :
              _op == xir::ArithmeticOp::MATRIX_COMP_MUL ? BinaryOp::FMul :
                                                          BinaryOp::FDiv;
    auto lane_binary = [&](BinaryOp binary_op, Value l, Value r) noexcept {
        return _context.strict(e.bin(binary_op, l, r));
    };
    if (unary) {
        // MATRIX_COMP_NEG: negate every lane of every column.
        luisa::vector<Value> columns;
        columns.reserve(dimension);
        for (auto c = uint32_t{0u}; c < dimension; ++c) {
            auto column = _context.extract_value_at(lhs, c);
            if (!column) { return fail("failed to read a matrix column"); }
            luisa::vector<Value> lanes;
            lanes.reserve(dimension);
            for (auto r = uint32_t{0u}; r < dimension; ++r) {
                auto lane = matrix_lane_of(_context, column, column_type_of(matrix_type), r);
                if (!lane) { return fail("failed to read a matrix lane"); }
                lanes.emplace_back(e.neg(lane));
            }
            columns.emplace_back(_context.assemble_lanes(
                _context.types().matrix_column_type(matrix_type),
                luisa::span<const Value>{lanes.data(), lanes.size()}));
        }
        return assemble_matrix(_context, result_type,
                               luisa::span<const Value>{columns.data(), columns.size()});
    }
    auto lhs_is_scalar = lhs_type != nullptr && lhs_type->is_scalar();
    auto rhs_is_scalar = rhs_type != nullptr && rhs_type->is_scalar();
    if (_op == xir::ArithmeticOp::MATRIX_COMP_DIV && lhs_is_scalar) {
        return reject("a scalar dividend over a matrix has no source form");
    }
    luisa::vector<Value> columns;
    columns.reserve(dimension);
    for (auto c = uint32_t{0u}; c < dimension; ++c) {
        auto lhs_column = lhs_is_scalar ? lhs : _context.extract_value_at(lhs, c);
        auto rhs_column = rhs_is_scalar ? rhs : _context.extract_value_at(rhs, c);
        if (!lhs_column || !rhs_column) { return fail("failed to read a matrix column"); }
        luisa::vector<Value> lanes;
        lanes.reserve(dimension);
        for (auto r = uint32_t{0u}; r < dimension; ++r) {
            // A scalar operand of the matrix-scalar forms is broadcast, so its
            // "lane" is the scalar itself.
            auto l = matrix_lane_of(_context, lhs_column,
                                    lhs_is_scalar ? matrix_type->element() :
                                                    column_type_of(matrix_type),
                                    r);
            auto rr = matrix_lane_of(_context, rhs_column,
                                     rhs_is_scalar ? matrix_type->element() :
                                                     column_type_of(matrix_type),
                                     r);
            if (!l || !rr) { return fail("failed to read a matrix lane"); }
            lanes.emplace_back(lane_binary(op, l, rr));
        }
        columns.emplace_back(_context.assemble_lanes(
            _context.types().matrix_column_type(matrix_type),
            luisa::span<const Value>{lanes.data(), lanes.size()}));
    }
    return assemble_matrix(_context, result_type,
                           luisa::span<const Value>{columns.data(), columns.size()});
}

// --- MATRIX_LINALG_MUL ----------------------------------------------------
Value MatrixEmitter::emit_linalg_mul() noexcept {
    auto e = helper();
    auto *lhs_type = operand_type(0u);
    auto *rhs_type = operand_type(1u);
    auto lhs = operand(0u);
    auto rhs = operand(1u);
    if (!lhs || !rhs || lhs_type == nullptr || rhs_type == nullptr) {
        return fail("the matrix-multiply operand is not available");
    }
    auto shape = make_matrix_float_shape(_context.builder(),
                                  _result_type == nullptr ? nullptr : _result_type->element());
    if (!shape.valid()) {
        return reject("only floating-point matrix products are supported");
    }
    auto ordered_sum = [&](luisa::span<const Value> products) noexcept {
        auto sum = products[0];
        for (auto i = size_t{1u}; i < products.size(); ++i) {
            sum = _context.strict(e.bin(BinaryOp::FAdd, sum, products[i]));
        }
        return sum;
    };
    if (lhs_type->is_matrix() && rhs_type->is_matrix()) {
        // Column-major `A * B`: column `c` of the product is
        // `sum_r B[r][c] * A_column_r`.
        auto dimension = lhs_type->dimension();
        if (dimension < 2u || dimension > 4u || rhs_type->dimension() != dimension) {
            return reject("matrix multiplication needs two equally sized 2x2/3x3/4x4 matrices");
        }
        auto matrix_type = _context.types().register_type(_result_type);
        if (!matrix_type) { return fail("the matrix type has no DXIL representation"); }
        auto lhs_columns = matrix_columns(_context, lhs, dimension);
        auto rhs_columns = matrix_columns(_context, rhs, dimension);
        luisa::vector<Value> result_columns;
        result_columns.reserve(dimension);
        for (auto c = uint32_t{0u}; c < dimension; ++c) {
            luisa::vector<Value> lanes;
            lanes.reserve(dimension);
            for (auto r = uint32_t{0u}; r < dimension; ++r) {
                luisa::vector<Value> products;
                products.reserve(dimension);
                for (auto k = uint32_t{0u}; k < dimension; ++k) {
                    auto a = matrix_lane_of(_context, lhs_columns[k], column_type_of(lhs_type), r);
                    auto b = matrix_lane_of(_context, rhs_columns[c], column_type_of(rhs_type), k);
                    if (!a || !b) { return fail("failed to read a matrix lane"); }
                    products.emplace_back(
                        _context.strict(e.bin(BinaryOp::FMul, a, b)));
                }
                lanes.emplace_back(ordered_sum(
                    luisa::span<const Value>{products.data(), products.size()}));
            }
            result_columns.emplace_back(_context.assemble_lanes(
                _context.types().matrix_column_type(_result_type),
                luisa::span<const Value>{lanes.data(), lanes.size()}));
        }
        return assemble_matrix(_context, matrix_type,
                               luisa::span<const Value>{result_columns.data(),
                                                        result_columns.size()});
    }
    if (lhs_type->is_matrix() && rhs_type->is_vector()) {
        // `M * v`: component `r` is `sum_k M[k][r] * v[k]`.
        auto dimension = lhs_type->dimension();
        if (dimension < 2u || dimension > 4u) {
            return reject("matrix-vector multiplication needs a 2x2/3x3/4x4 matrix");
        }
        auto lhs_columns = matrix_columns(_context, lhs, dimension);
        luisa::vector<Value> lanes;
        lanes.reserve(dimension);
        for (auto r = uint32_t{0u}; r < dimension; ++r) {
            luisa::vector<Value> products;
            products.reserve(dimension);
            for (auto k = uint32_t{0u}; k < dimension; ++k) {
                auto a = matrix_lane_of(_context, lhs_columns[k], column_type_of(lhs_type), r);
                auto b = matrix_lane_of(_context, rhs, rhs_type, k);
                if (!a || !b) { return fail("failed to read a matrix lane"); }
                products.emplace_back(_context.strict(e.bin(BinaryOp::FMul, a, b)));
            }
            lanes.emplace_back(ordered_sum(
                luisa::span<const Value>{products.data(), products.size()}));
        }
        return _context.assemble_lanes(
            _context.types().register_type(_result_type),
            luisa::span<const Value>{lanes.data(), lanes.size()});
    }
    if (lhs_type->is_vector() && rhs_type->is_matrix()) {
        // `v * M`: component `c` is `dot(v, M_column_c)`.
        auto dimension = rhs_type->dimension();
        if (dimension < 2u || dimension > 4u) {
            return reject("vector-matrix multiplication needs a 2x2/3x3/4x4 matrix");
        }
        auto rhs_columns = matrix_columns(_context, rhs, dimension);
        luisa::vector<Value> lanes;
        lanes.reserve(dimension);
        for (auto c = uint32_t{0u}; c < dimension; ++c) {
            luisa::vector<Value> products;
            products.reserve(dimension);
            for (auto k = uint32_t{0u}; k < dimension; ++k) {
                auto a = matrix_lane_of(_context, lhs, lhs_type, k);
                auto b = matrix_lane_of(_context, rhs_columns[c], column_type_of(rhs_type), k);
                if (!a || !b) { return fail("failed to read a matrix lane"); }
                products.emplace_back(_context.strict(e.bin(BinaryOp::FMul, a, b)));
            }
            lanes.emplace_back(ordered_sum(
                luisa::span<const Value>{products.data(), products.size()}));
        }
        return _context.assemble_lanes(
            _context.types().register_type(_result_type),
            luisa::span<const Value>{lanes.data(), lanes.size()});
    }
    return reject("matrix multiplication needs (matrix, matrix), (matrix, vector) "
                  "or (vector, matrix)");
}

// --- MATRIX_TRANSPOSE -----------------------------------------------------
Value MatrixEmitter::emit_transpose() noexcept {
    auto *matrix_type = _result_type;
    if (matrix_type == nullptr || !matrix_type->is_matrix()) {
        return reject("the result must be a matrix");
    }
    auto dimension = matrix_type->dimension();
    if (dimension < 2u || dimension > 4u) {
        return reject("only 2x2, 3x3 and 4x4 matrices are supported");
    }
    auto matrix = operand(0u);
    if (!matrix) { return fail("the matrix operand is not available"); }
    auto result_type = _context.types().register_type(matrix_type);
    auto columns = matrix_columns(_context, matrix, dimension);
    luisa::vector<Value> transposed;
    transposed.reserve(dimension);
    for (auto c = uint32_t{0u}; c < dimension; ++c) {
        luisa::vector<Value> lanes;
        lanes.reserve(dimension);
        for (auto r = uint32_t{0u}; r < dimension; ++r) {
            auto lane = matrix_lane_of(_context, columns[r], column_type_of(matrix_type), c);
            if (!lane) { return fail("failed to read a matrix lane"); }
            lanes.emplace_back(lane);
        }
        transposed.emplace_back(_context.assemble_lanes(
            _context.types().matrix_column_type(matrix_type),
            luisa::span<const Value>{lanes.data(), lanes.size()}));
    }
    return assemble_matrix(_context, result_type,
                           luisa::span<const Value>{transposed.data(), transposed.size()});
}

// --- MATRIX_DETERMINANT ---------------------------------------------------
Value MatrixEmitter::emit_determinant() noexcept {
    auto e = helper();
    auto *matrix_type = operand_type(0u);
    if (matrix_type == nullptr || !matrix_type->is_matrix()) {
        return reject("the operand must be a matrix");
    }
    auto dimension = matrix_type->dimension();
    if (dimension < 2u || dimension > 4u) {
        return reject("only 2x2, 3x3 and 4x4 matrices are supported");
    }
    auto matrix = operand(0u);
    if (!matrix) { return fail("the matrix operand is not available"); }
    // Column-major access with `a(row, column)`.
    auto columns = matrix_columns(_context, matrix, dimension);
    auto at = [&](uint32_t row, uint32_t column) noexcept {
        return matrix_lane_of(_context, columns[column], column_type_of(matrix_type), row);
    };
    auto product = [&](Value l, Value r) noexcept {
        return _context.strict(e.bin(BinaryOp::FMul, l, r));
    };
    auto difference = [&](Value l, Value r) noexcept {
        return _context.strict(e.bin(BinaryOp::FSub, l, r));
    };
    if (dimension == 2u) {
        // a00 * a11 - a01 * a10
        auto positive = product(at(0u, 0u), at(1u, 1u));
        auto negative = product(at(0u, 1u), at(1u, 0u));
        return difference(positive, negative);
    }
    if (dimension == 3u) {
        // a00 (a11 a22 - a12 a21) - a01 (a10 a22 - a12 a20) + a02 (a10 a21 - a11 a20)
        auto c0 = difference(product(at(1u, 1u), at(2u, 2u)),
                             product(at(1u, 2u), at(2u, 1u)));
        auto c1 = difference(product(at(1u, 0u), at(2u, 2u)),
                             product(at(1u, 2u), at(2u, 0u)));
        auto c2 = difference(product(at(1u, 0u), at(2u, 1u)),
                             product(at(1u, 1u), at(2u, 0u)));
        auto first = product(at(0u, 0u), c0);
        auto second = product(at(0u, 1u), c1);
        auto third = product(at(0u, 2u), c2);
        return _context.strict(e.bin(BinaryOp::FAdd, difference(first, second), third));
    }
    // 4x4: cofactor expansion along the first row, with the 3x3 minors written
    // out so no helper function is needed.
    auto minor3 = [&](uint32_t r0, uint32_t r1, uint32_t r2,
                      uint32_t c0, uint32_t c1, uint32_t c2) noexcept {
        auto m0 = difference(product(at(r1, c1), at(r2, c2)),
                             product(at(r1, c2), at(r2, c1)));
        auto m1 = difference(product(at(r1, c0), at(r2, c2)),
                             product(at(r1, c2), at(r2, c0)));
        auto m2 = difference(product(at(r1, c0), at(r2, c1)),
                             product(at(r1, c1), at(r2, c0)));
        return _context.strict(
            e.bin(BinaryOp::FAdd,
                  difference(product(at(r0, c0), m0), product(at(r0, c1), m1)),
                  product(at(r0, c2), m2)));
    };
    auto c0 = minor3(1u, 2u, 3u, 1u, 2u, 3u);
    auto c1 = minor3(1u, 2u, 3u, 0u, 2u, 3u);
    auto c2 = minor3(1u, 2u, 3u, 0u, 1u, 3u);
    auto c3 = minor3(1u, 2u, 3u, 0u, 1u, 2u);
    auto first = product(at(0u, 0u), c0);
    auto second = product(at(0u, 1u), c1);
    auto third = product(at(0u, 2u), c2);
    auto fourth = product(at(0u, 3u), c3);
    auto partial = difference(first, second);
    partial = _context.strict(e.bin(BinaryOp::FAdd, partial, third));
    return _context.strict(e.bin(BinaryOp::FSub, partial, fourth));
}

// --- MATRIX_INVERSE -------------------------------------------------------
Value MatrixEmitter::emit_inverse() noexcept {
    auto e = helper();
    auto *matrix_type = _result_type;
    if (matrix_type == nullptr || !matrix_type->is_matrix()) {
        return reject("the result must be a matrix");
    }
    auto dimension = matrix_type->dimension();
    if (dimension < 2u || dimension > 4u) {
        return reject("only 2x2, 3x3 and 4x4 matrices are supported");
    }
    auto matrix = operand(0u);
    if (!matrix) { return fail("the matrix operand is not available"); }
    auto result_type = _context.types().register_type(matrix_type);
    auto column_type = _context.types().matrix_column_type(matrix_type);
    auto columns = matrix_columns(_context, matrix, dimension);
    auto at = [&](uint32_t row, uint32_t column) noexcept {
        return matrix_lane_of(_context, columns[column], column_type_of(matrix_type), row);
    };
    auto product = [&](Value l, Value r) noexcept {
        return _context.strict(e.bin(BinaryOp::FMul, l, r));
    };
    auto difference = [&](Value l, Value r) noexcept {
        return _context.strict(e.bin(BinaryOp::FSub, l, r));
    };
    auto sum3 = [&](Value a, Value b, Value c) noexcept {
        return _context.strict(e.bin(BinaryOp::FAdd, difference(a, b), c));
    };
    // adjugate / determinant, i.e. the cofactor matrix transposed, matching the
    // host `inverse()` for 2x2/3x3/4x4 exactly in operation order.
    luisa::vector<Value> result_columns;
    result_columns.reserve(dimension);
    if (dimension == 2u) {
        // `[a11 -a01; -a10 a00] / (a00 a11 - a01 a10)`, the cofactor/adjugate form.
        auto determinant = difference(product(at(0u, 0u), at(1u, 1u)),
                                      product(at(0u, 1u), at(1u, 0u)));
        luisa::vector<Value> lane0{at(1u, 1u), e.neg(at(1u, 0u))};
        luisa::vector<Value> lane1{e.neg(at(0u, 1u)), at(0u, 0u)};
        auto adjugate0 = _context.assemble_lanes(
            column_type, luisa::span<const Value>{lane0.data(), lane0.size()});
        auto adjugate1 = _context.assemble_lanes(
            column_type, luisa::span<const Value>{lane1.data(), lane1.size()});
        result_columns.emplace_back(matrix_scale_column(_context, column_type,
                                                 column_type_of(matrix_type), 2u,
                                                 adjugate0, determinant));
        result_columns.emplace_back(matrix_scale_column(_context, column_type,
                                                 column_type_of(matrix_type), 2u,
                                                 adjugate1, determinant));
        return assemble_matrix(_context, result_type,
                               luisa::span<const Value>{result_columns.data(),
                                                        result_columns.size()});
    }
    if (dimension == 3u) {
        // Cofactors of the row-major matrix; the adjugate is their transpose.
        // Explicitly sorted row/column lists keep the 2x2 minor in its natural
        // (positive) order, so only the (-1)^(r+c) parity sign is applied.
        auto cofactor = [&](uint32_t row, uint32_t column) noexcept {
            std::array<uint32_t, 2u> rows{};
            std::array<uint32_t, 2u> others{};
            auto row_index = 0u;
            for (auto r = uint32_t{0u}; r < 3u; ++r) {
                if (r != row) { rows[row_index++] = r; }
            }
            auto column_index = 0u;
            for (auto c = uint32_t{0u}; c < 3u; ++c) {
                if (c != column) { others[column_index++] = c; }
            }
            auto value = difference(product(at(rows[0], others[0]), at(rows[1], others[1])),
                                    product(at(rows[0], others[1]), at(rows[1], others[0])));
            return ((row + column) % 2u == 0u) ? value : e.neg(value);
        };
        // `cofactor` already carries the (-1)^(r+c) sign, so the first-row
        // expansion is a plain three-term sum.
        auto determinant = _context.strict(
            e.bin(BinaryOp::FAdd,
                  _context.strict(e.bin(BinaryOp::FAdd,
                                        product(at(0u, 0u), cofactor(0u, 0u)),
                                        product(at(0u, 1u), cofactor(0u, 1u)))),
                  product(at(0u, 2u), cofactor(0u, 2u))));
        for (auto c = uint32_t{0u}; c < 3u; ++c) {
            luisa::vector<Value> lanes;
            lanes.reserve(3u);
            for (auto r = uint32_t{0u}; r < 3u; ++r) {
                // Column `c`, row `r` of the adjugate is `cofactor(row = c, column = r)`.
                lanes.emplace_back(cofactor(c, r));
            }
            auto column = _context.assemble_lanes(
                column_type, luisa::span<const Value>{lanes.data(), lanes.size()});
            result_columns.emplace_back(matrix_scale_column(_context, column_type,
                                                     column_type_of(matrix_type), 3u,
                                                     column, determinant));
        }
        return assemble_matrix(_context, result_type,
                               luisa::span<const Value>{result_columns.data(),
                                                        result_columns.size()});
    }
    // 4x4: cofactor expansion of the 3x3 minors, then the adjugate transpose.
    auto minor3 = [&](uint32_t row0, uint32_t row1, uint32_t row2,
                      uint32_t c0, uint32_t c1, uint32_t c2) noexcept {
        auto m0 = difference(product(at(row1, c1), at(row2, c2)),
                             product(at(row1, c2), at(row2, c1)));
        auto m1 = difference(product(at(row1, c0), at(row2, c2)),
                             product(at(row1, c2), at(row2, c0)));
        auto m2 = difference(product(at(row1, c0), at(row2, c1)),
                             product(at(row1, c1), at(row2, c0)));
        return sum3(product(at(row0, c0), m0),
                    product(at(row0, c1), m1),
                    product(at(row0, c2), m2));
    };
    auto cofactor = [&](uint32_t row, uint32_t column) noexcept {
        std::array<uint32_t, 3u> rows{};
        std::array<uint32_t, 3u> user_columns{};
        auto row_index = 0u;
        for (auto r = uint32_t{0u}; r < 4u; ++r) {
            if (r != row) { rows[row_index++] = r; }
        }
        auto column_index = 0u;
        for (auto c = uint32_t{0u}; c < 4u; ++c) {
            if (c != column) { user_columns[column_index++] = c; }
        }
        auto value = minor3(rows[0], rows[1], rows[2],
                            user_columns[0], user_columns[1], user_columns[2]);
        return ((row + column) % 2u == 0u) ? value : e.neg(value);
    };
    // Same rule for the 4x4: `cofactor` already carries the (-1)^(r+c) sign, so the
    // first-row expansion is a plain four-term sum.
    auto determinant = _context.strict(
        e.bin(BinaryOp::FAdd,
              _context.strict(e.bin(BinaryOp::FAdd,
                                    product(at(0u, 0u), cofactor(0u, 0u)),
                                    product(at(0u, 1u), cofactor(0u, 1u)))),
              _context.strict(e.bin(BinaryOp::FAdd,
                                    product(at(0u, 2u), cofactor(0u, 2u)),
                                    product(at(0u, 3u), cofactor(0u, 3u))))));
    for (auto c = uint32_t{0u}; c < 4u; ++c) {
        luisa::vector<Value> lanes;
        lanes.reserve(4u);
        for (auto r = uint32_t{0u}; r < 4u; ++r) {
            // Column `c`, row `r` of the adjugate is `cofactor(row = c, column = r)`.
            lanes.emplace_back(cofactor(c, r));
        }
        auto column = _context.assemble_lanes(
            column_type, luisa::span<const Value>{lanes.data(), lanes.size()});
        result_columns.emplace_back(matrix_scale_column(_context, column_type,
                                                 column_type_of(matrix_type), 4u,
                                                 column, determinant));
    }
    return assemble_matrix(_context, result_type,
                           luisa::span<const Value>{result_columns.data(),
                                                    result_columns.size()});
}

// --- OUTER_PRODUCT --------------------------------------------------------
Value MatrixEmitter::emit_outer_product() noexcept {
    auto e = helper();
    auto *lhs_type = operand_type(0u);
    auto *rhs_type = operand_type(1u);
    auto lhs = operand(0u);
    auto rhs = operand(1u);
    if (!lhs || !rhs || lhs_type == nullptr || rhs_type == nullptr) {
        return fail("the outer-product operand is not available");
    }
    auto *matrix_type = _result_type;
    if (matrix_type == nullptr || !matrix_type->is_matrix()) {
        return reject("the result must be a matrix");
    }
    auto dimension = matrix_type->dimension();
    if (dimension < 2u || dimension > 4u) {
        return reject("only 2x2, 3x3 and 4x4 matrices are supported");
    }
    auto result_type = _context.types().register_type(matrix_type);
    auto column_type = _context.types().matrix_column_type(matrix_type);
    if (lhs_type->is_vector() && rhs_type->is_vector()) {
        // `outer(a, b)` builds `dimension` column vectors: column `c` is
        // `a * b[c]` (row `r` of the matrix is `a[r] * b[c]`).
        luisa::vector<Value> result_columns;
        result_columns.reserve(dimension);
        for (auto c = uint32_t{0u}; c < dimension; ++c) {
            auto scale = matrix_lane_of(_context, rhs, rhs_type, c);
            if (!scale) { return fail("failed to read an outer-product lane"); }
            luisa::vector<Value> lanes;
            lanes.reserve(dimension);
            for (auto r = uint32_t{0u}; r < dimension; ++r) {
                auto component = matrix_lane_of(_context, lhs, lhs_type, r);
                if (!component) { return fail("failed to read an outer-product lane"); }
                lanes.emplace_back(_context.strict(e.bin(BinaryOp::FMul, component, scale)));
            }
            result_columns.emplace_back(_context.assemble_lanes(
                column_type, luisa::span<const Value>{lanes.data(), lanes.size()}));
        }
        return assemble_matrix(_context, result_type,
                               luisa::span<const Value>{result_columns.data(),
                                                        result_columns.size()});
    }
    if (lhs_type->is_matrix() && rhs_type->is_matrix()) {
        // Generalized form: `A * transpose(B)`.
        if (lhs_type->dimension() != dimension || rhs_type->dimension() != dimension) {
            return reject("a matrix outer product needs two equally sized matrices");
        }
        auto lhs_columns = matrix_columns(_context, lhs, dimension);
        auto rhs_columns = matrix_columns(_context, rhs, dimension);
        luisa::vector<Value> result_columns;
        result_columns.reserve(dimension);
        for (auto c = uint32_t{0u}; c < dimension; ++c) {
            luisa::vector<Value> lanes;
            lanes.reserve(dimension);
            for (auto r = uint32_t{0u}; r < dimension; ++r) {
                auto sum = _context.strict(
                    e.bin(BinaryOp::FMul,
                          matrix_lane_of(_context, lhs_columns[0], column_type_of(lhs_type), r),
                          matrix_lane_of(_context, rhs_columns[c], column_type_of(rhs_type), 0u)));
                for (auto k = uint32_t{1u}; k < dimension; ++k) {
                    auto product = _context.strict(
                        e.bin(BinaryOp::FMul,
                              matrix_lane_of(_context, lhs_columns[k], column_type_of(lhs_type), r),
                              matrix_lane_of(_context, rhs_columns[c], column_type_of(rhs_type), k)));
                    sum = _context.strict(e.bin(BinaryOp::FAdd, sum, product));
                }
                lanes.emplace_back(sum);
            }
            result_columns.emplace_back(_context.assemble_lanes(
                column_type, luisa::span<const Value>{lanes.data(), lanes.size()}));
        }
        return assemble_matrix(_context, result_type,
                               luisa::span<const Value>{result_columns.data(),
                                                        result_columns.size()});
    }
    return reject("the outer product needs two vectors or two matrices");
}

Value MatrixEmitter::emit() noexcept {
    switch (_op) {
        case xir::ArithmeticOp::MATRIX_COMP_NEG: return emit_component(true);
        case xir::ArithmeticOp::MATRIX_COMP_ADD:
        case xir::ArithmeticOp::MATRIX_COMP_SUB:
        case xir::ArithmeticOp::MATRIX_COMP_MUL:
        case xir::ArithmeticOp::MATRIX_COMP_DIV: return emit_component(false);
        case xir::ArithmeticOp::MATRIX_LINALG_MUL: return emit_linalg_mul();
        case xir::ArithmeticOp::MATRIX_TRANSPOSE: return emit_transpose();
        case xir::ArithmeticOp::MATRIX_DETERMINANT: return emit_determinant();
        case xir::ArithmeticOp::MATRIX_INVERSE: return emit_inverse();
        case xir::ArithmeticOp::OUTER_PRODUCT: return emit_outer_product();
        default: break;
    }
    return fail(luisa::format("arithmetic op '{}' is not a matrix op",
                              xir::to_string(_op)));
}

bool DxilCodegenContext::is_matrix_arithmetic_op(xir::ArithmeticOp op) noexcept {
    switch (op) {
        case xir::ArithmeticOp::MATRIX_COMP_NEG:
        case xir::ArithmeticOp::MATRIX_COMP_ADD:
        case xir::ArithmeticOp::MATRIX_COMP_SUB:
        case xir::ArithmeticOp::MATRIX_COMP_MUL:
        case xir::ArithmeticOp::MATRIX_COMP_DIV:
        case xir::ArithmeticOp::MATRIX_LINALG_MUL:
        case xir::ArithmeticOp::MATRIX_TRANSPOSE:
        case xir::ArithmeticOp::MATRIX_DETERMINANT:
        case xir::ArithmeticOp::MATRIX_INVERSE:
        case xir::ArithmeticOp::OUTER_PRODUCT: return true;
        default: return false;
    }
}

// A matrix `select` is column-wise: a matrix is an SSA aggregate, so the scalar
// `select` lowering cannot represent it. `ite` between two matrices (the
// debug-guarded instance-transform write is exactly that shape) selects whole
// columns, and the condition may be a scalar or one predicate per column.
luisa::dxil::ValueId DxilCodegenContext::emit_matrix_select(
    const xir::Instruction *instruction) noexcept {
    auto *arith = static_cast<const xir::ArithmeticInst *>(instruction);
    auto *matrix_type = arith->type();
    if (matrix_type == nullptr || !matrix_type->is_matrix()) { return {}; }
    if (arith->operand_count() < 3u) {
        add_error_at(instruction, "a matrix select needs two values and a condition");
        return {};
    }
    auto *condition_type = arith->operand(2u) == nullptr ?
                               nullptr :
                               arith->operand(2u)->type();
    auto false_value = emit_value(arith->operand(0u));
    auto true_value = emit_value(arith->operand(1u));
    auto condition = emit_value(arith->operand(2u));
    if (!false_value || !true_value || !condition) {
        add_error_at(instruction, "the matrix select operand is not available");
        return {};
    }
    auto matrix_id = _types.register_type(matrix_type);
    if (!matrix_id) {
        add_error_at(instruction,
                     luisa::format("matrix type '{}' is not representable: {}",
                                   matrix_type->description(),
                                   dxil_type_rejection_reason(matrix_type)));
        return {};
    }
    auto dimension = matrix_type->dimension();
    auto condition_lanes = dxil_lane_count(condition_type);
    luisa::vector<luisa::dxil::ValueId> columns;
    columns.reserve(dimension);
    for (auto i = uint32_t{0u}; i < dimension; ++i) {
        auto lane_condition = condition;
        if (condition_lanes > 1u) {
            lane_condition = _builder.create_extract_element(
                condition, _builder.make_int_constant(32u, i));
            if (!lane_condition) {
                add_error_at(instruction, "failed to extract a matrix select condition");
                return {};
            }
        }
        auto lane_true = extract_value_at(true_value, i);
        auto lane_false = extract_value_at(false_value, i);
        if (!lane_true || !lane_false) {
            add_error_at(instruction, "failed to extract a matrix select column");
            return {};
        }
        auto column = _builder.create_select(lane_condition, lane_true, lane_false);
        if (!column) {
            add_error_at(instruction, "failed to emit a matrix select column");
            return {};
        }
        columns.emplace_back(column);
    }
    return assemble_matrix(*this, matrix_id,
                           luisa::span<const luisa::dxil::ValueId>{
                               columns.data(), columns.size()});
}

luisa::dxil::ValueId DxilCodegenContext::emit_matrix_arithmetic(
    const xir::Instruction *instruction) noexcept {
    if (instruction == nullptr) { return {}; }
    MatrixEmitter emitter{*this, instruction};
    auto result = emitter.emit();
    if (!result) {
        add_error_at(instruction,
                     emitter.error().empty() ?
                         luisa::format("failed to emit arithmetic op '{}'",
                                       xir::to_string(
                                           static_cast<const xir::ArithmeticInst *>(instruction)->op())) :
                         emitter.error());
    }
    return result;
}

}// namespace lc::dxil