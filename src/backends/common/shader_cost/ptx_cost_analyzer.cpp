#include "ptx_cost_analyzer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

namespace lc::cost::ptx_detail {

using luisa::string;
using luisa::string_view;
using luisa::unordered_map;
using luisa::vector;

static bool is_ident_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '$';
}

static string trim(string_view s) noexcept {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) { ++b; }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) { --e; }
    return string{s.substr(b, e - b)};
}

static bool starts_with(string_view s, string_view p) noexcept {
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

static bool contains_word(string_view s, string_view w) noexcept {
    return s.size() >= w.size() && s.find(w) != string_view::npos;
}

static bool is_special_hw_reg(string_view reg) noexcept {
    return reg == "%tid" || reg == "%ctaid" || reg == "%ntid" || reg == "%nctaid" ||
           reg == "%laneid" || reg == "%warpid" || reg == "%nwarpid" ||
           reg == "%smid" || reg == "%nsmid" || reg == "%gridid" ||
           reg == "%clock" || reg == "%clock64" || reg == "%globaltimer" ||
           starts_with(reg, "%lanemask_") || starts_with(reg, "%envreg") ||
           starts_with(reg, "%pm");
}

static bool is_divergent_special_reg(string_view reg) noexcept {
    return reg == "%tid" || reg == "%laneid" || starts_with(reg, "%lanemask_") ||
           reg == "%clock" || reg == "%clock64" || reg == "%globaltimer" ||
           starts_with(reg, "%pm");
}

static uint32_t reg_prefix_slots(string_view reg) noexcept {
    if (is_special_hw_reg(reg)) { return 0u; }
    // Longest prefixes first: %rd/%fd/%sd are 64-bit, %rs 32-bit?; %p is predicate.
    if (starts_with(reg, "%rd") || starts_with(reg, "%fd") || starts_with(reg, "%pd")) { return 2u; }
    if (starts_with(reg, "%p")) { return 0u; }
    if (starts_with(reg, "%rs") || starts_with(reg, "%rz")) { return 2u; }
    return 1u;
}

static uint32_t type_bits_from_name(string_view t) noexcept {
    if (t == "pred") { return 0u; }
    if (t == "f16" || t == "bf16" || t == "u16" || t == "s16" || t == "b16" || t == "f16x2" || t == "bf16x2" || t == "s16x2" || t == "u16x2") { return 16u; }
    if (t == "f32" || t == "u32" || t == "s32" || t == "b32") { return 32u; }
    if (t == "f64" || t == "u64" || t == "s64" || t == "b64") { return 64u; }
    if (t == "b8" || t == "u8" || t == "s8") { return 8u; }
    return 32u;
}

struct ParsedInst {
    string op;
    string base;
    vector<string> mods;
    vector<string> operands;
    bool predicated{false};
    bool is_bra{false};
    bool bra_cond{false};
    bool is_terminal{false};
    string branch_target;

    // ALU classification
    bool alu{false};
    AluOpClass alu_class{AluOpClass::Fp32Simple};
    double lanes{1.0};

    // Def/use (virtual registers)
    vector<string> defs;
    vector<string> uses;

    // Auxiliary classification
    bool is_load{false};
    bool is_store{false};
    int mem_scope{0};// 0 none, 1 global/param, 2 shared, 3 local
    bool aligned16{false};
    bool is_texture{false};
    bool is_atomic{false};
    bool is_barrier{false};
    bool is_wave{false};
    bool is_call{false};
    bool is_red{false};
    string callee;
    string scalar_type;
    string dst_type;
    string src_type;
    bool is_div{false};
    bool is_sqrt{false};
    bool is_mul{false};
    bool is_addsub{false};
    bool div_fast{false};
};

struct Block {
    string label;
    vector<ParsedInst> insts;
    vector<int> successors;
    bool falls_through{false};
};

struct FunctionInfo {
    string name;
    vector<Block> blocks;
    unordered_map<string, int> label_to_block;
    unordered_map<string, uint32_t> reg_slots;
    vector<int> loop_depth;
};

static vector<string> split_operands(string_view rest) noexcept {
    vector<string> out;
    int paren = 0;
    int bracket = 0;
    int brace = 0;
    size_t start = 0;
    for (size_t i = 0; i < rest.size(); ++i) {
        char c = rest[i];
        if (c == '(') { ++paren; }
        else if (c == ')') { --paren; }
        else if (c == '[') { ++bracket; }
        else if (c == ']') { --bracket; }
        else if (c == '{') { ++brace; }
        else if (c == '}') { --brace; }
        else if (c == ',' && paren == 0 && bracket == 0 && brace == 0) {
            out.emplace_back(trim(rest.substr(start, i - start)));
            start = i + 1u;
        }
    }
    auto tail = trim(rest.substr(start));
    if (!tail.empty()) { out.emplace_back(std::move(tail)); }
    return out;
}

static void extract_regs(string_view text, vector<string> &out) noexcept {
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '%') { continue; }
        size_t j = i + 1u;
        while (j < text.size() && is_ident_char(text[j])) { ++j; }
        if (j > i + 1u) {
            out.emplace_back(string{text.substr(i, j - i)});
        }
        i = j == i + 1u ? i : j - 1u;
    }
}

static bool is_single_reg(string_view s, string &out) noexcept {
    if (s.size() < 2u || s[0] != '%') { return false; }
    for (size_t i = 1u; i < s.size(); ++i) {
        if (!is_ident_char(s[i])) { return false; }
    }
    out = string{s};
    return true;
}

static bool is_float_literal(string_view s) noexcept {
    if (s.size() >= 2u && s[0] == '0' && (s[1] == 'f' || s[1] == 'F' || s[1] == 'd' || s[1] == 'D')) { return true; }
    return false;
}

static bool is_int_literal(string_view s) noexcept {
    if (s.empty()) { return false; }
    size_t i = 0;
    if (s[0] == '-' || s[0] == '+') { i = 1; }
    if (i >= s.size()) { return false; }
    if (s.size() >= i + 2u && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
        for (size_t j = i + 2u; j < s.size(); ++j) {
            char c = s[j];
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) { return false; }
        }
        return true;
    }
    for (size_t j = i; j < s.size(); ++j) {
        if (s[j] < '0' || s[j] > '9') { return false; }
    }
    return true;
}

static void classify_instruction(ParsedInst &inst) noexcept {
    // Split mnemonic into dot-separated parts.
    vector<string> parts;
    size_t start = 0;
    for (size_t i = 0; i <= inst.op.size(); ++i) {
        if (i == inst.op.size() || inst.op[i] == '.') {
            parts.emplace_back(string{string_view{inst.op}.substr(start, i - start)});
            start = i + 1u;
        }
    }
    if (parts.empty()) { return; }
    inst.base = parts[0];
    for (size_t i = 1u; i < parts.size(); ++i) { inst.mods.emplace_back(parts[i]); }

    auto has_mod = [&](string_view m) noexcept {
        for (const auto &x : inst.mods) {
            if (x == m) { return true; }
        }
        return false;
    };
    auto find_type_mod = [&](int which) noexcept -> string {
        int found = 0;
        for (const auto &m : inst.mods) {
            if (m == "f16" || m == "bf16" || m == "f32" || m == "f64" ||
                m == "f16x2" || m == "bf16x2" || m == "s16x2" || m == "u16x2" ||
                m == "u16" || m == "s16" || m == "b16" ||
                m == "u32" || m == "s32" || m == "b32" ||
                m == "u64" || m == "s64" || m == "b64" ||
                m == "u8" || m == "s8" || m == "b8" || m == "pred") {
                if (found == which) { return string{m}; }
                ++found;
            }
        }
        return {};
    };
    inst.scalar_type = find_type_mod(0);
    inst.dst_type = find_type_mod(0);
    inst.src_type = find_type_mod(1);

    auto is_pair = [&]() noexcept {
        return has_mod("f16x2") || has_mod("bf16x2") || has_mod("s16x2") || has_mod("u16x2");
    };
    double pair_lanes = is_pair() ? 2.0 : 1.0;
    auto vec_width = [&]() noexcept -> double {
        if (has_mod("v2")) { return 2.0; }
        if (has_mod("v4")) { return 4.0; }
        if (has_mod("v8")) { return 8.0; }
        return 1.0;
    };
    auto scalar = [&]() noexcept -> const string & { return inst.scalar_type; };
    auto is_f32 = [&]() noexcept { return scalar() == "f32"; };
    auto is_f16 = [&]() noexcept {
        auto s = scalar();
        return s == "f16" || s == "bf16" || s == "f16x2" || s == "bf16x2";
    };
    auto is_f64 = [&]() noexcept { return scalar() == "f64"; };
    auto is_int_type = [&]() noexcept {
        auto s = scalar();
        return s == "u16" || s == "s16" || s == "b16" || s == "u32" || s == "s32" || s == "b32" ||
               s == "u64" || s == "s64" || s == "b64" || s == "u8" || s == "s8" || s == "b8" ||
               s == "s16x2" || s == "u16x2";
    };
    auto int_class = [&](uint32_t kind) noexcept -> AluOpClass {
        auto s = scalar();
        if (s == "u64" || s == "s64" || s == "b64") {
            return kind == 1u ? AluOpClass::Int64Mul : (kind == 2u ? AluOpClass::Int64DivRem : AluOpClass::Int64Simple);
        }
        if (s == "u16" || s == "s16" || s == "b16" || s == "s16x2" || s == "u16x2" || s == "u8" || s == "s8" || s == "b8") {
            return kind == 1u ? AluOpClass::Int16Mul : (kind == 2u ? AluOpClass::Int16DivRem : AluOpClass::Int16Simple);
        }
        return kind == 1u ? AluOpClass::Int32Mul : (kind == 2u ? AluOpClass::Int32DivRem : AluOpClass::Int32Simple);
    };

    const auto &b = inst.base;

    // Memory / control families first.
    if (b == "ld" || b == "ldu" || b == "ldg" || b == "ldcv") {
        if (has_mod("param")) { return; }
        inst.is_load = true;
        if (has_mod("shared")) { inst.mem_scope = 2; }
        else if (has_mod("local")) { inst.mem_scope = 3; }
        else { inst.mem_scope = 1; }
        inst.aligned16 = has_mod("v4") || has_mod("b128") || (has_mod("v2") && scalar() == "f64");
        return;
    }
    if (b == "st") {
        if (has_mod("param")) { return; }
        inst.is_store = true;
        if (has_mod("shared")) { inst.mem_scope = 2; }
        else if (has_mod("local")) { inst.mem_scope = 3; }
        else { inst.mem_scope = 1; }
        inst.aligned16 = has_mod("v4") || has_mod("b128") || (has_mod("v2") && scalar() == "f64");
        return;
    }
    if (b == "tex" || b == "tld4" || b == "txq" || b == "suld" || b == "sust") {
        inst.is_texture = true;
        return;
    }
    if (b == "atom" || b == "red") {
        inst.is_atomic = true;
        inst.is_red = (b == "red");
        return;
    }
    if (b == "bar" || b == "barrier" || b == "membar" || b == "fence") {
        inst.is_barrier = true;
        return;
    }
    if (b == "shfl" || b == "vote" || b == "match" || b == "redux") {
        inst.is_wave = true;
        return;
    }
    if (b == "bra") {
        inst.is_bra = true;
        inst.bra_cond = inst.predicated;
        inst.is_terminal = !inst.predicated;
        if (!inst.operands.empty()) {
            inst.branch_target = inst.operands[0];
        }
        return;
    }
    if (b == "ret" || b == "exit" || b == "trap" || b == "brx") {
        inst.is_terminal = true;
        return;
    }
    if (b == "call") {
        inst.is_call = true;
        // callee is normally the first operand (or second after a return tuple).
        for (const auto &op : inst.operands) {
            if (!op.empty() && op[0] != '%' && op[0] != '(' && op[0] != '[' && op[0] != '{' && op[0] != '"') {
                inst.callee = op;
                break;
            }
        }
        return;
    }
    if (b == "mov" || b == "cvta") {
        inst.alu = true;
        inst.alu_class = AluOpClass::BitcastNoop;
        inst.lanes = 1.0;
        return;
    }
    if (b == "dp4a" || b == "dp2a") {
        inst.alu = true;
        inst.alu_class = AluOpClass::PackedDot;
        inst.lanes = 1.0;
        return;
    }
    if (b == "cvt") {
        inst.alu = true;
        auto t = inst.dst_type.empty() ? scalar() : inst.dst_type;
        if (t == "f16" || t == "bf16" || t == "f16x2" || t == "bf16x2") { inst.alu_class = AluOpClass::ConvFp16; }
        else if (t == "f32") { inst.alu_class = AluOpClass::ConvFp32; }
        else if (t == "f64") { inst.alu_class = AluOpClass::ConvFp64; }
        else if (t == "u64" || t == "s64" || t == "b64") { inst.alu_class = AluOpClass::ConvInt64; }
        else { inst.alu_class = AluOpClass::ConvInt32; }
        inst.lanes = vec_width() * pair_lanes;
        return;
    }

    // Floating point.
    auto fp_simple_node = [&]() noexcept {
        if (is_f16()) { inst.alu_class = AluOpClass::Fp16Simple; inst.lanes = pair_lanes; }
        else if (is_f64()) { inst.alu_class = AluOpClass::Fp64Simple; inst.lanes = 1.0; }
        else { inst.alu_class = AluOpClass::Fp32Simple; inst.lanes = 1.0; }
        inst.alu = true;
    };
    if ((b == "fma" || b == "mad") && (is_f16() || is_f32() || is_f64())) {
        inst.alu = true;
        if (is_f16()) { inst.alu_class = AluOpClass::Fp16Fma; inst.lanes = pair_lanes; }
        else if (is_f64()) { inst.alu_class = AluOpClass::Fp64Fma; inst.lanes = 1.0; }
        else { inst.alu_class = AluOpClass::Fp32Fma; inst.lanes = 1.0; }
        return;
    }
    if (b == "div" && (is_f16() || is_f32() || is_f64())) {
        inst.alu = true;
        inst.is_div = true;
        bool approx = has_mod("approx") || has_mod("full");
        bool rn = has_mod("rn");
        inst.div_fast = approx && !rn;
        if (is_f16()) { inst.alu_class = AluOpClass::Fp16Div; inst.lanes = pair_lanes; }
        else if (is_f64()) { inst.alu_class = AluOpClass::Fp64Div; inst.lanes = 1.0; }
        else { inst.alu_class = inst.div_fast ? AluOpClass::Fp32DivFast : AluOpClass::Fp32DivStrict; inst.lanes = 1.0; }
        return;
    }
    if (b == "sqrt" && (is_f16() || is_f32() || is_f64())) {
        inst.alu = true;
        inst.is_sqrt = true;
        bool approx = has_mod("approx");
        if (is_f16()) { inst.alu_class = AluOpClass::Fp16Sfu; inst.lanes = pair_lanes; }
        else if (is_f64()) { inst.alu_class = AluOpClass::Fp64Sfu; inst.lanes = 1.0; }
        else { inst.alu_class = approx ? AluOpClass::SfuFp32 : AluOpClass::Fp32DivStrict; inst.lanes = 1.0; }
        return;
    }
    if (b == "rcp" || b == "rsqrt" || b == "sin" || b == "cos" || b == "ex2" || b == "lg2" || b == "tanh") {
        inst.alu = true;
        if (is_f16()) { inst.alu_class = AluOpClass::Fp16Sfu; inst.lanes = pair_lanes; }
        else if (is_f64()) { inst.alu_class = AluOpClass::Fp64Sfu; inst.lanes = 1.0; }
        else { inst.alu_class = AluOpClass::SfuFp32; inst.lanes = 1.0; }
        return;
    }
    if (is_f16() || is_f32() || is_f64()) {
        if (b == "mul") { inst.is_mul = true; }
        if (b == "add" || b == "sub") { inst.is_addsub = true; }
        if (b == "add" || b == "sub" || b == "min" || b == "max" || b == "abs" ||
            b == "neg" || b == "setp" || b == "selp" || b == "slct" ||
            b == "mul") {
            fp_simple_node();
            return;
        }
    }

    // Integer ALU.
    if (is_int_type()) {
        auto lanes = pair_lanes;
        if (b == "add" || b == "sub" || b == "min" || b == "max" || b == "and" || b == "or" ||
            b == "xor" || b == "not" || b == "shl" || b == "shr" || b == "shf" || b == "lop3" ||
            b == "bfe" || b == "bfi" || b == "prmt" || b == "popc" || b == "clz" || b == "brev" ||
            b == "setp" || b == "selp" || b == "slct") {
            inst.alu = true;
            inst.alu_class = int_class(0u);
            inst.lanes = lanes;
            return;
        }
        if (b == "mul" || b == "mad" || b == "mul24" || b == "mad24") {
            inst.alu = true;
            inst.alu_class = int_class(1u);
            inst.lanes = lanes;
            return;
        }
        if (b == "div" || b == "rem") {
            inst.alu = true;
            if (b == "div") { inst.is_div = true; }
            inst.alu_class = int_class(2u);
            inst.lanes = lanes;
            return;
        }
    }
    // Mixed / untyped bitwise operations.
    if (b == "add" || b == "sub" || b == "min" || b == "max" || b == "and" || b == "or" ||
        b == "xor" || b == "not" || b == "shl" || b == "shr" || b == "shf" || b == "lop3" ||
        b == "bfe" || b == "bfi" || b == "prmt" || b == "popc" || b == "clz" || b == "brev" ||
        b == "setp" || b == "selp" || b == "slct") {
        inst.alu = true;
        inst.alu_class = AluOpClass::Int32Simple;
        inst.lanes = 1.0;
        return;
    }
    if (b == "mul" || b == "mad" || b == "mul24" || b == "mad24") {
        inst.alu = true;
        inst.alu_class = AluOpClass::Int32Mul;
        inst.lanes = 1.0;
        return;
    }
    if (b == "div" || b == "rem") {
        inst.alu = true;
        if (b == "div") { inst.is_div = true; }
        inst.alu_class = AluOpClass::Int32DivRem;
        inst.lanes = 1.0;
        return;
    }
}

static ParsedInst parse_instruction(string statement, const bool predicated, string_view predicate_reg) noexcept {
    ParsedInst inst;
    inst.predicated = predicated;
    if (!predicate_reg.empty()) { inst.uses.emplace_back(string{predicate_reg}); }
    statement = trim(statement);
    if (statement.empty()) { return inst; }
    size_t pos = 0;
    while (pos < statement.size() && !(statement[pos] == ' ' || statement[pos] == '\t' || statement[pos] == '(')) { ++pos; }
    inst.op = string{string_view{statement}.substr(0, pos)};
    string rest = trim(string_view{statement}.substr(pos));
    inst.operands = split_operands(rest);
    classify_instruction(inst);

    // Determine destination registers.
    bool has_dst = false;
    if (inst.is_load || inst.is_texture || inst.is_wave || inst.is_atomic) {
        has_dst = !inst.is_red;
    } else if (inst.is_store || inst.is_call || inst.is_bra || inst.is_terminal || inst.is_barrier) {
        has_dst = false;
    } else if (inst.alu) {
        has_dst = true;
    }
    if (inst.is_atomic && !inst.operands.empty() && inst.operands[0].empty()) { has_dst = false; }
    if (has_dst && !inst.operands.empty()) {
        const auto &dst_operand = inst.operands[0];
        if (dst_operand.empty() || dst_operand[0] == '[') {
            has_dst = false;
        } else {
            string single;
            if (is_single_reg(dst_operand, single)) {
                inst.defs.emplace_back(std::move(single));
            } else if (dst_operand[0] == '{') {
                extract_regs(dst_operand, inst.defs);
            } else {
                has_dst = false;
            }
        }
    }
    for (size_t i = has_dst ? 1u : 0u; i < inst.operands.size(); ++i) {
        extract_regs(inst.operands[i], inst.uses);
    }
    if (inst.is_load || inst.is_store || inst.is_atomic) {
        // Address operands may have been processed above. For load, operand 0 is
        // the destination tuple, so uses start at 1 already.
    }
    return inst;
}

static void parse_reg_directive(const string &stmt, FunctionInfo &fn) noexcept {
    // .reg .<type> %<prefix><count>; or comma-separated list
    size_t pos = 0;
    auto skip_ws = [&]() noexcept {
        while (pos < stmt.size() && (stmt[pos] == ' ' || stmt[pos] == '\t')) { ++pos; }
    };
    skip_ws();
    if (pos + 4u <= stmt.size() && string_view{stmt}.substr(pos, 4) == ".reg") { pos += 4u; }
    else { return; }
    skip_ws();
    string type;
    if (pos < stmt.size() && stmt[pos] == '.') {
        size_t s = pos + 1u;
        size_t e = s;
        while (e < stmt.size() && (is_ident_char(stmt[e]) || stmt[e] == '.')) { ++e; }
        type = string{string_view{stmt}.substr(s, e - s)};
        pos = e;
    }
    auto bits = type_bits_from_name(type);
    uint32_t slots = 0;
    if (type == "pred") { slots = 0; }
    else if (type == "f32" || type == "u32" || type == "s32" || type == "b32") { slots = 1; }
    else if (type == "f16" || type == "bf16" || type == "u16" || type == "s16" || type == "b16") { slots = 1; }
    else if (type == "f64" || type == "u64" || type == "s64" || type == "b64") { slots = 2; }
    else if (type == "f16x2" || type == "bf16x2" || type == "s16x2" || type == "u16x2") { slots = 1; }
    else { slots = bits >= 64u ? 2u : (bits == 0u ? 0u : 1u); }
    while (pos < stmt.size()) {
        skip_ws();
        if (pos >= stmt.size() || stmt[pos] != '%') { break; }
        size_t s = pos;
        size_t e = s + 1u;
        while (e < stmt.size() && is_ident_char(stmt[e])) { ++e; }
        string name = string{string_view{stmt}.substr(s, e - s)};
        pos = e;
        if (pos < stmt.size() && stmt[pos] == '<') {
            size_t close = stmt.find('>', pos + 1u);
            if (close != string::npos) {
                long count = std::strtol(stmt.substr(pos + 1u, close - pos - 1u).c_str(), nullptr, 10);
                pos = close + 1u;
                // e.g. %f<10> means %f0 .. %f9
                for (long i = 0; i < count; ++i) {
                    fn.reg_slots.emplace(luisa::string{luisa::format("{}{}", name, i)}, slots);
                }
                continue;
            }
        }
        fn.reg_slots.emplace(std::move(name), slots);
        skip_ws();
        if (pos < stmt.size() && stmt[pos] == ',') { ++pos; }
    }
}

static bool parse_local_directive(const string &stmt, FunctionInfo & /*fn*/, uint64_t &bytes_out) noexcept {
    // .local [.align N] .<type> name[N]; or .local .b8 name[N];
    auto lb = stmt.find('[');
    auto rb = stmt.find(']', lb == string::npos ? 0u : lb + 1u);
    if (lb == string::npos || rb == string::npos) { return false; }
    auto count_text = trim(string_view{stmt}.substr(lb + 1u, rb - lb - 1u));
    long count = std::strtol(count_text.c_str(), nullptr, 10);
    if (count <= 0) { count = 1; }
    // Find type token after .local
    uint32_t elem_size = 1u;
    auto pos = stmt.find('.');
    while (pos != string::npos) {
        size_t s = pos + 1u;
        size_t e = s;
        while (e < stmt.size() && is_ident_char(stmt[e])) { ++e; }
        auto tok = string_view{stmt}.substr(s, e - s);
        if (tok == "b8" || tok == "u8" || tok == "s8") { elem_size = 1u; break; }
        if (tok == "b16" || tok == "u16" || tok == "s16" || tok == "f16") { elem_size = 2u; break; }
        if (tok == "b32" || tok == "u32" || tok == "s32" || tok == "f32") { elem_size = 4u; break; }
        if (tok == "b64" || tok == "u64" || tok == "s64" || tok == "f64") { elem_size = 8u; break; }
        if (tok == "local" || tok == "align" || tok == "extern" || tok == "weak" || tok == "visible") { pos = stmt.find('.', e); continue; }
        break;
    }
    bytes_out = static_cast<uint64_t>(count) * elem_size;
    return true;
}

static FunctionInfo *parse_function(const vector<string> &body_lines,
                                    string name) noexcept {
    auto *fn = new FunctionInfo{};
    fn->name = std::move(name);
    Block current;
    bool current_has_label = false;
    auto start_new_block = [&](const string &label) {
        if (!current.insts.empty() || current_has_label) {
            fn->blocks.emplace_back(std::move(current));
            current = Block{};
        }
        current.label = label;
        current_has_label = !label.empty();
    };

    for (const auto &raw_line : body_lines) {
        size_t cursor = 0;
        while (cursor < raw_line.size()) {
            // Split at ';' but keep labels.
            size_t semi = raw_line.find(';', cursor);
            string chunk = trim(string_view{raw_line}.substr(cursor, semi == string::npos ? string::npos : semi - cursor));
            cursor = semi == string::npos ? raw_line.size() : semi + 1u;
            if (chunk.empty()) { continue; }
            // A label may precede the statement.
            for (;;) {
                auto colon = chunk.find(':');
                if (colon == string::npos) { break; }
                auto maybe_label = trim(string_view{chunk}.substr(0, colon));
                if (maybe_label.empty() || maybe_label.find(' ') != string::npos || maybe_label.find('[') != string::npos) { break; }
                // Label chars in PTX: $, letters, digits, underscore.
                bool ok = true;
                for (char c : maybe_label) {
                    if (!is_ident_char(c)) { ok = false; break; }
                }
                if (!ok) { break; }
                start_new_block(maybe_label);
                chunk = trim(string_view{chunk}.substr(colon + 1u));
            }
            if (chunk.empty()) { continue; }
            if (chunk[0] == '.') {
                if (starts_with(chunk, ".local")) {
                    uint64_t bytes = 0;
                    static_cast<void>(parse_local_directive(chunk, *fn, bytes));
                    // Keep local declarations in a pseudo-instruction for analysis.
                    ParsedInst local_inst;
                    local_inst.op = ".local";
                    local_inst.operands.emplace_back(chunk);
                    current.insts.emplace_back(std::move(local_inst));
                } else if (starts_with(chunk, ".reg")) {
                    parse_reg_directive(chunk, *fn);
                }
                continue;
            }
            // Parse predicate prefix.
            bool predicated = false;
            string predicate_reg;
            string statement = chunk;
            if (!statement.empty() && statement[0] == '@') {
                predicated = true;
                size_t e = 1u;
                if (e < statement.size() && statement[e] == '!') { ++e; }
                size_t rstart = e;
                if (e < statement.size() && statement[e] == '%') {
                    ++e;
                    while (e < statement.size() && is_ident_char(statement[e])) { ++e; }
                    predicate_reg = string{string_view{statement}.substr(rstart, e - rstart)};
                } else {
                    while (e < statement.size() && (statement[e] == ' ' || statement[e] == '\t')) { ++e; }
                    while (e < statement.size() && is_ident_char(statement[e])) { ++e; }
                }
                while (e < statement.size() && (statement[e] == ' ' || statement[e] == '\t')) { ++e; }
                statement = statement.substr(e);
            }
            auto inst = parse_instruction(statement, predicated, predicate_reg);
            current.insts.emplace_back(std::move(inst));
        }
    }
    if (!current.insts.empty() || current_has_label) {
        fn->blocks.emplace_back(std::move(current));
    }
    if (fn->blocks.empty()) { fn->blocks.emplace_back(); }

    // Build label -> block map and successor edges.
    for (size_t i = 0; i < fn->blocks.size(); ++i) {
        if (!fn->blocks[i].label.empty()) {
            fn->label_to_block.emplace(fn->blocks[i].label, static_cast<int>(i));
        }
    }
    for (size_t i = 0; i < fn->blocks.size(); ++i) {
        auto &block = fn->blocks[i];
        const ParsedInst *term = nullptr;
        for (const auto &inst : block.insts) {
            if (inst.is_bra || inst.is_terminal) { term = &inst; }
        }
        bool unconditional = false;
        bool conditional = false;
        const ParsedInst *branch_inst = nullptr;
        for (const auto &inst : block.insts) {
            if (inst.is_bra) {
                branch_inst = &inst;
                if (inst.predicated) { conditional = true; }
                else { unconditional = true; }
            } else if (inst.is_terminal) {
                unconditional = true;
            }
        }
        if (branch_inst != nullptr && !branch_inst->branch_target.empty()) {
            auto it = fn->label_to_block.find(branch_inst->branch_target);
            if (it != fn->label_to_block.end()) {
                block.successors.emplace_back(it->second);
            }
        }
        if ((conditional || branch_inst == nullptr) && !unconditional && i + 1u < fn->blocks.size()) {
            block.falls_through = true;
            block.successors.emplace_back(static_cast<int>(i + 1u));
        }
        (void)term;
    }

    // Loop depth: mark back-edge intervals (labels are normally emitted in
    // layout order, so [target, source] is a good approximation of the loop).
    fn->loop_depth.assign(fn->blocks.size(), 0);
    for (size_t i = 0; i < fn->blocks.size(); ++i) {
        for (int s : fn->blocks[i].successors) {
            if (s >= 0 && static_cast<size_t>(s) <= i) {
                for (size_t b = static_cast<size_t>(s); b <= i; ++b) {
                    fn->loop_depth[b] += 1;
                }
            }
        }
    }
    return fn;
}

static uint32_t reg_slots(const FunctionInfo &fn, const string &reg) noexcept {
    auto it = fn.reg_slots.find(reg);
    if (it != fn.reg_slots.end()) { return it->second; }
    return reg_prefix_slots(reg);
}

static void analyze_function(FunctionInfo &fn, const PtxCostAnalyzeOptions &options,
                             StageCostReport &report, uint32_t &next_loop_id) noexcept {
    const auto weights = cost_table_for_profile(options.profile);
    const auto &dw = options.dynamic_weights;

    // Static per-block weights.
    vector<double> block_weight(fn.blocks.size(), 1.0);
    for (size_t i = 0; i < fn.blocks.size(); ++i) {
        auto depth = fn.loop_depth[i];
        double w = 1.0;
        for (uint32_t d = 0; d < depth; ++d) { w *= dw.unknown_loop_trip_count; }
        block_weight[i] = w;
    }

    // Local declarations & defects.
    for (size_t bi = 0; bi < fn.blocks.size(); ++bi) {
        for (const auto &inst : fn.blocks[bi].insts) {
            if (inst.op == ".local") {
                uint64_t bytes = 0;
                if (!inst.operands.empty()) {
                    // Recompute bytes from the stored statement.
                    auto stmt = inst.operands[0];
                    auto lb = stmt.find('[');
                    auto rb = stmt.find(']', lb == string::npos ? 0u : lb + 1u);
                    if (lb != string::npos && rb != string::npos) {
                        auto count_text = trim(string_view{stmt}.substr(lb + 1u, rb - lb - 1u));
                        long count = std::strtol(count_text.c_str(), nullptr, 10);
                        if (count <= 0) { count = 1; }
                        uint32_t elem = 1u;
                        if (stmt.find(".b32") != string::npos || stmt.find(".f32") != string::npos || stmt.find(".u32") != string::npos) { elem = 4u; }
                        else if (stmt.find(".b64") != string::npos || stmt.find(".f64") != string::npos) { elem = 8u; }
                        else if (stmt.find(".b16") != string::npos || stmt.find(".f16") != string::npos) { elem = 2u; }
                        bytes = static_cast<uint64_t>(count) * elem;
                    }
                }
                report.pressure.local_alloca_bytes += bytes;
                if (bytes <= 16u) { report.defects.unpromoted_scalar_allocas += 1u; }
            }
        }
    }

    // Use/def sets and liveness.
    const size_t n = fn.blocks.size();
    struct BlockLive {
        unordered_map<string, bool> use;
        unordered_map<string, bool> def;
        unordered_map<string, bool> live_in;
        unordered_map<string, bool> live_out;
    };
    vector<BlockLive> live(n);
    for (size_t i = 0; i < n; ++i) {
        for (const auto &inst : fn.blocks[i].insts) {
            for (const auto &u : inst.uses) {
                if (!is_special_hw_reg(u) && !live[i].def.contains(u)) {
                    live[i].use[u] = true;
                }
            }
            for (const auto &d : inst.defs) {
                if (!is_special_hw_reg(d)) { live[i].def[d] = true; }
            }
        }
    }
    for (uint32_t iter = 0; iter < 64u; ++iter) {
        bool changed = false;
        for (size_t i = 0; i < n; ++i) {
            unordered_map<string, bool> new_out;
            for (int s : fn.blocks[i].successors) {
                if (s < 0 || static_cast<size_t>(s) >= n) { continue; }
                for (const auto &[reg, _] : live[s].live_in) { new_out[reg] = true; }
            }
            unordered_map<string, bool> new_in;
            for (const auto &[reg, _] : live[i].use) { new_in[reg] = true; }
            for (const auto &[reg, _] : new_out) {
                if (!live[i].def.contains(reg)) { new_in[reg] = true; }
            }
            if (new_out.size() != live[i].live_out.size() || new_in.size() != live[i].live_in.size()) {
                changed = true;
            } else {
                for (const auto &[reg, _] : new_out) {
                    if (!live[i].live_out.contains(reg)) { changed = true; break; }
                }
                for (const auto &[reg, _] : new_in) {
                    if (!live[i].live_in.contains(reg)) { changed = true; break; }
                }
            }
            if (changed) {
                live[i].live_out = std::move(new_out);
                live[i].live_in = std::move(new_in);
            }
        }
        if (!changed) { break; }
    }
    vector<uint32_t> block_peak(n, 0u);
    for (size_t i = 0; i < n; ++i) {
        unordered_map<string, bool> cur = live[i].live_out;
        auto live_slots = [&]() noexcept -> uint32_t {
            uint32_t total = 0u;
            for (const auto &[reg, _] : cur) { total += reg_slots(fn, reg); }
            return total;
        };
        uint32_t peak = live_slots();
        for (size_t idx = fn.blocks[i].insts.size(); idx > 0; --idx) {
            const auto &inst = fn.blocks[i].insts[idx - 1u];
            for (const auto &d : inst.defs) { cur.erase(d); }
            for (const auto &u : inst.uses) {
                if (!is_special_hw_reg(u)) { cur[u] = true; }
            }
            peak = std::max(peak, live_slots());
        }
        block_peak[i] = peak;
        report.pressure.peak_live_regs_32b = std::max(report.pressure.peak_live_regs_32b, peak);
        if (fn.loop_depth[i] > 0u) {
            report.pressure.peak_loop_live_regs_32b = std::max(report.pressure.peak_loop_live_regs_32b, peak);
        }
    }

    // Per-block defect helpers: use counts.
    for (size_t bi = 0; bi < n; ++bi) {
        const auto &block = fn.blocks[bi];
        // Count register uses in block.
        unordered_map<string, uint32_t> use_count;
        for (const auto &inst : block.insts) {
            for (const auto &u : inst.uses) { ++use_count[u]; }
        }
        // Redundant cast roundtrips: map dst reg -> info.
        struct CastInfo {
            string src_reg;
            string src_type;
            string dst_type;
        };
        unordered_map<string, CastInfo> cast_info;
        for (const auto &inst : block.insts) {
            // Uncontracted FMA candidate.
            if (options.enable_fast_math && inst.is_mul && inst.scalar_type == "f32" &&
                !inst.defs.empty()) {
                const auto &dst = inst.defs.front();
                if (use_count[dst] == 1u) {
                    for (const auto &other : block.insts) {
                        if ((other.base == "add" || other.base == "sub") && other.scalar_type == "f32") {
                            for (const auto &u : other.uses) {
                                if (u == dst) {
                                    report.defects.uncontracted_fma_candidates += 1u;
                                    goto done_mul;
                                }
                            }
                        }
                    }
                }
            done_mul:;
            }
            // Cast roundtrip.
            if (inst.base == "cvt" && !inst.defs.empty() && inst.operands.size() >= 2u) {
                const auto &dst = inst.defs.front();
                string src;
                if (is_single_reg(inst.operands[1], src)) {
                    auto it = cast_info.find(src);
                    if (it != cast_info.end() && it->second.dst_type == inst.src_type &&
                        inst.dst_type == it->second.src_type) {
                        report.defects.redundant_cast_roundtrips += 1u;
                    }
                    cast_info[dst] = CastInfo{src, inst.src_type, inst.dst_type};
                }
            }
            // Division by literal defects & strict math in fast-math mode.
              if (inst.is_div) {
                  if (!inst.operands.empty()) {
                      const auto &divisor = inst.operands.back();
                      if (inst.scalar_type == "f32" && is_float_literal(divisor)) {
                          report.defects.fp_div_by_constant += 1u;
                      }
                      auto st = inst.scalar_type;
                      if ((st == "s32" || st == "u32" || st == "s64" || st == "u64") && is_int_literal(divisor)) {
                          report.defects.int_div_mod_by_constant += 1u;
                      }
                  }
              }
            if (inst.base == "rem" && !inst.operands.empty()) {
                auto st = inst.scalar_type;
                const auto &divisor = inst.operands.back();
                if ((st == "s32" || st == "u32" || st == "s64" || st == "u64") && is_int_literal(divisor)) {
                    report.defects.int_div_mod_by_constant += 1u;
                }
            }
              if (inst.is_call && options.enable_fast_math && contains_word(inst.callee, "__nv_")) {
                report.defects.unintended_libdevice_calls += 1u;
            }
        }
    }

    // Forward dataflow taint for thread-divergent PTX virtual registers.
    unordered_map<string, bool> reg_divergent;
    for (uint32_t iter = 0u; iter < 16u; ++iter) {
        bool changed = false;
        for (size_t bi = 0; bi < n; ++bi) {
            for (const auto &inst : fn.blocks[bi].insts) {
                if (inst.op == ".local") { continue; }
                bool inst_div = inst.is_atomic || inst.is_texture || inst.is_wave ||
                                inst.is_call || (inst.is_load && inst.mem_scope == 3);
                if (!inst_div) {
                    for (const auto &u : inst.uses) {
                        if (is_divergent_special_reg(u) || reg_divergent.contains(u)) {
                            inst_div = true;
                            break;
                        }
                    }
                }
                if (inst_div) {
                    for (const auto &d : inst.defs) {
                        if (!reg_divergent.contains(d)) {
                            reg_divergent[d] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        if (!changed) { break; }
    }

    // Instruction level accumulation and critical-path approximation.
    for (size_t bi = 0; bi < n; ++bi) {
        const auto &block = fn.blocks[bi];
        double weight = block_weight[bi];
        double chain_max = 0.0;
        unordered_map<string, double> reg_cycle;
        for (const auto &inst : block.insts) {
            if (inst.op == ".local") { continue; }
            report.total_instructions += 1u;
            if (inst.is_load) {
                if (inst.mem_scope == 3) { report.mem_ctrl.local_alloca_loads += 1u; }
                else if (inst.mem_scope == 2) { report.mem_ctrl.shared_loads += 1u; }
                else { report.mem_ctrl.global_loads += 1u; }
                if (inst.aligned16) { report.mem_ctrl.aligned_16_mem_ops += 1u; }
            } else if (inst.is_store) {
                if (inst.mem_scope == 3) { report.mem_ctrl.local_alloca_stores += 1u; }
                else if (inst.mem_scope == 2) { report.mem_ctrl.shared_stores += 1u; }
                else { report.mem_ctrl.global_stores += 1u; }
                if (inst.aligned16) { report.mem_ctrl.aligned_16_mem_ops += 1u; }
            } else if (inst.is_texture) {
                report.mem_ctrl.texture_ops += 1u;
            } else if (inst.is_atomic) {
                report.mem_ctrl.atomic_ops += 1u;
            } else if (inst.is_barrier) {
                report.mem_ctrl.barriers += 1u;
            } else if (inst.is_wave) {
                report.mem_ctrl.wave_ops += 1u;
            } else if (inst.is_call) {
                report.mem_ctrl.non_inlined_calls += 1u;
            } else if (inst.is_bra && inst.predicated) {
                report.mem_ctrl.conditional_branches += 1u;
            }
            if (inst.alu) {
                bool is_div = false;
                for (const auto &u : inst.uses) {
                    if (is_divergent_special_reg(u) || reg_divergent.contains(u)) {
                        is_div = true;
                        break;
                    }
                }
                if (!is_div) {
                    for (const auto &d : inst.defs) {
                        if (reg_divergent.contains(d)) {
                            is_div = true;
                            break;
                        }
                    }
                }
                auto op_cost = record_alu_op(report.alu, weights, inst.alu_class, inst.lanes,
                                             weight, !is_div);
                // Rough dependency chain using defs/uses.
                double dep = 0.0;
                for (const auto &u : inst.uses) {
                    auto it = reg_cycle.find(u);
                    if (it != reg_cycle.end()) { dep = std::max(dep, it->second); }
                }
                double at = dep + op_cost;
                for (const auto &d : inst.defs) { reg_cycle[d] = at; }
                chain_max = std::max(chain_max, at);
            }
        }
        report.alu.critical_path_cycles = std::max(report.alu.critical_path_cycles, chain_max * weight);
    }

    // Hot loops from back-edge intervals.
    for (size_t i = 0; i < n; ++i) {
        for (int s : fn.blocks[i].successors) {
            if (s >= 0 && static_cast<size_t>(s) <= i) {
                LoopCostSummary summary;
                summary.loop_id = next_loop_id++;
                summary.depth = static_cast<uint32_t>(std::max(1, fn.loop_depth[static_cast<size_t>(s)]));
                summary.static_trip_count = 0u;
                summary.assumed_weight = dw.unknown_loop_trip_count;
                double body = 0.0;
                uint32_t peak = 0u;
                for (size_t b = static_cast<size_t>(s); b <= i && b < n; ++b) {
                    peak = std::max(peak, block_peak[b]);
                    for (const auto &inst : fn.blocks[b].insts) {
                        if (inst.alu) {
                            body += op_class_weight(weights, inst.alu_class) * inst.lanes;
                        }
                    }
                }
                summary.body_alu_cycles = body;
                summary.peak_live_regs_32b = peak;
                summary.invariant_op_count = 0u;
                report.hot_loops.emplace_back(summary);
            }
        }
    }
}

}// namespace lc::cost::ptx_detail

namespace lc::cost {

StageCostReport analyze_ptx_cost(luisa::string_view ptx_text,
                                 const PtxCostAnalyzeOptions &options) noexcept {
    StageCostReport report;
    report.stage = luisa::string{options.stage_name};
    report.binary_bytes = ptx_text.size();
    using namespace ptx_detail;

    // Strip comments, line by line, honoring /* ... */ across lines.
    vector<string> clean_lines;
    bool in_block_comment = false;
    size_t cursor = 0;
    while (cursor <= ptx_text.size()) {
        size_t nl = ptx_text.find('\n', cursor);
        auto line_view = ptx_text.substr(cursor, nl == luisa::string_view::npos ? luisa::string_view::npos : nl - cursor);
        cursor = nl == luisa::string_view::npos ? ptx_text.size() + 1u : nl + 1u;
        string out;
        for (size_t i = 0; i < line_view.size(); ++i) {
            char c = line_view[i];
            if (in_block_comment) {
                if (c == '*' && i + 1u < line_view.size() && line_view[i + 1u] == '/') {
                    in_block_comment = false;
                    ++i;
                }
                continue;
            }
            if (c == '/' && i + 1u < line_view.size() && line_view[i + 1u] == '/') {
                break;
            }
            if (c == '/' && i + 1u < line_view.size() && line_view[i + 1u] == '*') {
                in_block_comment = true;
                ++i;
                continue;
            }
            out.push_back(c);
        }
        clean_lines.emplace_back(std::move(out));
        if (nl == luisa::string_view::npos) { break; }
    }

    // Collect function bodies and analyze each.
    uint32_t next_loop_id = 1u;
    bool in_function = false;
    bool body_started = false;
    int brace_depth = 0;
    string function_name;
    vector<string> body_lines;
    auto finish_function = [&]() noexcept {
        if (!in_function) { return; }
        auto *fn = parse_function(body_lines, function_name);
        report.total_basic_blocks += fn->blocks.size();
        analyze_function(*fn, options, report, next_loop_id);
        delete fn;
        body_lines.clear();
        in_function = false;
        body_started = false;
        brace_depth = 0;
    };
    for (const auto &line : clean_lines) {
        auto l = trim(line);
        if (l.empty()) { continue; }
        if (!in_function) {
            bool is_entry = l.find(".entry") != string::npos;
            bool is_func = l.find(".func") != string::npos;
            if (is_entry || is_func) {
                if (l.find(';') != string::npos && l.find('{') == string::npos) { continue; }
                // Extract function name: token following .entry/.func (skipping return params for .func).
                auto pos = l.find(is_entry ? ".entry" : ".func");
                auto start = pos + (is_entry ? 6u : 5u);
                while (start < l.size() && (l[start] == ' ' || l[start] == '\t')) { ++start; }
                auto name_start = start;
                // For .func, the next token may be return param or name; skip until last identifier before '('.
                auto paren = l.find('(', start);
                auto name_end = paren == string::npos ? l.size() : paren;
                // Trim trailing whitespace.
                while (name_end > name_start && (l[name_end - 1] == ' ' || l[name_end - 1] == '\t')) { --name_end; }
                // If there is a space inside [name_start, name_end), take last token.
                auto name_text = string_view{l}.substr(name_start, name_end - name_start);
                auto sp = name_text.find_last_of(" \t");
                if (sp != string_view::npos) { name_text = name_text.substr(sp + 1u); }
                function_name = string{name_text};
                in_function = true;
                body_started = false;
                brace_depth = 0;
                if (paren != string::npos) {
                    auto brace = l.find('{', paren);
                    if (brace != string::npos) {
                        body_started = true;
                        brace_depth = 1;
                        auto rest = trim(string_view{l}.substr(brace + 1u));
                        if (!rest.empty()) { body_lines.emplace_back(rest); }
                    }
                }
            }
            continue;
        }
        if (!body_started) {
            // Multi-line entry/func signatures: wait for the opening brace
            // before treating lines as function body statements.
            auto brace = l.find('{');
            if (brace == string::npos) { continue; }
            body_started = true;
            brace_depth = 1;
            auto rest = trim(string_view{l}.substr(brace + 1u));
            if (!rest.empty()) { body_lines.emplace_back(rest); }
            continue;
        }
        // Inside function: track braces at statement boundaries. PTX braces are
        // normally standalone; remove them before parsing instructions.
        string line_text = l;
        int added = 0;
        int removed = 0;
        for (char c : line_text) {
            if (c == '{') { ++added; }
            if (c == '}') { ++removed; }
        }
        brace_depth += added - removed;
        if (brace_depth <= 0) {
            // Remove closing brace and finish.
            auto close = line_text.find('}');
            auto before = trim(string_view{line_text}.substr(0, close == string::npos ? line_text.size() : close));
            if (!before.empty()) { body_lines.emplace_back(before); }
            finish_function();
            continue;
        }
        // Remove braces from the body line.
        string filtered;
        filtered.reserve(line_text.size());
        for (char c : line_text) {
            if (c != '{' && c != '}') { filtered.push_back(c); }
        }
        if (!filtered.empty()) { body_lines.emplace_back(std::move(filtered)); }
    }
    if (in_function) { finish_function(); }
    return report;
}

}// namespace lc::cost
