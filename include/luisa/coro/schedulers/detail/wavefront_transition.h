#pragma once

#include <type_traits>
#include <luisa/ast/expression.h>
#include <luisa/ast/statement.h>
#include <luisa/dsl/coro_frame.h>

namespace luisa::compute::coro::detail {

// A single outgoing graph edge is insufficient: some lanes may exit instead.
// Prove that every path writes the same next token before reusing its indices.
class WavefrontTransition {

private:
    [[nodiscard]] static bool _is_target_token_member(
        const Expression *expr, uint frame_var_uid) noexcept {
        if (expr == nullptr || expr->tag() != Expression::Tag::MEMBER) {
            return false;
        }
        auto *member = static_cast<const MemberExpr *>(expr);
        if (member->is_swizzle() || member->member_index() != CoroFrameDesc::target_token_index ||
            member->self() == nullptr ||
            member->self()->tag() != Expression::Tag::REF) {
            return false;
        }
        return static_cast<const RefExpr *>(member->self())->variable().uid() == frame_var_uid;
    }

    [[nodiscard]] static bool _literal_equals_uint(
        const Expression *expr, uint expected) noexcept {
        if (expr == nullptr || expr->tag() != Expression::Tag::LITERAL) {
            return false;
        }
        auto *lit = static_cast<const LiteralExpr *>(expr);
        return luisa::visit(
            [expected]<typename T>(const T &v) noexcept -> bool {
                if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                    return static_cast<uint>(v) == expected;
                }
                return false;
            },
            lit->value());
    }

    [[nodiscard]] static bool _expr_references_var(
        const Expression *expr, uint var_uid) noexcept {
        if (expr == nullptr) { return false; }
        switch (expr->tag()) {
            case Expression::Tag::REF:
                return static_cast<const RefExpr *>(expr)->variable().uid() == var_uid;
            case Expression::Tag::UNARY:
                return _expr_references_var(static_cast<const UnaryExpr *>(expr)->operand(), var_uid);
            case Expression::Tag::BINARY: {
                auto *bin = static_cast<const BinaryExpr *>(expr);
                return _expr_references_var(bin->lhs(), var_uid) ||
                       _expr_references_var(bin->rhs(), var_uid);
            }
            case Expression::Tag::MEMBER:
                return _expr_references_var(static_cast<const MemberExpr *>(expr)->self(), var_uid);
            case Expression::Tag::ACCESS: {
                auto *acc = static_cast<const AccessExpr *>(expr);
                return _expr_references_var(acc->range(), var_uid) ||
                       _expr_references_var(acc->index(), var_uid);
            }
            case Expression::Tag::CALL: {
                auto *call = static_cast<const CallExpr *>(expr);
                for (auto *arg : call->arguments()) {
                    if (_expr_references_var(arg, var_uid)) { return true; }
                }
                return false;
            }
            case Expression::Tag::CAST:
                return _expr_references_var(static_cast<const CastExpr *>(expr)->expression(), var_uid);
            case Expression::Tag::LITERAL:
            case Expression::Tag::CONSTANT:
            case Expression::Tag::TYPE_ID:
            case Expression::Tag::STRING_ID:
            case Expression::Tag::FUNC_REF:
                return false;
            default:
                return true;
        }
    }

    [[nodiscard]] static bool _scope_may_return(const ScopeStmt *scope) noexcept {
        if (scope == nullptr) { return false; }
        for (auto *stmt : scope->statements()) {
            if (_stmt_may_return(stmt)) { return true; }
        }
        return false;
    }

    [[nodiscard]] static bool _stmt_may_return(const Statement *stmt) noexcept {
        if (stmt == nullptr) { return false; }
        switch (stmt->tag()) {
            case Statement::Tag::BREAK:
            case Statement::Tag::CONTINUE:
            case Statement::Tag::COMMENT:
            case Statement::Tag::DEBUG_BREAK:
            case Statement::Tag::ASSIGN:
            case Statement::Tag::EXPR:
            case Statement::Tag::PRINT:
                return false;
            case Statement::Tag::RETURN:
                return true;
            case Statement::Tag::SCOPE:
                return _scope_may_return(static_cast<const ScopeStmt *>(stmt));
            case Statement::Tag::IF: {
                auto *ifs = static_cast<const IfStmt *>(stmt);
                return _scope_may_return(ifs->true_branch()) ||
                       _scope_may_return(ifs->false_branch());
            }
            case Statement::Tag::FOR:
                return _scope_may_return(static_cast<const ForStmt *>(stmt)->body());
            case Statement::Tag::LOOP:
                return _scope_may_return(static_cast<const LoopStmt *>(stmt)->body());
            case Statement::Tag::SWITCH:
                return _scope_may_return(static_cast<const SwitchStmt *>(stmt)->body());
            case Statement::Tag::SWITCH_CASE:
                return _scope_may_return(static_cast<const SwitchCaseStmt *>(stmt)->body());
            case Statement::Tag::SWITCH_DEFAULT:
                return _scope_may_return(static_cast<const SwitchDefaultStmt *>(stmt)->body());
            case Statement::Tag::AUTO_DIFF:
                return _scope_may_return(static_cast<const AutoDiffStmt *>(stmt)->body());
            case Statement::Tag::SPAWN:
                return false;
            case Statement::Tag::RAY_QUERY: {
                auto *rq = static_cast<const RayQueryStmt *>(stmt);
                return _scope_may_return(rq->on_triangle_candidate()) ||
                       _scope_may_return(rq->on_procedural_candidate());
            }
            default:
                return true;
        }
    }

    struct _ScopeTokenAnalysis {
        bool always_returns{false};
        bool normal_expected{false};
        bool all_returns_ok{true};
    };

    [[nodiscard]] static _ScopeTokenAnalysis _analyze_scope_target_token(
        const ScopeStmt *scope, uint frame_var_uid,
        uint expected_token, bool definitely_expected) noexcept {
        if (scope == nullptr) {
            return {false, definitely_expected, true};
        }
        for (auto *stmt : scope->statements()) {
            if (stmt == nullptr) { continue; }
            switch (stmt->tag()) {
                case Statement::Tag::COMMENT:
                case Statement::Tag::DEBUG_BREAK:
                    break;
                case Statement::Tag::ASSIGN: {
                    auto *assign = static_cast<const AssignStmt *>(stmt);
                    if (_is_target_token_member(assign->lhs(), frame_var_uid)) {
                        definitely_expected = _literal_equals_uint(assign->rhs(), expected_token);
                    } else if (_expr_references_var(assign->rhs(), frame_var_uid)) {
                        // A call returning a value may also write the frame via
                        // a reference argument, even if the LHS is unrelated.
                        definitely_expected = false;
                    } else if (_expr_references_var(assign->lhs(), frame_var_uid)) {
                        // A non-target_token member write might still clobber if whole-frame or aliased;
                        // only direct non-token frame member writes preserve target_token.
                        bool safe_other_member = false;
                        if (assign->lhs()->tag() == Expression::Tag::MEMBER) {
                            auto *m = static_cast<const MemberExpr *>(assign->lhs());
                            if (!m->is_swizzle() && m->member_index() != CoroFrameDesc::target_token_index &&
                                m->self() != nullptr && m->self()->tag() == Expression::Tag::REF &&
                                static_cast<const RefExpr *>(m->self())->variable().uid() == frame_var_uid) {
                                safe_other_member = true;
                            }
                        }
                        if (!safe_other_member) {
                            definitely_expected = false;
                        }
                    }
                    break;
                }
                case Statement::Tag::EXPR: {
                    auto *expr = static_cast<const ExprStmt *>(stmt)->expression();
                    if (_expr_references_var(expr, frame_var_uid)) {
                        definitely_expected = false;
                    }
                    break;
                }
                case Statement::Tag::SCOPE: {
                    auto inner = _analyze_scope_target_token(
                        static_cast<const ScopeStmt *>(stmt),
                        frame_var_uid, expected_token, definitely_expected);
                    if (!inner.all_returns_ok) { return {false, false, false}; }
                    if (inner.always_returns) { return {true, false, true}; }
                    definitely_expected = inner.normal_expected;
                    break;
                }
                case Statement::Tag::IF: {
                    auto *ifs = static_cast<const IfStmt *>(stmt);
                    if (_expr_references_var(ifs->condition(), frame_var_uid)) {
                        definitely_expected = false;
                    }
                    auto t = _analyze_scope_target_token(
                        ifs->true_branch(), frame_var_uid, expected_token, definitely_expected);
                    auto f = _analyze_scope_target_token(
                        ifs->false_branch(), frame_var_uid, expected_token, definitely_expected);
                    if (!t.all_returns_ok || !f.all_returns_ok) {
                        return {false, false, false};
                    }
                    if (t.always_returns && f.always_returns) {
                        return {true, false, true};
                    }
                    if (!t.always_returns && !f.always_returns) {
                        definitely_expected = t.normal_expected && f.normal_expected;
                    } else if (!t.always_returns) {
                        definitely_expected = t.normal_expected;
                    } else {
                        definitely_expected = f.normal_expected;
                    }
                    break;
                }
                case Statement::Tag::RETURN: {
                    auto expr = static_cast<const ReturnStmt *>(stmt)->expression();
                    return {true, false, definitely_expected && !_expr_references_var(expr, frame_var_uid)};
                }
                case Statement::Tag::FOR:
                    if (_scope_may_return(static_cast<const ForStmt *>(stmt)->body())) {
                        return {false, false, false};
                    }
                    definitely_expected = false;
                    break;
                case Statement::Tag::LOOP:
                    if (_scope_may_return(static_cast<const LoopStmt *>(stmt)->body())) {
                        return {false, false, false};
                    }
                    definitely_expected = false;
                    break;
                case Statement::Tag::SWITCH:
                    if (_scope_may_return(static_cast<const SwitchStmt *>(stmt)->body())) {
                        return {false, false, false};
                    }
                    definitely_expected = false;
                    break;
                case Statement::Tag::RAY_QUERY:
                    // Candidate callbacks can write through captures. Only a
                    // fresh token assignment after the query proves a target.
                    if (_stmt_may_return(stmt)) { return {false, false, false}; }
                    definitely_expected = false;
                    break;
                default:
                    // Conservative fail-closed on unhandled statements.
                    return {false, false, false};
            }
        }
        return {false, definitely_expected, true};
    }

public:
    [[nodiscard]] static bool is_total(Function fn, uint expected_token) noexcept {
        if (!fn || !fn.body() || fn.arguments().empty() ||
            !fn.arguments().front().is_reference() ||
            expected_token == 0u || expected_token == CoroFrame::TERMINAL_TOKEN) {
            return false;
        }
        auto result = _analyze_scope_target_token(
            fn.body(), fn.arguments().front().uid(), expected_token, false);
        return result.all_returns_ok && (result.always_returns || result.normal_expected);
    }

    [[nodiscard]] static bool is_forwarder(const CallExpr *call, uint frame_uid) noexcept {
        if (!call->is_custom() || call->arguments().empty()) { return false; }
        auto frame = call->arguments().front();
        if (frame->tag() != Expression::Tag::REF ||
            static_cast<const RefExpr *>(frame)->variable().uid() != frame_uid) {
            return false;
        }
        for (auto arg : call->arguments().subspan(1u)) {
            if (_expr_references_var(arg, frame_uid)) { return false; }
        }
        return true;
    }
};

}// namespace luisa::compute::coro::detail
