#pragma once

#include <cassert>
#include <luisa/dsl/var.h>
#include <luisa/dsl/operators.h>

namespace luisa::compute {

namespace detail {

/// Add comment
template<typename S>
inline void comment(S &&s) noexcept {
    detail::FunctionBuilder::current()->comment_(luisa::string{std::forward<S>(s)});
}

/// Build if statement
class IfStmtBuilder {

private:
    IfStmt *_stmt;

public:
    /// Construct if statement with condition expression
    explicit IfStmtBuilder(Expr<bool> condition) noexcept
        : _stmt{FunctionBuilder::current()->if_(condition.expression())} {}

    template<typename S>
    [[nodiscard]] static auto create_with_comment(S &&s, Expr<bool> cond) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return IfStmtBuilder{cond};
    }

    /// Add statement to false branch. f is a function.
    template<typename FalseFunc>
    void else_(FalseFunc &&f) && noexcept {
        FunctionBuilder::current()->with(_stmt->false_branch(), std::forward<FalseFunc>(f));
    }

    /// Add statement to true branch. t is a function. Return this.
    template<typename TrueFunc>
    auto operator%(TrueFunc &&t) && noexcept {
        FunctionBuilder::current()->with(_stmt->true_branch(), std::forward<TrueFunc>(t));
        return *this;
    }

    /// Add statement to false branch. Same as else_ but no return.
    template<typename FalseFunc>
    void operator/(FalseFunc &&f) && noexcept {
        IfStmtBuilder{*this}.else_(std::forward<FalseFunc>(f));
    }

    /// Add else-if branch. Return builder of else-if statement.
    template<typename LazyElIfCond>
    [[nodiscard]] auto operator*(LazyElIfCond &&elif_cond) && noexcept {
        return FunctionBuilder::current()->with(_stmt->false_branch(), [&elif_cond] {
            return IfStmtBuilder{elif_cond()};
        });
    }
};

/// Build loop statement
class LoopStmtBuilder {

private:
    LoopStmt *_stmt;

public:
    LoopStmtBuilder() noexcept : _stmt{FunctionBuilder::current()->loop_()} {}

    template<typename S>
    [[nodiscard]] static auto create_with_comment(S &&s) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return LoopStmtBuilder{};
    }

    /// Add body statement. body is a function. Return this.
    template<typename Body>
    auto operator/(Body &&body) && noexcept {
        FunctionBuilder::current()->with(
            _stmt->body(), std::forward<Body>(body));
        return *this;
    }

    /// Add body statement. Same as operator/, but no return.
    template<typename Body>
    void operator%(Body &&body) && noexcept {
        LoopStmtBuilder{*this} / std::forward<Body>(body);
    }
};

/// Build a condition-bearing loop while retaining the historical explicit
/// guard in the AST. The condition is evaluated while the loop body is the
/// active DSL scope, which is important for conditions that materialize
/// temporaries or side-effecting calls.
class WhileStmtBuilder {

private:
    LoopStmt *_stmt;
    luisa::string _source_location;

private:
    explicit WhileStmtBuilder(luisa::string source_location) noexcept
        : _stmt{FunctionBuilder::current()->loop_()},
          _source_location{std::move(source_location)} {}

public:
    template<typename S>
    [[nodiscard]] static auto create_with_comment(S &&s) noexcept {
        auto source_location = luisa::string{std::forward<S>(s)};
        luisa::compute::detail::comment(source_location);
        return WhileStmtBuilder{std::move(source_location)};
    }

    template<typename Condition>
    auto operator/(Condition &&condition) && noexcept {
        auto builder = FunctionBuilder::current();
        builder->with(_stmt->body(), [&] {
            // Keep the condition's original value category and spelling for
            // the explicit guard. In particular, a host `bool` must remain a
            // host `bool` here instead of acquiring a DSL unary temporary.
            decltype(auto) cond = condition();
            auto condition_statement_count =
                _stmt->body()->statements().size();
            builder->mark_loop_as_while(
                _stmt, extract_expression(cond),
                condition_statement_count);
            luisa::compute::detail::comment(_source_location);
            IfStmtBuilder{Expr<bool>{!cond}} % []() noexcept {
                FunctionBuilder::current()->break_();
            };
        });
        return *this;
    }

    template<typename Body>
    void operator%(Body &&body) && noexcept {
        FunctionBuilder::current()->with(
            _stmt->body(), std::forward<Body>(body));
    }
};

/// Build AutoDiff statement
class AutoDiffStmtBuilder {

private:
    AutoDiffStmt *_stmt;

public:
    AutoDiffStmtBuilder() noexcept
        : _stmt{FunctionBuilder::current()->autodiff_()} {}

    template<typename S>
    [[nodiscard]] static auto create_with_comment(S &&s) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return AutoDiffStmtBuilder{};
    }

    /// Add body statement
    template<typename Body>
    void operator%(Body &&body) && noexcept {
        FunctionBuilder::current()->with(
            _stmt->body(), std::forward<Body>(body));
    }
};

/// Build structured coroutine spawn statement ($spawn / dsl::spawn_)
class SpawnStmtBuilder {

private:
    SpawnStmt *_stmt;

public:
    explicit SpawnStmtBuilder(luisa::string_view name = {}) noexcept
        : _stmt{FunctionBuilder::current()->spawn_(luisa::string{name})} {}

    template<typename S>
    [[nodiscard]] static auto create_with_comment(S &&s) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return SpawnStmtBuilder{};
    }

    template<typename S>
    [[nodiscard]] static auto create_with_comment(
        luisa::string_view name, S &&s) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return SpawnStmtBuilder{name};
    }

    template<typename Body>
    auto job(luisa::string_view name, Body &&job_body) && noexcept {
        auto *f = FunctionBuilder::current();
        f->push_spawn_scope(_stmt);
        struct PopGuard {
            FunctionBuilder *fb;
            SpawnStmt *stmt;
            ~PopGuard() noexcept { fb->pop_spawn_scope(stmt); }
        } guard{f, _stmt};
        auto *body_scope = f->spawn_job_(luisa::string{name});
        f->with(body_scope, std::forward<Body>(job_body));
        return *this;
    }

    template<typename Body>
    auto job(Body &&job_body) && noexcept {
        return std::move(*this).job(luisa::string_view{}, std::forward<Body>(job_body));
    }

    template<typename Body>
    void operator%(Body &&body) && noexcept {
        auto *f = FunctionBuilder::current();
        f->push_spawn_scope(_stmt);
        struct PopGuard {
            FunctionBuilder *fb;
            SpawnStmt *stmt;
            ~PopGuard() noexcept { fb->pop_spawn_scope(stmt); }
        } guard{f, _stmt};
        body();
    }
};

/// Build single child coroutine job inside $spawn ($job / dsl::job_)
class SpawnJobStmtBuilder {

private:
    ScopeStmt *_body;

public:
    explicit SpawnJobStmtBuilder(luisa::string_view name = {}) noexcept
        : _body{FunctionBuilder::current()->spawn_job_(luisa::string{name})} {}

    template<typename S>
    [[nodiscard]] static auto create_with_comment(S &&s) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return SpawnJobStmtBuilder{};
    }

    template<typename S>
    [[nodiscard]] static auto create_with_comment(
        luisa::string_view name, S &&s) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return SpawnJobStmtBuilder{name};
    }

    template<typename Body>
    void operator%(Body &&body) && noexcept {
        FunctionBuilder::current()->with(_body, std::forward<Body>(body));
    }
};

/// Build case statement of switch
class SwitchCaseStmtBuilder {

private:
    SwitchCaseStmt *_stmt;

public:
    /// Constrct from integral. Equals to "case c:"
    template<concepts::integral T>
    explicit SwitchCaseStmtBuilder(T c) noexcept
        : _stmt{FunctionBuilder::current()->case_(extract_expression(c))} {}

    template<concepts::integral T, concepts::integral... Ts>
        requires(sizeof...(Ts) > 0u && (std::is_same_v<T, Ts> && ...))
    explicit SwitchCaseStmtBuilder(T first, Ts... rest) noexcept {
        const Expression *expressions[]{extract_expression(first), extract_expression(rest)...};
        _stmt = FunctionBuilder::current()->case_(luisa::span{expressions});
    }

    template<concepts::integral T>
    explicit SwitchCaseStmtBuilder(luisa::span<const T> labels) noexcept {
        luisa::vector<const Expression *> expressions;
        expressions.reserve(labels.size());
        for (auto label : labels) { expressions.emplace_back(extract_expression(label)); }
        _stmt = FunctionBuilder::current()->case_(luisa::span{expressions});
    }

    template<typename S, typename... T>
    [[nodiscard]] static auto create_with_comment(S &&s, T &&...c) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return SwitchCaseStmtBuilder{std::forward<T>(c)...};
    }

    /// Add body of case statement. Will automatically add break at the end.
    template<typename Body>
    void operator%(Body &&body) && noexcept {
        FunctionBuilder::current()->with(_stmt->body(), [&body] {
            body();
            FunctionBuilder::current()->break_();
        });
    }
};

/// Build default statement of switch
class SwitchDefaultStmtBuilder {

private:
    SwitchDefaultStmt *_stmt;

public:
    SwitchDefaultStmtBuilder() noexcept
        : _stmt{FunctionBuilder::current()->default_()} {}

    template<typename S>
    [[nodiscard]] static auto create_with_comment(S &&s) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return SwitchDefaultStmtBuilder{};
    }

    /// Add body of default statement. Will automatically add break at the end.
    template<typename Body>
    void operator%(Body &&body) && noexcept {
        FunctionBuilder::current()->with(_stmt->body(), [&body] {
            body();
            FunctionBuilder::current()->break_();
        });
    }
};

/// Build switch statement
class SwitchStmtBuilder {

private:
    SwitchStmt *_stmt;

public:
    /// Construct from integral expression as condition.
    template<typename T>
        requires is_integral_expr_v<T>
    explicit SwitchStmtBuilder(T &&cond) noexcept
        : _stmt{FunctionBuilder::current()->switch_(
              extract_expression(std::forward<T>(cond)))} {}

    template<typename T, typename S>
        requires is_integral_expr_v<T>
    [[nodiscard]] static auto create_with_comment(S &&s, T &&cond) noexcept {
        luisa::compute::detail::comment(std::forward<S>(s));
        return SwitchStmtBuilder{std::forward<T>(cond)};
    }

    /// Add case statement. Return this
    template<typename T, typename Body>
    auto case_(T &&case_cond, Body &&case_body) && noexcept {
        FunctionBuilder::current()->with(_stmt->body(), [&case_cond, &case_body] {
            SwitchCaseStmtBuilder{case_cond} % std::forward<Body>(case_body);
        });
        return *this;
    }

    /// Add default statement.
    template<typename Default>
    auto default_(Default &&d) && noexcept {
        FunctionBuilder::current()->with(_stmt->body(), [&d] {
            SwitchDefaultStmtBuilder{} % std::forward<Default>(d);
        });
    }

    /// Set body
    template<typename Body>
    void operator%(Body &&body) && noexcept {
        FunctionBuilder::current()->with(_stmt->body(), std::forward<Body>(body));
    }
};

/// Invoke statement body
struct StmtBodyInvoke {
    template<typename F>
    void operator%(F &&body) && noexcept {
        luisa::invoke(std::forward<F>(body));
    }
};

/// Build for range statement
template<typename T, bool has_step>
class ForRange {

    static_assert(is_integral_v<T>);

public:
    struct ForRangeEnd {};

    /// Iterator of for range statement
    class ForRangeIter {
    private:
        Expr<T> _begin;
        Expr<T> _end;
        Expr<T> _step;
        const Expression *_var{nullptr};
        const Expression *_cond{nullptr};
        ForStmt *_stmt{nullptr};
        uint _time{0u};

    public:
        /// Construct for range iterator from begin, end and step expression
        explicit ForRangeIter(Expr<T> begin, Expr<T> end, Expr<T> step) noexcept
            : _begin{begin}, _end{end}, _step{step} {}

        /// Construct range and condition for for statement
        [[nodiscard]] auto operator*() noexcept {
            assert(_time == 0u && "Can only call operator* once");
            auto f = FunctionBuilder::current();
            Var var{_begin};
            _var = var.expression();
            auto bool_type = Type::of<bool>();
            _cond = f->binary(bool_type, BinaryOp::LESS, _var, _end.expression());
            if constexpr (has_step) {
                // step < 0
                auto neg_step = f->binary(bool_type, BinaryOp::LESS, _step.expression(), f->literal(Type::of<T>(), T{0}));
                // ((step < 0) && !(var < end)) || (!(step < 0) && (var < end))
                _cond = f->binary(bool_type, BinaryOp::BIT_XOR, _cond, neg_step);
            }
            _stmt = f->for_(_var, _cond, _step.expression());
            f->push_scope(_stmt->body());
            return Var{std::move(var)};// to guarantee rvo
        }

        auto &operator++() noexcept {
            _time++;
            FunctionBuilder::current()->pop_scope(_stmt->body());
            return *this;
        }

        [[nodiscard]] auto operator!=(ForRangeEnd) const noexcept {
            return _time == 0u;
        }
    };

private:
    Expr<T> _begin;
    Expr<T> _end;
    Expr<T> _step;

public:
    explicit ForRange(Expr<T> begin, Expr<T> end, Expr<T> step) noexcept
        : _begin{begin}, _end{end}, _step{step} {}
    [[nodiscard]] auto begin() const noexcept { return ForRangeIter{_begin, _end, _step}; }
    [[nodiscard]] auto end() const noexcept { return ForRangeEnd{}; }
};

// FIXME: review this...
template<typename Lhs, typename Rhs, size_t... i>
void assign_impl(Ref<Lhs> lhs, Expr<Rhs> rhs, std::index_sequence<i...>) noexcept {
    (dsl::assign(lhs.template get<i>(), rhs.template get<i>()), ...);
}

template<typename Lhs, typename Rhs>
void assign_impl(Ref<Lhs> lhs, Expr<Rhs> rhs) noexcept {
    using member_tuple = struct_member_tuple_t<expr_value_t<Lhs>>;
    assign_impl(lhs, rhs, std::make_index_sequence<std::tuple_size_v<member_tuple>>{});
}

}// namespace detail

inline namespace dsl {

template<typename Lhs, typename Rhs>
void assign(Lhs &&lhs, Rhs &&rhs) noexcept {
    static_assert(
        std::tuple_size_v<linear_layout_t<expr_value_t<Lhs>>> ==
        std::tuple_size_v<linear_layout_t<expr_value_t<Rhs>>>);
    if constexpr (concepts::assignable<expr_value_t<Lhs>, expr_value_t<Rhs>>) {
        detail::FunctionBuilder::current()->assign(
            detail::extract_expression(std::forward<Lhs>(lhs)),
            detail::extract_expression(std::forward<Rhs>(rhs)));
    } else if (is_tuple_v<std::remove_cvref_t<Rhs>>) {
        assign(
            detail::Ref{std::forward<Lhs>(lhs)},
            compose(std::forward<Rhs>(rhs)));
    } else {
        detail::assign_impl(
            detail::Ref{std::forward<Lhs>(lhs)},
            Expr{std::forward<Rhs>(rhs)});
    }
}

// statements
/// break
inline void break_() noexcept { detail::FunctionBuilder::current()->break_(); }
/// continue
inline void continue_() noexcept { detail::FunctionBuilder::current()->continue_(); }

/// if condition then t
template<typename TrueFunc>
inline auto if_(Expr<bool> condition, TrueFunc &&t) noexcept {
    return detail::IfStmtBuilder{condition} % std::forward<TrueFunc>(t);
}

/// unconditioned loop like `for (;;)`
template<typename Body>
inline void loop(Body &&body) noexcept {
    detail::LoopStmtBuilder{} % std::forward<Body>(body);
}

/// automatic differentiation block
template<typename Body>
inline void autodiff(Body &&body) noexcept {
    detail::AutoDiffStmtBuilder{} % std::forward<Body>(body);
}

/// switch(expr). Return SwitchStmtBuilder
template<typename T>
inline auto switch_(T &&expr) noexcept {
    return detail::SwitchStmtBuilder{std::forward<T>(expr)};
}

/// range from 0 to end, step = 1
template<typename Te>
    requires is_integral_expr_v<Te>
[[nodiscard]] inline auto dynamic_range(Te &&end) noexcept {
    using T = expr_value_t<Te>;
    Var e{std::forward<Te>(end)};
    return detail::ForRange<T, false>{static_cast<T>(0), e, static_cast<T>(1)};
}

/// range from begin to end, step = 1
template<typename Tb, typename Te>
    requires is_same_expr_v<Tb, Te> && is_integral_expr_v<Tb>
[[nodiscard]] inline auto dynamic_range(Tb &&begin, Te &&end) noexcept {
    using T = expr_value_t<Tb>;
    Var e{std::forward<Te>(end)};
    return detail::ForRange<T, false>{std::forward<Tb>(begin), e, static_cast<T>(1)};
}

/// range from 0 to end, step = step
template<typename Tb, typename Te, typename Ts>
    requires is_same_expr_v<Tb, Te, Ts> && is_integral_expr_v<Tb>
[[nodiscard]] inline auto dynamic_range(Tb &&begin, Te &&end, Ts &&step) noexcept {
    using T = expr_value_t<Tb>;
    Var e{std::forward<Te>(end)};
    Var s{std::forward<Ts>(step)};
    return detail::ForRange<T, true>{std::forward<Tb>(begin), e, s};
}

template<typename S, typename... Args>
[[nodiscard]] inline auto dynamic_range_with_comment(S &&s, Args &&...args) noexcept {
    luisa::compute::detail::comment(std::forward<S>(s));
    return dynamic_range(std::forward<Args>(args)...);
}

/// for(auto i: dynamic_range(n)) body(i);
template<typename N, typename Body>
inline void loop(N &&n, Body &&body) noexcept {
    for (auto i : dynamic_range(std::forward<N>(n))) {
        luisa::invoke(std::forward<Body>(body), std::move(i));
    }
}

/// for(auto i: dynamic_range(begin, end)) body(i);
template<typename Begin, typename End, typename Body>
inline void loop(Begin &&begin, End &&end, Body &&body) noexcept {
    for (auto i : dynamic_range(std::forward<Begin>(begin), std::forward<End>(end))) {
        luisa::invoke(std::forward<Body>(body), std::move(i));
    }
}

/// for(auto i: dynamic_range(begin, end, step)) body(i);
template<typename Begin, typename End, typename Step, typename Body>
inline void loop(Begin &&begin, End &&end, Step &&step, Body &&body) noexcept {
    for (auto i : dynamic_range(std::forward<Begin>(begin), std::forward<End>(end), std::forward<Step>(step))) {
        luisa::invoke(std::forward<Body>(body), std::move(i));
    }
}

/// Switch tag, when case t(in tags), call indexed_case(i), when default call otherwise
template<concepts::iterable AllTags, typename Tag, typename IndexedCase, typename Otherwise>
    requires concepts::invocable<IndexedCase, int> && concepts::invocable<Otherwise>
inline void match(AllTags &&tags, Tag &&tag, IndexedCase &&indexed_case, Otherwise &&otherwise) noexcept {
    auto s = switch_(std::forward<Tag>(tag));
    auto index = 0;
    for (auto &&t : std::forward<AllTags>(tags)) {
        s = std::move(s).case_(t, [&c = indexed_case, i = index] { c(i); });
        index++;
    }
    std::move(s).default_(std::forward<Otherwise>(otherwise));
}

/// Switch tag, when case t(in tags), call indexed_case(i), when default call otherwise
template<typename T, typename Tag, typename IndexedCase, typename Otherwise>
    requires concepts::invocable<IndexedCase, int> && concepts::invocable<Otherwise>
inline void match(std::initializer_list<T> all_tags, Tag &&tag, IndexedCase &&indexed_case, Otherwise &&otherwise) noexcept {
    auto s = switch_(std::forward<Tag>(tag));
    auto index = 0;
    for (auto &&t : all_tags) {
        s = std::move(s).case_(t, [&c = indexed_case, i = index] { c(i); });
        index++;
    }
    std::move(s).default_(std::forward<Otherwise>(otherwise));
}

/// Switch tag, when case t(in tags), call indexed_case(i)
template<typename AllTags, typename Tag, typename IndexedCase>
inline void match(AllTags &&tags, Tag &&tag, IndexedCase &&indexed_case) noexcept {
    match(std::forward<AllTags>(tags),
          std::forward<Tag>(tag),
          std::forward<IndexedCase>(indexed_case),
          [] {});
}

/// Switch tag, when case t(in tags), call indexed_case(i)
template<typename T, typename Tag, typename IndexedCase>
inline void match(std::initializer_list<T> tags, Tag &&tag, IndexedCase &&indexed_case) noexcept {
    match(tags, std::forward<Tag>(tag), std::forward<IndexedCase>(indexed_case), [] {});
}

template<typename T>
inline void return_(T &&t) noexcept {
    detail::FunctionBuilder::current()->return_(
        detail::extract_expression(std::forward<T>(t)));
}

inline void return_() noexcept {
    detail::FunctionBuilder::current()->return_();
}

template<typename FMT, typename... Args>
inline void device_log(FMT &&fmt, Args &&...args) noexcept {
    detail::FunctionBuilder::current()->print_(
        luisa::string{std::forward<FMT>(fmt)},
        std::array<const Expression *, sizeof...(args)>{
            detail::extract_expression(std::forward<Args>(args))...});
}

[[nodiscard]] inline auto spawn_(luisa::string_view name = {}) noexcept {
    return detail::SpawnStmtBuilder{name};
}

template<typename Body>
inline void job_(luisa::string_view name, Body &&body) noexcept {
    detail::SpawnJobStmtBuilder{name} % std::forward<Body>(body);
}

template<typename Body>
inline void job_(Body &&body) noexcept {
    detail::SpawnJobStmtBuilder{} % std::forward<Body>(body);
}

}// namespace dsl

}// namespace luisa::compute
