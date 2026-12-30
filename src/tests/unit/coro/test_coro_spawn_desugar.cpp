#define LUISA_COMPUTE_DESUGAR

#include <type_traits>
#include <utility>

#include <luisa/core/stl/format.h>
#include <luisa/dsl/syntax.h>
#include <luisa/dsl/stmt.h>
#include <luisa/dsl/coro_func.h>

#ifdef $await
#error "$await must not be defined when LUISA_COMPUTE_DESUGAR is set"
#endif
#ifdef $async_inline
#error "$async_inline must not be defined when LUISA_COMPUTE_DESUGAR is set"
#endif
#ifdef $async
#error "$async must not be defined when LUISA_COMPUTE_DESUGAR is set"
#endif

// Keep the region anonymous and the task name mandatory in both forms.
static_assert(!std::is_invocable_v<decltype(&luisa::compute::dsl::await_), luisa::string_view>);
template<typename Group>
concept AcceptsAnonymousTask = requires(Group group) {
    std::move(group).async([] {});
};
static_assert(!AcceptsAnonymousTask<decltype(luisa::compute::dsl::await_())>);

[[nodiscard]] luisa::compute::Coroutine<void(luisa::compute::Buffer<luisa::uint>)>
make_desugared_spawn_coro() {
    using namespace luisa::compute;
    return {[](BufferUInt out) {
        UInt tid = dispatch_id().x;
        UInt v0 = 0u;
        UInt v1 = 0u;
        auto suspend_step = [](luisa::string name) {
            luisa::compute::detail::FunctionBuilder::current()->suspend_(std::move(name));
        };

        await_()
            .async_inline("stolen", [&] {
                suspend_step("desugar_stolen_step");
                v0 = tid + 10u;
            })
            .async("sib", [&] {
                suspend_step("desugar_sib_step");
                for (auto i : dynamic_range(3u)) {
                    if_(i == 2u, [] { break_(); });
                    v1 = v1 + i + 1u;
                }
            });

        auto s = await_();
        for (luisa::uint k = 0u; k < 2u; ++k) {
            s = std::move(s).async(luisa::format("loop_j{}", k), [&, k] {
                suspend_step(luisa::format("desugar_loop_j{}", k));
                out.atomic(tid).fetch_add(k + 1u);
            });
        }

        UInt base_val = v0 + v1;
        await_() % [&] {
            async_("side_effect_j", [&] {
                suspend_step("desugar_det_step");
                out.atomic(tid).fetch_add(base_val);
            });
        };
    }};
}
