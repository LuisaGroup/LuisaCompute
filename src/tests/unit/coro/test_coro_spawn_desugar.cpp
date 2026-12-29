#define LUISA_COMPUTE_DESUGAR

#include <utility>

#include <luisa/core/stl/format.h>
#include <luisa/dsl/syntax.h>
#include <luisa/dsl/stmt.h>
#include <luisa/dsl/coro_func.h>

#ifdef $spawn
#error "$spawn must not be defined when LUISA_COMPUTE_DESUGAR is set"
#endif
#ifdef $job
#error "$job must not be defined when LUISA_COMPUTE_DESUGAR is set"
#endif
#ifdef $spawn_with_name
#error "$spawn_with_name must not be defined when LUISA_COMPUTE_DESUGAR is set"
#endif
#ifdef $job_with_name
#error "$job_with_name must not be defined when LUISA_COMPUTE_DESUGAR is set"
#endif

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

        spawn_("desugar_chain")
            .job("stolen", [&] {
                suspend_step("desugar_stolen_step");
                v0 = tid + 10u;
            })
            .job("sib", [&] {
                suspend_step("desugar_sib_step");
                for (auto i : dynamic_range(3u)) {
                    if_(i == 2u, [] { break_(); });
                    v1 = v1 + i + 1u;
                }
            });

        auto s = spawn_("desugar_loop");
        for (luisa::uint k = 0u; k < 2u; ++k) {
            s = std::move(s).job([&, k] {
                suspend_step(luisa::format("desugar_loop_j{}", k));
                out.atomic(tid).fetch_add(k + 1u);
            });
        }

        UInt base_val = v0 + v1;
        spawn_("desugar_scope") % [&] {
            job_("detached_j", [&] {
                suspend_step("desugar_det_step");
                out.atomic(tid).fetch_add(base_val);
            });
        };
    }};
}
