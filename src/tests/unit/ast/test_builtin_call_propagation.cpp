// Host-only regression for the AST bit the CUDA backend uses to detect a
// kernel that waits for its programmatic dependency
// (grid_dependency_synchronize()). The launch path cannot re-derive it - a
// shader-cache hit never runs codegen - so CUDAShaderMetadata records
// Function::propagated_builtin_callables() at creation time. That set must
// therefore contain GRID_DEPENDENCY_SYNCHRONIZE both for a kernel that calls the
// wait directly and for a kernel that calls a user callable which waits
// (src/ast/function_builder.cpp propagates it through every callable it uses).
//
// The bit is a *specific* builtin, not "some builtin call": an ordinary
// operation such as erf() must leave it clear, otherwise the CUDA launch
// path would relax the stream serialization for a kernel that never waits.
// The wire names of the appended CallOps are asserted here as well, because
// the HLSL/SPIR-V diagnostics and the AST serializers key on them.

#include "ut/ut.hpp"

#include <array>
#include <optional>

#include <luisa/ast/callable_library.h>
#include <luisa/ast/function.h>
#include <luisa/ast/function_builder.h>
#include <luisa/ast/op.h>
#include <luisa/core/magic_enum.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/sugar.h>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace test_builtin_call_propagation_detail {

using FuncBuilder = luisa::compute::detail::FunctionBuilder;

// The exact predicate CUDADevice::create_shader stores in the shader metadata.
[[nodiscard]] bool waits_for_programmatic_dependency(
    const luisa::shared_ptr<const FuncBuilder> &builder) noexcept {
    return Function{builder.get()}.propagated_builtin_callables().test(
        CallOp::GRID_DEPENDENCY_SYNCHRONIZE);
}

}// namespace test_builtin_call_propagation_detail

int main(int argc, char *argv[]) {

    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    using test_builtin_call_propagation_detail::waits_for_programmatic_dependency;

    "grid_dependency_synchronize_is_recorded_on_the_kernel"_test = [] {
        Kernel1D waiting = [] {
            grid_dependency_synchronize();
        };
        expect(waits_for_programmatic_dependency(waiting.function()))
            << "a kernel that waits for its programmatic dependency must report it";
        Kernel1D plain = [] {};
        expect(!waits_for_programmatic_dependency(plain.function()))
            << "a kernel without the wait must not report it";
    };

    "grid_dependency_synchronize_is_propagated_from_a_callable"_test = [] {
        Callable<void()> wait = [] {
            grid_dependency_synchronize();
        };
        expect(waits_for_programmatic_dependency(wait.function_builder()))
            << "the callable itself must record the wait";
        Kernel1D caller = [&wait] {
            wait();
        };
        expect(waits_for_programmatic_dependency(caller.function()))
            << "the wait must be propagated into every caller of the callable";
    };

    "a_plain_callable_does_not_mark_its_caller"_test = [] {
        Callable<void()> noop = [] {};
        Kernel1D caller = [&noop] {
            noop();
        };
        expect(!waits_for_programmatic_dependency(caller.function()))
            << "using a callable without the wait must not set the flag";
    };

    "an_ordinary_builtin_does_not_set_the_wait_bit"_test = [] {
        Callable<float(float)> ordinary = [](Float x) noexcept {
            return erf(x);
        };
        expect(!waits_for_programmatic_dependency(ordinary.function_builder()))
            << "erf must not be confused with the programmatic-dependency wait";
        Kernel1D direct = [](BufferFloat buffer) noexcept {
            buffer.write(0u, erf(buffer.read(0u)));
        };
        expect(!waits_for_programmatic_dependency(direct.function()))
            << "a kernel that only calls erf must keep the serialized launch";
        Kernel1D via_callable = [&ordinary](BufferFloat buffer) noexcept {
            buffer.write(0u, ordinary(buffer.read(0u)));
        };
        expect(!waits_for_programmatic_dependency(via_callable.function()))
            << "calling an erf callable must not set the wait bit";
        // Positive control inside the same test: the identical kernel *with* the
        // wait does set the bit, so the three assertions above cannot pass just
        // because the bit is never propagated at all.
        Kernel1D waiting_with_erf = [](BufferFloat buffer) noexcept {
            grid_dependency_synchronize();
            buffer.write(0u, erf(buffer.read(0u)));
        };
        expect(waits_for_programmatic_dependency(waiting_with_erf.function()))
            << "the wait must still be recorded next to an ordinary builtin call";
    };

    "special_function_call_op_wire_names_round_trip"_test = [] {
        constexpr std::array appended{CallOp::ERF, CallOp::ERFC,
                                      CallOp::EXPM1, CallOp::LDEXP};
        for (auto op : appended) {
            auto name = luisa::to_string(op);
            // The contract is that the four appended members are inside
            // LUISA_MAGIC_ENUM_RANGE (otherwise the name is empty) plus the four
            // spellings pinned below. A magic_enum::enum_cast(name) == op round trip
            // would only re-test magic_enum itself - luisa::to_string is literally
            // magic_enum::enum_name - so it is deliberately not asserted.
            expect(!name.empty())
                << "every appended CallOp needs a stable wire name";
        }
        // The names are part of the user-visible diagnostics, so pin them.
        expect(luisa::to_string(CallOp::ERF) == "ERF");
        expect(luisa::to_string(CallOp::ERFC) == "ERFC");
        expect(luisa::to_string(CallOp::EXPM1) == "EXPM1");
        expect(luisa::to_string(CallOp::LDEXP) == "LDEXP");
    };

    "coro_features_propagate_transitively_in_o1_without_marking_sync_siblings"_test = [] {
        Callable<int(int)> sync_d = [](Int x) noexcept {
            return x * 2 + 1;
        };
        Callable<int(int)> leaf_c = [](Int x) noexcept {
            $if (x > 0) { $suspend("leaf"); };
            return x + 3;
        };
        Callable<int(int)> mid_b = [&](Int x) noexcept {
            return leaf_c(x) + 5;
        };
        Callable<int(int)> top_a = [&](Int x) noexcept {
            return mid_b(x) + sync_d(x);
        };
        Coroutine<void(Buffer<int>, int)> root = [&](BufferInt out, Int x) noexcept {
            out.write(0u, top_a(x) + sync_d(x + 1));
        };

        auto check_sync = [](Function f) {
            expect(f.direct_coro_features() == CoroFeature::NONE);
            expect(f.propagated_coro_features() == CoroFeature::NONE);
            expect(!f.has_coro_features());
            expect(!f.may_suspend());
            expect(!f.may_spawn());
        };
        check_sync(sync_d.function());

        expect(leaf_c.function().direct_coro_features() == CoroFeature::SUSPEND);
        expect(leaf_c.function().propagated_coro_features() == CoroFeature::SUSPEND);
        expect(leaf_c.function().has_coro_features());
        expect(leaf_c.function().may_suspend());
        expect(!leaf_c.function().may_spawn());

        for (auto f : {mid_b.function(), top_a.function(), root.function()}) {
            expect(f.direct_coro_features() == CoroFeature::NONE);
            expect(f.propagated_coro_features() == CoroFeature::SUSPEND);
            expect(f.has_coro_features());
            expect(f.may_suspend());
            expect(!f.may_spawn());
        }
    };

    "callable_library_preserves_coro_feature_masks_across_both_codecs"_test = [] {
        Callable<int(int)> sync_d = [](Int x) noexcept {
            return x * 3 + 7;
        };
        Callable<int(int)> leaf_c = [](Int x) noexcept {
            $suspend(9u, "codec_leaf");
            return x + 11;
        };
        Callable<int(int)> top_a = [&](Int x) noexcept {
            return leaf_c(x) + sync_d(x);
        };
        Coroutine<void(Buffer<int>, int)> root = [&](BufferInt out, Int x) noexcept {
            out.write(0u, top_a(x) + sync_d(x));
        };

        // Codec 1: serialize_function_graph / deserialize_function_graph
        std::array roots_in{
            root.function_builder(),
            top_a.function_builder(),
            sync_d.function_builder(),
        };
        auto graph_bytes = CallableLibrary::serialize_function_graph(roots_in);
        expect(!graph_bytes.empty()) << fatal;
        luisa::vector<luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>> roots_out;
        expect(CallableLibrary::deserialize_function_graph(graph_bytes, roots_out, nullptr, {})) << fatal;
        expect(roots_out.size() == roots_in.size()) << fatal;
        for (size_t i = 0u; i < roots_in.size(); ++i) {
            expect(roots_out[i]->direct_coro_features() == roots_in[i]->direct_coro_features());
            expect(roots_out[i]->propagated_coro_features() == roots_in[i]->propagated_coro_features());
            expect(roots_out[i]->hash() == roots_in[i]->hash());
        }

        // Codec 2: legacy CallableLibrary serialize() / load()
        CallableLibrary lib;
        lib.add_callable("top_a", top_a.function_builder());
        lib.add_callable("leaf_c", leaf_c.function_builder());
        lib.add_callable("sync_d", sync_d.function_builder());
        auto lib_bytes = lib.serialize();
        expect(!lib_bytes.empty()) << fatal;
        CallableLibrary loaded;
        loaded.load(lib_bytes);
        for (auto &&[name, expected] : std::array<std::pair<luisa::string_view, Function>, 3u>{
                 std::pair{"top_a", top_a.function()},
                 std::pair{"leaf_c", leaf_c.function()},
                 std::pair{"sync_d", sync_d.function()},
             }) {
            auto f = loaded.get_function(name);
            expect(f.direct_coro_features() == expected.direct_coro_features());
            expect(f.propagated_coro_features() == expected.propagated_coro_features());
            expect(f.hash() == expected.hash());
        }
    };

    "define_coroutine_deduplicates_identical_callables_and_duplicates_leaked_outlines"_test = [] {
        Callable<int(int)> c1 = [](Int x) noexcept {
            $suspend(7u, "dup_leaf");
            return x * 5 + 2;
        };
        Callable<int(int)> c2 = [](Int x) noexcept {
            $suspend(7u, "dup_leaf");
            return x * 5 + 2;
        };
        expect(c1.function_builder() != c2.function_builder());
        expect(c1.function().hash() == c2.function().hash());

        Coroutine<void(Buffer<int>, int)> dedup_coro = [&](BufferInt out, Int x) noexcept {
            out.write(0u, c1(x) + c2(x + 1));
        };
        expect(dedup_coro.function().custom_callables().size() == 1_u);

        luisa::optional<Callable<int(int)>> escaped_reader;
        Callable<void()> leaker = [&]() noexcept {
            Int leaked_local = 19;
            escaped_reader.emplace([&](Int x) noexcept {
                $suspend("leaked_suspend");
                return leaked_local + x;
            });
        };
        Coroutine<void(Buffer<int>, int)> leaked_coro = [&](BufferInt out, Int x) noexcept {
            leaker();
            auto a = (*escaped_reader)(x);
            auto b = c1(x);
            auto c = c2(x + 1);
            out.write(0u, a + b + c);
        };
        auto fb = leaked_coro.function_builder();
        expect(fb != nullptr) << fatal;
        expect(fb->arguments().size() == 2_u);
        expect(fb->arguments().size() == fb->bound_arguments().size());
        expect(fb->may_suspend());
        // Only leaker, escaped_reader, and the single deduplicated leaf remain in direct custom_callables
        expect(fb->custom_callables().size() == 3_u);
    };
}
