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

    "callable_library_roundtrips_subgroup_config_and_flags_in_both_codecs"_test = [] {
        Callable<uint(uint)> configured = [](UInt x) noexcept {
            set_warp_size(32u);
            set_require_full_subgroups(true);
            return x + warp_lane_id();
        };
        // Mark _requires_cpu_custom_op without embedding an unserializable CpuCustomOpExpr in body.
        Callable<uint(uint)> with_cpu = [](UInt x) noexcept {
            auto *fb = luisa::compute::detail::FunctionBuilder::current();
            auto *arg_expr = x.expression();
            static_cast<void>(fb->call(
                Type::of<uint>(),
                [](void *, void *) noexcept {},
                [](void *) noexcept {},
                nullptr, arg_expr));
            return x + 1u;
        };

        auto orig_cfg = configured.function().subgroup_config();
        expect(orig_cfg.mode == SubgroupSizeMode::Hint);
        expect(orig_cfg.min_lanes == 32u);
        expect(orig_cfg.max_lanes == 32u);
        expect(orig_cfg.preferred_lanes == 32u);
        expect(orig_cfg.require_full_subgroups);
        expect(with_cpu.function().requires_cpu_custom_op());

        // Graph codec
        std::array roots_in{
            configured.function_builder(),
            with_cpu.function_builder(),
        };
        auto graph_bytes = CallableLibrary::serialize_function_graph(roots_in);
        expect(!graph_bytes.empty()) << fatal;
        luisa::vector<luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>> roots_out;
        expect(CallableLibrary::deserialize_function_graph(graph_bytes, roots_out, nullptr, {})) << fatal;
        expect(roots_out.size() == 2_u) << fatal;
        expect(roots_out[0]->subgroup_config() == orig_cfg);
        expect(roots_out[0]->allowed_warp_size() == configured.function().allowed_warp_size());
        expect(roots_out[1]->requires_cpu_custom_op());

        // Legacy codec
        CallableLibrary lib;
        lib.add_callable("configured", configured.function_builder());
        lib.add_callable("with_cpu", with_cpu.function_builder());
        auto lib_bytes = lib.serialize();
        expect(!lib_bytes.empty()) << fatal;
        CallableLibrary loaded;
        loaded.load(lib_bytes);
        auto loaded_cfg = loaded.get_function("configured");
        auto loaded_cpu = loaded.get_function("with_cpu");
        expect(loaded_cfg.subgroup_config() == orig_cfg);
        expect(loaded_cfg.allowed_warp_size() == configured.function().allowed_warp_size());
        expect(loaded_cpu.requires_cpu_custom_op());
    };

    "callable_library_graph_accepts_v3_call_op_set_width"_test = [] {
        // Construct a minimal valid v3 graph buffer (version=3, no 5-byte subgroup_config,
        // and 56-byte CallOpSets for the 448 pre-subgroup CallOps).
        luisa::vector<std::byte> bytes;
        auto push_bytes = [&](const void *p, size_t n) noexcept {
            auto old = bytes.size();
            bytes.resize(old + n);
            std::memcpy(bytes.data() + old, p, n);
        };
        auto push_u8 = [&](uint8_t v) noexcept { push_bytes(&v, sizeof(v)); };
        auto push_u32 = [&](uint32_t v) noexcept { push_bytes(&v, sizeof(v)); };
        auto push_u64 = [&](uint64_t v) noexcept { push_bytes(&v, sizeof(v)); };
        // Magic + version 3 + sizeof(size_t) + type_count(0) + const_count(0) + func_count(1) + root_count(1) + root_ids([0])
        const std::array<uint8_t, 8u> magic{'L', 'C', 'A', 'S', 'T', 'G', 0u, 1u};
        push_bytes(magic.data(), magic.size());
        push_u32(3u);
        push_u32(static_cast<uint32_t>(sizeof(size_t)));
        push_u32(0u); // types
        push_u32(0u); // constants
        push_u32(1u); // functions
        push_u32(1u); // roots
        push_u32(0u); // root_ids[0]
        // Function 0: hash, xir_cache_hash, tag(CALLABLE), name(""), has_ret(0), ret_tid(0),
        // curve_bits(0), block_size(0,0,0), allowed_warp_size(255), flags(0)
        push_u64(0x123456789abcdef0ull);
        push_u64(0ull);
        push_u32(static_cast<uint32_t>(Function::Tag::CALLABLE));
        push_u32(0u); // name length
        push_u8(0u);  // has_return_type
        push_u32(0u); // return_type_id
        push_u64(0u); // curve_bits
        const uint3 zero_block_size = make_uint3(0u);
        push_bytes(&zero_block_size, sizeof(zero_block_size)); // block_size (uint3 = 16 bytes)
        push_u8(255u); // allowed_warp_size
        push_u8(0u);   // flags
        push_u32(0u);  // attr_count
        push_u32(0u);  // builtin_vars
        push_u32(0u);  // args
        push_u32(0u);  // locals
        push_u32(0u);  // shared
        push_u32(0u);  // constants
        push_u32(0u);  // variable_usages
        push_u32(0u);  // variable_names
        // Two v3 56-byte CallOpSets (448 bits each)
        std::array<uint8_t, 56u> empty_ops{};
        push_bytes(empty_ops.data(), empty_ops.size());
        push_bytes(empty_ops.data(), empty_ops.size());
        push_u8(0u); // direct_coro_features
        push_u8(0u); // propagated_coro_features
        push_u32(0u); // callee_count
        push_u32(0u); // expr_count
        // Empty body scope: hash(0), tag(SCOPE), stmt_count(0)
        push_u64(0ull);
        push_u32(static_cast<uint32_t>(Statement::Tag::SCOPE));
        push_u32(0u);

        luisa::vector<luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>> roots_out;
        expect(CallableLibrary::deserialize_function_graph(bytes, roots_out, nullptr, {})) << fatal;
        expect(roots_out.size() == 1_u);
        expect(roots_out[0]->hash() == 0x123456789abcdef0ull);
    };
}
