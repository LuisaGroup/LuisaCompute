#include "ut/ut.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <luisa/luisa-compute.h>
#include <luisa/ast/callable_library.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2ast.h>
#include <luisa/xir/verifier.h>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] const xir::KernelFunction *find_kernel(const xir::Module &module) noexcept {
    for (auto *function : module.function_list()) {
        if (function->isa<xir::KernelFunction>()) {
            return static_cast<const xir::KernelFunction *>(function);
        }
    }
    return nullptr;
}

class ScopedEnvVar {
    std::string _name;
    bool _had_prev{false};
    std::string _prev;

public:
    ScopedEnvVar(const char *name, const char *value)
        : _name{name} {
        if (const char *old = std::getenv(name); old != nullptr) {
            _had_prev = true;
            _prev = old;
        }
#ifdef _WIN32
        _putenv_s(name, value == nullptr ? "" : value);
#else
        if (value == nullptr) {
            ::unsetenv(name);
        } else {
            ::setenv(name, value, 1);
        }
#endif
    }

    ~ScopedEnvVar() {
#ifdef _WIN32
        _putenv_s(_name.c_str(), _had_prev ? _prev.c_str() : "");
#else
        if (_had_prev) {
            ::setenv(_name.c_str(), _prev.c_str(), 1);
        } else {
            ::unsetenv(_name.c_str());
        }
#endif
    }
};

class ScopedTempDir {
    luisa::filesystem::path _path;

public:
    explicit ScopedTempDir(luisa::string_view suffix) {
        std::error_code ec;
        auto base = luisa::filesystem::temp_directory_path(ec);
        auto ticks = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        _path = base / luisa::platform::path_from_narrow(
                           luisa::format("luisa_{}_{}", suffix, ticks));
        luisa::filesystem::create_directories(_path, ec);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        luisa::filesystem::remove_all(_path, ec);
    }

    [[nodiscard]] luisa::string narrow() const {
        return luisa::platform::path_to_narrow(_path);
    }
};

}// namespace

int main(int argc, char *argv[]) {
    "coro_suspend_free_branch_merges_survive_distillation"_test = [&] {
        Coroutine<void(Buffer<uint>)> coroutine{[](BufferUInt out) {
            UInt tid = dispatch_x();
            UInt result = 0u;
            $if ((tid & 1u) == 0u) {
                result = (tid + 7u) * (tid + 3u);
            } $else {
                result = (tid + 9u) ^ tid;
            };
            out.write(tid, result);
        }};
        expect(coroutine.subroutine_count() == 1_u) << fatal;
        Kernel1D scheduler = [&](BufferUInt out) {
            auto frame = coroutine.instantiate(dispatch_id(), dispatch_size());
            coroutine.entry()(frame, out);
        };
        auto ir = xir::ast_to_xir_translate(scheduler.function()->function(), {});
        expect(xir::xir_verify_module(ir.get()).succeeded());
        if (argc > 1) {
            Context context{argv[0]};
            auto device = context.create_device(argv[1]);
            auto stream = device.create_stream();
            constexpr uint count = 32u;
            auto output = device.create_buffer<uint>(count);
            std::array<uint, count> values{};
            auto shader = device.compile(scheduler, {.enable_cache = false});
            stream << shader(output).dispatch(count)
                   << output.copy_to(values.data()) << synchronize();
            for (uint i = 0u; i < count; i++) {
                auto expected = (i & 1u) == 0u ? (i + 7u) * (i + 3u) : ((i + 9u) ^ i);
                expect(values[i] == expected);
            }
        }
    };

    "coro_pipeline_imports_continuations_into_fresh_scheduler_xir"_test = [&] {
        // Construction runs the actual coroutine compiler, including splitting,
        // materializing and caching its transformed continuations.
        Coroutine<void(Buffer<uint>)> coroutine{[](BufferUInt output) {
            UInt value = dispatch_x() ^ 0x3d6fu;
            $suspend("cache_first");
            value += 19u;
            output.write(dispatch_x(), value);
            $suspend("cache_second");
            output.write(dispatch_x(), value * 3u);
        }};
        expect(coroutine.subroutine_count() == 3_u);

        Callable ordinary = [](UInt x) { return x ^ 0x5123u; };
        // Assemble the same entry/resume call patterns used by the scheduler,
        // without creating a Device or compiling a backend shader.
        Kernel1D scheduler = [&](BufferUInt output) {
            auto frame = coroutine.instantiate(dispatch_id(), dispatch_size());
            coroutine.entry()(frame, output);
            coroutine.subroutine("cache_first")(frame, output);
            coroutine.subroutine("cache_second")(frame, output);
            output.write(dispatch_size().x + dispatch_x(), ordinary(dispatch_x()));
        };

        xir::AST2XIRTranslationStatistics cached_stats;
        auto cached = xir::ast_to_xir_translate(scheduler.function()->function(), {.statistics = &cached_stats});
        expect(cached_stats.ast_function_translations == 5_u)
            << "the scheduler root, ordinary callable, and three wrappers should lower from AST";
        expect(cached_stats.cached_function_imports == 3_u);
        expect(xir::xir_verify_module(cached.get()).succeeded());

        xir::AST2XIRTranslationStatistics uncached_stats;
        auto uncached = xir::ast_to_xir_translate(
            scheduler.function()->function(), {.use_transformed_function_cache = false, .statistics = &uncached_stats});
        expect(uncached_stats.cached_function_imports == 0_u);
        expect(uncached_stats.ast_function_translations == cached_stats.ast_function_translations + cached_stats.cached_function_imports);
        expect(xir::xir_verify_module(uncached.get()).succeeded());

        auto *cached_kernel = find_kernel(*cached);
        expect(cached_kernel != nullptr);
        for (auto *definition : cached->function_list()) {
            if (definition == cached_kernel) { continue; }
            definition->set_name("mutation_only_in_first_module");
        }
        expect(xir::xir_verify_module(cached.get()).succeeded());

        xir::AST2XIRTranslationStatistics second_stats;
        auto second = xir::ast_to_xir_translate(scheduler.function()->function(), {.statistics = &second_stats});
        expect(second_stats.ast_function_translations == cached_stats.ast_function_translations);
        expect(second_stats.cached_function_imports == 3_u);
        expect(xir::xir_verify_module(second.get()).succeeded());

        auto *second_kernel = find_kernel(*second);
        expect(second_kernel != nullptr);
        expect(cached_kernel != second_kernel);
        for (auto *definition : second->function_list()) {
            expect(definition->name() != "mutation_only_in_first_module");
        }

        // Optional device oracle: duplicate reconstructs an uncached AST DAG,
        // so the two shaders exercise cache import versus ordinary lowering.
        // Disable shader disk caching to ensure both compiler paths execute.
        if (argc > 1) {
            Kernel1D<Buffer<uint>> oracle{scheduler.function()->duplicate()};
            xir::AST2XIRTranslationStatistics duplicate_stats;
            auto duplicate_ir = xir::ast_to_xir_translate(
                oracle.function()->function(), {.statistics = &duplicate_stats});
            expect(duplicate_stats.cached_function_imports == 0_u);
            expect(duplicate_stats.ast_function_translations == 8_u);
            Context context{argv[0]};
            auto device = context.create_device(argv[1]);
            auto stream = device.create_stream();
            constexpr uint count = 32u;
            auto output = device.create_buffer<uint>(2u * count);
            std::array<uint, 2u * count> cached_values{}, oracle_values{};
            auto shader = device.compile(scheduler, {.enable_cache = false});
            auto oracle_shader = device.compile(oracle, {.enable_cache = false});
            stream << shader(output).dispatch(count)
                   << output.copy_to(cached_values.data()) << synchronize();
            stream << oracle_shader(output).dispatch(count)
                   << output.copy_to(oracle_values.data()) << synchronize();
            for (uint i = 0u; i < count; i++) {
                expect(cached_values[i] == ((i ^ 0x3d6fu) + 19u) * 3u);
                expect(cached_values[count + i] == (i ^ 0x5123u));
            }
            expect(cached_values == oracle_values);
        }

        if (std::getenv("LUISA_XIR_CACHE_BENCHMARK") != nullptr) {
            constexpr size_t iterations = 30u;
            for (bool use_cache : {true, false}) {
                xir::AST2XIRTranslationStatistics totals;
                const auto begin = std::chrono::steady_clock::now();
                for (size_t i = 0u; i < iterations; ++i) {
                    xir::AST2XIRTranslationStatistics stats;
                    auto module = xir::ast_to_xir_translate(
                        scheduler.function()->function(),
                        {.use_transformed_function_cache = use_cache, .statistics = &stats});
                    totals.ast_function_translations += stats.ast_function_translations;
                    totals.cached_function_imports += stats.cached_function_imports;
                    totals.function_reuses += stats.function_reuses;
                }
                const auto elapsed = std::chrono::duration<double, std::milli>{
                    std::chrono::steady_clock::now() - begin}.count();
                std::printf("AST2XIR cache=%s independent_modules=%zu total_ms=%.3f "
                            "ast_translations=%zu cache_imports=%zu function_reuses=%zu\n",
                            use_cache ? "on" : "off", iterations, elapsed,
                            totals.ast_function_translations, totals.cached_function_imports,
                            totals.function_reuses);
            }
        }
    };

    "deserialize_function_graph_without_xir_provider_clears_xir_hash_and_rehashes"_test = [] {
        xir::Module module;
        xir::XIRBuilder builder;
        auto *root = module.create_callable(Type::of<uint>());
        root->set_name("cached_root");
        root->add_comment("xir_retained_metadata");
        auto *x = root->create_value_argument(Type::of<uint>());
        builder.set_insertion_point(root->create_body_block());
        auto *sum = builder.call(Type::of<uint>(), xir::ArithmeticOp::BINARY_ADD,
                                 {x, module.create_constant_one(Type::of<uint>())});
        builder.return_(sum);

        auto retained = xir::xir_to_ast_translate(*root, {.cache_transformed_functions = true});
        auto plain = xir::xir_to_ast_translate(*root, {.cache_transformed_functions = false});
        expect(retained != nullptr && plain != nullptr) << fatal;
        expect(retained->has_xir_cache());
        expect(retained->xir_cache_hash() != 0_u64);
        expect(!plain->has_xir_cache());
        expect(plain->xir_cache_hash() == 0_u64);
        expect(retained->hash() != plain->hash());

        Callable<uint(uint)> call_retained_ast{retained};
        Callable<uint(uint)> call_plain_ast{plain};
        Callable outer_retained = [&](UInt v) { return call_retained_ast(v) + 7u; };
        Callable outer_plain = [&](UInt v) { return call_plain_ast(v) + 7u; };
        const auto &outer_retained_fb = outer_retained.function_builder();
        const auto &outer_plain_fb = outer_plain.function_builder();
        expect(outer_retained_fb->hash() != outer_plain_fb->hash());

        std::array roots_in{retained, outer_retained_fb};
        auto bytes = CallableLibrary::serialize_function_graph(roots_in);
        expect(!bytes.empty()) << fatal;

        luisa::vector<luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>> roots_out;
        expect(CallableLibrary::deserialize_function_graph(bytes, roots_out, nullptr, {})) << fatal;
        expect(roots_out.size() == 2_u) << fatal;

        const auto &deser_root = roots_out[0];
        const auto &deser_outer = roots_out[1];
        expect(!deser_root->has_xir_cache());
        expect(deser_root->xir_cache_hash() == 0_u64);
        expect(deser_root->resolve_xir_cache() == nullptr);
        expect(deser_root->hash() == plain->hash());
        expect(deser_outer->hash() == outer_plain_fb->hash());
    };

    "coro_compile_cache_cold_vs_warm_consistency_with_and_without_xir_tail"_test = [] {
        auto make_coro = [] {
            return Coroutine<void(Buffer<uint>)>{[](BufferUInt output) {
                UInt v = dispatch_x() ^ 0x1357u;
                $suspend("split_a");
                // Ensure the continuation needs phi lowering. Process-wide
                // spill IDs must not affect the retained XIR fingerprint.
                $for(i, 2u) {
                    $if((v & 1u) != 0u) {
                        v += i + 11u;
                    } $else {
                        v ^= i + 3u;
                    };
                };
                output.write(dispatch_x(), v);
                $suspend("split_b");
                output.write(dispatch_x(), v * 5u);
            }};
        };
        auto continuation_of = [](const Coroutine<void(Buffer<uint>)> &coro, size_t idx) {
            auto f = coro[idx].function();
            expect(f.custom_callables().size() == 1_u) << fatal;
            return *f.custom_callables().begin();
        };
        auto run_scheduler_xir_stats = [](const Coroutine<void(Buffer<uint>)> &coro) {
            Kernel1D sched = [&](BufferUInt output) {
                auto frame = coro.instantiate(dispatch_id(), dispatch_size());
                coro.entry()(frame, output);
                coro.subroutine("split_a")(frame, output);
                coro.subroutine("split_b")(frame, output);
            };
            xir::AST2XIRTranslationStatistics stats{};
            auto ir = xir::ast_to_xir_translate(sched.function()->function(), {.statistics = &stats});
            expect(xir::xir_verify_module(ir.get()).succeeded());
            return stats;
        };

        // Sub-case A: XIR bitcode persistence disabled (mirrors large coroutines exceeding max insts).
        std::array<uint64_t, 3u> ast_only_hashes{};
        {
            ScopedTempDir cache_dir{"coro_cache_ast_only"};
            auto cache_dir_str = cache_dir.narrow();
            ScopedEnvVar env_enable{"LUISA_CORO_COMPILE_CACHE", "1"};
            ScopedEnvVar env_dir{"LUISA_CORO_COMPILE_CACHE_DIR", cache_dir_str.c_str()};
            ScopedEnvVar env_max{"LUISA_CORO_COMPILE_CACHE_XIR_MAX_INSTS", "0"};

            auto cold = make_coro();
            auto warm = make_coro();
            expect(cold.subroutine_count() == 3_u && warm.subroutine_count() == 3_u) << fatal;
            for (size_t i = 0u; i < 3u; ++i) {
                auto c = continuation_of(cold, i);
                auto w = continuation_of(warm, i);
                expect(!c->has_xir_cache() && c->xir_cache_hash() == 0_u64 && c->resolve_xir_cache() == nullptr);
                expect(!w->has_xir_cache() && w->xir_cache_hash() == 0_u64 && w->resolve_xir_cache() == nullptr);
                expect(c->hash() == w->hash());
                expect(cold[i].function().hash() == warm[i].function().hash());
                ast_only_hashes[i] = c->hash();
            }
            expect(run_scheduler_xir_stats(cold).cached_function_imports == 0_u);
            expect(run_scheduler_xir_stats(warm).cached_function_imports == 0_u);
        }

        // Sub-case B: XIR bitcode persisted and restored lazily on warm hit.
        {
            ScopedTempDir cache_dir{"coro_cache_with_xir"};
            auto cache_dir_str = cache_dir.narrow();
            ScopedEnvVar env_enable{"LUISA_CORO_COMPILE_CACHE", "1"};
            ScopedEnvVar env_dir{"LUISA_CORO_COMPILE_CACHE_DIR", cache_dir_str.c_str()};
            ScopedEnvVar env_max{"LUISA_CORO_COMPILE_CACHE_XIR_MAX_INSTS", "16384"};

            auto uncached = [&] {
                ScopedEnvVar disable{"LUISA_CORO_COMPILE_CACHE", "0"};
                return make_coro();
            }();
            auto cold = make_coro();
            auto warm = make_coro();
            expect(uncached.subroutine_count() == 3_u && cold.subroutine_count() == 3_u && warm.subroutine_count() == 3_u) << fatal;
            for (size_t i = 0u; i < 3u; ++i) {
                auto u = continuation_of(uncached, i);
                auto c = continuation_of(cold, i);
                auto w = continuation_of(warm, i);
                expect(u->xir_cache_hash() == c->xir_cache_hash());
                expect(u->hash() == c->hash());
                expect(uncached[i].function().hash() == cold[i].function().hash());
                expect(c->has_xir_cache() && c->xir_cache_hash() != 0_u64 && c->resolve_xir_cache() != nullptr);
                expect(w->has_xir_cache() && w->xir_cache_hash() == c->xir_cache_hash() && w->resolve_xir_cache() != nullptr);
                expect(c->hash() == w->hash());
                expect(cold[i].function().hash() == warm[i].function().hash());
                expect(c->hash() != ast_only_hashes[i]);
            }
            expect(run_scheduler_xir_stats(warm).cached_function_imports == 3_u);
        }
    };
}
