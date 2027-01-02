#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <luisa/luisa-compute.h>
#include <luisa/ast/callable_library.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/rtx/ray_query.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2ast.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/translators/xir_interchange.h>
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
    "coro_replayed_predicates_control_guarded_successors"_test = [] {
        ScopedTempDir dir{"coro_successor"};
        auto path = dir.narrow();
        ScopedEnvVar enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache{"LUISA_CORO_COMPILE_CACHE_DIR", path.c_str()};
        auto make = [](uint mode) {
            return Coroutine<void(Buffer<uint>)>{[=](BufferUInt out) {
                const UInt id = dispatch_x();
                UInt value = out.read(id);
                Bool pending = false;
                $suspend("producer");
                Bool bypass = false;
                if (mode == 1u) {
                    bypass = (value & 1u) != 0u;
                } else if (mode == 2u) {
                    bypass = pending;
                } else if (mode == 3u) {
                    UInt4 data = make_uint4(value, value + 1u, 71u, value * 2u);
                    bypass = data.z != 71u;
                } else if (mode == 4u) {
                    $if(value >= 32u) { bypass = true; };
                }
                Bool test = bypass;
                $if(!test) {
                    $suspend("traverse");
                    value += 3u;
                };
                $suspend("consume");
                out.write(id, value + 1u);
            }};
        };
        for (auto mode : {0u, 1u, 2u, 3u, 4u}) {
            for (auto round = 0u; round != 2u; ++round) {
                auto program = make(mode);
                const auto &graph = program.graph();
                auto *producer = graph.node_by_name("producer", 0u);
                auto *traverse = graph.node_by_name("traverse", 0u);
                auto *consume = graph.node_by_name("consume", 0u);
                expect(producer && traverse && consume) << fatal;
                bool guarded = mode == 1u || mode == 4u;
                expect(producer->targets.size() == (guarded ? 2u : 1u)) << mode << round;
                expect(std::find(producer->targets.begin(), producer->targets.end(),
                                 traverse->index) != producer->targets.end());
            }
        }
    };

    "conditional_task_wiring_survives_replay"_test = [] {
        ScopedTempDir dir{"coro_predicate_group"};
        auto path = dir.narrow();
        ScopedEnvVar enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache{"LUISA_CORO_COMPILE_CACHE_DIR", path.c_str()};
        ScopedEnvVar split{"LUISA_CORO_DISABLE_TASK_FUSION", "1"};
        auto make = [](bool dynamic_guard) {
            return Coroutine<void(Buffer<uint>)>{[=](BufferUInt out) {
                UInt id = dispatch_x();
                UInt v = out.read(id);
                $suspend("guard");
                UInt4 fields = make_uint4(v, v + 1u, 71u, v * 2u);
                Bool go = fields.z != 71u;
                if (dynamic_guard) { go = fields.x != 71u; }
                $if(go) {
                    UInt a = 0u;
                    UInt b = 0u;
                    $await {
                        $async("a") {
                            $suspend("ga");
                            a = v + 5u;
                        };
                        $async("b") {
                            $suspend("gb");
                            b = v - 1u;
                        };
                    };
                    v = a + b;
                };
                $suspend("finish");
                out.write(id, v + 2u);
            }};
        };
        for (bool dynamic_guard : {true, false}) {
            for (uint round = 0; round < 2u; ++round) {
                auto task = make(dynamic_guard);
                auto &graph = task.graph();
                expect(graph.node_by_name("finish", 0u) != nullptr);
                expect(graph.spawn_edge_count() == (dynamic_guard ? 1u : 0u));
            }
        }
    };

    "suspend_status_distinguishes_domains_callables_and_eliminated_cuts"_test = [] {
        using Status = coro::CoroGraph::SuspendStatus;
        ScopedTempDir dir{"coro_suspend_status"};
        auto path = dir.narrow();
        ScopedEnvVar enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache{"LUISA_CORO_COMPILE_CACHE_DIR", path.c_str()};
        ScopedEnvVar split{"LUISA_CORO_DISABLE_TASK_FUSION", "1"};
        auto make = [] {
            Callable<uint(uint)> through = [](UInt x) {
                Bool skip = false;
                $while (skip) {
                    $suspend("from_call_dead");
                    skip = false;
                };
                $suspend("from_call");
                return x + 1u;
            };
            return Coroutine<void(Buffer<uint>)>{[&](BufferUInt out) {
                UInt id = dispatch_x();
                UInt x = through(id);
                Bool skip = false;
                $while (skip) {
                    $suspend("shared_name");
                    $suspend("twice");
                    skip = false;
                };
                $suspend("twice");
                UInt left = 0u;
                UInt right = 0u;
                $await {
                    $async_inline("local") {
                        $suspend("local_cut");
                        left = x * 3u;
                    };
                    $async("remote") {
                        Bool absent = false;
                        $while (absent) {
                            $suspend("child_dead");
                            absent = false;
                        };
                        $suspend("shared_name");
                        $suspend("child_only");
                        right = x * 5u;
                    };
                };
                out.write(id, left + right);
            }};
        };
        for (auto round = 0u; round < 2u; ++round) {
            auto program = make();
            auto &graph = program.graph();
            auto *child = graph.node_by_name("child_only");
            expect(child != nullptr && child->domain_id != 0u) << fatal;
            auto check = [&](luisa::string_view name, size_t domain, Status expected) {
                expect(static_cast<bool>(graph.suspend_status(name, domain) == expected))
                    << name << " in domain " << domain << " round " << round;
            };
            check("from_call", 0u, Status::live);
            check("from_call_dead", 0u, Status::eliminated);
            check("local_cut", 0u, Status::live);
            check("twice", 0u, Status::live);
            check("shared_name", 0u, Status::eliminated);
            check("shared_name", child->domain_id, Status::live);
            check("child_only", 0u, Status::unknown);
            check("child_dead", 0u, Status::unknown);
            check("child_dead", child->domain_id, Status::eliminated);
            check("from_call_dead", child->domain_id, Status::unknown);
            check("typo", 0u, Status::unknown);
            check("", 0u, Status::unknown);
            check("shared_name", graph.frame_domain_count() + 1u, Status::unknown);
        }
    };

    "await_admission_respects_predicates_across_a_suspend"_test = [] {
        ScopedTempDir dir{"coro_predicate_await"};
        auto path = dir.narrow();
        ScopedEnvVar enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache{"LUISA_CORO_COMPILE_CACHE_DIR", path.c_str()};
        ScopedEnvVar split{"LUISA_CORO_DISABLE_TASK_FUSION", "1"};
        auto make = [](bool dynamic, bool pair) {
            return Coroutine<void(Buffer<uint>)>{[=](BufferUInt out) {
                UInt id = dispatch_x();
                UInt value = out.read(id);
                Bool guard = (value & 1u) != 0u;
                Bool independent = (value & 2u) != 0u;
                UInt left = 0u;
                UInt right = 0u;
                $if (guard) {
                    $suspend("entered");
                    // Both branch operands are dynamic before suspension.
                    // Only the incoming predicate proves this site dead.
                    Bool skip = guard;
                    if (dynamic) { skip = independent; }
                    $if (!skip) {
                        $await {
                            $async("left") {
                                $suspend("left_cut");
                                left = value + 2u;
                            };
                            if (pair) {
                                $async("right") {
                                    $suspend("right_cut");
                                    right = value + 3u;
                                };
                            }
                        };
                    };
                };
                $suspend("done");
                out.write(id, left + right + 1u);
            }};
        };
        for (bool dynamic : {false, true}) {
            for (bool pair : {false, true}) {
                for (auto round = 0u; round < 2u; ++round) {
                    auto instance = make(dynamic, pair);
                    auto &graph = instance.graph();
                    expect(graph.node_by_name("entered", 0u) != nullptr);
                    expect(graph.node_by_name("done", 0u) != nullptr);
                    expect(graph.spawn_edge_count() == (dynamic ? 1u : 0u));
                }
            }
        }
    };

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

    "coro_cache_bounded_large_entry_round_trip"_test = [] {
        // Cross the cumulative record limit with a compact module. Ordinary
        // interchange keeps its existing budget for unrelated input files.
        xir::Module module;
        auto type = Type::of<uint>();
        auto unrelated = module.create_callable(type);
        auto value = module.create_constant_one(type);
        xir::XIRBuilder builder;
        builder.set_insertion_point(unrelated->create_body_block());
        builder.return_(value);
        auto callee = module.create_callable(type);
        auto first = callee->create_value_argument(type);
        constexpr size_t arity = 512u;
        for (size_t i = 1u; i < arity; ++i) { callee->create_value_argument(type); }
        builder.set_insertion_point(callee->create_body_block());
        builder.return_(first);
        auto entry = module.create_callable(type);
        builder.set_insertion_point(entry->create_body_block());
        luisa::vector<xir::Value *> args(arity, value);
        for (size_t i = 0; i < 2048u; ++i) {
            args[0] = builder.call(type, callee, args);
        }
        builder.return_(args.front());

        size_t ordinal{};
        auto encoded = xir::shader_cache::encode(entry, ordinal);
        expect(encoded.succeeded() && ordinal < 2u) << fatal;
        auto parsed = xir::shader_cache::decode(encoded.bitcode);
        expect(parsed.succeeded()) << fatal;
        expect(parsed.module->function_list().count_size() == 2u);
        size_t position{};
        for (auto *f : parsed.module->function_list()) {
            if (position++ != ordinal) { continue; }
            size_t decoded_ordinal{};
            auto checked = xir::shader_cache::encode(f->definition(), decoded_ordinal);
            expect(checked.succeeded() && decoded_ordinal == ordinal) << fatal;
            expect(std::equal(encoded.bitcode.begin(), encoded.bitcode.end(),
                              checked.bitcode.begin(), checked.bitcode.end()));
        }
        auto *diagnostic = std::getenv("LUISA_XIR_DIAGNOSTIC_LARGE_INTERCHANGE");
        if (luisa::string_view{diagnostic ? diagnostic : ""} != "1") {
            expect(!xir::xir_to_bitcode(&module).succeeded());
            expect(!xir::xir_from_bitcode(encoded.bitcode).succeeded());
        }
        encoded.bitcode.pop_back();
        expect(!xir::shader_cache::decode(encoded.bitcode).succeeded());
        expect(!xir::shader_cache::encode(nullptr, ordinal).succeeded());
    };

    "coro_cache_saves_the_retained_continuation_module"_test = [] {
        ScopedTempDir dir{"coro_mixed_cache"};
        auto path = dir.narrow();
        ScopedEnvVar enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar cache{"LUISA_CORO_COMPILE_CACHE_DIR", path.c_str()};
        ScopedEnvVar limit{"LUISA_CORO_COMPILE_CACHE_XIR_MAX_INSTS", nullptr};
        auto make = [] {
            return Coroutine<void(Accel, Buffer<uint>)>{[](AccelVar accel, BufferUInt out) {
                auto id = dispatch_id().x;
                UInt v = out.read(id) + 5u;
                $suspend("query");
                auto ray = make_ray(make_float3(0.f, 0.f, 1.f), make_float3(0.f, 0.f, -1.f));
                auto hit = accel.traverse(ray, {})
                               .on_surface_candidate([](SurfaceCandidate &candidate) { candidate.commit(); })
                               .trace();
                v += ite(hit->miss(), 7u, 9u);
                $suspend("store");
                out.write(id, v * 3u);
            }};
        };
        auto cold = make();
        auto warm = make();
        expect(cold.subroutine_count() == 3u && warm.subroutine_count() == 3u) << fatal;
        size_t retained = 0u;
        for (size_t i = 0; i < cold.subroutine_count(); ++i) {
            expect(cold[i].function().custom_callables().size() == 1u &&
                   warm[i].function().custom_callables().size() == 1u) << fatal;
            auto first = *cold[i].function().custom_callables().begin();
            auto second = *warm[i].function().custom_callables().begin();
            expect(first->hash() == second->hash());
            expect(first->xir_cache_hash() == second->xir_cache_hash());
            if (first->xir_cache_hash() == 0u) {
                // This continuation includes a ray query. Nested callbacks must
                // take the same path before and after graph serialization.
                xir::AST2XIRTranslationStatistics cold_stats, warm_stats;
                auto x = xir::ast_to_xir_translate(first->function(), {.statistics = &cold_stats});
                auto y = xir::ast_to_xir_translate(second->function(), {.statistics = &warm_stats});
                expect(cold_stats.cached_function_imports == 0u);
                expect(warm_stats.cached_function_imports == 0u);
                expect(cold_stats.ast_function_translations == warm_stats.ast_function_translations);
                expect(xir::xir_to_text_translate(x.get(), false) == xir::xir_to_text_translate(y.get(), false));
                continue;
            }
            ++retained;
            auto a = first->resolve_xir_cache();
            auto b = second->resolve_xir_cache();
            expect(a != nullptr && b != nullptr) << fatal;
            // A large cache can shard its roots. Check the full reachable
            // program for each entry, independently of module ownership.
            size_t ordinal_a{}, ordinal_b{};
            auto x = xir::shader_cache::encode(a.get(), ordinal_a);
            auto y = xir::shader_cache::encode(b.get(), ordinal_b);
            expect(x.succeeded() && y.succeeded()) << fatal;
            expect(ordinal_a == ordinal_b && std::equal(x.bitcode.begin(), x.bitcode.end(),
                                                        y.bitcode.begin(), y.bitcode.end()));
        }
        expect(retained == 2u);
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

    "coro_compile_cache_retains_large_xir_by_default_and_matches_uncached"_test = [&] {
        auto make_large_coro = [] {
            return Coroutine<void(Buffer<uint>)>{[](BufferUInt output) {
                UInt tid = dispatch_x();
                UInt v = tid ^ 0x9e3779b9u;
                for (uint i = 0u; i < 1500u; ++i) {
                    v = (v ^ (i * 0x45d9f3bu + 17u)) + ((v << 3u) ^ (v >> 5u));
                }
                $suspend("large_split");
                for (uint i = 0u; i < 1500u; ++i) {
                    v = (v + (i * 0x27d4eb2du + 31u)) ^ ((v << 5u) ^ (v >> 3u));
                }
                output.write(tid, v);
            }};
        };
        auto continuation_of = [](const Coroutine<void(Buffer<uint>)> &coro, size_t idx) {
            auto f = coro[idx].function();
            expect(f.custom_callables().size() == 1_u) << fatal;
            return *f.custom_callables().begin();
        };
        auto count_scheduler_imports = [](const Coroutine<void(Buffer<uint>)> &coro) {
            Kernel1D sched = [&](BufferUInt output) {
                auto frame = coro.instantiate(dispatch_id(), dispatch_size());
                coro.entry()(frame, output);
                coro.subroutine("large_split")(frame, output);
            };
            xir::AST2XIRTranslationStatistics stats{};
            auto ir = xir::ast_to_xir_translate(sched.function()->function(), {.statistics = &stats});
            expect(xir::xir_verify_module(ir.get()).succeeded());
            return stats.cached_function_imports;
        };

        ScopedTempDir cache_dir{"coro_cache_large_xir_default"};
        auto cache_dir_str = cache_dir.narrow();
        ScopedEnvVar env_enable{"LUISA_CORO_COMPILE_CACHE", "1"};
        ScopedEnvVar env_dir{"LUISA_CORO_COMPILE_CACHE_DIR", cache_dir_str.c_str()};

        auto uncached = [&] {
            ScopedEnvVar disable{"LUISA_CORO_COMPILE_CACHE", "0"};
            return make_large_coro();
        }();
        auto cold = make_large_coro();
        auto warm = make_large_coro();
        expect(uncached.subroutine_count() == 2_u &&
               cold.subroutine_count() == 2_u &&
               warm.subroutine_count() == 2_u)
            << fatal;
        for (size_t i = 0u; i < 2_u; ++i) {
            auto u = continuation_of(uncached, i);
            auto c = continuation_of(cold, i);
            auto w = continuation_of(warm, i);
            expect(u->has_xir_cache() && u->xir_cache_hash() != 0_u64);
            expect(c->has_xir_cache() && c->xir_cache_hash() == u->xir_cache_hash() &&
                   c->resolve_xir_cache() != nullptr);
            expect(w->has_xir_cache() && w->xir_cache_hash() == u->xir_cache_hash() &&
                   w->resolve_xir_cache() != nullptr);
            expect(u->hash() == c->hash());
            expect(c->hash() == w->hash());
        }
        expect(count_scheduler_imports(cold) == 2_u);
        expect(count_scheduler_imports(warm) == 2_u);

        if (argc > 1) {
            Context context{argv[0]};
            auto device = context.create_device(argv[1]);
            auto stream = device.create_stream();
            constexpr uint count = 16u;
            coro::WavefrontCoroSchedulerConfig wf_cfg{};
            wf_cfg.thread_count = count;
            wf_cfg.shader_option.enable_cache = false;
            auto run_coro = [&](const Coroutine<void(Buffer<uint>)> &coro) {
                coro::WavefrontCoroScheduler<Buffer<uint>> sched{device, coro, wf_cfg};
                auto out = device.create_buffer<uint>(count);
                std::array<uint, count> host{};
                stream << sched(out).dispatch(count)
                       << out.copy_to(host.data()) << synchronize();
                return host;
            };
            auto h_u = run_coro(uncached);
            auto h_c = run_coro(cold);
            auto h_w = run_coro(warm);
            expect(h_u == h_c && h_c == h_w);
        }
    };

    "coro_compile_cache_ast_only_preserves_nested_loop_switch_nonlocal_exit"_test = [&] {
        auto make_nested_coro = [] {
            return Coroutine<void(Buffer<uint>)>{[](BufferUInt output) {
                UInt tid = dispatch_x();
                UInt outer = 0u;
                UInt acc = 0u;
                $while(outer < 3u) {
                    $suspend("outer_head");
                    UInt inner = 0u;
                    $while(inner < 4u) {
                        UInt sel = (tid + outer + inner) % 3u;
                        $switch(sel) {
                            $case(0) {
                                $suspend("case0_step");
                                acc += 1u;
                                $if(inner >= 2u) {
                                    acc += 100u;
                                    $break;
                                };
                            };
                            $case(1) {
                                acc += 20u;
                                $suspend("case1_exit");
                                inner = 99u;
                            };
                            $default {
                                $switch((tid ^ outer) & 1u) {
                                    $case(0) { acc += 30u; };
                                    $default { acc += 40u; };
                                };
                                $suspend("default_exit");
                                inner = 99u;
                            };
                        };
                        $if(inner >= 99u) {
                            $break;
                        };
                        inner += 1u;
                    };
                    // Post-inner-loop work inside outer loop: must execute for every outer iteration.
                    acc = (acc ^ 0x1357u) + 7u;
                    outer += 1u;
                };
                output.write(tid, acc);
            }};
        };

        auto expected_acc = [](uint tid) noexcept -> uint {
            uint acc = 0u;
            for (uint outer = 0u; outer < 3u; ++outer) {
                for (uint inner = 0u; inner < 4u; ++inner) {
                    const uint sel = (tid + outer + inner) % 3u;
                    if (sel == 0u) {
                        acc += 1u;
                        if (inner >= 2u) {
                            acc += 100u;
                            break;
                        }
                    } else if (sel == 1u) {
                        acc += 20u;
                        break;
                    } else {
                        acc += ((tid ^ outer) & 1u) == 0u ? 30u : 40u;
                        break;
                    }
                }
                acc = (acc ^ 0x1357u) + 7u;
            }
            return acc;
        };

        ScopedTempDir xir_cache_dir{"coro_nested_switch_xir"};
        auto xir_dir_str = xir_cache_dir.narrow();
        ScopedTempDir ast_cache_dir{"coro_nested_switch_ast_only"};
        auto ast_dir_str = ast_cache_dir.narrow();

        auto coro_xir_warm = [&] {
            ScopedEnvVar env_enable{"LUISA_CORO_COMPILE_CACHE", "1"};
            ScopedEnvVar env_dir{"LUISA_CORO_COMPILE_CACHE_DIR", xir_dir_str.c_str()};
            auto cold_xir = make_nested_coro();
            auto warm_xir = make_nested_coro();
            expect(cold_xir.subroutine_count() == warm_xir.subroutine_count());
            return warm_xir;
        }();

        auto [coro_ast_cold, coro_ast_warm] = [&] {
            ScopedEnvVar env_enable{"LUISA_CORO_COMPILE_CACHE", "1"};
            ScopedEnvVar env_dir{"LUISA_CORO_COMPILE_CACHE_DIR", ast_dir_str.c_str()};
            ScopedEnvVar env_max{"LUISA_CORO_COMPILE_CACHE_XIR_MAX_INSTS", "0"};
            auto cold_ast = make_nested_coro();
            auto warm_ast = make_nested_coro();
            expect(cold_ast.subroutine_count() == coro_xir_warm.subroutine_count());
            expect(warm_ast.subroutine_count() == coro_xir_warm.subroutine_count());
            for (size_t i = 0u; i < cold_ast.subroutine_count(); ++i) {
                expect(cold_ast[i].function().hash() == warm_ast[i].function().hash());
            }
            return std::pair{std::move(cold_ast), std::move(warm_ast)};
        }();

        if (argc > 1) {
            Context context{argv[0]};
            auto device = context.create_device(argv[1]);
            auto stream = device.create_stream();
            constexpr uint count = 32u;
            coro::WavefrontCoroSchedulerConfig wf_cfg{};
            wf_cfg.thread_count = count;
            wf_cfg.shader_option.enable_cache = false;

            auto run_coro = [&](const Coroutine<void(Buffer<uint>)> &coro) {
                coro::WavefrontCoroScheduler<Buffer<uint>> sched{device, coro, wf_cfg};
                auto out = device.create_buffer<uint>(count);
                std::array<uint, count> host{};
                stream << sched(out).dispatch(count)
                       << out.copy_to(host.data()) << synchronize();
                return host;
            };

            auto host_xir = run_coro(coro_xir_warm);
            auto host_ast_cold = run_coro(coro_ast_cold);
            auto host_ast_warm = run_coro(coro_ast_warm);
            for (uint tid = 0u; tid < count; ++tid) {
                const uint exp = expected_acc(tid);
                expect(host_xir[tid] == exp);
                expect(host_ast_cold[tid] == exp);
                expect(host_ast_warm[tid] == exp);
            }
        }
    };
}
