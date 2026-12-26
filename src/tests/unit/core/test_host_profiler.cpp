// Test for the host profiler interface (<luisa/core/host_profiler.h>).
// This test covers:
// - compile-time enabled/macro contract
// - disabled build: every stub is a no-op and store() returns false without writing
// - enabled build: zones/marks/plots/messages/thread names are recorded and store()
//   writes a valid Chrome Trace Event JSON report (including a second store call)

#include "ut/ut.hpp"
#include <luisa/core/host_profiler.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <yyjson.h>

using namespace boost::ut;
using namespace boost::ut::literals;

static_assert(luisa::host_profiler::enabled == (LUISA_ENABLE_TRACY != 0));

namespace {

constexpr const char *k_report_path = "luisa_host_profiler_unit_report.json";
constexpr const char *k_report_path_2 = "luisa_host_profiler_unit_report_2.json";

void unit_early_return_scope(bool early) {
    auto _hp = luisa::host_profiler::zone("luisa.unit.early_return");
    if (early) { return; }
    [[maybe_unused]] auto unused = 0;
}

[[nodiscard]] std::string read_file_text(const char *path) {
    auto *file = std::fopen(path, "rb");
    if (file == nullptr) { return {}; }
    std::fseek(file, 0, SEEK_END);
    auto size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    if (size <= 0) {
        std::fclose(file);
        return {};
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    auto count = std::fread(text.data(), 1u, text.size(), file);
    std::fclose(file);
    text.resize(count);
    return text;
}

[[nodiscard]] bool file_exists(const char *path) {
    auto *file = std::fopen(path, "rb");
    if (file == nullptr) { return false; }
    std::fclose(file);
    return true;
}

// Reuse one label across threads while new locations are added. A live
// Tracy client may read any of the queued locations after this returns.
void exercise_repeated_zones() {
    static const auto labels = [] {
        std::array<std::array<char, 32u>, 300u> names{};
        for (auto i = 0u; i < names.size(); ++i) {
            std::snprintf(names[i].data(), names[i].size(), "luisa.unit.label.%u", i);
        }
        return names;
    }();
    for (auto &&label : labels) {
        auto outer = luisa::host_profiler::zone("luisa.unit.repeated");
        auto inner = luisa::host_profiler::zone(label.data());
    }
}

[[nodiscard]] bool report_is_complete(const std::string &text) {
    auto *doc = yyjson_read(text.data(), text.size(), 0);
    if (doc == nullptr) { return false; }
    auto *root = yyjson_doc_get_root(doc);
    auto *schema = yyjson_is_obj(root) ? yyjson_obj_get(root, "schema") : nullptr;
    auto *events = yyjson_is_obj(root) ? yyjson_obj_get(root, "traceEvents") : nullptr;
    auto *threads = yyjson_is_obj(root) ? yyjson_obj_get(root, "threads") : nullptr;
    auto *summary = yyjson_is_obj(root) ? yyjson_obj_get(root, "summary") : nullptr;
    auto *zones = yyjson_obj_get(summary, "zones");
    auto *repeated = yyjson_obj_get(zones, "luisa.unit.repeated");
    auto ok = yyjson_is_obj(root) &&
              yyjson_is_str(schema) &&
              std::strcmp(yyjson_get_str(schema), "luisa-host-profiler-report") == 0 &&
              yyjson_is_arr(events) && yyjson_arr_size(events) > 0u &&
              yyjson_is_arr(threads) && yyjson_arr_size(threads) > 0u &&
              yyjson_is_obj(summary) &&
              yyjson_get_uint(yyjson_obj_get(repeated, "count")) == 600u;
    yyjson_doc_free(doc);
    return ok;
}

void exercise_stubs() {
    using namespace luisa::host_profiler;
    set_thread_name("luisa-unit-main");
    {
        auto _hp_outer = zone("luisa.unit.outer");
        {
            auto _hp_inner = zone("luisa.unit.inner");
        }
    }
    unit_early_return_scope(true);
    for (auto i = 0; i < 4; ++i) {
        auto _hp_loop = zone("luisa.unit.loop");
    }
    frame_mark("luisa.unit.frame");
    plot("luisa.unit.plot", 1.5);
    plot_int("luisa.unit.plot_int", 42);
    message("luisa unit message");
}

}// namespace

static auto test_host_profiler_registration = [] {
    "test_host_profiler"_test = [] {
        using namespace luisa::host_profiler;
        std::remove(k_report_path);
        std::remove(k_report_path_2);
        if constexpr (!enabled) {
            exercise_stubs();
            expect(static_cast<bool>(!store(k_report_path)));
            expect(static_cast<bool>(!file_exists(k_report_path)));
            expect(static_cast<bool>(!store(nullptr)));
        } else {
            exercise_stubs();
            {
                // Nested and sequential scopes, plus a quoted message that must be
                // escaped by the report writer.
                auto _hp_outer = zone("luisa.unit.nested_outer");
                {
                    auto _hp_inner = zone("luisa.unit.nested_inner");
                }
                auto _hp_second = zone("luisa.unit.nested_second");
            }
            message("luisa unit message \"quoted\"\nline2");
            std::thread worker([] {
                using namespace luisa::host_profiler;
                set_thread_name("luisa-unit-worker");
                auto _hp_worker = zone("luisa.unit.worker");
                exercise_repeated_zones();
            });
            exercise_repeated_zones();
            worker.join();

            expect(static_cast<bool>(store(k_report_path)));
            auto text = read_file_text(k_report_path);
            expect(!text.empty()) << "report file must be non-empty";
            expect(report_is_complete(text)) << "report must contain all repeated zones";
            expect(text.find("\"schema\": \"luisa-host-profiler-report\"") != std::string::npos)
                << "report schema marker missing";
            expect(text.find("\"schema_version\": 1") != std::string::npos);
            expect(text.find("\"traceEvents\"") != std::string::npos);
            expect(text.find("\"tracy_available\"") != std::string::npos);
            expect(text.find("\"dropped_events\"") != std::string::npos);
            expect(text.find("\"thread_name\"") != std::string::npos);
            expect(text.find("luisa-unit-worker") != std::string::npos);
            expect(text.find("\"luisa.unit.outer\"") != std::string::npos);
            expect(text.find("\"luisa.unit.inner\"") != std::string::npos);
            expect(text.find("\"luisa.unit.loop\"") != std::string::npos);
            expect(text.find("\"luisa.unit.early_return\"") != std::string::npos);
            expect(text.find("\"luisa.unit.worker\"") != std::string::npos);
            expect(text.find("\"luisa.unit.frame\"") != std::string::npos);
            expect(text.find("\"luisa.unit.plot\"") != std::string::npos);
            expect(text.find("\"luisa.unit.plot_int\"") != std::string::npos);
            expect(text.find("\"zone_events\"") != std::string::npos);
            expect(text.find("\"total_ns\"") != std::string::npos);
            expect(text.find("\"max_ns\"") != std::string::npos);
            expect(text.find("\"dur\"") != std::string::npos);
            expect(text.find("\"ts\"") != std::string::npos);
            expect(text.find("luisa unit message") != std::string::npos);

            // store() is one-shot for recording; calling it a second time must
            // still write a valid report from the same snapshot.
            expect(static_cast<bool>(store(k_report_path_2)));
            auto text_2 = read_file_text(k_report_path_2);
            expect(report_is_complete(text_2)) << "second report must contain all repeated zones";
            expect(text_2.find("\"schema\": \"luisa-host-profiler-report\"") != std::string::npos);
            expect(text_2.find("\"traceEvents\"") != std::string::npos);

            // Zones after recording stopped must be harmless no-ops.
            {
                auto _hp_after = zone("luisa.unit.after_store");
            }
        }
        std::remove(k_report_path);
        std::remove(k_report_path_2);
    };
    return 0;
}();

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
}
