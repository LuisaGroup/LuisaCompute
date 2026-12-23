#include <luisa/core/host_profiler.h>

#include <luisa/core/dynamic_module.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32) || defined(_WIN64)
#include <process.h>
#else
#include <unistd.h>
#endif

// When the option is ON, include TracyC.h for ABI types and declarations. The
// declared functions are never called directly or have their addresses taken at
// runtime (that would create a link-time symbol reference); only `decltype` is
// used to derive exact function pointer types, and the addresses are resolved by
// name from the dynamically loaded luisa-tracy library.
#if LUISA_ENABLE_TRACY
#define TRACY_ENABLE 1
#include <tracy/TracyC.h>
#endif

namespace luisa::host_profiler::detail {

namespace {

[[nodiscard]] std::uint64_t hp_now_ns() noexcept {
    using namespace std::chrono;
    return static_cast<std::uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

[[nodiscard]] std::int32_t hp_current_process_id() noexcept {
#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32) || defined(_WIN64)
    return static_cast<std::int32_t>(_getpid());
#else
    return static_cast<std::int32_t>(::getpid());
#endif
}

}// namespace

#if !LUISA_ENABLE_TRACY

[[nodiscard]] zone_token begin_zone(const char *name) noexcept {
    (void)name;
    return {};
}

void end_zone(const zone_token &token) noexcept { (void)token; }

void frame_mark(const char *name) noexcept { (void)name; }

void plot(const char *name, double value) noexcept {
    (void)name;
    (void)value;
}

void plot_int(const char *name, std::int64_t value) noexcept {
    (void)name;
    (void)value;
}

void message(const char *text) noexcept { (void)text; }

void set_thread_name(const char *name) noexcept { (void)name; }

bool store(const char *path) noexcept {
    (void)path;
    return false;
}

#else

enum class TraceEventKind : std::uint8_t {
    Zone = 0u,
    Instant = 1u,
    CounterDouble = 2u,
    CounterInt = 3u
};

struct TraceEvent {
    TraceEventKind kind{TraceEventKind::Zone};
    const char *name{nullptr};
    std::uint64_t start_ns{0u};
    std::uint64_t duration_ns{0u};
    double double_value{0.0};
    std::int64_t int_value{0};
};

struct TraceMessage {
    std::uint64_t start_ns{0u};
    luisa::string text;
};

struct TraceThread {
    std::int32_t tid{0};
    luisa::string name;
    std::mutex mutex;
    luisa::vector<TraceEvent> events;
    luisa::vector<TraceMessage> messages;
};

struct SrclocRecord {
    luisa::string name;
    std::uint64_t srcloc{0u};
};

struct SrclocCacheEntry {
    const char *name{nullptr};
    std::uint64_t srcloc{0u};
};

constexpr std::size_t hp_srcloc_cache_size = 256u;
thread_local SrclocCacheEntry hp_srcloc_cache[hp_srcloc_cache_size]{};
thread_local TraceThread *hp_current_thread = nullptr;

[[nodiscard]] std::size_t hp_srcloc_cache_index(const char *name) noexcept {
    auto bits = reinterpret_cast<std::uintptr_t>(name);
    bits ^= bits >> 11u;
    bits ^= bits >> 23u;
    return static_cast<std::size_t>(bits) & (hp_srcloc_cache_size - 1u);
}

// File-scope static global context class. The single instance is created
// lazily (on the first enabled hook/store) and intentionally kept alive for the
// process lifetime: Tracy owns a worker thread and the loaded module must never
// be unloaded during static teardown.
class HostProfilerContext {

private:
#if LUISA_ENABLE_TRACY
    using alloc_srcloc_name_fn = decltype(::___tracy_alloc_srcloc_name);
    using emit_zone_begin_alloc_fn = decltype(::___tracy_emit_zone_begin_alloc);
    using emit_zone_end_fn = decltype(::___tracy_emit_zone_end);
    using emit_frame_mark_fn = decltype(::___tracy_emit_frame_mark);
    using emit_plot_fn = decltype(::___tracy_emit_plot);
    using emit_plot_int_fn = decltype(::___tracy_emit_plot_int);
    using set_thread_name_fn = decltype(::___tracy_set_thread_name);
    using emit_log_string_fn = decltype(::___tracy_emit_logStringL);
    using connected_fn = decltype(::___tracy_connected);
#endif

public:
    std::atomic<int> init_state{0};// 0 = uninitialized, 1 = initializing, 2 = ready
    bool tracy_available_flag{false};

private:
    DynamicModule _module;
#if LUISA_ENABLE_TRACY
    alloc_srcloc_name_fn *_alloc_srcloc_name{nullptr};
    emit_zone_begin_alloc_fn *_emit_zone_begin_alloc{nullptr};
    emit_zone_end_fn *_emit_zone_end{nullptr};
    emit_frame_mark_fn *_emit_frame_mark{nullptr};
    emit_plot_fn *_emit_plot{nullptr};
    emit_plot_int_fn *_emit_plot_int{nullptr};
    set_thread_name_fn *_set_thread_name{nullptr};
    emit_log_string_fn *_emit_log_string{nullptr};
    connected_fn *_connected{nullptr};
#endif

    std::mutex _srcloc_mutex;
    luisa::vector<SrclocRecord> _srclocs;

    std::mutex _thread_mutex;
    std::mutex _store_mutex;
    luisa::vector<TraceThread *> _threads;
    std::int32_t _next_tid{1};

    std::atomic<bool> recording{true};
    std::atomic<std::uint64_t> event_count{0u};
    std::atomic<std::uint64_t> dropped_events{0u};
    std::uint64_t max_events{2000000u};
    std::uint64_t epoch_ns{hp_now_ns()};
    std::int32_t pid{hp_current_process_id()};

public:
    HostProfilerContext() noexcept = default;
    HostProfilerContext(const HostProfilerContext &) = delete;
    HostProfilerContext &operator=(const HostProfilerContext &) = delete;

    [[nodiscard]] bool tracy_available() const noexcept {
        return init_state.load(std::memory_order_acquire) == 2 && tracy_available_flag;
    }

    [[nodiscard]] bool is_recording() const noexcept {
        return recording.load(std::memory_order_acquire);
    }

    void ensure_initialized() noexcept {
        if (init_state.load(std::memory_order_acquire) == 2) { return; }
        int expected = 0;
        if (init_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            initialize();
            init_state.store(2, std::memory_order_release);
        } else {
            while (init_state.load(std::memory_order_acquire) != 2) {
                std::this_thread::yield();
            }
        }
    }

private:
    void parse_environment() noexcept {
        if (auto value = luisa::get_environment_variable("LUISA_TRACY_MAX_EVENTS");
            value.has_value() && !value->empty()) {
            char *end = nullptr;
            auto parsed = std::strtoull(value->c_str(), &end, 10);
            if (end != value->c_str() && parsed > 0u) {
                max_events = static_cast<std::uint64_t>(parsed);
            }
        }
    }

    void initialize() noexcept {
        parse_environment();
        // 1. Explicit override.
        if (auto env = luisa::get_environment_variable("LUISA_TRACY_LIBRARY");
            env.has_value() && !env->empty()) {
            auto path = luisa::platform::path_from_narrow(luisa::string_view{*env});
            if (!path.empty()) { _module = DynamicModule::load_exact(path); }
        }
        // 2. Library next to the executable.
        if (!_module) {
            auto exe_path = luisa::platform::path_from_narrow(
                luisa::string_view{luisa::current_executable_path()});
            if (!exe_path.empty()) {
                auto folder = exe_path.parent_path();
                auto file_name = luisa::dynamic_module_name("luisa-tracy");
                auto candidate = folder / luisa::platform::path_from_narrow(
                                            luisa::string_view{file_name});
                std::error_code ec;
                if (!candidate.empty() &&
                    luisa::filesystem::exists(candidate, ec) && !ec) {
                    _module = DynamicModule::load_exact(candidate);
                }
#ifdef LUISA_PLATFORM_APPLE
                if (!_module) {
                    auto dylib_candidate = candidate;
                    dylib_candidate.replace_extension(".dylib");
                    ec.clear();
                    if (luisa::filesystem::exists(dylib_candidate, ec) && !ec) {
                        _module = DynamicModule::load_exact(dylib_candidate);
                    }
                }
#endif
            }
        }
        // 3. Normal dynamic-module search (search paths + working directory).
        if (!_module) { _module = DynamicModule::load("luisa-tracy"); }
        // 4. Optional fallback to a system Tracy library with the same ABI.
        if (!_module) { _module = DynamicModule::load("tracy"); }
        if (!_module) {
            LUISA_WARNING_WITH_LOCATION(
                "luisa-tracy shared library was not found; host profiling will "
                "record the in-process JSON report only.");
            tracy_available_flag = false;
            return;
        }
        _alloc_srcloc_name = _module.function<alloc_srcloc_name_fn>("___tracy_alloc_srcloc_name");
        _emit_zone_begin_alloc = _module.function<emit_zone_begin_alloc_fn>("___tracy_emit_zone_begin_alloc");
        _emit_zone_end = _module.function<emit_zone_end_fn>("___tracy_emit_zone_end");
        _emit_frame_mark = _module.function<emit_frame_mark_fn>("___tracy_emit_frame_mark");
        _emit_plot = _module.function<emit_plot_fn>("___tracy_emit_plot");
        _emit_plot_int = _module.function<emit_plot_int_fn>("___tracy_emit_plot_int");
        _set_thread_name = _module.function<set_thread_name_fn>("___tracy_set_thread_name");
        _emit_log_string = _module.function<emit_log_string_fn>("___tracy_emit_logStringL");
        _connected = _module.function<connected_fn>("___tracy_connected");
        if (_alloc_srcloc_name == nullptr ||
            _emit_zone_begin_alloc == nullptr ||
            _emit_zone_end == nullptr) {
            LUISA_WARNING_WITH_LOCATION(
                "luisa-tracy is missing required Tracy C API symbols; host "
                "profiling will record the in-process JSON report only.");
            tracy_available_flag = false;
            return;
        }
        tracy_available_flag = true;
    }

public:
    [[nodiscard]] std::uint64_t srcloc_for(const char *name) noexcept {
        if (name == nullptr) { name = "luisa.unnamed"; }
        auto index = hp_srcloc_cache_index(name);
        auto &cached = hp_srcloc_cache[index];
        if (cached.srcloc != 0u) {
            if (cached.name == name) { return cached.srcloc; }
            if (cached.name != nullptr && std::strcmp(cached.name, name) == 0) {
                return cached.srcloc;
            }
        }
        std::lock_guard lock{_srcloc_mutex};
        for (auto &record : _srclocs) {
            if (record.name == name) {
                cached.name = name;
                cached.srcloc = record.srcloc;
                return record.srcloc;
            }
        }
        std::uint64_t id = 0u;
        if (tracy_available_flag && _alloc_srcloc_name != nullptr) {
            auto length = std::strlen(name);
            id = _alloc_srcloc_name(0u, "luisa", 5u, name, length, name, length, 0u);
        }
        _srclocs.push_back(SrclocRecord{luisa::string{name}, id});
        cached.name = name;
        cached.srcloc = id;
        return id;
    }

    [[nodiscard]] TraceThread *thread_record() noexcept {
        if (hp_current_thread != nullptr) { return hp_current_thread; }
        auto *thread = new TraceThread{};
        {
            std::lock_guard lock{_thread_mutex};
            thread->tid = _next_tid++;
            char name_buffer[64];
            std::snprintf(name_buffer, sizeof(name_buffer),
                          "luisa-thread-%d", static_cast<int>(thread->tid));
            thread->name = luisa::string{name_buffer};
            _threads.push_back(thread);
        }
        hp_current_thread = thread;
        return thread;
    }

    [[nodiscard]] bool reserve_event() noexcept {
        auto count = event_count.load(std::memory_order_relaxed);
        while (count < max_events) {
            if (event_count.compare_exchange_weak(
                    count, count + 1u, std::memory_order_relaxed)) {
                return true;
            }
        }
        dropped_events.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    bool finalize_and_write(const char *path) noexcept;

#if LUISA_ENABLE_TRACY
    [[nodiscard]] emit_zone_begin_alloc_fn *zone_begin_alloc() const noexcept { return _emit_zone_begin_alloc; }
    [[nodiscard]] emit_zone_end_fn *zone_end() const noexcept { return _emit_zone_end; }
    [[nodiscard]] emit_frame_mark_fn *frame_mark_fn() const noexcept { return _emit_frame_mark; }
    [[nodiscard]] emit_plot_fn *plot_fn() const noexcept { return _emit_plot; }
    [[nodiscard]] emit_plot_int_fn *plot_int_fn() const noexcept { return _emit_plot_int; }
    [[nodiscard]] set_thread_name_fn *thread_name_fn() const noexcept { return _set_thread_name; }
    [[nodiscard]] emit_log_string_fn *log_string_fn() const noexcept { return _emit_log_string; }
#endif
};

[[nodiscard]] HostProfilerContext &context() noexcept {
    // Immortal function-local static: constructed on first enabled hook/store,
    // never destroyed (keeps the loaded Tracy module and its worker thread safe
    // through process teardown).
    static auto *g_host_profiler_context = new HostProfilerContext{};
    return *g_host_profiler_context;
}

namespace {

void hp_write_double(FILE *file, double value) noexcept {
    if (!std::isfinite(value)) { value = 0.0; }
    char buffer[64];
    auto length = std::snprintf(buffer, sizeof(buffer), "%.6f", value);
    if (length > 0) {
        auto count = static_cast<std::size_t>(length);
        if (count >= sizeof(buffer)) { count = sizeof(buffer) - 1u; }
        std::fwrite(buffer, 1u, count, file);
    }
}

void hp_write_int64(FILE *file, std::int64_t value) noexcept {
    char buffer[32];
    auto length = std::snprintf(buffer, sizeof(buffer), "%lld",
                                static_cast<long long>(value));
    if (length > 0) {
        auto count = static_cast<std::size_t>(length);
        if (count >= sizeof(buffer)) { count = sizeof(buffer) - 1u; }
        std::fwrite(buffer, 1u, count, file);
    }
}

void hp_write_json_string(FILE *file, luisa::string_view text) noexcept {
    std::fputc('"', file);
    for (auto character : text) {
        auto c = static_cast<unsigned char>(character);
        switch (c) {
            case '"': std::fputs("\\\"", file); break;
            case '\\': std::fputs("\\\\", file); break;
            case '\b': std::fputs("\\b", file); break;
            case '\f': std::fputs("\\f", file); break;
            case '\n': std::fputs("\\n", file); break;
            case '\r': std::fputs("\\r", file); break;
            case '\t': std::fputs("\\t", file); break;
            default:
                if (c < 0x20u) {
                    char escaped[8];
                    std::snprintf(escaped, sizeof(escaped), "\\u%04x",
                                  static_cast<unsigned>(c));
                    std::fputs(escaped, file);
                } else {
                    std::fputc(static_cast<int>(c), file);
                }
                break;
        }
    }
    std::fputc('"', file);
}

void hp_write_us(FILE *file, std::uint64_t timestamp_ns,
                 std::uint64_t epoch_ns) noexcept {
    auto delta = timestamp_ns >= epoch_ns ? timestamp_ns - epoch_ns : 0u;
    hp_write_double(file, static_cast<double>(delta) * 1e-3);
}

struct ZoneSummary {
    std::uint64_t count{0u};
    std::uint64_t total_ns{0u};
    std::uint64_t max_ns{0u};
};

struct ThreadSnapshot {
    std::int32_t tid{0};
    luisa::string name;
    luisa::vector<TraceEvent> events;
    luisa::vector<TraceMessage> messages;
};

}// namespace

bool HostProfilerContext::finalize_and_write(const char *path) noexcept {
    if (path == nullptr || path[0] == '\0') {
        LUISA_WARNING_WITH_LOCATION(
            "host_profiler::store called with an empty path.");
        return false;
    }
    // Serialize concurrent store() calls so snapshots and file writes cannot
    // interleave on the same shared context.
    std::lock_guard store_lock{_store_mutex};
    recording.store(false, std::memory_order_acq_rel);

    luisa::vector<ThreadSnapshot> snapshots;
    {
        std::lock_guard lock{_thread_mutex};
        snapshots.reserve(_threads.size());
        for (auto *thread : _threads) {
            std::lock_guard thread_lock{thread->mutex};
            ThreadSnapshot snapshot;
            snapshot.tid = thread->tid;
            snapshot.name = thread->name;
            snapshot.events = thread->events;
            snapshot.messages = thread->messages;
            snapshots.push_back(std::move(snapshot));
        }
    }

    auto available = tracy_available();
    auto dropped = dropped_events.load(std::memory_order_acquire);
    auto total_event_count = event_count.load(std::memory_order_acquire);

    luisa::unordered_map<luisa::string, ZoneSummary> zone_summaries;
    std::uint64_t zone_events = 0u;
    for (auto &snapshot : snapshots) {
        for (auto &event : snapshot.events) {
            if (event.kind == TraceEventKind::Zone) {
                ++zone_events;
                auto name = luisa::string{event.name != nullptr ? event.name : "unnamed"};
                auto &summary = zone_summaries[name];
                ++summary.count;
                summary.total_ns += event.duration_ns;
                if (event.duration_ns > summary.max_ns) {
                    summary.max_ns = event.duration_ns;
                }
            }
        }
    }

    auto fs_path = luisa::platform::path_from_narrow(luisa::string_view{path});
    if (fs_path.empty()) {
        LUISA_WARNING_WITH_LOCATION(
            "host_profiler::store failed to convert path '{}'.", path);
        return false;
    }
    if (auto parent = fs_path.parent_path(); !parent.empty()) {
        std::error_code ec;
        luisa::filesystem::create_directories(parent, ec);
    }
    FILE *file = nullptr;
#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32) || defined(_WIN64)
    file = _wfopen(fs_path.c_str(), L"wb");
#else
    file = std::fopen(fs_path.c_str(), "wb");
#endif
    if (file == nullptr) {
        LUISA_WARNING_WITH_LOCATION(
            "host_profiler::store failed to open '{}' for writing.", path);
        return false;
    }

    std::fputs("{\n", file);
    std::fputs("  \"schema\": \"luisa-host-profiler-report\",\n", file);
    std::fputs("  \"schema_version\": 1,\n", file);
    std::fputs("  \"generated_by\": \"luisa::host_profiler\",\n", file);
    std::fputs("  \"tracy_available\": ", file);
    std::fputs(available ? "true" : "false", file);
    std::fputs(",\n  \"dropped_events\": ", file);
    hp_write_int64(file, static_cast<std::int64_t>(dropped));
    std::fputs(",\n  \"event_count\": ", file);
    hp_write_int64(file, static_cast<std::int64_t>(total_event_count));
    std::fputs(",\n  \"pid\": ", file);
    hp_write_int64(file, static_cast<std::int64_t>(pid));
    std::fputs(",\n  \"epoch_ns\": ", file);
    hp_write_int64(file, static_cast<std::int64_t>(epoch_ns));
    std::fputs(",\n  \"threads\": [", file);
    for (std::size_t i = 0u; i < snapshots.size(); ++i) {
        if (i != 0u) { std::fputc(',', file); }
        std::fputs("\n    {\"tid\": ", file);
        hp_write_int64(file, static_cast<std::int64_t>(snapshots[i].tid));
        std::fputs(", \"name\": ", file);
        hp_write_json_string(file, snapshots[i].name);
        std::fputc('}', file);
    }
    if (!snapshots.empty()) { std::fputs("\n  ", file); }
    std::fputs("],\n  \"summary\": {\n", file);
    std::fputs("    \"zone_events\": ", file);
    hp_write_int64(file, static_cast<std::int64_t>(zone_events));
    std::fputs(",\n    \"zones\": {", file);
    bool first_zone = true;
    for (auto &entry : zone_summaries) {
        if (!first_zone) { std::fputc(',', file); }
        first_zone = false;
        std::fputs("\n      ", file);
        hp_write_json_string(file, entry.first);
        std::fputs(": {\"count\": ", file);
        hp_write_int64(file, static_cast<std::int64_t>(entry.second.count));
        std::fputs(", \"total_ns\": ", file);
        hp_write_int64(file, static_cast<std::int64_t>(entry.second.total_ns));
        std::fputs(", \"max_ns\": ", file);
        hp_write_int64(file, static_cast<std::int64_t>(entry.second.max_ns));
        std::fputs("}", file);
    }
    if (!zone_summaries.empty()) { std::fputs("\n    ", file); }
    std::fputs("}\n  },\n  \"traceEvents\": [", file);

    bool first_trace_event = true;
    auto write_separator = [&]() noexcept {
        if (!first_trace_event) { std::fputs(",\n", file); }
        first_trace_event = false;
        std::fputs("    ", file);
    };

    if (!snapshots.empty()) {
        write_separator();
        std::fputs("{\"name\": \"process_name\", \"ph\": \"M\", \"pid\": ", file);
        hp_write_int64(file, static_cast<std::int64_t>(pid));
        std::fputs(", \"args\": {\"name\": \"LuisaCompute\"}}", file);
    }
    for (auto &snapshot : snapshots) {
        write_separator();
        std::fputs("{\"name\": \"thread_name\", \"ph\": \"M\", \"pid\": ", file);
        hp_write_int64(file, static_cast<std::int64_t>(pid));
        std::fputs(", \"tid\": ", file);
        hp_write_int64(file, static_cast<std::int64_t>(snapshot.tid));
        std::fputs(", \"args\": {\"name\": ", file);
        hp_write_json_string(file, snapshot.name);
        std::fputs("}}", file);

        for (auto &event : snapshot.events) {
            write_separator();
            auto event_name = event.name != nullptr ? event.name : "unnamed";
            switch (event.kind) {
                case TraceEventKind::Zone:
                    std::fputs("{\"name\": ", file);
                    hp_write_json_string(file, event_name);
                    std::fputs(", \"cat\": \"luisa\", \"ph\": \"X\", \"ts\": ", file);
                    hp_write_us(file, event.start_ns, epoch_ns);
                    std::fputs(", \"dur\": ", file);
                    hp_write_double(file, static_cast<double>(event.duration_ns) * 1e-3);
                    std::fputs(", \"pid\": ", file);
                    hp_write_int64(file, static_cast<std::int64_t>(pid));
                    std::fputs(", \"tid\": ", file);
                    hp_write_int64(file, static_cast<std::int64_t>(snapshot.tid));
                    std::fputc('}', file);
                    break;
                case TraceEventKind::Instant:
                    std::fputs("{\"name\": ", file);
                    hp_write_json_string(file, event_name);
                    std::fputs(", \"cat\": \"luisa\", \"ph\": \"i\", \"s\": \"t\", \"ts\": ", file);
                    hp_write_us(file, event.start_ns, epoch_ns);
                    std::fputs(", \"pid\": ", file);
                    hp_write_int64(file, static_cast<std::int64_t>(pid));
                    std::fputs(", \"tid\": ", file);
                    hp_write_int64(file, static_cast<std::int64_t>(snapshot.tid));
                    std::fputc('}', file);
                    break;
                case TraceEventKind::CounterDouble:
                    std::fputs("{\"name\": ", file);
                    hp_write_json_string(file, event_name);
                    std::fputs(", \"ph\": \"C\", \"ts\": ", file);
                    hp_write_us(file, event.start_ns, epoch_ns);
                    std::fputs(", \"pid\": ", file);
                    hp_write_int64(file, static_cast<std::int64_t>(pid));
                    std::fputs(", \"args\": {\"value\": ", file);
                    hp_write_double(file, event.double_value);
                    std::fputs("}}", file);
                    break;
                case TraceEventKind::CounterInt:
                    std::fputs("{\"name\": ", file);
                    hp_write_json_string(file, event_name);
                    std::fputs(", \"ph\": \"C\", \"ts\": ", file);
                    hp_write_us(file, event.start_ns, epoch_ns);
                    std::fputs(", \"pid\": ", file);
                    hp_write_int64(file, static_cast<std::int64_t>(pid));
                    std::fputs(", \"args\": {\"value\": ", file);
                    hp_write_int64(file, event.int_value);
                    std::fputs("}}", file);
                    break;
            }
        }
        for (auto &message : snapshot.messages) {
            write_separator();
            std::fputs("{\"name\": \"luisa.message\", \"cat\": \"luisa\", \"ph\": \"i\", "
                       "\"s\": \"t\", \"ts\": ",
                       file);
            hp_write_us(file, message.start_ns, epoch_ns);
            std::fputs(", \"pid\": ", file);
            hp_write_int64(file, static_cast<std::int64_t>(pid));
            std::fputs(", \"tid\": ", file);
            hp_write_int64(file, static_cast<std::int64_t>(snapshot.tid));
            std::fputs(", \"args\": {\"message\": ", file);
            hp_write_json_string(file, message.text);
            std::fputs("}}", file);
        }
    }
    if (!first_trace_event) { std::fputs("\n  ", file); }
    std::fputs("]\n}\n", file);

    auto ok = std::ferror(file) == 0;
    if (std::fclose(file) != 0) { ok = false; }
    if (!ok) {
        LUISA_WARNING_WITH_LOCATION(
            "host_profiler::store failed while writing '{}'.", path);
    }
    return ok;
}

namespace {

void hp_append_event(TraceThread *thread, const TraceEvent &event) noexcept {
    std::lock_guard lock{thread->mutex};
    auto &ctx = context();
    if (!ctx.is_recording()) { return; }
    if (!ctx.reserve_event()) { return; }
    thread->events.push_back(event);
}

}// namespace

[[nodiscard]] zone_token begin_zone(const char *name) noexcept {
    auto &ctx = context();
    if (!ctx.is_recording()) { return {}; }
    ctx.ensure_initialized();
    if (name == nullptr) { name = "luisa.unnamed"; }
    zone_token token{};
    token.name = name;
    token.start_ns = hp_now_ns();
    token.active = true;
    if (ctx.tracy_available()) {
        if (auto emit_begin = ctx.zone_begin_alloc(); emit_begin != nullptr) {
            auto srcloc = ctx.srcloc_for(name);
            TracyCZoneCtx zone_ctx = emit_begin(srcloc, 1);
            static_assert(sizeof(TracyCZoneCtx) <= sizeof(std::uint64_t) * 2u);
            std::uint64_t payload[2]{0u, 0u};
            std::memcpy(payload, &zone_ctx, sizeof(TracyCZoneCtx));
            token.payload0 = payload[0];
            token.payload1 = payload[1];
        }
    }
    return token;
}

void end_zone(const zone_token &token) noexcept {
    if (!token.active) { return; }
    auto &ctx = context();
    if (ctx.tracy_available()) {
        if (auto emit_end = ctx.zone_end(); emit_end != nullptr) {
            TracyCZoneCtx zone_ctx{};
            std::uint64_t payload[2]{token.payload0, token.payload1};
            std::memcpy(&zone_ctx, payload, sizeof(TracyCZoneCtx));
            emit_end(zone_ctx);
        }
    }
    if (!ctx.is_recording()) { return; }
    auto *thread = ctx.thread_record();
    auto end_ns = hp_now_ns();
    auto duration = end_ns >= token.start_ns ? end_ns - token.start_ns : 0u;
    hp_append_event(thread, TraceEvent{TraceEventKind::Zone, token.name,
                                       token.start_ns, duration, 0.0, 0});
}

void frame_mark(const char *name) noexcept {
    auto &ctx = context();
    if (!ctx.is_recording()) { return; }
    ctx.ensure_initialized();
    if (ctx.tracy_available()) {
        if (auto emit = ctx.frame_mark_fn(); emit != nullptr) {
            emit(name);
        }
    }
    auto *thread = ctx.thread_record();
    hp_append_event(thread, TraceEvent{TraceEventKind::Instant,
                                       name != nullptr ? name : "frame",
                                       hp_now_ns(), 0u, 0.0, 0});
}

void plot(const char *name, double value) noexcept {
    auto &ctx = context();
    if (!ctx.is_recording()) { return; }
    ctx.ensure_initialized();
    if (ctx.tracy_available()) {
        if (auto emit = ctx.plot_fn(); emit != nullptr && name != nullptr) {
            emit(name, value);
        }
    }
    auto *thread = ctx.thread_record();
    hp_append_event(thread, TraceEvent{TraceEventKind::CounterDouble,
                                       name != nullptr ? name : "plot",
                                       hp_now_ns(), 0u, value, 0});
}

void plot_int(const char *name, std::int64_t value) noexcept {
    auto &ctx = context();
    if (!ctx.is_recording()) { return; }
    ctx.ensure_initialized();
    if (ctx.tracy_available()) {
        if (auto emit = ctx.plot_int_fn(); emit != nullptr && name != nullptr) {
            emit(name, value);
        }
    }
    auto *thread = ctx.thread_record();
    hp_append_event(thread, TraceEvent{TraceEventKind::CounterInt,
                                       name != nullptr ? name : "plot",
                                       hp_now_ns(), 0u, 0.0, value});
}

void message(const char *text) noexcept {
    if (text == nullptr) { return; }
    auto &ctx = context();
    if (!ctx.is_recording()) { return; }
    ctx.ensure_initialized();
    if (ctx.tracy_available()) {
        if (auto emit = ctx.log_string_fn(); emit != nullptr) {
            // TracyMessageSeverityInfo = 2, no color, no callstack.
            emit(2, 0, 0, text);
        }
    }
    auto *thread = ctx.thread_record();
    std::lock_guard lock{thread->mutex};
    if (!ctx.is_recording()) { return; }
    if (!ctx.reserve_event()) { return; }
    thread->messages.push_back(TraceMessage{hp_now_ns(), luisa::string{text}});
}

void set_thread_name(const char *name) noexcept {
    if (name == nullptr) { return; }
    auto &ctx = context();
    ctx.ensure_initialized();
    if (ctx.tracy_available()) {
        if (auto emit = ctx.thread_name_fn(); emit != nullptr) {
            emit(name);
        }
    }
    auto *thread = ctx.thread_record();
    std::lock_guard lock{thread->mutex};
    thread->name = luisa::string{name};
}

bool store(const char *path) noexcept {
    return context().finalize_and_write(path);
}

#endif// LUISA_ENABLE_TRACY

}// namespace luisa::host_profiler::detail
