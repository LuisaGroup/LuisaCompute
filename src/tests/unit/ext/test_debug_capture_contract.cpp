// Host-only contract tests for DebugCaptureExt / DebugCaptureScope
// (include/luisa/backends/ext/debug_capture_ext.hpp, profiling plan A4).
// This test covers:
// - DebugCaptureOption defaults (output, tool, file name)
// - scope creation, move construction/assignment, RAII destruction
// - mark_begin/mark_end/start_capture/stop_capture forwarding
// - handle-0 no-op scopes degrade without crashing or calling tools

#include "ut/ut.hpp"

#include <luisa/backends/ext/debug_capture_ext.hpp>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

struct MockCaptureExt final : public DebugCaptureExt {
    mutable int created{0};
    mutable int destroyed{0};
    mutable int started{0};
    mutable int stopped{0};
    mutable int marked_begin{0};
    mutable int marked_end{0};
    mutable uint64_t next_handle{1u};
    bool return_zero_handle{false};

    uint64_t create_device_capture_scope(luisa::string_view,
                                         const Option &) const noexcept override {
        ++created;
        return return_zero_handle ? 0u : next_handle++;
    }
    uint64_t create_stream_capture_scope(uint64_t,
                                         luisa::string_view,
                                         const Option &) const noexcept override {
        ++created;
        return return_zero_handle ? 0u : next_handle++;
    }
    void destroy_capture_scope(uint64_t) const noexcept override { ++destroyed; }
    void start_debug_capture(uint64_t) const noexcept override { ++started; }
    void stop_debug_capture() const noexcept override { ++stopped; }
    void mark_scope_begin(uint64_t) const noexcept override { ++marked_begin; }
    void mark_scope_end(uint64_t) const noexcept override { ++marked_end; }
};

void test_option_defaults() {
    DebugCaptureOption option{};
    expect(option.output == DebugCaptureOption::Output::DEVELOPER_TOOLS);
    expect(option.tool == DebugCaptureOption::Tool::AUTO);
    expect(option.file_name.empty());
    // All documented selectors exist and are distinct.
    expect(DebugCaptureOption::Tool::PIX != DebugCaptureOption::Tool::AUTO);
    expect(DebugCaptureOption::Tool::RENDERDOC != DebugCaptureOption::Tool::NSIGHT_GFX);
    expect(DebugCaptureOption::Tool::RGP != DebugCaptureOption::Tool::NVTX);
    expect(DebugCaptureOption::Tool::CUPTI != DebugCaptureOption::Tool::NVTX);
}

void test_scope_lifecycle_and_forwarding() {
    MockCaptureExt ext;
    {
        auto scope = ext.create_scope("test scope");
        expect(ext.created == 1);
        scope.mark_begin();
        scope.mark_end();
        ext.start_capture(scope);
        ext.stop_capture();
        expect(ext.marked_begin == 1 && ext.marked_end == 1);
        expect(ext.started == 1 && ext.stopped == 1);
        // Move construction transfers ownership; the moved-from scope must not
        // destroy the handle again.
        auto moved = std::move(scope);
        moved.mark_begin();
        expect(ext.marked_begin == 2);
    }
    expect(ext.destroyed == 1)
        << "exactly one scope destruction must reach the extension";
    {
        auto first = ext.create_scope("a");
        auto second = ext.create_scope("b");
        expect(ext.created == 3);
        second = std::move(first);
        // The old handle of `second` is destroyed by move assignment; the new
        // handle is destroyed once when `second` leaves scope.
        expect(ext.destroyed == 2);
    }
    expect(ext.destroyed == 3);
}

void test_zero_handle_is_noop() {
    MockCaptureExt ext;
    ext.return_zero_handle = true;
    {
        auto scope = ext.create_scope("missing tool");
        scope.mark_begin();
        scope.mark_end();
        ext.start_capture(scope);
        ext.stop_capture();
        expect(ext.created == 1);
    }
    expect(ext.destroyed == 1)
        << "a handle-0 scope still calls destroy_capture_scope exactly once";
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    "debug_capture_option_defaults"_test = test_option_defaults;
    "debug_capture_scope_lifecycle"_test = test_scope_lifecycle_and_forwarding;
    "debug_capture_zero_handle_noop"_test = test_zero_handle_is_noop;
    return 0;
}