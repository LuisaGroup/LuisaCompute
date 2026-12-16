// Host-only regression test for the `DStorageStream::Delegate` contract.
//
// `DStorageStream::operator<<` returns a temporary `Delegate` that records into a
// private `DStorageCommandList` and commits it when it dies.  Three members of that
// class have to *flush the pending commands first*:
//
//   * `Delegate::operator<<(Synchronize &&)` - `stream << cmd << synchronize()`;
//   * `Delegate::operator<<(DStorageCommandListCommit &&)` - recording an explicit
//     list after a pending request must keep record order;
//   * `Delegate::operator<<(Commit &&)` - the ordinary "close this submission" tag.
//
// The first two once forgot the flush, so a request recorded right before a
// synchronize (or right before an explicit list) was silently dropped: the stream
// synchronized an empty submission and the transfer never happened.  Nothing about
// that is backend-specific, so the whole contract is pinned here against a mock
// `DeviceInterface` that records what the runtime actually forwarded - no GPU, no
// driver, no file.

#include "ut/ut.hpp"

#include <luisa/runtime/device.h>
#include <luisa/runtime/dstorage.h>
#include <luisa/runtime/dstorage_stream.h>
#include "mock_dstorage_device.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;

namespace {

/// A read request whose source is an opaque file handle: the mock never resolves
/// it, it only records that a `Read` request was forwarded.
[[nodiscard]] luisa::unique_ptr<DStorageReadCommand> make_read(uint64_t file_handle,
                                                               size_t offset = 0u) noexcept {
    constexpr auto kSize = size_t{4096u};
    return luisa::make_unique<DStorageReadCommand>(
        DStorageReadCommand::Source{DStorageReadCommand::FileSource{
            .handle = file_handle,
            .offset_bytes = offset,
            .size_bytes = kSize}},
        DStorageReadCommand::Request{DStorageReadCommand::BufferRequest{
            .offset_bytes = offset,
            .size_bytes = kSize}},
        DStorageCompression::None);
}

/// True when the device saw exactly `dispatch_count` dispatches followed by
/// `then_synchronize` synchronizations, in that order.
[[nodiscard]] bool saw_dispatches_before_synchronize(
    test::MockDStorageDevice const &mock, size_t dispatch_count) noexcept {
    using Kind = test::MockDStorageEventKind;
    if (mock.events.size() != dispatch_count + 1u) { return false; }
    for (auto i = size_t{0u}; i < dispatch_count; i++) {
        if (mock.events[i].kind != Kind::Dispatch) { return false; }
    }
    return mock.events.back().kind == Kind::Synchronize;
}

/// The mock device plus the runtime `Device`/upload stream built on top of it.
///
/// `Device` owns the `shared_ptr<DeviceInterface>`, so the fixture keeps its own
/// reference to the mock for the assertions and lets the stream outlive neither.
struct Fixture {
    luisa::shared_ptr<test::MockDStorageDevice> mock;
    Device device;
    DStorageStream stream;

    Fixture() noexcept
        : mock{luisa::make_shared<test::MockDStorageDevice>()},
          device{luisa::shared_ptr<DeviceInterface>{mock}},
          stream{[this] {
              DStorageCapabilities caps;
              // An upload stream is the direction every backend supports, and it is
              // the one that carries `Read` requests; the delegate machinery under
              // test is shared by both directions.
              caps.supports_upload = true;
              mock->set_dstorage_capabilities(caps);
              return device.create_dstorage_stream(DStorageStreamOption{});
          }()} {}
};

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "dstorage_stream_commits_a_pending_read_before_synchronize"_test = [] {
        // The exact regression: the command recorded before `synchronize()` used to
        // be dropped, so the device saw no dispatch at all.
        Fixture f;
        expect(static_cast<bool>(f.stream));
        f.stream << make_read(0x11u) << synchronize();
        expect(eq(f.mock->dispatches.size(), size_t{1u}))
            << "the pending read must reach the device";
        expect(saw_dispatches_before_synchronize(*f.mock, 1u))
            << "the pending read must be committed *before* the synchronize, not "
               "flushed afterwards by the delegate destructor";
        expect(eq(f.mock->dispatches.front().kinds.size(), size_t{1u}));
        expect(f.mock->dispatches.front().kinds.front() == DStorageCommandKind::Read);
        expect(eq(f.mock->synchronize_calls, size_t{1u}));
        expect(f.mock->synchronize_calls == 1u &&
               f.mock->synchronized_streams.front() == f.stream.handle())
            << "the synchronize names the same stream the list went to";
    };

    "dstorage_stream_commits_a_pending_batch_in_record_order"_test = [] {
        Fixture f;
        f.stream << make_read(0x12u, 0u) << make_read(0x13u, 4096u) << synchronize();
        expect(eq(f.mock->dispatches.size(), size_t{1u}))
            << "one synchronize submits the pending list once";
        expect(saw_dispatches_before_synchronize(*f.mock, 1u))
            << "the whole batch is committed before the synchronize";
        auto const &kinds = f.mock->dispatches.front().kinds;
        expect(eq(kinds.size(), size_t{2u}));
        expect(kinds.front() == DStorageCommandKind::Read &&
               kinds.back() == DStorageCommandKind::Read);
    };

    "dstorage_stream_flushes_a_pending_callback_before_synchronize"_test = [] {
        Fixture f;
        auto ran = false;
        f.stream << [&ran] { ran = true; } << synchronize();
        expect(eq(f.mock->dispatches.size(), size_t{1u}))
            << "a pending callback alone still has to be committed";
        expect(saw_dispatches_before_synchronize(*f.mock, 1u))
            << "the callback submission is committed before the synchronize";
        expect(eq(f.mock->dispatches.front().callback_count, size_t{1u}));
        expect(ran) << "the flushed callback runs at completion";
    };

    "dstorage_stream_delegate_dtor_flushes_without_a_synchronize"_test = [] {
        Fixture f;
        {
            auto pending = f.stream << make_read(0x14u);
            expect(f.mock->dispatches.empty())
                << "nothing is committed while the delegate lives";
            static_cast<void>(pending);
        }
        expect(eq(f.mock->dispatches.size(), size_t{1u}))
            << "the delegate destructor commits the recorded request";
        expect(eq(f.mock->synchronize_calls, size_t{0u}));
    };

    "dstorage_stream_flushes_pending_commands_before_an_explicit_list"_test = [] {
        // Record order must survive mixing the two submission forms: the request
        // recorded through the delegate may not be delivered *after* the explicit
        // list that was recorded later.
        Fixture f;
        auto pending = f.stream << make_read(0x15u);
        DStorageCommandList explicit_list;
        explicit_list << make_read(0x16u);
        std::move(pending) << explicit_list.commit();
        expect(eq(f.mock->dispatches.size(), size_t{2u}))
            << "the pending request and the explicit list are two submissions";
        expect(f.mock->events.size() == 2u &&
               f.mock->events[0].kind == test::MockDStorageEventKind::Dispatch &&
               f.mock->events[0].index == 0u &&
               f.mock->events[1].kind == test::MockDStorageEventKind::Dispatch &&
               f.mock->events[1].index == 1u)
            << "the pending request still reaches the device before the explicit "
               "list that was recorded after it";
        expect(eq(f.mock->dispatches.front().kinds.size(), size_t{1u}));
        expect(eq(f.mock->dispatches.back().kinds.size(), size_t{1u}));
        expect(f.mock->dispatches.front().kinds.front() == DStorageCommandKind::Read &&
               f.mock->dispatches.back().kinds.front() == DStorageCommandKind::Read);
    };

    "dstorage_stream_explicit_list_is_submitted_as_one_dispatch"_test = [] {
        Fixture f;
        DStorageCommandList list;
        list << make_read(0x17u, 0u) << make_read(0x18u, 4096u);
        f.stream << list.commit();
        expect(eq(f.mock->dispatches.size(), size_t{1u}));
        expect(eq(f.mock->dispatches.front().kinds.size(), size_t{2u}));
    };

    "dstorage_stream_empty_synchronize_submits_nothing"_test = [] {
        // The flush is conditional: an empty delegate must not fabricate an empty
        // dispatch for every plain `synchronize()`.
        Fixture f;
        f.stream << synchronize();
        expect(f.mock->dispatches.empty());
        expect(eq(f.mock->synchronize_calls, size_t{1u}));
    };

    "dstorage_command_list_prepended_callback_runs_before_recorded_ones"_test = [] {
        // The validation layer injects its own completion bookkeeping (the layer
        // sync) into a list it is about to forward, and it has to be the *first*
        // callback so the bookkeeping runs before whatever the application recorded.
        DStorageCommandList list;
        luisa::vector<int> order;
        list << make_read(0x1au);
        list.add_callback([&order] { order.emplace_back(1); });
        list.add_callback([&order] { order.emplace_back(2); });
        expect(eq(list.callback_count(), size_t{2u}));
        list.prepend_callback([&order] { order.emplace_back(0); });
        expect(eq(list.callback_count(), size_t{3u}))
            << "prepending keeps the callbacks recorded so far";
        Fixture f;
        f.stream << list.commit();
        expect(eq(f.mock->dispatches.size(), size_t{1u}));
        expect(eq(f.mock->dispatches.front().callback_count, size_t{3u}))
            << "the prepended callback travels with the whole list";
        expect(order.size() == 3u && order[0] == 0 &&
               order[1] == 1 && order[2] == 2)
            << "the prepended callback runs first, the recorded ones keep their order";
    };

    "dstorage_command_list_prepend_callback_is_accepted_after_a_commit"_test = [] {
        // The runtime prepends its bookkeeping into the list the commit token is
        // already carrying, i.e. *after* `commit()` sealed it.  `prepend_callback()`
        // is the one recording member that must tolerate a committed list - the
        // equivalent `add_callback()` is an error - because otherwise the layer's
        // dispatch path would reject its own submission.
        DStorageCommandList list;
        luisa::vector<int> order;
        list << make_read(0x1bu);
        list.add_callback([&order] { order.emplace_back(1); });
        auto token = list.commit();
        expect(token.cmd_list.committed());
        token.cmd_list.prepend_callback([&order] { order.emplace_back(0); });
        expect(eq(token.cmd_list.callback_count(), size_t{2u}))
            << "prepending into a committed list keeps the recorded callbacks";
        Fixture f;
        f.stream << std::move(token);
        expect(eq(f.mock->dispatches.size(), size_t{1u}));
        expect(eq(f.mock->dispatches.front().callback_count, size_t{2u}))
            << "the prepended bookkeeping callback travels with the committed list";
        expect(order.size() == 2u && order[0] == 0 && order[1] == 1)
            << "the prepended bookkeeping callback runs before the application's";
    };

    "dstorage_stream_callback_closes_the_preceding_submission"_test = [] {
        // Moving a committed list must reset the moved-from `_committed` flag: the
        // delegate reuses that list for the request recorded after the callback.
        Fixture f;
        auto ran = false;
        f.stream << make_read(0x1cu, 0u)
                 << [&ran] { ran = true; }
                 << make_read(0x1du, 4096u)
                 << synchronize();
        expect(ran) << "the first submission ran its completion callback";
        expect(eq(f.mock->dispatches.size(), size_t{2u}))
            << "the callback separates the requests into two submissions";
        expect(eq(f.mock->dispatches[0].kinds.size(), size_t{1u}));
        expect(eq(f.mock->dispatches[0].callback_count, size_t{1u}));
        expect(eq(f.mock->dispatches[1].kinds.size(), size_t{1u}));
        expect(eq(f.mock->dispatches[1].callback_count, size_t{0u}));
        expect(saw_dispatches_before_synchronize(*f.mock, 2u))
            << "both submissions precede the final synchronize";
    };

    "dstorage_committed_list_may_be_discarded_without_a_false_uncommitted_assert"_test = [] {
        // A commit token owns the commands; discarding the token unsubmitted is not
        // the same error as destroying a raw, non-empty, uncommitted list.
        DStorageCommandList list;
        list << make_read(0x1eu);
        auto token = list.commit();
        expect(token.cmd_list.committed());
        expect(eq(token.cmd_list.size(), size_t{1u}));
    };

    "dstorage_stream_commit_tag_submits_pending_commands"_test = [] {
        // `Commit` is the third member that closes a submission; it goes through the
        // same flush, so `stream << cmd << commit()` is one dispatch and no extra
        // synchronize.
        Fixture f;
        f.stream << make_read(0x19u) << DStorageStream::Commit{};
        expect(eq(f.mock->dispatches.size(), size_t{1u}))
            << "the commit tag closes the pending submission";
        expect(eq(f.mock->synchronize_calls, size_t{0u}));
    };

    return 0;
}
