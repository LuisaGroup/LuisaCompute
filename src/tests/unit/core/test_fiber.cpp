// Test for luisa::fiber utilities.
// Covers: scheduler, event, counter, Future<T> (including result lifetime and the
// ownership hand-over on assignment), parallel, async, async_parallel, and the
// marl primitives luisa::fiber is built on (Ticket::Queue, bounded/unbounded pools).

#include "ut/ut.hpp"

#include <atomic>
#include <luisa/core/fiber.h>
#include <luisa/core/logging.h>

// The regression tests for marl::Ticket::Queue and the marl pools at the bottom of
// this file use these headers directly. They are header-only and are always on the
// include path (marl is a hard dependency of luisa-compute-core), so the same
// source compiles with and without MARL_USE_SYSTEM_STL.
#include <marl/pool.h>
#include <marl/ticket.h>

using namespace boost::ut;
using namespace boost::ut::literals;

// All fiber tests need a scheduler, so we create one for the process lifetime.
static luisa::fiber::scheduler global_scheduler;

namespace {

// Counts live instances so a test can tell whether a Future released a result that
// nobody observed (and must therefore be gone) or kept one alive (because a caller
// still holds the reference returned by wait()).
struct TrackedResult {
    static int constructions;
    static int destructions;
    static int alive() { return constructions - destructions; }
    static void reset() {
        constructions = 0;
        destructions = 0;
    }
    int value = 0;
    explicit TrackedResult(int v) : value{v} { ++constructions; }
    TrackedResult(const TrackedResult &other) : value{other.value} { ++constructions; }
    TrackedResult(TrackedResult &&other) noexcept : value{other.value} { ++constructions; }
    TrackedResult &operator=(const TrackedResult &) = default;
    TrackedResult &operator=(TrackedResult &&) = default;
    ~TrackedResult() {
        ++destructions;
        value = -1;// poison, so a dangling reference is observable
    }
};
int TrackedResult::constructions = 0;
int TrackedResult::destructions = 0;

}// namespace

// ---- scheduler ----

// ---- event ----

// ---- counter (WaitGroup) ----

// ---- Future<T> ----

// ---- async (void return) ----

// ---- parallel ----

// ---- async_parallel ----

void reg_scheduler_worker_count() {

    "scheduler_worker_count"_test = [] {
        auto count = luisa::fiber::worker_thread_count();
        expect(count > 0u) << "worker_thread_count must be positive";
    };
}

void reg_event_manual() {

    "event_manual_mode"_test = [] {
        luisa::fiber::event evt;
        expect(!evt.test()) << "event should not be signalled initially";
        expect(!evt.is_signalled());

        evt.signal();
        expect(evt.test()) << "event should be signalled after signal()";
        expect(evt.is_signalled());

        // manual mode: test() doesn't clear the signal
        expect(evt.is_signalled()) << "manual event stays signalled after test()";

        evt.clear();
        expect(!evt.is_signalled()) << "event should be cleared after clear()";
    };
}

void reg_event_wait() {

    "event_signal_wait"_test = [] {
        luisa::fiber::event evt;

        // Signal from a scheduled task, wait on main fiber
        luisa::fiber::schedule([evt]() mutable {
            evt.signal();
        });
        evt.wait();
        expect(evt.is_signalled());
    };
}

void reg_event_auto_mode() {

    "event_auto_mode"_test = [] {
        luisa::fiber::event evt{luisa::fiber::event::Mode::Auto, false};
        expect(!evt.test());

        evt.signal();
        // In auto mode, test() returns true and clears the signal
        bool was_signalled = evt.test();
        expect(was_signalled);
        // After auto-clear, should not be signalled
        expect(!evt.is_signalled());
    };
}

void reg_counter_basic() {

    "counter_basic"_test = [] {
        luisa::fiber::counter c{3};

        std::atomic<int> completed{0};
        for (int i = 0; i < 3; ++i) {
            luisa::fiber::schedule([c, &completed]() mutable {
                completed.fetch_add(1, std::memory_order_relaxed);
                c.done();
            });
        }
        c.wait();
        expect(completed.load() == 3_i) << "all 3 tasks should have completed";
    };
}

void reg_future_basic() {

    "future_basic"_test = [] {
        luisa::fiber::Future<int> fut;
        expect(!fut.test()) << "future should not be signalled initially";
        expect(!fut.isSignalled());

        fut.signal(42);
        expect(fut.test());
        expect(fut.isSignalled());

        auto &val = fut.wait();
        expect(val == 42_i);
    };
}

void reg_future_async() {

    "future_from_async"_test = [] {
        auto fut = luisa::fiber::async([]() -> int {
            return 100;
        });
        auto &result = fut.wait();
        expect(result == 100_i);
    };
}

void reg_future_clear() {

    "future_clear"_test = [] {
        luisa::fiber::Future<int> fut;
        fut.signal(10);
        expect(fut.isSignalled());

        fut.clear();
        expect(!fut.isSignalled());
    };
}

void reg_future_signal_overwrite() {

    "future_signal_overwrite"_test = [] {
        luisa::fiber::Future<int> fut;
        fut.signal(1);
        expect(fut.wait() == 1_i);

        // Signal again overwrites the value
        fut.signal(2);
        expect(fut.wait() == 2_i);
    };
}

// wait() returns a reference to the published result. That reference has to stay
// valid until the last Future sharing the state is destroyed, even if the state is
// cleared or signalled again in the meantime; only results that were never handed
// out may be destroyed as soon as they are replaced.
void reg_future_result_lifetime() {

    "future_result_reference_stability"_test = [] {
        TrackedResult::reset();
        {
            luisa::fiber::Future<TrackedResult> future;
            future.signal(1);
            auto &first = future.wait();
            expect(first.value == 1_i);
            expect(&future.wait() == &first) << "wait() must return the same published object";

            future.signal(2);
            expect(first.value == 1_i) << "a reference from an earlier wait() was invalidated by signal()";
            auto &second = future.wait();
            expect(second.value == 2_i);
            expect(&second != &first) << "signal() must publish a new object";

            future.clear();
            expect(first.value == 1_i) << "clear() invalidated a reference returned by wait()";
            expect(second.value == 2_i) << "clear() invalidated a reference returned by wait()";
            expect(!future.isSignalled());
            expect(!future.test());

            future.signal(3);
            expect(first.value == 1_i) << "a later signal() invalidated a reference returned by wait()";
            expect(second.value == 2_i) << "a later signal() invalidated a reference returned by wait()";
            expect(future.wait().value == 3_i);
        }
        expect(TrackedResult::alive() == 0_i) << "every published result must be released with the future state";
    };

    "future_unobserved_result_released"_test = [] {
        TrackedResult::reset();
        {
            luisa::fiber::Future<TrackedResult> future;
            future.signal(1);
            auto &observed = future.wait();
            expect(TrackedResult::alive() == 1_i);

            // An unobserved result is released as soon as it is replaced: signalling
            // (or clearing) without waiting retains O(1) results, only the distinct
            // results that were actually handed out survive.
            const auto destroyed_before = TrackedResult::destructions;
            future.signal(2);
            future.signal(3);
            expect(TrackedResult::destructions == destroyed_before + 1)
                << "only the unobserved result may be destroyed while 2 is replaced by 3";
            expect(observed.value == 1_i) << "the observed result must still be alive";
            expect(future.wait().value == 3_i);
        }
        expect(TrackedResult::alive() == 0_i);
    };

    "future_clear_releases_unobserved_result"_test = [] {
        TrackedResult::reset();
        {
            luisa::fiber::Future<TrackedResult> future;
            future.signal(1);
            future.clear();
            expect(TrackedResult::destructions == 1_i) << "clear() must release a result nobody observed";
            expect(!future.isSignalled());
        }
        expect(TrackedResult::alive() == 0_i);
    };

    // A bounded number of signal() calls without any wait() must not accumulate
    // results: the state keeps at most the current one.
    "future_signal_without_wait_stays_bounded"_test = [] {
        TrackedResult::reset();
        {
            luisa::fiber::Future<TrackedResult> future;
            constexpr int signal_count = 1000;
            for (int i = 0; i < signal_count; ++i) {
                future.signal(i);
            }
            expect(TrackedResult::alive() == 1_i)
                << "signal() without wait() retained " << TrackedResult::alive() << " results";
            expect(future.wait().value == signal_count - 1) << "the last signalled value must be published";
        }
        expect(TrackedResult::alive() == 0_i);
    };

    "future_assignment_shares_state"_test = [] {
        luisa::fiber::Future<int> a;
        luisa::fiber::Future<int> b;
        a.signal(1);
        b.signal(2);

        a = b;// copy assignment: both futures now share b's state
        expect(a.wait() == 2_i) << "copy assignment must adopt the source state";
        expect(&a.wait() == &b.wait()) << "assigned futures must share the published state";

        luisa::fiber::Future<int> c;
        c = std::move(b);// move assignment
        expect(c.wait() == 2_i) << "move assignment must adopt the source state";

        a = luisa::fiber::Future<int>();// assigning a fresh future rebinds the state
        expect(!a.isSignalled());
        a.signal(3);
        expect(a.wait() == 3_i) << "a rebinding future must be usable again";
    };
}

// marl::Ticket::Queue and the marl pools are the primitives behind luisa::fiber.
// The checks below are single-threaded: they only exercise the ownership and
// ordering contracts (no cross-thread hand-over), so they cannot be flaky.
void reg_marl_ticket_queue() {

    "marl_ticket_queue_take_zero"_test = [] {
        marl::Ticket::Queue queue;
        int calls = 0;
        queue.take(0, [&](marl::Ticket &&) { ++calls; });
        expect(calls == 0) << "take(0) must not invoke the callback";

        // the queue must still be usable and ordered after a zero-count take
        auto first = queue.take();
        auto second = queue.take();
        first.wait();// the head ticket is already in the called state
        first.done();// done() on the head calls the next ticket
        second.wait();
        int dropped = 0;
        queue.take(3, [&](marl::Ticket &&) { ++dropped; });// immediate drops (implicit done)
        expect(dropped == 3) << "take(n) must invoke the callback once per ticket";
        second.done();
    };
}

void reg_marl_pool_immediate_drop() {

    "marl_pool_immediate_drop"_test = [] {
        // Dropping the loan inside the callback returns the item to the pool while
        // borrow() would otherwise hold the pool's own mutex (self-deadlock).
        marl::UnboundedPool<int> unbounded;
        int calls = 0;
        unbounded.borrow(4, [&](marl::Loan<int> &&) { ++calls; });
        expect(calls == 4) << "UnboundedPool::borrow() self-deadlocked or skipped an item";
        calls = 0;
        unbounded.borrow(4, [&](marl::Loan<int> &&loan) { *loan = calls++; });
        expect(calls == 4) << "the pool must be reusable after immediate drops";

        marl::BoundedPool<int, 4> bounded;
        calls = 0;
        bounded.borrow(4, [&](marl::Loan<int> &&) { ++calls; });
        bounded.borrow(4, [&](marl::Loan<int> &&) { ++calls; });
        expect(calls == 8) << "BoundedPool::borrow() self-deadlocked or skipped an item";

        // Preserve policy: items keep their state across immediate drops
        marl::BoundedPool<int, 2, marl::PoolPolicy::Preserve> preserve;
        preserve.borrow(2, [](marl::Loan<int> &&loan) { *loan = 7; });
        int sum = 0;
        preserve.borrow(2, [&](marl::Loan<int> &&loan) { sum += *loan; });
        expect(sum == 14) << "Preserve items lost their state across an immediate drop";
    };
}

void reg_async_void() {

    "async_void_return"_test = [] {
        std::atomic<bool> executed{false};
        auto evt = luisa::fiber::async([&executed]() {
            executed.store(true, std::memory_order_release);
        });
        evt.wait();
        expect(executed.load(std::memory_order_acquire)) << "async void lambda should have executed";
    };
}

void reg_parallel_basic() {

    "parallel_basic"_test = [] {
        constexpr uint32_t N = 1000;
        std::atomic<uint32_t> sum{0};
        luisa::fiber::parallel(N, [&sum](uint32_t i) {
            sum.fetch_add(i, std::memory_order_relaxed);
        });
        // sum of 0..999 = 999*1000/2 = 499500
        expect(sum.load() == 499500u);
    };
}

void reg_parallel_single_job() {

    "parallel_single_job"_test = [] {
        std::atomic<int> called{0};
        luisa::fiber::parallel(1u, [&called](uint32_t) {
            called.fetch_add(1, std::memory_order_relaxed);
        });
        expect(called.load() == 1_i);
    };
}

void reg_parallel_zero_jobs() {

    "parallel_zero_jobs"_test = [] {
        std::atomic<int> called{0};
        luisa::fiber::parallel(0u, [&called](uint32_t) {
            called.fetch_add(1, std::memory_order_relaxed);
        });
        expect(called.load() == 0_i) << "zero jobs should call lambda zero times";
    };
}

void reg_parallel_range() {

    "parallel_range_signature"_test = [] {
        // Test the (job_count, lambda(begin, end)) overload
        constexpr uint32_t N = 100;
        std::atomic<uint32_t> total_range{0};
        luisa::fiber::parallel(N, [&total_range](uint32_t begin, uint32_t end) {
            total_range.fetch_add(end - begin, std::memory_order_relaxed);
        });
        expect(total_range.load() == N);
    };
}

void reg_async_parallel() {

    "async_parallel_basic"_test = [] {
        constexpr uint32_t N = 500;
        std::atomic<uint32_t> sum{0};
        auto c = luisa::fiber::async_parallel(N, [&sum](uint32_t i) {
            sum.fetch_add(i, std::memory_order_relaxed);
        });
        c.wait();
        // sum of 0..499 = 499*500/2 = 124750
        expect(sum.load() == 124750u);
    };
}

void reg_async_parallel_with_counter() {

    "async_parallel_with_external_counter"_test = [] {
        constexpr uint32_t N = 200;
        std::atomic<uint32_t> count{0};
        luisa::fiber::counter c{0u};

        luisa::fiber::async_parallel(c, N, [&count](uint32_t) {
            count.fetch_add(1, std::memory_order_relaxed);
        });
        c.wait();
        expect(count.load() == N);
    };
}

int main(int argc, char *argv[]) {

    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    reg_scheduler_worker_count();
    reg_event_manual();
    reg_event_wait();
    reg_event_auto_mode();
    reg_counter_basic();
    reg_future_basic();
    reg_future_async();
    reg_future_clear();
    reg_future_signal_overwrite();
    reg_future_result_lifetime();
    reg_async_void();
    reg_parallel_basic();
    reg_parallel_single_job();
    reg_parallel_zero_jobs();
    reg_parallel_range();
    reg_async_parallel();
    reg_async_parallel_with_counter();
    reg_marl_ticket_queue();
    reg_marl_pool_immediate_drop();
    return 0;
}
