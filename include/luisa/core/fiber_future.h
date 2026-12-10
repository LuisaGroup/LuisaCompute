#pragma once

#include <marl/conditionvariable.h>
#include <marl/containers.h>
#include <marl/export.h>
#include <marl/memory.h>

#include <luisa/core/stl/type_traits.h>
#include <luisa/core/concepts.h>
#include <luisa/core/stl/memory.h>

namespace luisa::fiber {

// Future is a synchronization primitive used to block until a signal is raised.
//
// wait() returns a reference to the published result. That reference stays valid
// until the last Future sharing the same state is destroyed, even if the state is
// cleared or signalled again in the meantime: replacing a result that was handed
// out by wait() retains the result object instead of destroying it.
template<typename T>
class Future {
public:
    explicit Future(marl::Allocator *allocator = marl::Allocator::Default);
    template<typename... Args>
        requires(luisa::is_constructible_v<T, Args && ...>)
    void signal(Args &&...) const;

    // clear() clears the signaled state.
    // A result that has not been handed out by wait() is destroyed by clear(); a
    // result that was returned by an earlier wait() is retained so that the
    // returned reference stays valid.
    void clear() const;

    // wait() blocks until the event is signaled.
    // The returned reference points to the object published by the signal() call
    // that satisfied this wait(). It stays valid until the last Future sharing
    // the same state is destroyed, even if the state is cleared or signalled
    // again in the meantime.
    [[nodiscard]] T &wait() const;

    // test() returns true if a result has been published (signalled) and not
    // cleared, otherwise false.
    // The result is not consumed: test() is equivalent to isSignalled() (there
    // is no Auto-reset mode for Future).
    [[nodiscard]] bool test() const;

    // isSignalled() returns true if a result has been published (signalled) and
    // not cleared, otherwise false. Equivalent to test().
    // Note: No lock is held after bool() returns, so the state may immediately
    // change after returning. Use with caution.
    [[nodiscard]] bool isSignalled() const;
    Future(Future const &) = default;
    Future(Future &&) = default;
    // `shared` is no longer const, so the defaulted assignments are all that is
    // needed (the previous destroy_at()/construct_at() dance existed only to work
    // around the const member).
    Future &operator=(Future const &) = default;
    Future &operator=(Future &&) noexcept = default;

private:
    struct Shared {
        explicit Shared(marl::Allocator *allocator);
        template<typename... Args>
        void signal(Args &&...args);
        T &wait();
        void clear();
        // retireCurrentLocked() takes the current result out of `current`:
        // - if the result was handed out by wait(), the owning pointer is moved
        //   into `retired` (the result object itself does not move, so the
        //   reference handed out by wait() stays valid until this state dies),
        // - otherwise the owning pointer is returned to the caller, which
        //   destroys the result outside of the lock.
        // Returns nullptr if there is no result to destroy.
        [[nodiscard]] marl::Allocator::unique_ptr<T> retireCurrentLocked();

        // Result owns a published result object. The object lives on the heap so
        // that moving the owning pointer never moves the object.
        using Result = marl::Allocator::unique_ptr<T>;

        marl::mutex mutex;
        marl::ConditionVariable cv;
        marl::Allocator *const allocator;
        // current is the current result, or nullptr if this future has not been
        // signalled or has been cleared.
        Result current;
        // currentReferenced is set once the current result has been handed out by
        // wait(). From then on the result may be referenced by the caller for an
        // arbitrary amount of time, so replacing it must not destroy it.
        bool currentReferenced = false;
        // retired holds the results that were handed out by wait() and then
        // replaced. They are released when this state is destroyed. Results that
        // were never handed out are destroyed as soon as they are replaced, so
        // signalling (or clearing) without waiting retains O(1) results: only the
        // distinct results actually observed through wait() are retained.
        marl::containers::vector<Result, 1> retired;
    };
    using SharedPtr = decltype(std::declval<marl::Allocator>().make_shared<Shared>(std::declval<marl::Allocator *>()));
    SharedPtr shared;
};
template<typename T>
inline Future<T>::Shared::Shared(marl::Allocator *allocator)
    : cv(allocator), allocator(allocator), retired(allocator) {}

template<typename T>
inline T &Future<T>::Shared::wait() {
    marl::lock lock(mutex);
    cv.wait(lock, [&] { return current != nullptr; });
    // The caller may keep this reference for as long as it likes: from now on,
    // replacing the current result has to retain (not destroy) it.
    currentReferenced = true;
    return *current;
}

template<typename T>
inline typename Future<T>::Shared::Result Future<T>::Shared::retireCurrentLocked() {
    Result replaced = std::move(current);
    if (currentReferenced) {
        // A caller may still be using *current: keep the object (not the pointer)
        // alive until this state is destroyed.
        if (replaced != nullptr) { retired.emplace_back(std::move(replaced)); }
    }
    currentReferenced = false;
    return replaced;
}

template<typename T>
inline Future<T>::Future(marl::Allocator *allocator /* = marl::Allocator::Default */)
    : shared(allocator->make_shared<Shared>(allocator)) {}

template<typename T>
template<typename... Args>
    requires(luisa::is_constructible_v<T, Args && ...>)
inline void Future<T>::signal(Args &&...args) const {
    shared->signal(std::forward<Args>(args)...);
}

template<typename T>
template<typename... Args>
inline void Future<T>::Shared::signal(Args &&...args) {
    // Construct the new result before taking the lock: this runs user code (a
    // constructor of T) which must not be able to re-enter this state.
    Result next = allocator->make_unique<T>(std::forward<Args>(args)...);
    // A result that was never handed out by wait() is destroyed here, outside of
    // the lock.
    Result garbage;
    {
        marl::lock lock(mutex);
        garbage = retireCurrentLocked();
        current = std::move(next);
        cv.notify_all();
    }
}

template<typename T>
inline void Future<T>::Shared::clear() {
    // An unobserved result is destroyed here, outside of the lock; an observed
    // one is retained by retireCurrentLocked() so that references stay valid.
    Result garbage;
    {
        marl::lock lock(mutex);
        garbage = retireCurrentLocked();
    }
}

template<typename T>
inline void Future<T>::clear() const {
    shared->clear();
}

template<typename T>
inline T &Future<T>::wait() const {
    return shared->wait();
}

template<typename T>
inline bool Future<T>::test() const {
    marl::lock lock(shared->mutex);
    return shared->current != nullptr;
}

template<typename T>
inline bool Future<T>::isSignalled() const {
    marl::lock lock(shared->mutex);
    return shared->current != nullptr;
}

}// namespace luisa::fiber
