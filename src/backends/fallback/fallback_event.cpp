#include "fallback_event.h"

#include <chrono>
#include <thread>

namespace luisa::compute::fallback {

void FallbackEvent::signal(uint64_t value) noexcept {
    auto current = _value.load(std::memory_order_acquire);
    while (current < value &&
           !_value.compare_exchange_weak(
               current, value, std::memory_order_release,
               std::memory_order_acquire)) {}
}

void FallbackEvent::wait(uint64_t value) const noexcept {
    while (!is_completed(value)) {
        using namespace std::chrono_literals;
        std::this_thread::sleep_for(50us);
    }
}

}// namespace luisa::compute::fallback
