#pragma once
#include <volk.h>
#include <atomic>
#include <mutex>

namespace lc::vk {

namespace detail {
// Pipeline and pipeline-layout destruction can retire concurrently on the
// stream worker and the shader-owning thread. Keep the native calls ordered:
// the Vulkan loader/validation path does not reliably tolerate that overlap.
[[nodiscard]] inline std::mutex &pipeline_destruction_mutex() noexcept {
    static std::mutex mutex;
    return mutex;
}
}// namespace detail

class Device;

// Reference-counted VkPipeline.
// Both ComputeShader and RayTracingShader share this pattern:
// their pipelines must outlive any command buffer that references them.
//
// The pipeline *cache* is deliberately not owned here any more (plan P1.3): the
// `VkPipelineCache` belongs to the Device, is shared by every DSL shader and is
// destroyed exactly once by `Device::~Device`. A `PipelineRef` only keeps the
// pipeline alive, so a shader (or a retired command buffer) that releases the
// last reference can never destroy the device cache underneath a live device.
//
// Usage:
//   PipelineRef *ref = PipelineRef::create(device, pipeline);
//   ref->retain();  // on dispatch into a command buffer
//   ref->release(); // when the command buffer completes, or shader destruction
struct PipelineRef {

    VkPipeline pipeline{VK_NULL_HANDLE};
    VkRenderPass render_pass{VK_NULL_HANDLE};
    VkDevice device{};
    VkAllocationCallbacks const *alloc_callbacks{};
    std::atomic<uint32_t> ref_count{1u};

    static PipelineRef *create(VkDevice device,
                               VkPipeline pipeline,
                               VkAllocationCallbacks const *alloc_callbacks) noexcept {
        auto ptr = new PipelineRef{};
        ptr->pipeline = pipeline;
        ptr->device = device;
        ptr->alloc_callbacks = alloc_callbacks;
        ptr->ref_count.store(1u, std::memory_order_relaxed);
        return ptr;
    }

    void retain() noexcept {
        ref_count.fetch_add(1u, std::memory_order_relaxed);
    }

    void release() noexcept {
        if (ref_count.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            do_destroy();
            delete this;
        }
    }

private:
    PipelineRef() noexcept = default;
    ~PipelineRef() noexcept = default;

    void do_destroy() noexcept {
        std::lock_guard lock{detail::pipeline_destruction_mutex()};
        if (pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, pipeline, alloc_callbacks);
            pipeline = VK_NULL_HANDLE;
        }
        if (render_pass != VK_NULL_HANDLE) {
            vkDestroyRenderPass(device, render_pass, alloc_callbacks);
        }
        // No vkDestroyPipelineCache here: see the note at the top of this file.
    }
};

// Movable, non-trivially-destructible holder for use with
// CommandBufferState::dispose_after_flush (which requires a type
// with a non-trivial destructor).
struct PipelineRefHolder {
    PipelineRef *ref{nullptr};

    explicit PipelineRefHolder(PipelineRef *r) noexcept
        : ref{r} {
        if (ref) { ref->retain(); }
    }

    PipelineRefHolder(const PipelineRefHolder &other) noexcept
        : ref{other.ref} {
        if (ref) { ref->retain(); }
    }

    PipelineRefHolder(PipelineRefHolder &&other) noexcept
        : ref{other.ref} {
        other.ref = nullptr;
    }

    ~PipelineRefHolder() noexcept {
        if (ref) { ref->release(); }
    }

    PipelineRefHolder &operator=(const PipelineRefHolder &) = delete;
    PipelineRefHolder &operator=(PipelineRefHolder &&) = delete;
};

}// namespace lc::vk
