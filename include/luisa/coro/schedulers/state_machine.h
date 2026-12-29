#pragma once

#include <utility>

#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/detail/register_spawn.h>
#include <luisa/dsl/coro_frame.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace luisa::compute::coro {

struct StateMachineCoroSchedulerConfig {
    uint3 block_size = luisa::make_uint3(128, 1, 1);
    bool shared_memory = false;
    bool shared_memory_soa = true;
    ShaderOption shader_option{};
};

template<typename... Args>
class StateMachineCoroScheduler : public CoroScheduler<Args...> {

public:
    using Coro = Coroutine<void(Args...)>;
    using Config = StateMachineCoroSchedulerConfig;

private:
    Shader3D<Args...> _shader;

    void _create_shader(Device &device, const Coro &coroutine, const Config &config) noexcept {
        Kernel3D kernel = [&coroutine, &config](Var<Args>... args) noexcept {
            set_block_size(config.block_size);
            auto frame = coroutine.instantiate(dispatch_id());
            frame.target_token = 0u;
            coroutine[0u](frame, args...);
            const auto &graph = coroutine.graph();
            if (graph.spawn_edge_count() == 0u) {
                $while (!frame.is_terminated()) {
                    // A token identifies exactly one continuation. Preserve that
                    // exclusivity in the shader CFG instead of encoding it as a
                    // sequence of correlated independent `if`s. Besides avoiding
                    // O(N) predicate evaluation, the switch keeps continuation-
                    // local opaque objects (notably Vulkan ray queries) inside a
                    // region where their initialization structurally dominates
                    // every use.
                    auto dispatch = switch_(frame.target_token);
                    for (size_t i = 1u; i < coroutine.subroutine_count(); ++i) {
                        dispatch = std::move(dispatch).case_(
                            coroutine.trigger_token(i), [&, i] {
                            coroutine[i](frame, args...);
                        });
                    }
                    std::move(dispatch).default_([] {});
                };
            } else {
                $while (!frame.is_terminated()) {
                    auto dispatch = switch_(frame.target_token);
                    for (size_t i = 1u; i < coroutine.subroutine_count(); ++i) {
                        const auto &n = graph.node(i);
                        if (n.domain_id != 0u ||
                            n.role != CoroGraph::Node::Role::continuation) {
                            continue;
                        }
                        const CoroGraph::SpawnEdge *matched_se = nullptr;
                        for (size_t se_i = 0u; se_i < graph.spawn_edge_count(); ++se_i) {
                            const auto &se = graph.spawn_edge(se_i);
                            if (se.parent_domain_id == 0u &&
                                se.after_spawn_node_index == n.index) {
                                matched_se = &se;
                                break;
                            }
                        }
                        dispatch = std::move(dispatch).case_(
                            static_cast<uint>(n.token), [&, i, matched_se] {
                                if (matched_se != nullptr) {
                                    detail::run_register_spawn_jobs<Coro, Args...>(
                                        coroutine,
                                        static_cast<size_t>(matched_se - graph.spawn_edges().data()),
                                        frame, args...);
                                }
                                coroutine[i](frame, args...);
                            });
                    }
                    std::move(dispatch).default_([] {});
                };
            }
        };
        if (kernel.function()->name().empty()) {
            kernel.function()->set_name("state_machine");
        }
        _shader = detail::coro_scheduler_label_shader(
            device.compile(
                kernel,
                detail::coro_scheduler_shader_option(
                    config.shader_option, "state_machine")),
            "state_machine");
    }

    void _dispatch(Stream &stream, uint3 dispatch_size,
                   compute::detail::prototype_to_shader_invocation_t<Args>... args) noexcept override {
        stream << _shader(args...).dispatch(dispatch_size);
    }

public:
    [[nodiscard]] static CoroSchedulerDeviceMemoryUsage
    quote_device_memory(const Coro &, const Config & = Config{}) noexcept {
        return {};
    }
    [[nodiscard]] CoroSchedulerDeviceMemoryUsage
    device_memory_usage() const noexcept override {
        return {};
    }
    [[nodiscard]] CoroSchedulerDeviceMemoryUsage
    planned_device_memory_usage() const noexcept override {
        return {};
    }

    StateMachineCoroScheduler(Device &device, const Coro &coro, const Config &config) noexcept {
        _create_shader(device, coro, config);
    }
    StateMachineCoroScheduler(Device &device, const Coro &coro) noexcept
        : StateMachineCoroScheduler{device, coro, Config{}} {}
};

template<typename... Args>
StateMachineCoroScheduler(Device &, const Coroutine<void(Args...)> &)
    -> StateMachineCoroScheduler<Args...>;

template<typename... Args>
StateMachineCoroScheduler(Device &, const Coroutine<void(Args...)> &,
                          const StateMachineCoroSchedulerConfig &)
    -> StateMachineCoroScheduler<Args...>;

}// namespace luisa::compute::coro
