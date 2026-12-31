#pragma once

#if defined(__linux__)

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <luisa/runtime/rhi/device_memory_info.h>

namespace luisa::compute::detail {

namespace linux_mem_detail {

[[nodiscard]] inline bool parse_u64(std::string_view text, uint64_t &out) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1u);
    }
    while (!text.empty() &&
           (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '\t')) {
        text.remove_suffix(1u);
    }
    if (text.empty()) { return false; }
    uint64_t value{};
    const auto *begin = text.data();
    const auto *end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end) { return false; }
    out = value;
    return true;
}

[[nodiscard]] inline std::optional<uint64_t> read_u64_file(const char *path) noexcept {
    std::FILE *file = std::fopen(path, "r");
    if (!file) { return std::nullopt; }
    char buf[128]{};
    const auto n = std::fread(buf, 1u, sizeof(buf) - 1u, file);
    std::fclose(file);
    if (n == 0u) { return std::nullopt; }
    uint64_t value{};
    if (!parse_u64(std::string_view{buf, n}, value)) { return std::nullopt; }
    return value;
}

[[nodiscard]] inline std::optional<uint64_t> read_key_u64_file(
    const char *path, std::string_view key, uint64_t scale = 1u) noexcept {
    std::FILE *file = std::fopen(path, "r");
    if (!file) { return std::nullopt; }
    char line[256]{};
    std::optional<uint64_t> result;
    while (std::fgets(line, sizeof(line), file)) {
        std::string_view sv{line};
        if (!sv.starts_with(key)) { continue; }
        sv.remove_prefix(key.size());
        if (sv.empty() || (sv.front() != ' ' && sv.front() != '\t')) { continue; }
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) {
            sv.remove_prefix(1u);
        }
        size_t end_pos = 0u;
        while (end_pos < sv.size() && sv[end_pos] >= '0' && sv[end_pos] <= '9') {
            ++end_pos;
        }
        uint64_t value{};
        if (end_pos > 0u && parse_u64(sv.substr(0u, end_pos), value)) {
            const auto max_u64 = (std::numeric_limits<uint64_t>::max)();
            result = (scale > 1u && value > max_u64 / scale) ? max_u64 : (value * scale);
            break;
        }
    }
    std::fclose(file);
    return result;
}

[[nodiscard]] inline std::optional<uint64_t> query_proc_meminfo_available() noexcept {
    if (auto avail = read_key_u64_file("/proc/meminfo", "MemAvailable:", 1024ull)) {
        return avail;
    }
    auto mem_free = read_key_u64_file("/proc/meminfo", "MemFree:", 1024ull);
    if (!mem_free) { return std::nullopt; }
    const auto buffers = read_key_u64_file("/proc/meminfo", "Buffers:", 1024ull).value_or(0ull);
    const auto cached = read_key_u64_file("/proc/meminfo", "Cached:", 1024ull).value_or(0ull);
    const auto max_u64 = (std::numeric_limits<uint64_t>::max)();
    auto sum = *mem_free;
    sum = (buffers > max_u64 - sum) ? max_u64 : (sum + buffers);
    sum = (cached > max_u64 - sum) ? max_u64 : (sum + cached);
    return sum;
}

inline void tighten_cgroup_v2_dir(const std::string &dir, std::optional<uint64_t> &best) noexcept {
    auto max_bytes = read_u64_file((dir + "/memory.max").c_str());
    if (!max_bytes) { return; }
    auto cur_bytes = read_u64_file((dir + "/memory.current").c_str());
    if (!cur_bytes) { return; }
    // Subtract reclaimable inactive page cache so heavy file I/O does not look like OOM.
    const auto inactive_file =
        read_key_u64_file((dir + "/memory.stat").c_str(), "inactive_file").value_or(uint64_t{0});
    const uint64_t working_set = *cur_bytes > inactive_file ? (*cur_bytes - inactive_file) : uint64_t{0};
    const uint64_t avail = *max_bytes > working_set ? (*max_bytes - working_set) : uint64_t{0};
    best = best ? std::min<uint64_t>(*best, avail) : std::optional<uint64_t>{avail};
}

inline void tighten_cgroup_v1_dir(const std::string &dir, std::optional<uint64_t> &best) noexcept {
    auto limit_bytes = read_u64_file((dir + "/memory.limit_in_bytes").c_str());
    // Unlimited cgroup v1 nodes report a sentinel near INT64_MAX.
    if (!limit_bytes || *limit_bytes >= (1ull << 60u)) { return; }
    auto usage_bytes = read_u64_file((dir + "/memory.usage_in_bytes").c_str());
    if (!usage_bytes) { return; }
    const auto stat_path = dir + "/memory.stat";
    const auto inactive_file =
        read_key_u64_file(stat_path.c_str(), "total_inactive_file")
            .value_or(read_key_u64_file(stat_path.c_str(), "inactive_file").value_or(uint64_t{0}));
    const uint64_t working_set = *usage_bytes > inactive_file ? (*usage_bytes - inactive_file) : uint64_t{0};
    const uint64_t avail = *limit_bytes > working_set ? (*limit_bytes - working_set) : uint64_t{0};
    best = best ? std::min<uint64_t>(*best, avail) : std::optional<uint64_t>{avail};
}

inline void walk_cgroup_hierarchy(const std::string &mount_root,
                                  std::string rel_path,
                                  bool is_v2,
                                  std::optional<uint64_t> &best) noexcept {
    while (!rel_path.empty() && rel_path.back() == '/') {
        rel_path.pop_back();
    }
    for (;;) {
        const auto dir = rel_path.empty() ? mount_root : (mount_root + rel_path);
        if (is_v2) {
            tighten_cgroup_v2_dir(dir, best);
        } else {
            tighten_cgroup_v1_dir(dir, best);
        }
        if (rel_path.empty()) { break; }
        const auto slash = rel_path.rfind('/');
        if (slash == std::string::npos || slash == 0u) {
            rel_path.clear();
        } else {
            rel_path.resize(slash);
        }
    }
}

[[nodiscard]] inline std::optional<uint64_t> query_cgroup_available() noexcept {
    std::optional<uint64_t> best;
    std::FILE *file = std::fopen("/proc/self/cgroup", "r");
    if (!file) { return best; }
    char line[512]{};
    bool checked_v2 = false;
    bool checked_v1 = false;
    while (std::fgets(line, sizeof(line), file)) {
        std::string_view sv{line};
        while (!sv.empty() && (sv.back() == '\n' || sv.back() == '\r')) {
            sv.remove_suffix(1u);
        }
        const auto c1 = sv.find(':');
        if (c1 == std::string_view::npos) { continue; }
        const auto c2 = sv.find(':', c1 + 1u);
        if (c2 == std::string_view::npos) { continue; }
        const auto controllers = sv.substr(c1 + 1u, c2 - c1 - 1u);
        const auto rel = sv.substr(c2 + 1u);
        if (sv.substr(0u, c1) == "0" && controllers.empty()) {
            checked_v2 = true;
            walk_cgroup_hierarchy("/sys/fs/cgroup", std::string{rel}, true, best);
        } else if (controllers == "memory" ||
                   controllers.find(",memory,") != std::string_view::npos ||
                   controllers.starts_with("memory,") ||
                   controllers.ends_with(",memory")) {
            checked_v1 = true;
            walk_cgroup_hierarchy("/sys/fs/cgroup/memory", std::string{rel}, false, best);
        }
    }
    std::fclose(file);
    if (!checked_v2) { tighten_cgroup_v2_dir("/sys/fs/cgroup", best); }
    if (!checked_v1) { tighten_cgroup_v1_dir("/sys/fs/cgroup/memory", best); }
    return best;
}

}// namespace linux_mem_detail

[[nodiscard]] inline std::optional<uint64_t> query_linux_system_available_bytes() noexcept {
    auto avail = linux_mem_detail::query_proc_meminfo_available();
    if (auto cg_avail = linux_mem_detail::query_cgroup_available()) {
        avail = avail ? std::min(*avail, *cg_avail) : cg_avail;
    }
    rlimit as_limit{};
    if (getrlimit(RLIMIT_AS, &as_limit) == 0 && as_limit.rlim_cur != RLIM_INFINITY) {
        const uint64_t vm_size =
            linux_mem_detail::read_key_u64_file("/proc/self/status", "VmSize:", 1024ull)
                .value_or(uint64_t{0});
        const uint64_t as_avail =
            as_limit.rlim_cur > vm_size ? static_cast<uint64_t>(as_limit.rlim_cur - vm_size) : uint64_t{0};
        avail = avail ? std::min<uint64_t>(*avail, as_avail) : std::optional<uint64_t>{as_avail};
    }
    return avail;
}

// Linux counterpart to query_dxgi_memory(). Preserves any heap budgets already
// reported by the native API (e.g. Vulkan VK_EXT_memory_budget) and fills in
// system RAM availability plus CUDA/HIP local and non-local budgets.
inline void query_linux_memory(DeviceMemoryInfo &out,
                               uint64_t pinned_host_usage_bytes = 0u) noexcept {
    if (!out.system_available_bytes) {
        out.system_available_bytes = query_linux_system_available_bytes();
    }
    if (!out.local_budget_bytes && !out.local_usage_bytes &&
        out.total_bytes && out.free_bytes) {
        out.local_budget_bytes = *out.total_bytes;
        out.local_usage_bytes =
            *out.total_bytes - std::min(*out.total_bytes, *out.free_bytes);
    }
    if (out.discrete_host_mapping.value_or(0u) != 0u && out.system_available_bytes) {
        const auto sys_avail = *out.system_available_bytes;
        if (!out.nonlocal_free_bytes) {
            out.nonlocal_free_bytes = sys_avail;
        }
        if (!out.nonlocal_budget_bytes && !out.nonlocal_usage_bytes) {
            out.nonlocal_usage_bytes = pinned_host_usage_bytes;
            const auto max_u64 = (std::numeric_limits<uint64_t>::max)();
            out.nonlocal_budget_bytes =
                (pinned_host_usage_bytes > max_u64 - sys_avail)
                    ? max_u64
                    : (pinned_host_usage_bytes + sys_avail);
        }
    }
}

}// namespace luisa::compute::detail

#endif
