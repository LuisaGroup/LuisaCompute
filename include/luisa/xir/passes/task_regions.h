#pragma once

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

namespace luisa::compute::xir {

class BasicBlock;
class FunctionDefinition;
class TaskGroupTerminator;

struct TaskRegionGroup {
    const TaskGroupTerminator *group{nullptr};
    // Includes nested work and token-only resumes, excludes the continuation.
    luisa::vector<luisa::vector<const BasicBlock *>> tasks;
};

struct TaskRegions {
    luisa::vector<TaskRegionGroup> groups;
    luisa::string_view error;
    [[nodiscard]] bool succeeded() const noexcept { return error.empty(); }
};

[[nodiscard]] LUISA_XIR_API TaskRegions collect_task_regions(const FunctionDefinition *def) noexcept;

}// namespace luisa::compute::xir
