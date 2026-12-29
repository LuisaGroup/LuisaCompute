#include <luisa/core/stl/unordered_map.h>

#include <luisa/ast/type.h>
#include <luisa/core/logging.h>
#include <luisa/xir/function.h>
#include <luisa/xir/passes/scalar_evolution.h>

namespace luisa::compute::xir {

Function::Function(Module *parent_module, const Type *type) noexcept
    : Super{parent_module, type}, _arguments{this}, _basic_blocks{this},
      _lifetime_token{luisa::make_shared<uint8_t>(0u)} {
    detail::scev_register_function(this);
}

Function::~Function() noexcept {
    detail::scev_invalidate_function(this);
}

Argument *Function::create_argument(const Type *type, bool by_ref) noexcept {
    if (type->is_resource()) {
        LUISA_ASSERT(!by_ref, "Resource argument must not be passed by reference.");
        return create_resource_argument(type);
    }
    if (type->is_custom()) { return create_reference_argument(type); }
    return by_ref ? static_cast<Argument *>(create_reference_argument(type)) :
                    static_cast<Argument *>(create_value_argument(type));
}

ValueArgument *Function::create_value_argument(const Type *type) noexcept {
    LUISA_ASSERT(!type->is_resource(), "Resource argument must be created with create_resource_argument.");
    LUISA_ASSERT(!type->is_custom(), "Opaque argument must be created with create_reference_argument.");
    auto argument = luisa::make_managed<ValueArgument>(this, type);
    auto *result = static_cast<ValueArgument *>(_arguments.push_back(std::move(argument)));
    if (auto *definition = this->definition()) { definition->bump_ir_revision(); }
    return result;
}

ReferenceArgument *Function::create_reference_argument(const Type *type) noexcept {
    LUISA_ASSERT(!type->is_resource(), "Resource argument must be created with create_resource_argument.");
    auto argument = luisa::make_managed<ReferenceArgument>(this, type);
    auto *result = static_cast<ReferenceArgument *>(_arguments.push_back(std::move(argument)));
    if (auto *definition = this->definition()) { definition->bump_ir_revision(); }
    return result;
}

ResourceArgument *Function::create_resource_argument(const Type *type) noexcept {
    LUISA_ASSERT(type->is_resource(), "Resource argument must be created with create_resource_argument.");
    auto argument = luisa::make_managed<ResourceArgument>(this, type);
    auto *result = static_cast<ResourceArgument *>(_arguments.push_back(std::move(argument)));
    if (auto *definition = this->definition()) { definition->bump_ir_revision(); }
    return result;
}

BasicBlock *Function::create_basic_block() noexcept {
    auto block = luisa::make_managed<BasicBlock>(this);
    auto *result = _basic_blocks.push_back(std::move(block));
    if (auto *definition = this->definition()) { definition->bump_ir_revision(); }
    return result;
}

SentinelFunction::SentinelFunction(Module *parent_module) noexcept
    : Function{parent_module, nullptr} {}

DerivedFunctionTag SentinelFunction::derived_function_tag() const noexcept {
    LUISA_ERROR_WITH_LOCATION("Sentinel function should not be used.");
}

void FunctionDefinition::set_body_block(BasicBlock *block) noexcept {
    LUISA_DEBUG_ASSERT(block != nullptr, "Invalid body block.");
    block->_set_parent_function(this);
    _body_block = block;
    bump_ir_revision();
}

BasicBlock *FunctionDefinition::create_body_block(bool overwrite_existing) noexcept {
    LUISA_ASSERT(_body_block == nullptr || overwrite_existing, "Body block already exists.");
    auto new_block = create_basic_block();
    set_body_block(new_block);
    return new_block;
}

RasterStageFunction::RasterStageFunction(Module *parent_module, const Type *ret_type,
                                         RasterStage stage) noexcept
    : Super{parent_module, ret_type}, _stage{stage} {}

namespace detail {

// NOTE: iterative explicit-stack DFS (instead of recursion) to avoid deep
// stack usage on the 1 MB default Windows thread stack for large kernels.
// The visitation order is identical to the former recursive implementations.
void traverse_basic_block_pre_order(luisa::unordered_set<BasicBlock *> &visited, BasicBlock *block,
                                    void *visit_ctx, void (*visit)(void *, BasicBlock *)) noexcept {
    if (block == nullptr) { return; }
    luisa::vector<BasicBlock *> stack;
    stack.emplace_back(block);
    luisa::vector<BasicBlock *> successors;
    while (!stack.empty()) {
        auto *curr = stack.back();
        stack.pop_back();
        if (!visited.emplace(curr).second) { continue; }
        visit(visit_ctx, curr);
        if (!curr->is_terminated()) { continue; }
        successors.clear();
        auto *terminator = curr->terminator();
        for (auto *use : terminator->operand_uses()) {
            if (auto *v = use->value(); v != nullptr && v->isa<BasicBlock>()) {
                successors.emplace_back(static_cast<BasicBlock *>(v));
            }
        }
        for (auto it = successors.rbegin(); it != successors.rend(); ++it) {
            stack.emplace_back(*it);
        }
    }
}

void traverse_basic_block_post_order(luisa::unordered_set<BasicBlock *> &visited, BasicBlock *block,
                                     void *visit_ctx, void (*visit)(void *, BasicBlock *)) noexcept {
    if (block == nullptr) { return; }
    struct Frame {
        BasicBlock *block;
        bool expanded;
    };
    luisa::vector<Frame> stack;
    stack.emplace_back(Frame{block, false});
    luisa::vector<BasicBlock *> successors;
    while (!stack.empty()) {
        auto frame = stack.back();
        stack.pop_back();
        if (frame.expanded) {
            visit(visit_ctx, frame.block);
            continue;
        }
        if (!visited.emplace(frame.block).second) { continue; }
        stack.emplace_back(Frame{frame.block, true});
        if (!frame.block->is_terminated()) { continue; }
        successors.clear();
        auto *terminator = frame.block->terminator();
        for (auto *use : terminator->operand_uses()) {
            if (auto *v = use->value(); v != nullptr && v->isa<BasicBlock>()) {
                successors.emplace_back(static_cast<BasicBlock *>(v));
            }
        }
        for (auto it = successors.rbegin(); it != successors.rend(); ++it) {
            stack.emplace_back(Frame{*it, false});
        }
    }
}

}// namespace detail

void FunctionDefinition::_traverse_basic_block_pre_order(BasicBlock *block, void *visit_ctx,
                                                         void (*visit)(void *, BasicBlock *)) noexcept {
    luisa::unordered_set<BasicBlock *> visited;
    detail::traverse_basic_block_pre_order(visited, block, visit_ctx, visit);
}

void FunctionDefinition::_traverse_basic_block_post_order(BasicBlock *block, void *visit_ctx, void (*visit)(void *, BasicBlock *)) noexcept {
    luisa::unordered_set<BasicBlock *> visited;
    detail::traverse_basic_block_post_order(visited, block, visit_ctx, visit);
}

void FunctionDefinition::_traverse_basic_block_reverse_pre_order(BasicBlock *block, void *visit_ctx, void (*visit)(void *, BasicBlock *)) noexcept {
    luisa::vector<BasicBlock *> stack;
    _traverse_basic_block_pre_order(block, &stack, [](void *ctx, BasicBlock *bb) noexcept {
        static_cast<luisa::vector<BasicBlock *> *>(ctx)->emplace_back(bb);
    });
    for (auto iter = stack.rbegin(); iter != stack.rend(); ++iter) {
        visit(visit_ctx, *iter);
    }
}

void FunctionDefinition::_traverse_basic_block_reverse_post_order(BasicBlock *block, void *visit_ctx, void (*visit)(void *, BasicBlock *)) noexcept {
    luisa::vector<BasicBlock *> stack;
    _traverse_basic_block_post_order(block, &stack, [](void *ctx, BasicBlock *bb) noexcept {
        static_cast<luisa::vector<BasicBlock *> *>(ctx)->emplace_back(bb);
    });
    for (auto iter = stack.rbegin(); iter != stack.rend(); ++iter) {
        visit(visit_ctx, *iter);
    }
}

KernelFunction::KernelFunction(Module *parent_module, luisa::uint3 block_size) noexcept
    : Super{parent_module}, _block_size{}, _subgroup_config{} { set_block_size(block_size); }

bool KernelFunction::is_valid_block_size(luisa::uint3 size) noexcept {
    constexpr auto max_thread_count = uint64_t{1024u};
    if (size.x == 0u || size.y == 0u || size.z == 0u ||
        size.x > max_thread_count || size.y > max_thread_count ||
        size.z > max_thread_count) {
        return false;
    }
    auto thread_count = static_cast<uint64_t>(size.x) * size.y * size.z;
    return thread_count >= 32u && thread_count <= max_thread_count &&
           thread_count % 32u == 0u;
}

void KernelFunction::set_block_size(luisa::uint3 size) noexcept {
    LUISA_ASSERT(is_valid_block_size(size),
                 "Invalid block size: {}.", size);
    _block_size = {size.x, size.y, size.z};
}

luisa::uint3 KernelFunction::block_size() const noexcept {
    return luisa::make_uint3(_block_size[0], _block_size[1], _block_size[2]);
}

void KernelFunction::set_subgroup_config(SubgroupConfig config) noexcept {
    LUISA_ASSERT(is_valid_subgroup_config(config),
                 "Invalid subgroup configuration: mode={}, min={}, max={}, preferred={}, require_full_subgroups={}.",
                 static_cast<uint32_t>(config.mode), config.min_lanes,
                 config.max_lanes, config.preferred_lanes,
                 config.require_full_subgroups);
    _subgroup_config = config;
}

luisa::optional<uint8_t> KernelFunction::allowed_warp_size() const noexcept {
    if (auto size = _subgroup_config.single_lane_count(); size != 0u) {
        return size;
    }
    return luisa::nullopt;
}

}// namespace luisa::compute::xir
