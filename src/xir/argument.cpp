#include <luisa/core/logging.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/function.h>

namespace luisa::compute::xir {

namespace {
void bump_argument_parent_revision(Argument *arg) noexcept {
    if (arg == nullptr) { return; }
    auto *function = arg->parent_function();
    if (function == nullptr) { return; }
    if (auto *definition = function->definition()) {
        definition->bump_ir_revision();
    }
}
}// namespace

Argument *Argument::insert_before_self(ManagedPtr<Argument> node) noexcept {
    auto *p = Super::insert_before_self(std::move(node));
    bump_argument_parent_revision(this);
    bump_argument_parent_revision(p);
    return p;
}

ManagedPtr<Argument> Argument::remove_self() noexcept {
    bump_argument_parent_revision(this);
    return Super::remove_self();
}

SentinelArgument::SentinelArgument(Function *parent_function) noexcept
    : Argument{parent_function, nullptr} {}

DerivedArgumentTag SentinelArgument::derived_argument_tag() const noexcept {
    LUISA_ERROR_WITH_LOCATION("Sentinel argument should not be used.");
}

}// namespace luisa::compute::xir
