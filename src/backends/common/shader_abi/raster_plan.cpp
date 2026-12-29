#include "raster_plan.h"
#include <algorithm>
#include <luisa/ast/statement.h>
#include <luisa/ast/type_registry.h>
#include "binding_to_arg.h"
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/hash.h>
#include <luisa/core/stl/unordered_map.h>

namespace lc::raster {
namespace {

[[nodiscard]] bool valid_format(PixelFormat format) noexcept {
    return format <= PixelFormat::RGBA32F || format == PixelFormat::R10G10B10A2UInt ||
           format == PixelFormat::R10G10B10A2UNorm;
}

[[nodiscard]] bool is_stage_value(const Type *type) noexcept {
    if (type == nullptr || !type->is_scalar_or_vector()) { return false; }
    if (type->is_vector()) {
        if (type->dimension() > 4u) { return false; }
        type = type->element();
    }
    return type->is_float32() || type->is_float16() || type->is_int32() || type->is_uint32();
}

[[nodiscard]] bool valid_stage(Function stage) noexcept {
    return stage && stage.tag() == Function::Tag::RASTER_STAGE && !stage.arguments().empty() &&
           stage.arguments().size() == stage.bound_arguments().size() &&
           luisa::holds_alternative<luisa::monostate>(stage.bound_arguments().front());
}

// These operations have no AST-to-XIR representation. Reject them before
// entering the translator, including uses inside a nested callable.
[[nodiscard]] bool has_no_lowering(CallOp op) noexcept {
    switch (canonical_bindless_resource_call(op)) {
        case CallOp::ADDRESS_OF:
        case CallOp::BINDLESS_BUFFER_TYPE:
        case CallOp::ASYNC_COPY:
        case CallOp::PIPELINE_COMMIT:
        case CallOp::PIPELINE_WAIT_PRIOR:
        case CallOp::RAY_QUERY_CLUSTER_ID:
        case CallOp::GRAPH_SET_CONDITIONAL:
        case CallOp::GRAPH_LAUNCH:
        case CallOp::GET_CURRENT_GRAPH_EXEC:
        case CallOp::GRAPH_NODE_SET_PARAM:
        case CallOp::GRAPH_NODE_SET_GRID_DIM:
        case CallOp::GRAPH_NODE_SET_ENABLED:
        case CallOp::GRID_DEPENDENCY_SYNCHRONIZE:
        case CallOp::TRIGGER_PROGRAMMATIC_LAUNCH_COMPLETION: return true;
        default: return uses_cluster_launch_control(op);
    }
}

[[nodiscard]] luisa::string validate_expressions(Function stage) noexcept {
    if (stage.propagated_builtin_callables().uses_ray_query()) {
        return "Stateful ray queries are invalid in raster stages.";
    }
    luisa::unordered_set<decltype(stage.builder())> visited;
    luisa::string error;
    auto inspect = [&](auto &&self, Function f) noexcept -> void {
        auto visit = [&](const Expression *expr) noexcept {
            if (!error.empty()) { return; }
              switch (expr->tag()) {
                  case Expression::Tag::CPUCUSTOM: error = "Raster stages cannot invoke a CpuCallable."; break;
                  case Expression::Tag::GPUCUSTOM: error = "Unsupported custom GPU expression in raster stage."; break;
                  case Expression::Tag::FUNC_REF: error = "Raster stages cannot use function references."; break;
                  case Expression::Tag::REF: {
                      // SubgroupId / NumSubgroups are compute/mesh/task only in
                      // SPIR-V/Vulkan. Reject them before translation with the
                      // exact restriction instead of producing a module that the
                      // validator would reject later.
                      auto tag = static_cast<const RefExpr *>(expr)->variable().tag();
                      if (tag == Variable::Tag::SUBGROUP_COUNT) {
                          error =
                              "Invalid raster special register 'subgroup_count': "
                              "BuiltIn NumSubgroups is only valid in compute, mesh, "
                              "and task execution models (VUID-NumSubgroups-NumSubgroups-04293); "
                              "vertex and fragment shaders cannot use it.";
                      } else if (tag == Variable::Tag::SUBGROUP_ID) {
                          error =
                              "Invalid raster special register 'subgroup_id': "
                              "BuiltIn SubgroupId is only valid in compute, mesh, "
                              "and task execution models (VUID-SubgroupId-SubgroupId-04367); "
                              "vertex and fragment shaders cannot use it.";
                      }
                      break;
                  }
                  case Expression::Tag::CALL: {
                    auto call = static_cast<const CallExpr *>(expr);
                    if (call->is_custom()) {
                        auto callee = call->custom();
                        if (visited.emplace(callee.builder()).second) { self(self, callee); }
                    } else if (has_no_lowering(call->op())) {
                        error = luisa::format("Unsupported raster operation '{}'.", luisa::to_string(call->op()));
                    }
                    break;
                }
                default: break;
            }
        };
        auto ignore = [](const Statement *) noexcept {};
        traverse_expressions<true>(f.body(), visit, ignore, ignore);
    };
    inspect(inspect, stage);
    return error;
}

[[nodiscard]] luisa::string_view validate_app_data(const Type *app) noexcept {
    if (!app || !app->is_structure() || app->members().size() != 7u) {
        return "Raster vertex input must be AppData.";
    }
    auto m = app->members();
    if (m[0] != Type::of<luisa::float3>() || m[1] != m[0] ||
        m[2] != Type::of<luisa::float4>() || m[3] != m[2] ||
        !m[4]->is_array() || m[4]->dimension() != 4u || m[4]->element() != Type::of<luisa::float2>() ||
        !m[5]->is_uint32() || !m[6]->is_uint32()) {
        return "Raster vertex input must match the AppData layout.";
    }
    return {};
}

[[nodiscard]] PlanDiagnostic validate_functions(const Plan &plan) noexcept {
    for (auto role : {Stage::vertex, Stage::fragment}) {
        if (!valid_stage(plan.function(role))) { return {role, "Invalid raster stage or missing payload argument."}; }
    }
    VertexInputs inputs;
    if (auto error = inputs.map(plan.mesh, plan.vertex.arguments().front().type()); !error.empty()) {
        return {Stage::vertex, luisa::string{error}};
    }
    if (plan.mesh.deferred() && plan.mesh != inputs.deferred_layout(plan.vertex.arguments().front().type())) {
        return {Stage::vertex, "Raster deferred vertex signature does not match the vertex declaration."};
    }
    auto payload = plan.vertex.return_type();
    if (payload != plan.fragment.arguments().front().type()) {
        return {Stage::fragment, "Raster vertex output and fragment input must match exactly."};
    }
    return {};
}

[[nodiscard]] bool valid_capture(const Function::Binding &capture) noexcept {
    return luisa::visit([](auto &&binding) noexcept {
        if constexpr (requires { binding.handle; }) {
            return binding.handle != 0u && binding.handle != invalid_resource_handle;
        } else {
            return false;
        }
    }, capture);
}

// Construction and validation must agree on both argument order and the
// combined size limit, even for a directly supplied plan.
[[nodiscard]] PlanDiagnostic visit_roots(const Plan &plan, const ShaderOption &option, auto &&visit) noexcept {
    auto size = 0u;
    for (auto bound : {true, false}) {
        for (auto stage : {Stage::vertex, Stage::fragment}) {
            auto f = plan.function(stage);
            auto args = f.arguments();
            auto captures = f.bound_arguments();
            for (auto i = 1u; i < args.size(); ++i) {
                if (luisa::holds_alternative<luisa::monostate>(captures[i]) == bound) { continue; }
                if (bound && option.compile_only) { return {stage, "Raster AOT cannot contain implicit bindings."}; }
                if (bound && !valid_capture(captures[i])) {
                    return {stage, luisa::format("Invalid raster capture handle at stage index {}.", i)};
                }
                auto type = args[i].type();
                if (!type) { return {stage, "Missing raster root type."}; }
                if (type->is_resource() || (type->is_custom() && type->description() == "LC_IndirectDispatchBuffer")) {
                    size += 16u;
                } else if ((type->is_basic() || type->is_array() || type->is_structure()) && type->size() <= 65536u) {
                    size += static_cast<uint32_t>(luisa::align(type->size(), 16u));
                } else {
                    return {stage, luisa::format("Unsupported raster root argument '{}'.", type->description())};
                }
                if (size > 65536u) { return {stage, "Raster root arguments exceed 64 KiB."}; }
                auto root = Root{type, i, stage, f.variable_usage(args[i].uid())};
                if (!visit(root, bound ? &captures[i] : nullptr)) {
                    return {stage, luisa::format("Invalid raster root argument at stage index {}.", i)};
                }
            }
        }
    }
    return {};
}

[[nodiscard]] luisa::string visit_varyings(const Type *payload, auto &&visit) noexcept {
    auto float4_type = Type::of<luisa::float4>();
    if (payload == float4_type) { return {}; }
    if (!payload || !payload->is_structure() || payload->members().empty() ||
        payload->members().front() != float4_type) {
        return "Raster vertex output must be float4 or a structure beginning with float4.";
    }
    auto members = payload->members();
    auto attributes = payload->member_attributes();
    if (!attributes.empty()) {
        auto &position = attributes.front();
        if (attributes.size() != members.size() || (!position.key.empty() && position.key != "position") ||
            !position.value.empty()) {
            return "Raster position must be the first member and cannot carry interpolation.";
        }
    }
    for (auto i = 1u; i < members.size(); ++i) {
        auto type = members[i];
        if (!is_stage_value(type)) { return luisa::format("Unsupported raster varying type at member {}.", i); }
        auto mode = RasterInterpolation::DEFAULT;
        if (!attributes.empty()) {
            auto &attribute = attributes[i];
            if (attribute.key == "position") { return "Raster payload contains more than one position."; }
            if (attribute.key == raster_interpolation_attribute_key && !parse_raster_interpolation(attribute, mode)) {
                return luisa::format("Invalid raster interpolation mode '{}'.", attribute.value);
            }
        }
        auto element = type->is_vector() ? type->element() : type;
        auto floating = element->is_float32() || element->is_float16();
        if (mode == RasterInterpolation::DEFAULT) {
            mode = floating ? RasterInterpolation::CENTER_PERSPECTIVE : RasterInterpolation::FLAT;
        }
        if (!floating && mode != RasterInterpolation::FLAT) { return "Integer raster varyings require flat interpolation."; }
        visit(Varying{type, mode});
    }
    return {};
}

[[nodiscard]] luisa::string_view invalid_options(const ShaderOption &option) noexcept {
    if (option.enable_extended_accel_limits) { return "Raster stages do not support extended acceleration structure limits."; }
    if (!option.native_include.empty()) { return "Native XIR raster stages do not support native_include."; }
    if (option.compile_only && option.name.empty()) { return "Raster AOT requires a non-empty name."; }
    return {};
}

}// namespace

luisa::string_view VertexInputs::map(const MeshLayout &mesh, const Type *type) noexcept {
    *this = {};
    if (!type || !type->is_structure()) {
        return "Raster vertex input must be AppData or a vertex structure.";
    }
    if (!mesh.valid()) { return "Invalid raster mesh layout."; }
    auto attributes = type->member_attributes();
    if (attributes.empty() && validate_app_data(type).empty()) {
        return mesh.deferred() ? "Raster meshes require 1 to 4 vertex streams for fixed AppData." : luisa::string_view{};
    }
    auto members = type->members();
    if (members.empty() || (attributes.empty() ? members.size() > 7u :
                                                 members.size() > kVertexAttributeCount + 2u || attributes.size() != members.size())) {
        return "Invalid raster vertex input field count.";
    }
    explicit_fields = true;
    fields.fill(UINT32_MAX);
    vertex_id = instance_id = UINT32_MAX;
    auto inputs = mesh.inputs();
    auto store_id = [&](uint32_t &id, uint32_t field) noexcept -> luisa::string_view {
        if (!members[field]->is_uint32()) { return "Raster system IDs must be uint fields."; }
        if (id != UINT32_MAX) { return "Duplicate raster system ID."; }
        id = field;
        return {};
    };
    for (auto i = 0u; i < members.size(); ++i) {
        auto member = members[i];
        auto semantic = i;
        if (!attributes.empty()) {
            auto &attribute = attributes[i];
            if (!attribute.value.empty()) { return "Raster vertex semantic annotations cannot have a value."; }
            if (attribute.key == "vertex_id" || attribute.key == "instance_id") {
                auto &id = attribute.key == "vertex_id" ? vertex_id : instance_id;
                if (auto error = store_id(id, i); !error.empty()) { return error; }
                continue;
            }
            constexpr std::array<luisa::string_view, kVertexAttributeCount> names{
                "position", "normal", "tangent", "color", "uv0", "uv1", "uv2", "uv3"};
            auto name = std::find(names.begin(), names.end(), attribute.key);
            if (name == names.end()) { return "Unknown raster vertex semantic."; }
            semantic = static_cast<uint32_t>(name - names.begin());
        } else {
            // Legacy unannotated fields follow HLSL defaultAppKeys.
            if (i == 5u || i == 6u) {
                if (auto error = store_id(i == 5u ? vertex_id : instance_id, i); !error.empty()) { return error; }
                continue;
            }
        }
        auto input = std::find_if(inputs.begin(), inputs.end(), [&](auto a) noexcept {
            return static_cast<uint32_t>(a.semantic) == semantic;
        });
        if (attributes.empty() && (mesh.deferred() || input == inputs.end()) && member->is_uint32()) {
            if (auto error = store_id(instance_id == UINT32_MAX ? instance_id : vertex_id, i); !error.empty()) { return error; }
            continue;
        }
        if (!is_stage_value(member)) { return "Unsupported raster vertex input type."; }
        auto element = member->is_vector() ? member->element() : member;
        if (element->is_float16()) { return "Raster vertex input fields require 32-bit components."; }
        auto width = member->is_vector() ? member->dimension() : 1u;
        if (!mesh.deferred()) {
            if (input == inputs.end()) { return "Raster vertex semantic is absent from MeshFormat."; }
            if (element != input->element() || (attributes.empty() && width != input->channels())) {
                return "Raster vertex input field does not match the format's numeric type and channel count.";
            }
        }
        if (fields[semantic] != UINT32_MAX) { return "Duplicate raster vertex semantic."; }
        fields[semantic] = i;
    }
    return {};
}

MeshLayout VertexInputs::deferred_layout(const Type *type) const noexcept {
    MeshLayout layout{.stream_count = MeshLayout::kDeferredStreams};
    for (auto i = 0u; i < fields.size(); ++i) {
        if (fields[i] == UINT32_MAX) { continue; }
        auto member = type->members()[fields[i]];
        auto element = member->is_vector() ? member->element() : member;
        auto storage = element->is_uint32() ? PixelFormat::R32UInt :
                       element->is_int32()  ? PixelFormat::R32SInt :
                                              PixelFormat::R32F;
        layout.attributes[layout.attribute_count++] = {static_cast<VertexAttributeType>(i), static_cast<uint8_t>(storage), 0u, 0u};
    }
    return layout;
}

const Type *AttributeLayout::element() const noexcept { return format_element(format()); }

const Type *format_element(PixelFormat format) noexcept {
    switch (format) {
        case PixelFormat::R8SInt:
        case PixelFormat::RG8SInt:
        case PixelFormat::RGBA8SInt:
        case PixelFormat::R16SInt:
        case PixelFormat::RG16SInt:
        case PixelFormat::RGBA16SInt:
        case PixelFormat::R32SInt:
        case PixelFormat::RG32SInt:
        case PixelFormat::RGBA32SInt: return Type::of<int32_t>();
        case PixelFormat::R8UInt:
        case PixelFormat::RG8UInt:
        case PixelFormat::RGBA8UInt:
        case PixelFormat::R16UInt:
        case PixelFormat::RG16UInt:
        case PixelFormat::RGBA16UInt:
        case PixelFormat::R32UInt:
        case PixelFormat::RG32UInt:
        case PixelFormat::R10G10B10A2UInt:
        case PixelFormat::RGBA32UInt: return Type::of<uint32_t>();
        default: return Type::of<float>();
    }
}

bool MeshLayout::valid() const noexcept {
    if (deferred()) {
        if (attribute_count > attributes.size() || strides != decltype(strides){}) { return false; }
        uint32_t next = 0u;
        for (auto a : inputs()) {
            auto semantic = static_cast<uint32_t>(a.semantic);
            if (semantic < next || semantic >= attributes.size() || a.stream || a.offset ||
                (a.format() != PixelFormat::R32F && a.format() != PixelFormat::R32SInt && a.format() != PixelFormat::R32UInt)) { return false; }
            next = semantic + 1u;
        }
        return std::ranges::all_of(luisa::span{attributes}.subspan(attribute_count), [](auto a) noexcept { return a == AttributeLayout{}; });
    }
    if (!stream_count || stream_count > strides.size() || attribute_count > attributes.size()) { return false; }
    std::array<uint8_t, 4u> sizes{};
    uint32_t mask = 0u;
    uint32_t previous = 0u;
    for (auto a : inputs()) {
        auto semantic = static_cast<uint32_t>(a.semantic);
        if (semantic >= attributes.size() || (mask & (1u << semantic)) ||
            !valid_format(a.format()) || a.stream < previous || a.stream >= stream_count ||
            sizes[a.stream] != a.offset || a.offset % a.alignment() != 0u) { return false; }
        mask |= 1u << semantic;
        previous = a.stream;
        sizes[a.stream] += static_cast<uint8_t>(pixel_format_size(a.format(), luisa::make_uint3(1u)));
    }
    for (auto i = 0u; i < stream_count; ++i) {
        if (sizes[i] == 0u) { return false; }
    }
    for (size_t i = attribute_count; i < attributes.size(); ++i) {
        if (attributes[i] != AttributeLayout{}) { return false; }
    }
    return sizes == strides;
}

bool MeshLayout::accepts(const MeshLayout &draw) const noexcept {
    if (!deferred()) { return *this == draw; }
    return std::ranges::all_of(inputs(), [&](auto required) noexcept {
        return std::ranges::any_of(draw.inputs(), [&](auto provided) noexcept {
            return required.semantic == provided.semantic && required.element() == provided.element();
        });
    });
}

bool MeshLayout::consumes(VertexAttributeType semantic) const noexcept {
    return !deferred() || std::ranges::any_of(inputs(), [&](auto a) noexcept { return a.semantic == semantic; });
}

bool MeshLayout::matches(const MeshFormat &mesh) const noexcept {
    if (mesh.vertex_stream_count() != stream_count) { return false; }
    auto i = 0u;
    for (auto stream = 0u; stream < stream_count; ++stream) {
        for (auto a : mesh.attributes(stream)) {
            if (i >= attribute_count || attributes[i].stream != stream ||
                attributes[i].semantic != a.type || attributes[i].format() != a.format) { return false; }
            ++i;
        }
    }
    return i == attribute_count;
}

vstd::MD5 type_hash(luisa::span<const Type *const> types) noexcept {
    luisa::fixed_vector<uint64_t, 16u> hashes;
    hashes.reserve(types.size());
    for (auto type : types) { hashes.emplace_back(type->hash()); }
    return vstd::MD5{vstd::span<const uint8_t>{
        reinterpret_cast<const uint8_t *>(hashes.data()), hashes.size() * sizeof(uint64_t)}};
}

uint64_t Plan::hash(const ShaderOption &option) const noexcept {
    auto hash = luisa::hash_combine({vertex.hash(), fragment.hash(), option.enable_fast_math,
                                     option.enable_debug_info, option.enable_scalarizer,
                                     option.assume_no_packed_textures, option.enable_driver_optimization,
                                     bindings.size()});
    // The capture pattern affects the binding permutation, the handles do not.
    for (auto root : roots) {
        hash = luisa::hash_combine({root.type->hash(), root.index, static_cast<uint64_t>(root.stage),
                                    static_cast<uint64_t>(root.usage)},
                                   hash);
    }
    return luisa::hash64(&mesh, sizeof(mesh), hash);
}

PlanDiagnostic Plan::validate(const ShaderOption &option) const noexcept {
    if (!diagnostic.empty()) { return {diagnostic_stage, diagnostic}; }
    if (auto error = invalid_options(option); !error.empty()) { return {Stage::vertex, luisa::string{error}}; }
    if (!mesh.valid()) { return {Stage::vertex, "Invalid raster mesh layout."}; }
    if (auto error = validate_functions(*this); !error.message.empty()) { return error; }
    auto payload = vertex.return_type();
    size_t count = 0u;
    bool mismatch = false;
    auto error = visit_varyings(payload, [&](Varying v) noexcept {
        mismatch |= count >= varyings.size() || varyings[count] != v;
        ++count;
    });
    if (!error.empty()) { return {Stage::vertex, std::move(error)}; }
    if (mismatch || count != varyings.size()) { return {Stage::vertex, "Invalid raster varying layout."}; }
    auto output = fragment.return_type();
    auto color_count = !output ? 0u : output->is_structure() ? output->members().size() :
                                                               1u;
    if (colors.size() != color_count || color_count > 8u || (output && !color_count)) {
        return {Stage::fragment, "Invalid raster color count."};
    }
    for (auto i = 0u; i < color_count; ++i) {
        auto type = output->is_structure() ? output->members()[i] : output;
        if (!is_stage_value(type) || colors[i] != type) {
            return {Stage::fragment, "Invalid raster color type."};
        }
    }

    // Both native builders index stage-local arrays through these roots.
    // Check the whole permutation without allocating a second binding plan.
    size_t index = 0u;
    auto root_error = visit_roots(*this, option, [&](Root expected, const Function::Binding *binding) noexcept {
        if (index >= roots.size() || (index < bindings.size()) != (binding != nullptr)) { return false; }
        auto &actual = roots[index++];
        return actual.stage == expected.stage && actual.index == expected.index &&
               actual.type == expected.type && actual.usage == expected.usage;
    });
    if (!root_error.message.empty()) { return root_error; }
    if (index != roots.size() || bindings.size() > index) { return {Stage::fragment, "Unexpected raster root argument."}; }
    for (auto role : {Stage::vertex, Stage::fragment}) {
        if (auto reason = validate_expressions(function(role)); !reason.empty()) {
            return {role, std::move(reason)};
        }
    }
    return {};
}

luisa::string make_mesh_layout(const MeshFormat &mesh, MeshLayout &layout) noexcept {
    layout = {};
    if (!mesh.vertex_stream_count()) { return {}; }
    if (mesh.vertex_stream_count() > layout.strides.size()) {
        return "Raster meshes require 1 to 4 vertex streams.";
    }
    for (auto &&stream : mesh) {
        if (stream.empty()) { return "Raster vertex streams cannot be empty."; }
        auto &stride = layout.strides[layout.stream_count];
        for (auto a : stream) {
            if (!valid_format(a.format)) {
                return luisa::format("Unsupported raster vertex format {}.", static_cast<uint32_t>(a.format));
            }
            if (layout.attribute_count >= layout.attributes.size()) { return "Too many raster vertex attributes."; }
            auto &input = layout.attributes[layout.attribute_count++];
            input = {a.type, static_cast<uint8_t>(a.format), layout.stream_count, stride};
            if (stride % input.alignment() != 0u) {
                return luisa::format("Misaligned raster vertex attribute at byte {} of stream {}.", stride, layout.stream_count);
            }
            stride += static_cast<uint8_t>(pixel_format_size(a.format, luisa::make_uint3(1u)));
        }
        ++layout.stream_count;
    }
    if (!layout.valid()) { return "Invalid or duplicated raster vertex attribute semantic."; }
    return {};
}

namespace {

[[nodiscard]] luisa::string plan_interface(Plan &plan, const MeshFormat &mesh, const ShaderOption &option) noexcept {
    if (auto error = invalid_options(option); !error.empty()) { return luisa::string{error}; }
    if (auto error = make_mesh_layout(mesh, plan.mesh); !error.empty()) { return error; }
    if (!mesh.vertex_stream_count() && valid_stage(plan.vertex)) {
        auto type = plan.vertex.arguments().front().type();
        plan.mesh.stream_count = MeshLayout::kDeferredStreams;
        VertexInputs inputs;
        if (auto error = inputs.map(plan.mesh, type); !error.empty()) { return luisa::string{error}; }
        plan.mesh = inputs.deferred_layout(type);
    }
    if (auto error = validate_functions(plan); !error.message.empty()) {
        plan.diagnostic_stage = error.stage;
        return std::move(error.message);
    }
    auto vertex = plan.vertex;
    auto fragment = plan.fragment;
    auto payload = vertex.return_type();
    if (payload && payload->is_structure() && !payload->members().empty()) {
        plan.varyings.reserve(payload->members().size() - 1u);
    }
    auto error = visit_varyings(payload, [&](Varying v) noexcept { plan.varyings.emplace_back(v); });
    if (!error.empty()) { return error; }
    plan.diagnostic_stage = Stage::fragment;
    if (auto result = fragment.return_type()) {
        if (result->is_structure()) {
            auto members = result->members();
            if (members.empty() || members.size() > 8u) { return "Raster output requires 1 to 8 color targets."; }
            for (auto type : members) { plan.colors.emplace_back(type); }
        } else {
            plan.colors.emplace_back(result);
        }
        for (auto type : plan.colors) {
            if (!is_stage_value(type)) { return luisa::format("Unsupported raster color type '{}'.", type->description()); }
        }
    }
    auto count = vertex.arguments().size() + fragment.arguments().size() - 2u;
    plan.roots.reserve(count);
    luisa::fixed_vector<const Type *, 16u> types;
    types.reserve(count);
    vstd::vector<Function::Binding> bindings;
    auto roots = visit_roots(plan, option, [&](Root root, const Function::Binding *binding) noexcept {
        if (binding) { bindings.emplace_back(*binding); }
        plan.roots.emplace_back(root);
        types.emplace_back(root.type);
        return true;
    });
    if (!roots.message.empty()) {
        plan.diagnostic_stage = roots.stage;
        return std::move(roots.message);
    }
    plan.type_hash = type_hash(types);
    plan.bindings = shader_abi::binding_to_arg(bindings);
    plan.diagnostic_stage = Stage::vertex;
    return {};
}

}// namespace

Plan make_plan(const MeshFormat &mesh, Function vertex, Function fragment, const ShaderOption &option) noexcept {
    Plan plan{};
    plan.vertex = vertex;
    plan.fragment = fragment;
    plan.diagnostic = plan_interface(plan, mesh, option);
    return plan;
}

}// namespace lc::raster
