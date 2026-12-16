// Test for backend-independent command reordering.
// This test covers:
// - bindless resource snapshots and saved read/write usage
// - canonical buffer/texture identities across backend wrapper aliases
// - range-sensitive buffer and texture hazards, including mip suffixes
// - raster captured-binding usage indexing

#include "ut/ut.hpp"

#include "command_reorder_visitor.h"
#include "bindless_update_contract.h"

#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

struct FakeReorderState {
    struct Resource {
        uint64_t handle;
        bool is_buffer;
    };
    std::unordered_map<uint64_t, Usage> shader_usages;
    std::unordered_map<uint64_t, std::vector<Usage>> indexed_shader_usages;
    std::unordered_map<uint64_t, std::vector<Argument>> shader_captured_bindings;
    std::unordered_map<uint64_t, std::vector<Argument>> raster_shader_captured_bindings;
    std::unordered_map<uint64_t, std::vector<Resource>> bindless_resources;
    std::unordered_map<
        uint64_t,
        std::map<std::pair<size_t, uint8_t>, Resource>>
        bindless_slot_resources;
    std::unordered_map<uint64_t, uint64_t> buffer_aliases;
    std::unordered_map<uint64_t, uint64_t> texture_aliases;
};

struct FakeReorderFuncTable {
    std::shared_ptr<FakeReorderState> state;

    [[nodiscard]] uint64_t canonical_buffer_handle(
        uint64_t handle) const noexcept {
        if (auto iter = state->buffer_aliases.find(handle);
            iter != state->buffer_aliases.end()) {
            return iter->second;
        }
        return handle;
    }

    [[nodiscard]] uint64_t canonical_texture_handle(
        uint64_t handle) const noexcept {
        if (auto iter = state->texture_aliases.find(handle);
            iter != state->texture_aliases.end()) {
            return iter->second;
        }
        return handle;
    }

    void traverse_bindless_resources(
        uint64_t bindless_handle,
        ReorderBindlessResourceVisitor visitor) const noexcept {
        if (auto iter = state->bindless_resources.find(bindless_handle);
            iter != state->bindless_resources.end()) {
            for (auto resource : iter->second) {
                visitor(resource.handle, resource.is_buffer);
            }
        }
        if (auto iter = state->bindless_slot_resources.find(bindless_handle);
            iter != state->bindless_slot_resources.end()) {
            for (auto &&[slot, resource] : iter->second) {
                static_cast<void>(slot);
                visitor(resource.handle, resource.is_buffer);
            }
        }
    }

    [[nodiscard]] Usage get_usage(
        uint64_t shader_handle, size_t argument_index) const noexcept {
        if (auto iter = state->indexed_shader_usages.find(shader_handle);
            iter != state->indexed_shader_usages.end()) {
            return iter->second.at(argument_index);
        }
        return state->shader_usages.at(shader_handle);
    }

private:
    void update_slot(
        uint64_t bindless_handle, size_t slot, uint8_t kind,
        BindlessArrayUpdateCommand::Operation operation,
        uint64_t resource_handle, bool is_buffer) const noexcept {
        auto &slots = state->bindless_slot_resources[bindless_handle];
        auto key = std::pair{slot, kind};
        switch (operation) {
            case BindlessArrayUpdateCommand::Operation::NONE: break;
            case BindlessArrayUpdateCommand::Operation::EMPLACE:
                slots.insert_or_assign(
                    key, FakeReorderState::Resource{
                             .handle = resource_handle,
                             .is_buffer = is_buffer});
                break;
            case BindlessArrayUpdateCommand::Operation::REMOVE:
                slots.erase(key);
                break;
        }
    }

public:
    void update_bindless(
        uint64_t handle,
        luisa::span<const BindlessArrayUpdateCommand::Modification> mods) const noexcept {
        for (auto &&mod : mods) {
            update_slot(handle, mod.slot, 0u, mod.buffer.op,
                        mod.buffer.handle, true);
            update_slot(handle, mod.slot, 1u, mod.tex2d.op,
                        mod.tex2d.handle, false);
            update_slot(handle, mod.slot, 2u, mod.tex3d.op,
                        mod.tex3d.handle, false);
        }
    }

    void update_bindless(
        uint64_t handle,
        luisa::span<const BindlessArrayUpdateCommand::BufferModification> mods) const noexcept {
        for (auto &&mod : mods) {
            update_slot(handle, mod.slot, 0u, mod.buffer.op,
                        mod.buffer.handle, true);
        }
    }

    void update_bindless(
        uint64_t handle,
        luisa::span<const BindlessArrayUpdateCommand::Texture2DModification> mods) const noexcept {
        for (auto &&mod : mods) {
            update_slot(handle, mod.slot, 1u, mod.tex2d.op,
                        mod.tex2d.handle, false);
        }
    }

    void update_bindless(
        uint64_t handle,
        luisa::span<const BindlessArrayUpdateCommand::Texture3DModification> mods) const noexcept {
        for (auto &&mod : mods) {
            update_slot(handle, mod.slot, 2u, mod.tex3d.op,
                        mod.tex3d.handle, false);
        }
    }

    [[nodiscard]] luisa::span<const Argument>
    shader_bindings(uint64_t shader_handle) const noexcept {
        if (auto iter = state->shader_captured_bindings.find(shader_handle);
            iter != state->shader_captured_bindings.end()) {
            return luisa::span<const Argument>{iter->second.data(), iter->second.size()};
        }
        return {};
    }

    [[nodiscard]] luisa::span<const Argument>
    raster_shader_bindings(uint64_t shader_handle) const noexcept {
        if (auto iter = state->raster_shader_captured_bindings.find(shader_handle);
            iter != state->raster_shader_captured_bindings.end()) {
            return luisa::span<const Argument>{iter->second.data(), iter->second.size()};
        }
        return {};
    }
};

struct IncompleteBindlessUpdateFuncTable : FakeReorderFuncTable {
    void update_bindless(
        uint64_t,
        luisa::span<const BindlessArrayUpdateCommand::Modification>) const noexcept {}
};

static_assert(ReorderFuncTable<FakeReorderFuncTable>);
static_assert(!ReorderFastBindlessFuncTable<FakeReorderFuncTable>);
static_assert(!ReorderFuncTable<IncompleteBindlessUpdateFuncTable>);

struct FastFakeReorderFuncTable : FakeReorderFuncTable {
    std::shared_ptr<size_t> traverse_count;

    void traverse_bindless_resources(
        uint64_t bindless_handle,
        ReorderBindlessResourceVisitor visitor) const noexcept {
        if (traverse_count != nullptr) {
            ++(*traverse_count);
        }
        FakeReorderFuncTable::traverse_bindless_resources(bindless_handle, visitor);
    }

    [[nodiscard]] size_t bindless_pending_count(
        uint64_t bindless_handle) const noexcept {
        size_t count = 0u;
        if (auto iter = state->bindless_resources.find(bindless_handle);
            iter != state->bindless_resources.end()) {
            count += iter->second.size();
        }
        if (auto iter = state->bindless_slot_resources.find(bindless_handle);
            iter != state->bindless_slot_resources.end()) {
            count += iter->second.size();
        }
        return count;
    }

    [[nodiscard]] bool bindless_has_pending_buffers(
        uint64_t bindless_handle) const noexcept {
        if (auto iter = state->bindless_resources.find(bindless_handle);
            iter != state->bindless_resources.end()) {
            for (auto const &r : iter->second) {
                if (r.is_buffer) { return true; }
            }
        }
        if (auto iter = state->bindless_slot_resources.find(bindless_handle);
            iter != state->bindless_slot_resources.end()) {
            for (auto const &[slot, r] : iter->second) {
                static_cast<void>(slot);
                if (r.is_buffer) { return true; }
            }
        }
        return false;
    }

    template<typename F>
    void with_bindless_pending_lookup(
        uint64_t bindless_handle, F &&fn) const noexcept {
        std::unordered_set<uint64_t> buffers;
        std::unordered_set<uint64_t> textures;
        auto add = [&](FakeReorderState::Resource const &r) {
            if (r.is_buffer) {
                buffers.emplace(canonical_buffer_handle(r.handle));
            } else {
                textures.emplace(canonical_texture_handle(r.handle));
            }
        };
        if (auto iter = state->bindless_resources.find(bindless_handle);
            iter != state->bindless_resources.end()) {
            for (auto const &r : iter->second) { add(r); }
        }
        if (auto iter = state->bindless_slot_resources.find(bindless_handle);
            iter != state->bindless_slot_resources.end()) {
            for (auto const &[slot, r] : iter->second) {
                static_cast<void>(slot);
                add(r);
            }
        }
        fn([&](uint64_t canonical, bool is_buffer) noexcept {
            return is_buffer ? buffers.contains(canonical) : textures.contains(canonical);
        });
    }
};

static_assert(ReorderFastBindlessFuncTable<FastFakeReorderFuncTable>);

using Reorder = CommandReorderVisitor<FakeReorderFuncTable, true>;
using FastReorder = CommandReorderVisitor<FastFakeReorderFuncTable, true>;

[[nodiscard]] ShaderDispatchCommand make_bindless_dispatch(
    uint64_t shader_handle, uint64_t bindless_handle) {
    Argument argument{
        .tag = Argument::Tag::BINDLESS_ARRAY,
        .bindless_array = {bindless_handle}};
    luisa::vector<std::byte> argument_buffer(sizeof(argument));
    std::memcpy(argument_buffer.data(), &argument, sizeof(argument));
    return ShaderDispatchCommand{
        shader_handle, std::move(argument_buffer), 1u,
        uint3{1u, 1u, 1u}};
}

[[nodiscard]] ShaderDispatchCommand make_buffer_dispatch(
    uint64_t shader_handle, uint64_t buffer_handle,
    size_t offset, size_t size) {
    Argument argument{
        .tag = Argument::Tag::BUFFER,
        .buffer = {buffer_handle, offset, size}};
    luisa::vector<std::byte> argument_buffer(sizeof(argument));
    std::memcpy(argument_buffer.data(), &argument, sizeof(argument));
    return ShaderDispatchCommand{
        shader_handle, std::move(argument_buffer), 1u,
        uint3{1u, 1u, 1u}};
}

[[nodiscard]] ShaderDispatchCommand make_texture_dispatch(
    uint64_t shader_handle, uint64_t texture_handle,
    uint32_t level) {
    Argument argument{
        .tag = Argument::Tag::TEXTURE,
        .texture = {texture_handle, level}};
    luisa::vector<std::byte> argument_buffer(sizeof(argument));
    std::memcpy(argument_buffer.data(), &argument, sizeof(argument));
    return ShaderDispatchCommand{
        shader_handle, std::move(argument_buffer), 1u,
        uint3{1u, 1u, 1u}};
}

[[nodiscard]] DrawRasterSceneCommand make_raster_buffer_dispatch(
    uint64_t shader_handle, uint64_t buffer_handle,
    size_t offset, size_t size, MeshFormat const &mesh_format) {
    Argument argument{
        .tag = Argument::Tag::BUFFER,
        .buffer = {buffer_handle, offset, size}};
    luisa::vector<std::byte> argument_buffer(sizeof(argument));
    std::memcpy(argument_buffer.data(), &argument, sizeof(argument));
    std::array<Argument::Texture, 8u> render_targets{};
    Argument::Texture depth_target{
        .handle = std::numeric_limits<uint64_t>::max(),
        .level = 0u};
    return DrawRasterSceneCommand{
        shader_handle, std::move(argument_buffer), 1u, render_targets, 0u, depth_target, {}, Viewport{0u, 0u, 1u, 1u}, RasterState{}, &mesh_format};
}

[[nodiscard]] DrawRasterSceneCommand make_empty_raster_dispatch(
    uint64_t shader_handle, MeshFormat const &mesh_format) {
    std::array<Argument::Texture, 8u> render_targets{};
    Argument::Texture depth_target{
        .handle = std::numeric_limits<uint64_t>::max(),
        .level = 0u};
    return DrawRasterSceneCommand{
        shader_handle, {}, 0u, render_targets, 0u, depth_target, {}, Viewport{0u, 0u, 1u, 1u}, RasterState{}, &mesh_format};
}

[[nodiscard]] size_t direct_read_then_bindless(
    Usage bindless_usage) {
    constexpr auto resource = 11u;
    constexpr auto heap = 21u;
    constexpr auto shader = 31u;
    auto state = std::make_shared<FakeReorderState>();
    state->shader_usages.emplace(shader, bindless_usage);
    state->bindless_resources.emplace(
        heap, std::vector{FakeReorderState::Resource{
                  .handle = resource, .is_buffer = true}});
    Reorder reorder{FakeReorderFuncTable{state}};
    std::byte destination{};
    BufferDownloadCommand direct_read{resource, 0u, 1u, &destination};
    auto dispatch = make_bindless_dispatch(shader, heap);
    reorder.visit(&direct_read);
    reorder.visit(&dispatch);
    return reorder.command_lists().size();
}

[[nodiscard]] size_t aliased_buffer_access_layers(
    bool first_writes, bool second_writes,
    size_t first_offset = 0u, size_t second_offset = 0u) {
    constexpr auto owner = 41u;
    constexpr auto alias = 42u;
    constexpr auto access_size = 4u;
    auto state = std::make_shared<FakeReorderState>();
    state->buffer_aliases.emplace(alias, owner);
    Reorder reorder{FakeReorderFuncTable{state}};
    std::array<std::byte, access_size> first_data{};
    std::array<std::byte, access_size> second_data{};
    BufferUploadCommand first_write{
        owner, first_offset, access_size, first_data.data()};
    BufferDownloadCommand first_read{
        owner, first_offset, access_size, first_data.data()};
    BufferUploadCommand second_write{
        alias, second_offset, access_size, second_data.data()};
    BufferDownloadCommand second_read{
        alias, second_offset, access_size, second_data.data()};
    if (first_writes) {
        reorder.visit(&first_write);
    } else {
        reorder.visit(&first_read);
    }
    if (second_writes) {
        reorder.visit(&second_write);
    } else {
        reorder.visit(&second_read);
    }
    return reorder.command_lists().size();
}

template<typename R>
[[nodiscard]] size_t command_layer(
    R const &reorder, Command const *command) noexcept {
    auto layers = reorder.command_lists();
    for (auto layer = 0u; layer < layers.size(); ++layer) {
        for (auto link = layers[layer]; link != nullptr;
             link = link->p_next) {
            if (link->cmd == command) { return layer; }
        }
    }
    return std::numeric_limits<size_t>::max();
}

class IsolatedBindlessCustomCommand final : public CustomDispatchCommand {
private:
    Argument::BindlessArray _argument;
    Usage _usage;

public:
    explicit IsolatedBindlessCustomCommand(uint64_t handle,
                                           Usage usage = Usage::READ) noexcept
        : _argument{handle}, _usage{usage} {}

    [[nodiscard]] uint64_t custom_cmd_uuid() const noexcept override {
        return static_cast<uint64_t>(
            CustomCommandUUID::CUSTOM_DISPATCH);
    }

    [[nodiscard]] StreamTag stream_tag() const noexcept override {
        return StreamTag::COMPUTE;
    }

    [[nodiscard]] uint3 max_dispatch_size() const noexcept override {
        return make_uint3(1u);
    }

    void traverse_arguments(
        MutableArgumentVisitor &visitor) noexcept override {
        visitor.visit(_argument, _usage);
    }

    void traverse_arguments(
        ArgumentVisitor &visitor) const noexcept override {
        visitor.visit(_argument, _usage);
    }
};

}// namespace

int main() {
    "bindless_write_waits_for_prior_direct_read"_test = [] {
        expect(direct_read_then_bindless(Usage::WRITE) == 2u);
    };

    "bindless_read_can_share_prior_direct_read_layer"_test = [] {
        expect(direct_read_then_bindless(Usage::READ) == 1u);
    };

    "isolated_custom_read_shares_layer_with_abstract_reads"_test = [] {
        // A declared READ is a read-only contract: an isolated custom
        // command reading a bindless array whose snapshot resource was
        // already read merges into the same layer, before and after.
        constexpr auto texture = 14u;
        constexpr auto heap = 24u;
        auto state = std::make_shared<FakeReorderState>();
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = texture, .is_buffer = false}});
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> before_data{};
        std::array<std::byte, 4u> after_data{};
        TextureDownloadCommand before{
            texture, PixelStorage::BYTE4, 0u,
            make_uint3(1u), before_data.data()};
        IsolatedBindlessCustomCommand native{heap, Usage::READ};
        TextureDownloadCommand after{
            texture, PixelStorage::BYTE4, 0u,
            make_uint3(1u), after_data.data()};

        before.accept(reorder);
        native.accept(reorder);
        after.accept(reorder);

        expect(command_layer(reorder, &before) == 0u);
        expect(command_layer(reorder, &native) == 0u)
            << "a declared READ must merge with compatible reads";
        expect(command_layer(reorder, &after) == 0u);
    };

    "isolated_custom_write_keeps_exclusive_layer"_test = [] {
        // A declared WRITE stays exclusive over its snapshot resources: an
        // isolated custom command writing through a bindless array takes
        // its own layer between the surrounding reads.
        constexpr auto texture = 14u;
        constexpr auto heap = 24u;
        auto state = std::make_shared<FakeReorderState>();
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = texture, .is_buffer = false}});
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> before_data{};
        std::array<std::byte, 4u> after_data{};
        TextureDownloadCommand before{
            texture, PixelStorage::BYTE4, 0u,
            make_uint3(1u), before_data.data()};
        IsolatedBindlessCustomCommand native{heap, Usage::WRITE};
        TextureDownloadCommand after{
            texture, PixelStorage::BYTE4, 0u,
            make_uint3(1u), after_data.data()};

        before.accept(reorder);
        native.accept(reorder);
        after.accept(reorder);

        expect(command_layer(reorder, &before) == 0u);
        expect(command_layer(reorder, &native) == 1u)
            << "a declared WRITE must not merge with a prior read (WAR)";
        expect(command_layer(reorder, &after) == 2u)
            << "a following read must start after the write (RAW)";
    };

    "direct_read_waits_for_prior_bindless_write_snapshot"_test = [] {
        constexpr auto resource = 12u;
        constexpr auto heap = 22u;
        constexpr auto shader = 32u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::WRITE);
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = resource, .is_buffer = true}});
        Reorder reorder{FakeReorderFuncTable{state}};
        auto dispatch = make_bindless_dispatch(shader, heap);
        reorder.visit(&dispatch);

        // Mutating the heap after the dispatch must not erase the resource
        // dependency snapshotted for that dispatch.
        state->bindless_resources[heap].clear();
        std::byte destination{};
        BufferDownloadCommand direct_read{
            resource, 0u, 1u, &destination};
        reorder.visit(&direct_read);
        expect(reorder.command_lists().size() == 2u);
    };

    "distinct_bindless_arrays_order_shared_buffer"_test = [] {
        constexpr auto resource = 13u;
        constexpr auto write_heap = 23u;
        constexpr auto read_heap = 24u;
        constexpr auto write_shader = 33u;
        constexpr auto read_shader = 34u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(write_shader, Usage::WRITE);
        state->shader_usages.emplace(read_shader, Usage::READ);
        auto binding = std::vector{FakeReorderState::Resource{
            .handle = resource, .is_buffer = true}};
        state->bindless_resources.emplace(write_heap, binding);
        state->bindless_resources.emplace(read_heap, binding);
        Reorder reorder{FakeReorderFuncTable{state}};
        auto write = make_bindless_dispatch(write_shader, write_heap);
        auto read = make_bindless_dispatch(read_shader, read_heap);
        reorder.visit(&write);
        reorder.visit(&read);
        expect(reorder.command_lists().size() == 2u);
    };

    "bindless_write_usage_marks_snapshot_textures_as_writes"_test = [] {
        // Regression: add_bindless_dispatch_handles() used to degrade
        // textures of a WRITE-usage bindless snapshot to reads
        // ("is_buffer && writes_buffers"), assuming the WRITE bit only
        // covers buffer slots. The DSL marks the WHOLE bindless array
        // variable WRITE when a shader writes through any slot, and
        // tex2d()/tex3d() views support write(), so the texture was left
        // unordered: a later direct read could share the writing
        // dispatch's layer (RAW hazard).
        constexpr auto texture = 14u;
        constexpr auto heap = 25u;
        constexpr auto shader = 35u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::WRITE);
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = texture, .is_buffer = false}});
        Reorder reorder{FakeReorderFuncTable{state}};
        auto dispatch = make_bindless_dispatch(shader, heap);
        reorder.visit(&dispatch);
        std::array<std::byte, 4u> destination{};
        TextureDownloadCommand direct_read{
            texture, PixelStorage::BYTE4, 0u,
            uint3{1u, 1u, 1u}, destination.data()};
        reorder.visit(&direct_read);
        expect(reorder.command_lists().size() == 2u)
            << "a direct read of a bindless-written texture must start on "
               "a later layer than the writing dispatch (RAW)";
    };

    "bindless_texture_read_waits_for_prior_upload"_test = [] {
        constexpr auto texture = 15u;
        constexpr auto heap = 26u;
        constexpr auto shader = 36u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::READ);
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = texture, .is_buffer = false}});
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> source{};
        TextureUploadCommand upload{
            texture, PixelStorage::BYTE4, 5u,
            uint3{1u, 1u, 1u}, source.data()};
        auto dispatch = make_bindless_dispatch(shader, heap);
        reorder.visit(&upload);
        reorder.visit(&dispatch);
        expect(reorder.command_lists().size() == 2u);
    };

    "canonical_buffer_owner_write_alias_read"_test = [] {
        expect(aliased_buffer_access_layers(true, false) == 2u);
    };

    "canonical_buffer_owner_read_alias_write"_test = [] {
        expect(aliased_buffer_access_layers(false, true) == 2u);
    };

    "canonical_buffer_owner_write_alias_write"_test = [] {
        expect(aliased_buffer_access_layers(true, true) == 2u);
    };

    "canonical_buffer_disjoint_alias_ranges_share_layer"_test = [] {
        expect(aliased_buffer_access_layers(true, false, 0u, 4u) == 1u);
    };

    "canonical_bindless_buffer_alias_orders_direct_alias"_test = [] {
        constexpr auto owner = 51u;
        constexpr auto bindless_alias = 52u;
        constexpr auto direct_alias = 53u;
        constexpr auto heap = 54u;
        constexpr auto shader = 55u;
        auto state = std::make_shared<FakeReorderState>();
        state->buffer_aliases.emplace(bindless_alias, owner);
        state->buffer_aliases.emplace(direct_alias, owner);
        state->shader_usages.emplace(shader, Usage::WRITE);
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = bindless_alias, .is_buffer = true}});
        Reorder reorder{FakeReorderFuncTable{state}};
        auto dispatch = make_bindless_dispatch(shader, heap);
        reorder.visit(&dispatch);
        std::array<std::byte, 4u> destination{};
        BufferDownloadCommand direct_read{
            direct_alias, 0u, destination.size(), destination.data()};
        reorder.visit(&direct_read);
        expect(reorder.command_lists().size() == 2u);
    };

    "canonical_shader_buffer_alias_orders_direct_owner"_test = [] {
        constexpr auto owner = 56u;
        constexpr auto shader_alias = 57u;
        constexpr auto shader = 58u;
        auto state = std::make_shared<FakeReorderState>();
        state->buffer_aliases.emplace(shader_alias, owner);
        state->shader_usages.emplace(shader, Usage::READ);
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> source{};
        BufferUploadCommand direct_write{
            owner, 0u, source.size(), source.data()};
        auto dispatch = make_buffer_dispatch(
            shader, shader_alias, 0u, source.size());
        reorder.visit(&direct_write);
        reorder.visit(&dispatch);
        expect(reorder.command_lists().size() == 2u);
    };

    "canonical_texture_owner_write_alias_read"_test = [] {
        constexpr auto owner = 61u;
        constexpr auto alias = 62u;
        auto state = std::make_shared<FakeReorderState>();
        state->texture_aliases.emplace(alias, owner);
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> source{};
        std::array<std::byte, 4u> destination{};
        TextureUploadCommand write{
            owner, PixelStorage::BYTE4, 0u,
            uint3{1u, 1u, 1u}, source.data()};
        TextureDownloadCommand read{
            alias, PixelStorage::BYTE4, 0u,
            uint3{1u, 1u, 1u}, destination.data()};
        reorder.visit(&write);
        reorder.visit(&read);
        expect(reorder.command_lists().size() == 2u);
    };

    "buffer_and_texture_identity_namespaces_are_distinct"_test = [] {
        constexpr auto shared_bits = 71u;
        auto state = std::make_shared<FakeReorderState>();
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> source{};
        std::array<std::byte, 4u> destination{};
        BufferUploadCommand buffer_write{
            shared_bits, 0u, source.size(), source.data()};
        TextureDownloadCommand texture_read{
            shared_bits, PixelStorage::BYTE4, 0u,
            uint3{1u, 1u, 1u}, destination.data()};
        reorder.visit(&buffer_write);
        reorder.visit(&texture_read);
        expect(reorder.command_lists().size() == 1u);
    };

    "sampled_texture_read_uses_base_mip_suffix"_test = [] {
        constexpr auto texture = 72u;
        constexpr auto shader = 73u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::READ);
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> source{};
        TextureUploadCommand upload{
            texture, PixelStorage::BYTE4, 5u,
            uint3{1u, 1u, 1u}, source.data()};
        auto sample = make_texture_dispatch(shader, texture, 2u);
        reorder.visit(&upload);
        reorder.visit(&sample);
        expect(reorder.command_lists().size() == 2u);
    };

    "sampled_texture_read_excludes_lower_mips"_test = [] {
        constexpr auto texture = 74u;
        constexpr auto shader = 75u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::READ);
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> source{};
        TextureUploadCommand upload{
            texture, PixelStorage::BYTE4, 1u,
            uint3{1u, 1u, 1u}, source.data()};
        auto sample = make_texture_dispatch(shader, texture, 2u);
        reorder.visit(&upload);
        reorder.visit(&sample);
        expect(reorder.command_lists().size() == 1u);
    };

    "storage_texture_write_uses_only_base_mip"_test = [] {
        constexpr auto texture = 76u;
        constexpr auto shader = 77u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::WRITE);
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> source{};
        TextureUploadCommand upload{
            texture, PixelStorage::BYTE4, 5u,
            uint3{1u, 1u, 1u}, source.data()};
        auto write = make_texture_dispatch(shader, texture, 2u);
        reorder.visit(&upload);
        reorder.visit(&write);
        expect(reorder.command_lists().size() == 1u);
    };

    "read_write_texture_splits_sampled_suffix_and_storage_base"_test = [] {
        constexpr auto texture = 78u;
        constexpr auto shader = 79u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::READ_WRITE);
        std::array<std::byte, 4u> data{};

        Reorder suffix_reorder{FakeReorderFuncTable{state}};
        TextureUploadCommand upper_mip_write{
            texture, PixelStorage::BYTE4, 5u,
            uint3{1u, 1u, 1u}, data.data()};
        auto read_write = make_texture_dispatch(shader, texture, 2u);
        suffix_reorder.visit(&upper_mip_write);
        suffix_reorder.visit(&read_write);
        expect(suffix_reorder.command_lists().size() == 2u);

        Reorder base_reorder{FakeReorderFuncTable{state}};
        TextureDownloadCommand base_mip_read{
            texture, PixelStorage::BYTE4, 2u,
            uint3{1u, 1u, 1u}, data.data()};
        auto second_read_write = make_texture_dispatch(shader, texture, 2u);
        base_reorder.visit(&base_mip_read);
        base_reorder.visit(&second_read_write);
        expect(base_reorder.command_lists().size() == 2u);
    };

    "buffer_ranges_are_safe_near_uint64_limit"_test = [] {
        constexpr auto buffer = 80u;
        constexpr auto max_offset = std::numeric_limits<size_t>::max();
        std::array<std::byte, 8u> upload_data{};
        std::array<std::byte, 8u> download_data{};

        Reorder disjoint_reorder{FakeReorderFuncTable{
            std::make_shared<FakeReorderState>()}};
        BufferUploadCommand lower_write{
            buffer, max_offset - 8u, 4u, upload_data.data()};
        BufferDownloadCommand upper_read{
            buffer, max_offset - 4u, 4u, download_data.data()};
        disjoint_reorder.visit(&lower_write);
        disjoint_reorder.visit(&upper_read);
        expect(disjoint_reorder.command_lists().size() == 1u);

        Reorder overlap_reorder{FakeReorderFuncTable{
            std::make_shared<FakeReorderState>()}};
        BufferUploadCommand full_tail_write{
            buffer, max_offset - 8u, 8u, upload_data.data()};
        BufferDownloadCommand tail_read{
            buffer, max_offset - 1u, 1u, download_data.data()};
        overlap_reorder.visit(&full_tail_write);
        overlap_reorder.visit(&tail_read);
        expect(overlap_reorder.command_lists().size() == 2u);

        if constexpr (sizeof(size_t) >= sizeof(uint64_t)) {
            constexpr auto signed_boundary = static_cast<size_t>(
                std::numeric_limits<int64_t>::max());
            Reorder signed_crossing_reorder{FakeReorderFuncTable{
                std::make_shared<FakeReorderState>()}};
            BufferUploadCommand crossing_write{
                buffer, signed_boundary - 1u, 4u, upload_data.data()};
            BufferDownloadCommand crossing_read{
                buffer, signed_boundary + 1u, 1u, download_data.data()};
            signed_crossing_reorder.visit(&crossing_write);
            signed_crossing_reorder.visit(&crossing_read);
            expect(signed_crossing_reorder.command_lists().size() == 2u)
                << "a half-open range crossing INT64_MAX must remain an "
                   "overlapping unsigned resource range";
        }
    };

    "texture_copy_buffer_hazard_size_uses_checked_wide_products"_test = [] {
        if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
            constexpr auto buffer = 203u;
            constexpr auto texture = 204u;
            Reorder reorder{FakeReorderFuncTable{
                std::make_shared<FakeReorderState>()}};
            BufferToTextureCopyCommand texture_copy{
                buffer, 0u, texture, PixelStorage::BYTE1, 0u,
                uint3{65536u, 65536u, 1u}};
            std::byte source{};
            BufferUploadCommand overlapping_write{
                buffer,
                static_cast<size_t>(uint64_t{1u} << 31u),
                1u, &source};
            reorder.visit(&texture_copy);
            reorder.visit(&overlapping_write);
            expect(reorder.command_lists().size() == 2u)
                << "the 4-GiB texture-copy source range must not wrap to "
                   "an empty 32-bit product";
        }
    };

    "independent_commands_preserve_source_order_within_a_layer"_test = [] {
        auto state = std::make_shared<FakeReorderState>();
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> first_destination{};
        std::array<std::byte, 4u> second_destination{};
        BufferDownloadCommand first{
            201u, 0u, first_destination.size(),
            first_destination.data()};
        BufferDownloadCommand second{
            202u, 0u, second_destination.size(),
            second_destination.data()};
        reorder.visit(&first);
        reorder.visit(&second);
        auto layers = reorder.command_lists();
        expect(layers.size() == 1u);
        auto link = layers.front();
        expect(link != nullptr);
        if (link != nullptr) {
            expect(link->cmd == &first);
            link = link->p_next;
        }
        expect(link != nullptr);
        if (link != nullptr) {
            expect(link->cmd == &second);
            expect(link->p_next == nullptr);
        }
    };

    "raster_captured_resource_participates_in_reordering"_test = [] {
        constexpr auto buffer = 81u;
        constexpr auto shader = 82u;
        auto state = std::make_shared<FakeReorderState>();
        state->indexed_shader_usages.emplace(
            shader, std::vector{Usage::READ});
        state->raster_shader_captured_bindings.emplace(
            shader, std::vector{Argument{
                        .tag = Argument::Tag::BUFFER,
                        .buffer = {buffer, 0u, 4u}}});
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> source{};
        BufferUploadCommand upload{
            buffer, 0u, source.size(), source.data()};
        MeshFormat mesh_format;
        auto draw = make_empty_raster_dispatch(shader, mesh_format);
        reorder.visit(&upload);
        reorder.visit(&draw);
        expect(reorder.command_lists().size() == 2u);
    };

    "raster_captured_uniform_advances_usage_index"_test = [] {
        constexpr auto buffer = 83u;
        constexpr auto shader = 84u;
        auto state = std::make_shared<FakeReorderState>();
        state->indexed_shader_usages.emplace(
            shader, std::vector{Usage::NONE, Usage::WRITE});
        state->raster_shader_captured_bindings.emplace(
            shader, std::vector{Argument{
                        .tag = Argument::Tag::UNIFORM,
                        .uniform = {0u, 4u, 4u}}});
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> destination{};
        BufferDownloadCommand prior_read{
            buffer, 0u, destination.size(), destination.data()};
        MeshFormat mesh_format;
        auto draw = make_raster_buffer_dispatch(
            shader, buffer, 0u, destination.size(), mesh_format);
        reorder.visit(&prior_read);
        reorder.visit(&draw);
        expect(reorder.command_lists().size() == 2u);
    };

    "indirect_workload_is_charged_after_resource_layering"_test = [] {
        constexpr auto indirect_buffer = 91u;
        constexpr auto direct_buffer = 92u;
        constexpr auto indirect_shader = 93u;
        constexpr auto direct_shader = 94u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(direct_shader, Usage::READ);
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> data{};
        BufferUploadCommand indirect_source_write{
            indirect_buffer, 0u, data.size(), data.data()};
        ShaderDispatchCommand indirect{
            indirect_shader, {}, 0u, IndirectDispatchArg{.handle = indirect_buffer, .offset = 0u, .max_dispatch_size = std::numeric_limits<uint32_t>::max()}};
        BufferUploadCommand direct_source_write{
            direct_buffer, 0u, data.size(), data.data()};
        auto direct = make_buffer_dispatch(
            direct_shader, direct_buffer, 0u, data.size());

        reorder.visit(&indirect_source_write);
        reorder.visit(&indirect);
        reorder.visit(&direct_source_write);
        reorder.visit(&direct);
        expect(reorder.command_lists().size() == 3u)
            << "the oversized indirect dispatch must charge its dependency-selected layer";
    };

    "multiple_dispatch_workload_charges_every_dispatch_in_the_batch"_test = [] {
        auto state = std::make_shared<FakeReorderState>();
        Reorder reorder{FakeReorderFuncTable{state}};
        luisa::vector<uint3> dispatches;
        dispatches.emplace_back(1'100'000u, 1u, 1u);
        dispatches.emplace_back(1'100'000u, 1u, 1u);
        ShaderDispatchCommand batch{
            95u, {}, 0u, std::move(dispatches)};
        ShaderDispatchCommand following{
            96u, {}, 0u, uint3{1u, 1u, 1u}};
        reorder.visit(&batch);
        reorder.visit(&following);
        expect(command_layer(reorder, &batch) == 0u);
        expect(command_layer(reorder, &following) == 1u)
            << "a batch whose cumulative workload exceeds the layer budget "
               "must displace following independent work";
    };

    "bindless_update_contract_distinguishes_none_and_checks_slots"_test = [] {
        using namespace lc::bindless_update_detail;
        using Operation = BindlessArrayUpdateCommand::Operation;
        static_assert(valid_operation(Operation::NONE));
        static_assert(valid_operation(Operation::EMPLACE));
        static_assert(valid_operation(Operation::REMOVE));
        static_assert(!valid_operation(static_cast<Operation>(3u)));
        static_assert(!changes_slot(Operation::NONE));
        static_assert(changes_slot(Operation::EMPLACE));
        static_assert(changes_slot(Operation::REMOVE));
        static_assert(slot_in_bounds(3u, 4u));
        static_assert(!slot_in_bounds(4u, 4u));

        expect(!changes_slot(Operation::NONE))
            << "NONE must not dereference an existing backend slot";
        expect(!slot_in_bounds(4u, 4u));
    };

    "all_bindless_update_variants_feed_the_next_snapshot"_test = [] {
        using Update = BindlessArrayUpdateCommand;
        constexpr auto heap = 101u;
        constexpr auto shader = 102u;
        auto exercise_buffer = [&](auto modifications) {
            constexpr auto resource = 103u;
            auto state = std::make_shared<FakeReorderState>();
            state->shader_usages.emplace(shader, Usage::WRITE);
            Reorder reorder{FakeReorderFuncTable{state}};
            Update update{heap, std::move(modifications)};
            auto dispatch = make_bindless_dispatch(shader, heap);
            std::array<std::byte, 4u> destination{};
            BufferDownloadCommand read{
                resource, 0u, destination.size(), destination.data()};
            reorder.visit(&update);
            reorder.visit(&dispatch);
            reorder.visit(&read);
            expect(reorder.command_lists().size() == 3u);
        };
        auto exercise_texture = [&](auto modifications) {
            constexpr auto resource = 104u;
            auto state = std::make_shared<FakeReorderState>();
            state->shader_usages.emplace(shader, Usage::READ);
            Reorder reorder{FakeReorderFuncTable{state}};
            Update update{heap, std::move(modifications)};
            auto dispatch = make_bindless_dispatch(shader, heap);
            std::array<std::byte, 4u> source{};
            TextureUploadCommand write{
                resource, PixelStorage::BYTE4, 5u,
                uint3{1u, 1u, 1u}, source.data()};
            reorder.visit(&update);
            reorder.visit(&dispatch);
            reorder.visit(&write);
            expect(reorder.command_lists().size() == 3u);
        };

        luisa::vector<Update::Modification> general;
        general.emplace_back(
            0u, Update::ModifiedBuffer::emplace(103u, 0u, 4u),
            Update::ModifiedTexture{}, Update::ModifiedTexture{});
        exercise_buffer(std::move(general));

        luisa::vector<Update::BufferModification> buffers;
        buffers.emplace_back(
            0u, Update::ModifiedBuffer::emplace(103u, 0u, 4u));
        exercise_buffer(std::move(buffers));

        luisa::vector<Update::Texture2DModification> textures_2d;
        textures_2d.emplace_back(
            0u, Update::ModifiedTexture::emplace(
                    104u, Sampler::point_zero()));
        exercise_texture(std::move(textures_2d));

        luisa::vector<Update::Texture3DModification> textures_3d;
        textures_3d.emplace_back(
            0u, Update::ModifiedTexture::emplace(
                    104u, Sampler::point_zero()));
        exercise_texture(std::move(textures_3d));
    };

    "bindless_replacement_and_removal_change_future_snapshots"_test = [] {
        using Update = BindlessArrayUpdateCommand;
        constexpr auto heap = 111u;
        constexpr auto shader = 112u;
        constexpr auto old_resource = 113u;
        constexpr auto new_resource = 114u;

        {
            auto state = std::make_shared<FakeReorderState>();
            state->shader_usages.emplace(shader, Usage::WRITE);
            Reorder reorder{FakeReorderFuncTable{state}};
            luisa::vector<Update::BufferModification> initial;
            initial.emplace_back(
                0u, Update::ModifiedBuffer::emplace(
                        old_resource, 0u, 4u));
            Update initial_update{heap, std::move(initial)};
            auto old_dispatch = make_bindless_dispatch(shader, heap);
            luisa::vector<Update::BufferModification> replacement;
            replacement.emplace_back(
                0u, Update::ModifiedBuffer::emplace(
                        new_resource, 0u, 4u));
            Update replace_update{heap, std::move(replacement)};
            auto new_dispatch = make_bindless_dispatch(shader, heap);
            std::array<std::byte, 4u> old_data{};
            std::array<std::byte, 4u> new_data{};
            BufferDownloadCommand old_read{
                old_resource, 0u, old_data.size(), old_data.data()};
            BufferDownloadCommand new_read{
                new_resource, 0u, new_data.size(), new_data.data()};

            reorder.visit(&initial_update);
            reorder.visit(&old_dispatch);
            reorder.visit(&replace_update);
            reorder.visit(&new_dispatch);
            reorder.visit(&old_read);
            reorder.visit(&new_read);
            expect(command_layer(reorder, &old_read) == 2u)
                << "the replacement dispatch must stop naming the old slot resource";
            expect(command_layer(reorder, &new_read) == 4u)
                << "the replacement dispatch must name the new slot resource";
        }

        {
            auto state = std::make_shared<FakeReorderState>();
            state->shader_usages.emplace(shader, Usage::WRITE);
            Reorder reorder{FakeReorderFuncTable{state}};
            luisa::vector<Update::BufferModification> initial;
            initial.emplace_back(
                0u, Update::ModifiedBuffer::emplace(
                        old_resource, 0u, 4u));
            Update initial_update{heap, std::move(initial)};
            auto old_dispatch = make_bindless_dispatch(shader, heap);
            luisa::vector<Update::BufferModification> removal;
            removal.emplace_back(
                0u, Update::ModifiedBuffer::remove());
            Update remove_update{heap, std::move(removal)};
            auto empty_dispatch = make_bindless_dispatch(shader, heap);
            std::array<std::byte, 4u> data{};
            BufferDownloadCommand old_read{
                old_resource, 0u, data.size(), data.data()};

            reorder.visit(&initial_update);
            reorder.visit(&old_dispatch);
            reorder.visit(&remove_update);
            reorder.visit(&empty_dispatch);
            reorder.visit(&old_read);
            expect(command_layer(reorder, &old_read) == 2u)
                << "a removed slot must not participate in later dispatch snapshots";
        }
    };

    "bindless_write_usage_waits_for_prior_direct_texture_read"_test = [] {
        // Same root cause as
        // bindless_write_usage_marks_snapshot_textures_as_writes: with the
        // texture registered as a read, a WRITE-usage dispatch ignored
        // prior reads of the texture and could share their layer (WAR
        // hazard) instead of starting one layer later.
        constexpr auto texture = 121u;
        constexpr auto heap = 122u;
        constexpr auto shader = 123u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::WRITE);
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = texture, .is_buffer = false}});
        Reorder reorder{FakeReorderFuncTable{state}};
        std::array<std::byte, 4u> destination{};
        TextureDownloadCommand prior_read{
            texture, PixelStorage::BYTE4, 0u,
            uint3{1u, 1u, 1u}, destination.data()};
        auto dispatch = make_bindless_dispatch(shader, heap);
        reorder.visit(&prior_read);
        reorder.visit(&dispatch);
        expect(reorder.command_lists().size() == 2u)
            << "a WRITE-usage bindless dispatch must start one layer after "
               "a prior direct read of a snapshot texture (WAR)";
    };

    "bindless_write_usage_serializes_repeated_texture_writes"_test = [] {
        // Same root cause: with the texture registered as a read, two
        // consecutive WRITE-usage dispatches were chained through
        // read layers (which do not order writes), so both could land
        // in one layer (WAW hazard).
        constexpr auto texture = 131u;
        constexpr auto heap = 132u;
        constexpr auto shader = 133u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::WRITE);
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = texture, .is_buffer = false}});
        Reorder reorder{FakeReorderFuncTable{state}};
        auto first = make_bindless_dispatch(shader, heap);
        auto second = make_bindless_dispatch(shader, heap);
        reorder.visit(&first);
        reorder.visit(&second);
        expect(reorder.command_lists().size() == 2u)
            << "repeated WRITE-usage dispatches on one snapshot texture "
               "must occupy distinct layers (WAW)";
    };

    "bindless_write_usage_serializes_later_direct_texture_write"_test = [] {
        // Same root cause: a direct upload after a WRITE-usage dispatch
        // used to be ordered only through the texture's read layer. That
        // happened to add a layer, but the invariant to lock is that the
        // upload starts strictly after the writing dispatch.
        constexpr auto texture = 141u;
        constexpr auto heap = 142u;
        constexpr auto shader = 143u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::WRITE);
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = texture, .is_buffer = false}});
        Reorder reorder{FakeReorderFuncTable{state}};
        auto dispatch = make_bindless_dispatch(shader, heap);
        std::array<std::byte, 4u> source{};
        TextureUploadCommand upload{
            texture, PixelStorage::BYTE4, 0u,
            uint3{1u, 1u, 1u}, source.data()};
        reorder.visit(&dispatch);
        reorder.visit(&upload);
        expect(reorder.command_lists().size() == 2u)
            << "a direct upload after a bindless-written texture must "
               "start on a later layer than the writing dispatch";
    };

    "bindless_read_usage_keeps_sharing_texture_layer"_test = [] {
        // Guard against over-serialization from the fix: READ-usage
        // bindless snapshots must still register textures as reads, so
        // hazard-free readers keep sharing one layer.
        constexpr auto texture = 151u;
        constexpr auto heap = 152u;
        constexpr auto shader = 153u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::READ);
        state->bindless_resources.emplace(
            heap, std::vector{FakeReorderState::Resource{
                      .handle = texture, .is_buffer = false}});
        Reorder reorder{FakeReorderFuncTable{state}};
        auto dispatch = make_bindless_dispatch(shader, heap);
        std::array<std::byte, 4u> destination{};
        TextureDownloadCommand direct_read{
            texture, PixelStorage::BYTE4, 0u,
            uint3{1u, 1u, 1u}, destination.data()};
        reorder.visit(&dispatch);
        reorder.visit(&direct_read);
        expect(reorder.command_lists().size() == 1u)
            << "READ-usage bindless snapshots must not force extra layers";
    };

    "fast_bindless_path_matches_eager_across_hazards_and_updates"_test = [] {
        using Update = BindlessArrayUpdateCommand;
        constexpr auto heap1 = 301u;
        constexpr auto heap2 = 302u;
        constexpr auto empty_heap = 303u;
        constexpr auto read_shader = 311u;
        constexpr auto write_shader = 312u;
        constexpr auto direct_read_write_shader = 313u;
        constexpr auto buf_a = 401u;
        constexpr auto buf_a_alias = 402u;
        constexpr auto buf_b = 403u;
        constexpr auto buf_c = 404u;
        constexpr auto tex_a = 501u;
        constexpr auto tex_a_alias = 502u;

        auto make_state = [=] {
            auto s = std::make_shared<FakeReorderState>();
            s->buffer_aliases.emplace(buf_a_alias, buf_a);
            s->texture_aliases.emplace(tex_a_alias, tex_a);
            s->shader_usages.emplace(read_shader, Usage::READ);
            s->shader_usages.emplace(write_shader, Usage::WRITE);
            s->indexed_shader_usages.emplace(
                direct_read_write_shader,
                std::vector{Usage::READ, Usage::WRITE});
            s->bindless_resources.emplace(
                heap1, std::vector{
                           FakeReorderState::Resource{.handle = buf_a, .is_buffer = true},
                           FakeReorderState::Resource{.handle = tex_a, .is_buffer = false}});
            s->bindless_resources.emplace(
                heap2, std::vector{
                           FakeReorderState::Resource{.handle = buf_a_alias, .is_buffer = true},
                           FakeReorderState::Resource{.handle = buf_b, .is_buffer = true}});
            s->bindless_resources.emplace(empty_heap, std::vector<FakeReorderState::Resource>{});
            return s;
        };

        auto run_sequence = [&](auto &reorder, std::vector<Command const *> &ordered_cmds) {
            std::array<std::byte, 4u> data{};
            // 1. Direct write -> bindless read -> direct write (RAW + WAR via alias)
            BufferUploadCommand upload_a{buf_a, 0u, 4u, data.data()};
            auto bdls_read_1 = make_bindless_dispatch(read_shader, heap1);
            auto bdls_read_2 = make_bindless_dispatch(read_shader, heap1);
            BufferUploadCommand upload_a_alias{buf_a_alias, 0u, 4u, data.data()};
            // 2. Bindless write on heap1 -> bindless read on heap2 (overlapping canonical alias)
            auto bdls_write_1 = make_bindless_dispatch(write_shader, heap1);
            auto bdls_read_heap2 = make_bindless_dispatch(read_shader, heap2);
            // 3. Direct read of texture alias after bindless write on heap1 (RAW)
            TextureDownloadCommand read_tex_alias{
                tex_a_alias, PixelStorage::BYTE4, 0u, uint3{1u, 1u, 1u}, data.data()};
            // 4. Empty bindless write must not falsely serialize with heap1
            auto empty_write = make_bindless_dispatch(write_shader, empty_heap);
            // 5. Mid-batch BindlessArrayUpdateCommand replacing slot on heap1
            luisa::vector<Update::BufferModification> mods_add;
            mods_add.emplace_back(0u, Update::ModifiedBuffer::emplace(buf_c, 0u, 4u));
            Update update_add{heap1, std::move(mods_add)};
            auto bdls_write_after_update = make_bindless_dispatch(write_shader, heap1);
            luisa::vector<Update::BufferModification> mods_rem;
            mods_rem.emplace_back(0u, Update::ModifiedBuffer::remove());
            Update update_rem{heap1, std::move(mods_rem)};
            auto bdls_write_after_remove = make_bindless_dispatch(write_shader, heap1);
            BufferDownloadCommand read_c{buf_c, 0u, 4u, data.data()};

            // Same-dispatch direct + bindless argument
            std::array<Argument, 2u> combo_args{
                Argument{.tag = Argument::Tag::BINDLESS_ARRAY, .bindless_array = {heap2}},
                Argument{.tag = Argument::Tag::BUFFER, .buffer = {buf_b, 0u, 4u}}};
            luisa::vector<std::byte> combo_buf(sizeof(combo_args));
            std::memcpy(combo_buf.data(), combo_args.data(), sizeof(combo_args));
            ShaderDispatchCommand combo_dispatch{
                direct_read_write_shader, std::move(combo_buf), 2u, uint3{1u, 1u, 1u}};
            BufferDownloadCommand read_b_after_combo{buf_b, 0u, 4u, data.data()};

            ordered_cmds = {
                &upload_a, &bdls_read_1, &bdls_read_2, &upload_a_alias,
                &bdls_write_1, &bdls_read_heap2, &read_tex_alias, &empty_write,
                &update_add, &bdls_write_after_update, &update_rem,
                &bdls_write_after_remove, &read_c, &combo_dispatch, &read_b_after_combo};
            for (auto const *cmd : ordered_cmds) {
                cmd->accept(reorder);
            }
            std::vector<size_t> layers;
            layers.reserve(ordered_cmds.size());
            for (auto const *cmd : ordered_cmds) {
                layers.emplace_back(command_layer(reorder, cmd));
            }
            return layers;
        };

        auto eager_state = make_state();
        auto fast_state = make_state();
        Reorder eager_reorder{FakeReorderFuncTable{eager_state}};
        FastReorder fast_reorder{FastFakeReorderFuncTable{{fast_state}, nullptr}};
        std::vector<Command const *> eager_cmds;
        std::vector<Command const *> fast_cmds;
        auto eager_layers = run_sequence(eager_reorder, eager_cmds);
        auto fast_layers = run_sequence(fast_reorder, fast_cmds);

        expect(eager_layers.size() == fast_layers.size());
        for (size_t i = 0u; i < eager_layers.size(); ++i) {
            expect(fast_layers[i] == eager_layers[i])
                << "command " << i << " layer mismatch: fast=" << fast_layers[i]
                << " eager=" << eager_layers[i];
        }
    };

    "fast_bindless_path_avoids_traversing_large_read_only_heaps"_test = [] {
        constexpr auto heap = 601u;
        constexpr auto shader = 602u;
        auto state = std::make_shared<FakeReorderState>();
        state->shader_usages.emplace(shader, Usage::READ);
        std::vector<FakeReorderState::Resource> resources;
        resources.reserve(10'000u);
        for (uint64_t i = 0u; i < 10'000u; ++i) {
            resources.emplace_back(FakeReorderState::Resource{
                .handle = 10'000u + i, .is_buffer = (i % 10u != 0u)});
        }
        state->bindless_resources.emplace(heap, std::move(resources));

        auto traverse_count = std::make_shared<size_t>(0u);
        FastFakeReorderFuncTable table{{state}, traverse_count};
        FastReorder reorder{std::move(table)};
        std::vector<ShaderDispatchCommand> dispatches;
        dispatches.reserve(32u);
        for (size_t i = 0u; i < 32u; ++i) {
            dispatches.emplace_back(make_bindless_dispatch(shader, heap));
        }
        for (auto const &d : dispatches) {
            reorder.visit(&d);
        }
        expect(*traverse_count == 0u)
            << "fast bindless reorder must never traverse the full heap for read-only dispatches";
        expect(reorder.command_lists().size() == 1u)
            << "concurrent read-only dispatches over a 10k-resource heap must share one layer";

        std::array<std::byte, 4u> data{};
        BufferUploadCommand write_hit{10'001u, 0u, 4u, data.data()};
        BufferUploadCommand write_miss{999'999u, 0u, 4u, data.data()};
        reorder.visit(&write_hit);
        reorder.visit(&write_miss);
        expect(*traverse_count == 0u);
        expect(command_layer(reorder, &write_hit) == 1u)
            << "writing a buffer inside the 10k heap must wait for prior bindless reads (WAR)";
        expect(command_layer(reorder, &write_miss) == 0u)
            << "writing an unrelated buffer must not be delayed by the bindless heap";
    };
}
