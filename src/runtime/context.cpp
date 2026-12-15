#include <luisa/version.h>
#include <luisa/core/dynamic_module.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/core/binary_io.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/optional.h>

#include <array>
#include <cctype>
#include <optional>

// Hack to make LLVM happy. The following code is not used but *must* be included in the shared library!!!!

#ifdef LUISA_PLATFORM_UNIX

namespace llvm_hack {

union CWrapperFunctionResultDataUnion {
    char *ValuePtr;
    char Value[sizeof(ValuePtr)];
};

typedef struct {
    CWrapperFunctionResultDataUnion Data;
    size_t Size;
} CWrapperFunctionResult;

extern "C" CWrapperFunctionResult llvm_orc_registerEHFrameSectionWrapper(const char *Data, size_t Size) {
    CWrapperFunctionResult r;
    r.Data.ValuePtr = nullptr;
    r.Size = 0;
    return r;
}
extern "C" CWrapperFunctionResult llvm_orc_deregisterEHFrameSectionWrapper(const char *Data, size_t Size) {
    CWrapperFunctionResult r;
    r.Data.ValuePtr = nullptr;
    r.Size = 0;
    return r;
}

}// namespace llvm_hack

#endif

namespace luisa::compute {

struct BackendModule {
    using BackendDeviceNames = Context::StaticBackendDeviceNames;
    DynamicModule module;
    Device::Creator *creator;
    Device::Deleter *deleter;
    BackendDeviceNames *backend_device_names;
};

struct ValidationLayer {
    using Creator = DeviceInterface *(Context &&ctx, luisa::shared_ptr<DeviceInterface> &&native);
    DynamicModule module;
    Creator *creator{};
    Device::Deleter *deleter{};
};

// Make context global, so dynamic modules cannot be redundantly loaded
namespace detail {

struct StaticBackendRegistration {
    Context::StaticBackendCreator *creator{};
    Context::StaticBackendDeleter *deleter{};
    Context::StaticBackendDeviceNames *device_names{};
};

struct StaticBackendRegistry {
    std::mutex mutex;
    luisa::unordered_map<luisa::string, StaticBackendRegistration> backends;
};

[[nodiscard]] StaticBackendRegistry &static_backend_registry() noexcept {
    static StaticBackendRegistry registry;
    return registry;
}

[[nodiscard]] luisa::optional<StaticBackendRegistration>
find_static_backend(luisa::string_view backend_name) noexcept {
    auto &registry = static_backend_registry();
    std::scoped_lock lock{registry.mutex};
    if (auto iter = registry.backends.find(luisa::string{backend_name});
        iter != registry.backends.cend()) {
        return iter->second;
    }
    return luisa::nullopt;
}

// The standalone SIMD CPU backend has been merged into the fallback backend.
// Accept the old device/plugin name for one release so scripts and applications
// keep working, but always resolve it to the surviving backend: the dynamic
// module that is loaded, the reported Device::backend_name(), and the execution
// model all describe "fallback".
[[nodiscard]] bool is_legacy_cpu_backend_name(luisa::string_view name) noexcept {
    return name == "simd";
}

[[nodiscard]] luisa::string normalize_cpu_backend_alias(
    luisa::string_view backend_name) noexcept {
    if (is_legacy_cpu_backend_name(backend_name)) {
        LUISA_WARNING_WITH_LOCATION(
            "Backend name 'simd' is deprecated and will be removed in the next "
            "release; using the unified 'fallback' CPU backend instead.");
        return luisa::string{"fallback"};
    }
    return luisa::string{backend_name};
}

class ContextImpl {

public:
    luisa::filesystem::path runtime_directory;
    luisa::filesystem::path data_directory;
    luisa::unordered_map<luisa::string, luisa::unique_ptr<BackendModule>> loaded_backends;
    luisa::vector<luisa::string> installed_backends;
    ValidationLayer validation_layer;
    luisa::unordered_map<luisa::string, luisa::unique_ptr<luisa::filesystem::path>> runtime_subdir_paths;
    luisa::unordered_map<luisa::string, luisa::unique_ptr<luisa::filesystem::path>> data_subdir_paths;
    std::mutex runtime_subdir_mutex;
    std::mutex data_subdir_mutex;
    std::mutex module_mutex;

    [[nodiscard]] const BackendModule &load_backend(const luisa::string &backend_name) noexcept {
        if (
            std::find(
                installed_backends.cbegin(),
                installed_backends.cend(),
                backend_name) == installed_backends.cend()) {
            LUISA_ERROR_WITH_LOCATION("Backend '{}' is not installed.", backend_name);
        }

        std::scoped_lock lock{module_mutex};
        if (
            auto iter = loaded_backends.find(backend_name);
            iter != loaded_backends.cend()) {
            return *iter->second;
        }
        BackendModule m{};
        if (auto static_backend = find_static_backend(backend_name)) {
            m.creator = static_backend->creator;
            m.deleter = static_backend->deleter;
            m.backend_device_names = static_backend->device_names;
        } else {
            m.module = DynamicModule::load(
                runtime_directory,
                luisa::format("luisa-backend-{}", backend_name));
            LUISA_ASSERT(m.module, "Failed to load backend '{}'.", backend_name);
            auto backend_version = m.module.function<int()>("backend_version");
            LUISA_ASSERT(backend_version != nullptr, "Backend '{}' does not export version info.", backend_name);
            LUISA_ASSERT(backend_version() == LUISA_COMPUTE_VERSION,
                         "Backend '{}' version mismatch: compiled with {}, loaded {}.",
                         backend_name, LUISA_COMPUTE_VERSION, backend_version());
            m.creator = m.module.function<Device::Creator>("create");
            m.deleter = m.module.function<Device::Deleter>("destroy");
            m.backend_device_names = m.module.function<BackendModule::BackendDeviceNames>("backend_device_names");
        }
        LUISA_ASSERT(m.creator != nullptr && m.deleter != nullptr &&
                         m.backend_device_names != nullptr,
                     "Backend '{}' has an incomplete registration.", backend_name);
        auto pm = loaded_backends.emplace(
                                     backend_name,
                                     luisa::make_unique<BackendModule>(std::move(m)))
                      .first->second.get();
        return *pm;
    }

    [[nodiscard]] const ValidationLayer &load_validation_layer() noexcept {
        std::scoped_lock lock{module_mutex};
        if (!validation_layer.module) {
            validation_layer.module = DynamicModule::load(runtime_directory, "luisa-validation-layer");
            validation_layer.creator = validation_layer.module.function<ValidationLayer::Creator>("create");
            validation_layer.deleter = validation_layer.module.function<Device::Deleter>("destroy");
        }

        return validation_layer;
    }

    explicit ContextImpl(luisa::string_view program_path, luisa::string_view data_dir) noexcept {
        using namespace std::string_view_literals;

        // program_path is application-supplied narrow text (usually argv[0]).
        // path_from_narrow() decodes it exactly like path's narrow constructor,
        // but reports an unrepresentable name through its return value instead of
        // throwing (the library is built without C++ exceptions, where that throw
        // would terminate the process). A failed decode leaves the path empty and
        // the fallbacks below resolve it to the current executable.
        luisa::filesystem::path program;
        if (!path_from_narrow(program_path, program)) [[unlikely]] {
            LUISA_WARNING_WITH_LOCATION(
                "Program path '{}' cannot be represented in the ANSI code page; "
                "using the current executable path instead.",
                program_path);
        }
        LUISA_INFO(
            "Created context for program '{}'.",
            luisa::to_string(program.filename()));

        {
            if (!program.empty() && !luisa::filesystem::exists(program) && program.has_parent_path()) {
                program = program.parent_path();
            }
            if (program.empty()) {
                program = luisa::current_executable_path();
            } else if (program.is_relative()) {
                program = luisa::filesystem::absolute(program);
            }
            program = luisa::filesystem::canonical(program);
            if (luisa::filesystem::is_directory(program)) {
                runtime_directory = std::move(program);
            } else {
                runtime_directory = luisa::filesystem::canonical(program.parent_path());
            }
            luisa::filesystem::path data_dir_path;
            if (data_dir.empty() || !path_from_narrow(data_dir, data_dir_path)) [[unlikely]] {
                if (!data_dir.empty()) {
                    LUISA_WARNING_WITH_LOCATION(
                        "Data directory '{}' cannot be represented in the ANSI code page; "
                        "using the current working directory instead.",
                        data_dir);
                }
                data_directory = luisa::filesystem::current_path();
            } else {
                data_directory = luisa::filesystem::canonical(data_dir_path);
            }

            LUISA_INFO(
                "Runtime directory: {}.",
                luisa::to_string(runtime_directory));
            DynamicModule::add_search_path(runtime_directory);
        }
        installed_backends = Context::discover_backends(runtime_directory);
    }

    explicit ContextImpl(luisa::string_view program_path) noexcept {
        using namespace std::string_view_literals;

        // See the comment in the two-argument constructor: narrow decoding goes
        // through path_from_narrow() so it can never throw.
        luisa::filesystem::path program;
        if (!path_from_narrow(program_path, program)) [[unlikely]] {
            LUISA_WARNING_WITH_LOCATION(
                "Program path '{}' cannot be represented in the ANSI code page; "
                "using the current executable path instead.",
                program_path);
        }
        LUISA_INFO(
            "Created context for program '{}'.",
            luisa::to_string(program.filename()));

        {
            if (!program.empty() && !luisa::filesystem::exists(program) && program.has_parent_path()) {
                program = program.parent_path();
            }
            if (program.empty()) {
                program = luisa::current_executable_path();
            } else if (program.is_relative()) {
                program = luisa::filesystem::absolute(program);
            }
            program = luisa::filesystem::canonical(program);
            if (luisa::filesystem::is_directory(program)) {
                runtime_directory = std::move(program);
            } else {
                runtime_directory = luisa::filesystem::canonical(program.parent_path());
            }
            data_directory =
#if defined(LUISA_PLATFORM_IOS)
                luisa::filesystem::current_path();
#else
                runtime_directory;
#endif
            LUISA_INFO(
                "Runtime directory: {}.",
                luisa::to_string(runtime_directory));
            DynamicModule::add_search_path(runtime_directory);
        }
        installed_backends = Context::discover_backends(runtime_directory);
    }

    ~ContextImpl() noexcept {
        // Backend plugins are deliberately left mapped: release() hands the handle
        // to the OS loader instead of freeing it.
        //
        // Loading a GPU backend does more than make create/destroy reachable - it
        // lets the backend and the driver it pulls in (nvcuda.dll for the cuda
        // backend) register process-detach and thread-notification state that points
        // back into the module image. FreeLibrary leaves those references dangling,
        // and the next time the loader walks them - LdrShutdownProcess during
        // ExitProcess - it branches into an address that belongs to no mapped module
        // any more. On Windows that showed up as an execute access violation
        // (0xC0000005 with param[0] == 8 and the ip outside every loaded module)
        // after the program had already finished all of its work, in every process
        // that had created a cuda device; keeping the plugins loaded makes it go
        // away (test_cuda_graph went from 0xC0000005 to a clean exit).
        //
        // Plugin images are process-lifetime resources anyway: the per-device state
        // is torn down by the device destructors, and the mappings are reclaimed
        // with the process. Repeated Context create/destroy cycles only bump the
        // loader's module reference count.
        for (auto &&[backend_name, backend_module] : loaded_backends) {
            static_cast<void>(backend_name);
            if (backend_module) {
                static_cast<void>(backend_module->module.release());
            }
        }
        static_cast<void>(validation_layer.module.release());
        DynamicModule::remove_search_path(runtime_directory);
    }
};

}// namespace detail

Context::Context(string_view program_path, string_view data_dir) noexcept
    : _impl{luisa::make_shared<detail::ContextImpl>(program_path, data_dir)} {}

Context::Context(string_view program_path) noexcept
    : _impl{luisa::make_shared<detail::ContextImpl>(program_path)} {}

void Context::register_static_backend(
    luisa::string_view backend_name,
    StaticBackendCreator *creator,
    StaticBackendDeleter *deleter,
    StaticBackendDeviceNames *device_names) noexcept {
    LUISA_ASSERT(!backend_name.empty(),
                 "A static backend must have a non-empty name.");
    LUISA_ASSERT(creator != nullptr && deleter != nullptr &&
                     device_names != nullptr,
                 "Static backend '{}' has null entry points.", backend_name);
    luisa::string normalized_name{backend_name};
    for (auto &c : normalized_name) {
        c = static_cast<char>(
            std::tolower(static_cast<unsigned char>(c)));
    }
    auto registration = detail::StaticBackendRegistration{
        .creator = creator,
        .deleter = deleter,
        .device_names = device_names};
    auto &registry = detail::static_backend_registry();
    std::scoped_lock lock{registry.mutex};
    auto [iter, inserted] = registry.backends.try_emplace(
        normalized_name, registration);
    LUISA_ASSERT(
        inserted ||
            (iter->second.creator == creator &&
             iter->second.deleter == deleter &&
             iter->second.device_names == device_names),
        "Static backend '{}' was registered with different entry points.",
        normalized_name);
}

Device Context::create_device(
    luisa::string_view backend_name_in,
    const DeviceConfig *settings,
    bool enable_validation) noexcept {
    luisa::string backend_name = detail::normalize_cpu_backend_alias(backend_name_in);
    auto &&m = _impl->load_backend(backend_name);
    auto interface = m.creator(Context{_impl}, settings);
    interface->_backend_name = std::move(backend_name);
    auto handle = Device::Handle{
        interface,
        [impl = _impl, deleter = m.deleter](auto p) noexcept {
            deleter(p);
        }};
    if (enable_validation) {
        auto &validation_layer = _impl->load_validation_layer();
        auto layer_handle = Device::Handle{
            validation_layer.creator(Context{_impl}, std::move(handle)),
            [impl = _impl](auto layer) noexcept {
                impl->validation_layer.deleter(layer);
            }};
        return Device{std::move(layer_handle)};
    }
    return Device{std::move(handle)};
}

Device Context::create_device(luisa::string_view backend_name, const DeviceConfig *settings) noexcept {
    auto enable_validation = [] {
        using namespace std::string_view_literals;
        if (auto env = getenv("LUISA_ENABLE_VALIDATION")) {
            return env == "1"sv;
        }
        return false;
    }();
    return create_device(backend_name, settings, enable_validation);
}

Context::Context(luisa::shared_ptr<detail::ContextImpl> impl) noexcept
    : _impl{std::move(impl)} {}

Context::~Context() noexcept = default;

luisa::vector<luisa::string> Context::discover_backends(
    const luisa::filesystem::path &runtime_dir) noexcept {
    using namespace std::string_view_literals;
    std::error_code ec;
    if (runtime_dir.empty() || !luisa::filesystem::is_directory(runtime_dir, ec)) {
        return {};
    }
    luisa::vector<luisa::string> names;
    {
        auto &registry = detail::static_backend_registry();
        std::scoped_lock lock{registry.mutex};
        names.reserve(registry.backends.size());
        for (auto &&entry : registry.backends) { names.emplace_back(entry.first); }
    }
    constexpr std::array prefixes{"luisa-backend-"sv, "libluisa-backend-"sv};
    luisa::filesystem::directory_iterator it{runtime_dir, ec}, end;
    for (; !ec && it != end; it.increment(ec)) {
        std::error_code file_ec;
        if (!it->is_regular_file(file_ec)) { continue; }
        const auto &path = it->path();
        const auto ext = path.extension();
        if (ext != ".so" && ext != ".dll" && ext != ".dylib") { continue; }
        const auto filename = luisa::to_string(path.stem());
        for (auto prefix : prefixes) {
            if (filename.size() > prefix.size() && filename.starts_with(prefix)) {
                auto name = filename.substr(prefix.size());
                for (auto &c : name) {
                    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                }
                names.emplace_back(std::move(name));
                break;
            }
        }
    }
    luisa::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

DeviceExecutionInfo::Model Context::backend_execution_model(luisa::string_view backend_name) noexcept {
    using Model = DeviceExecutionInfo::Model;
    // Resolve the one-release "simd" alias without warning: this query is also
    // used by tests and tools that legitimately probe the legacy name.
    auto normalized_name = detail::is_legacy_cpu_backend_name(backend_name) ?
                               luisa::string_view{"fallback"} :
                               backend_name;
    static constexpr struct {
        luisa::string_view name;
        Model model;
    } models[] = {
#if __has_include("backend_models.inl")
#include "backend_models.inl"
#endif
        {"", Model::UNKNOWN}};
    for (auto &&entry : models) {
        if (entry.name == normalized_name) { return entry.model; }
    }
    return Model::UNKNOWN;
}

luisa::span<const luisa::string> Context::installed_backends() const noexcept {
    return _impl->installed_backends;
}

Device Context::create_default_device() noexcept {
    LUISA_ASSERT(!installed_backends().empty(), "No backends installed.");
    return create_device(installed_backends().front());
}

luisa::vector<luisa::string> Context::backend_device_names(luisa::string_view backend_name_in) const noexcept {
    luisa::string backend_name{backend_name_in};
    for (auto &c : backend_name) { c = static_cast<char>(std::tolower(c)); }
    backend_name = detail::normalize_cpu_backend_alias(backend_name);
    auto &&m = _impl->load_backend(backend_name);
    luisa::vector<luisa::string> names;
    m.backend_device_names(names);
    return names;
}

const luisa::filesystem::path &Context::runtime_directory() const noexcept {
    return _impl->runtime_directory;
}

const luisa::filesystem::path &Context::data_directory() const noexcept {
    return _impl->data_directory;
}

const DynamicModule &Context::load_backend(luisa::string_view backend_name) const noexcept {
    return _impl->load_backend(detail::normalize_cpu_backend_alias(backend_name)).module;
}

const luisa::filesystem::path &Context::create_runtime_subdir(luisa::string_view folder_name) const noexcept {
    std::lock_guard lock{_impl->runtime_subdir_mutex};
    auto iter = _impl->runtime_subdir_paths.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
        luisa::string{folder_name},
#else
        folder_name,
#endif
        luisa::lazy_construct([&]() {
            // `path / narrow_string_view` converts the bytes through the ANSI code
            // page and throws when they are not representable, so decode first.
            luisa::filesystem::path subdir;
            if (!path_from_narrow(folder_name, subdir)) [[unlikely]] {
                LUISA_WARNING_WITH_LOCATION(
                    "Runtime sub-directory '{}' cannot be represented in the ANSI code page.",
                    folder_name);
            }
            auto dir = runtime_directory() / subdir;
            std::error_code ec;
            luisa::filesystem::create_directories(dir, ec);
            if (ec) [[unlikely]] {
                LUISA_WARNING_WITH_LOCATION(
                    "Failed to create runtime sub-directory '{}': {}.",
                    to_string(dir), ec.message());
            }
            return luisa::make_unique<luisa::filesystem::path>(std::move(dir));
        }));
    return *iter.first->second;
}

const luisa::filesystem::path &Context::create_data_subdir(luisa::string_view folder_name) const noexcept {
    std::lock_guard lock{_impl->data_subdir_mutex};
    auto iter = _impl->data_subdir_paths.try_emplace(
#ifdef LUISA_USE_SYSTEM_STL
        luisa::string{folder_name},
#else
        folder_name,
#endif
        luisa::lazy_construct([&]() {
            // See create_runtime_subdir(): append a decoded path, never raw bytes.
            luisa::filesystem::path subdir;
            if (!path_from_narrow(folder_name, subdir)) [[unlikely]] {
                LUISA_WARNING_WITH_LOCATION(
                    "Data sub-directory '{}' cannot be represented in the ANSI code page.",
                    folder_name);
            }
            auto dir = data_directory() / subdir;
            std::error_code ec;
            luisa::filesystem::create_directories(dir, ec);
            if (ec) [[unlikely]] {
                LUISA_WARNING_WITH_LOCATION(
                    "Failed to create data sub-directory '{}': {}.",
                    to_string(dir), ec.message());
            }
            return luisa::make_unique<luisa::filesystem::path>(std::move(dir));
        }));
    return *iter.first->second;
}

}// namespace luisa::compute
