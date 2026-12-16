#include "glslang_compiler.h"

#include <cstring>
#include <fstream>
#include <mutex>

#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <SPIRV/GlslangToSpv.h>

#include <luisa/core/logging.h>
#include <luisa/core/stl/filesystem.h>

namespace lc::vk {

namespace {
namespace glslang_compiler_detail {

// glslang keeps process-global tables, so process initialisation happens once
// and is never torn down while shaders may still be compiled; parsing is
// serialised because the front end shares those tables (R13).
void ensure_glslang_initialized() noexcept {
    static std::once_flag init_flag;
    std::call_once(init_flag, [] {
        if (!glslang::InitializeProcess()) {
            LUISA_WARNING("glslang::InitializeProcess() failed; GLSL native "
                          "shaders will not compile.");
        }
    });
}

std::mutex &glslang_mutex() noexcept {
    static std::mutex mutex;
    return mutex;
}

uint32_t glsl_version_number(luisa::string_view source) noexcept {
    // glslang wants the client to state the language version; `#version 450`
    // is the Vulkan GLSL default, so it is only overridden when the source
    // asks for more.
    auto version = 450u;
    if (auto at = source.find("#version"); at != luisa::string_view::npos) {
        auto pos = at + 8u;
        while (pos < source.size() && (source[pos] == ' ' || source[pos] == '\t')) {
            pos++;
        }
        auto value = 0u;
        while (pos < source.size() && source[pos] >= '0' && source[pos] <= '9') {
            value = value * 10u + static_cast<uint32_t>(source[pos] - '0');
            pos++;
        }
        if (value != 0u) { version = value; }
    }
    return version;
}

// File-system includer backing `#include` directives in GLSL sources. GLSL
// only resolves includes when the source declares
// `#extension GL_GOOGLE_include_directive : require`; without it glslang
// rejects the directive itself. The search order mirrors the compiler CLIs:
// quoted includes look in the directory of the includer first (so nested
// includes resolve relative to the file that names them), then each external
// include directory, then the header name as-is (the current working
// directory); angle-bracket includes skip the includer directory. The
// includer borrows the caller's `include_dirs` and is attached to every
// parse, so a missing header reports a "could not find" error instead of
// glslang's default "not supported".
// GLSL include names are taken from the shader source, which is UTF-8 text, so
// they are decoded with path_from_utf8(): filesystem::path's own narrow
// conversion uses the ANSI code page and throws std::system_error on bytes that
// page cannot represent, which these noexcept overrides cannot survive. An
// undecodable name yields an empty path, i.e. a header that is simply not found.
[[nodiscard]] luisa::filesystem::path glsl_include_path(luisa::string_view text) noexcept {
    luisa::filesystem::path result;
    static_cast<void>(luisa::path_from_utf8(text, result));
    return result;
}

class GlslFileIncluder final : public glslang::TShader::Includer {
  public:
    explicit GlslFileIncluder(
        luisa::span<const luisa::filesystem::path> include_dirs) noexcept
        : _include_dirs{include_dirs} {}
    IncludeResult *includeLocal(const char *header_name,
                                const char *includer_name,
                                size_t /*inclusion_depth*/) override {
        if (includer_name != nullptr) {
            if (auto *result = read_file(glsl_include_path(includer_name).parent_path() /
                                         glsl_include_path(header_name))) {
                return result;
            }
        }
        return includeSystem(header_name, includer_name, 0u);
    }

    IncludeResult *includeSystem(const char *header_name,
                                 const char * /*includer_name*/,
                                 size_t /*inclusion_depth*/) override {
        for (auto &&dir : _include_dirs) {
            if (auto *result = read_file(dir / glsl_include_path(header_name))) { return result; }
        }
        // Fallback: the header name as-is, relative to the current working
        // directory, matching the compiler CLIs' last-resort behaviour.
        return read_file(glsl_include_path(header_name));
    }

    void releaseInclude(IncludeResult *result) override {
        if (result != nullptr) {
            delete[] static_cast<char *>(result->userData);
            delete result;
        }
    }

private:
    [[nodiscard]] static IncludeResult *read_file(
        const luisa::filesystem::path &path) {
        // `std::ifstream` stays instead of `luisa::BinaryFileStream`: this
        // overload opens the platform path (a GLSL include path may be
        // Unicode), whereas the luisa stream only takes a `luisa::string` and
        // would re-enter the lossy ANSI conversion documented below.
        std::ifstream file{path, std::ios::binary | std::ios::ate};
        if (!file) { return nullptr; }
        auto end = file.tellg();
        if (end < 0) { return nullptr; }
        auto length = static_cast<size_t>(end);
        // One extra NUL keeps the payload safe for consumers treating the
        // buffer as a C string; the explicit headerLength stays authoritative.
        auto *content = new char[length + 1u];
        file.seekg(0, std::ios::beg);
        if (length > 0 && !file.read(content, static_cast<std::streamsize>(length))) {
            delete[] content;
            return nullptr;
        }
        content[length] = '\0';
        // includeName is only echoed back in diagnostics: luisa::to_string()
        // degrades lossily for names the ANSI code page cannot represent, while
        // path::generic_string() would throw (the decoded path may hold any
        // Unicode scalar because GLSL sources are UTF-8).
        auto include_name = std::string{luisa::to_string(path)};
        return new IncludeResult{
            include_name, content, length, content};
    }

    luisa::span<const luisa::filesystem::path> _include_dirs;
};

}  // namespace glslang_compiler_detail
}// namespace

GlslCompileResult compile_glsl_to_spirv(
    luisa::string_view source, luisa::string_view entry_point,
    bool optimize, bool debug,
    luisa::span<const luisa::filesystem::path> include_dirs,
    GlslShaderStage stage) noexcept {
    GlslCompileResult result;
    if (source.empty()) {
        result.error = "GLSL source is empty.";
        return result;
    }
    // glslang needs the stage twice: once to pick the front end that parses the
    // source, and once to fetch the linked intermediate of that stage.
    auto lang = [stage]() noexcept {
        switch (stage) {
            case GlslShaderStage::Vertex: return EShLangVertex;
            case GlslShaderStage::Fragment: return EShLangFragment;
            case GlslShaderStage::Compute: break;
        }
        return EShLangCompute;
    }();
    glslang_compiler_detail::ensure_glslang_initialized();
    std::lock_guard lock{glslang_compiler_detail::glslang_mutex()};
    // GLSL has exactly one entry point per stage, and it is called `main`;
    // glslang's `setEntryPoint` selects an entry point of that name instead of
    // renaming it.
    if (!entry_point.empty() && entry_point != "main") {
        result.error = luisa::format(
            "GLSL entry points must be named 'main' (requested '{}').",
            entry_point);
        return result;
    }
    std::array<const char *, 1u> strings{source.data()};
    // Lives next to the shader so it outlives parse/link; it is always
    // attached, even with an empty search path (see GlslFileIncluder).
    glslang_compiler_detail::GlslFileIncluder includer{include_dirs};
    glslang::TShader shader{lang};
    shader.setStrings(strings.data(), static_cast<int>(strings.size()));
    // State the Vulkan 1.3 / SPIR-V 1.6 environment explicitly. A native GLSL
    // shader that uses GL_KHR_cooperative_matrix, GL_EXT_integer_dot_product,
    // GL_EXT_bfloat16 or GL_EXT_shader_explicit_arithmetic_types_int8 needs the
    // matching environment: the default (Vulkan 1.0 / SPIR-V 1.0) makes glslang
    // reject the extensions themselves, and the SPIR-V header version follows
    // this target. The result is still consumed as SPIR-V 1.6, which every
    // Vulkan 1.2+ driver accepts (memoryModel and capability checks are done by
    // the backend at pipeline creation).
    shader.setEnvInput(glslang::EShSourceGlsl, lang,
                       glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan,
                        glslang::EShTargetVulkan_1_3);
    shader.setEnvTarget(glslang::EShTargetSpv,
                        glslang::EShTargetSpv_1_6);
    auto resources = *GetDefaultResources();
    auto messages = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules);
    if (debug) {
        messages = static_cast<EShMessages>(messages | EShMsgDebugInfo);
    }
    if (!shader.parse(&resources, glslang_compiler_detail::glsl_version_number(source), false, messages,
                      includer)) {
        result.error = luisa::string{"GLSL parse failed: "};
        result.error.append(shader.getInfoLog() == nullptr ? "unknown error" :
                                                            shader.getInfoLog());
        if (auto *debug_log = shader.getInfoDebugLog(); debug_log != nullptr) {
            result.error.append(" | ");
            result.error.append(debug_log);
        }
        return result;
    }
    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(messages)) {
        result.error = luisa::string{"GLSL link failed: "};
        result.error.append(program.getInfoLog() == nullptr ? "unknown error" :
                                                             program.getInfoLog());
        return result;
    }
    auto *intermediate = program.getIntermediate(lang);
    if (intermediate == nullptr) {
        // Keep the historical wording for the compute route, which is the only
        // one that existed before the raster route.
        result.error = stage == GlslShaderStage::Compute ?
                           "glslang produced no compute intermediate." :
                           "glslang produced no intermediate for the requested stage.";
        return result;
    }
    glslang::SpvOptions options;
    options.generateDebugInfo = debug;
    options.stripDebugInfo = !debug;
    options.disableOptimizer = !optimize;
    options.optimizeSize = false;
    std::vector<uint32_t> words;
    glslang::GlslangToSpv(*intermediate, words, &options);
    if (words.empty()) {
        result.error = "glslang produced an empty SPIR-V module.";
        return result;
    }
    result.spirv.resize(words.size() * sizeof(uint32_t));
    std::memcpy(result.spirv.data(), words.data(), result.spirv.size());
    return result;
}

}// namespace lc::vk
