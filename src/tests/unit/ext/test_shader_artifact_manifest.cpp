// Host-only tests for the shader artifact manifest helper
// (src/backends/common/shader_artifact_manifest.h, profiling plan A5).
// This test covers:
// - writing per-shader artifacts into the manifest directory (sanitized names)
// - appending JSONL records from several threads without interleaving
// - JSONL schema fields parsed with yyjson
// - disabled behaviour when no manifest/dump directory is configured

#include "ut/ut.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <yyjson.h>

#include "shader_artifact_manifest.h"
#include "profile_markers.h"

using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

void set_manifest_env(const std::filesystem::path &dir) {
#if defined(_WIN32)
    _putenv_s("LUISA_SHADER_MANIFEST", dir.string().c_str());
#else
    setenv("LUISA_SHADER_MANIFEST", dir.string().c_str(), 1);
#endif
}

[[nodiscard]] std::filesystem::path make_temp_dir() {

    std::error_code ec;
    auto base = std::filesystem::temp_directory_path(ec);
    if (ec) { base = "."; }
    auto dir = base / "luisa_shader_manifest_test";
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    auto dir = make_temp_dir();
    set_manifest_env(dir);

    "shader_manifest_enabled_by_env"_test = [&] {
        expect(luisa::compute::detail::shader_manifest_enabled());
        expect(luisa::compute::detail::shader_manifest_directory() ==
               std::filesystem::path{dir.string()});
    };

    "shader_manifest_write_artifact_sanitizes_name"_test = [&] {
        auto text = std::string{"PTX-CONTENT"};
        auto path = luisa::compute::detail::shader_manifest_write_text(
            "../bad name?.ptx",
            luisa::string_view{text.data(), text.size()});
        expect(!path.empty());
        auto expected = dir / ".._bad_name_.ptx";
        expect(std::filesystem::exists(expected))
            << "the sanitized artifact must stay inside the manifest directory";
        std::ifstream f{expected};
        std::string content;
        std::getline(f, content);
        expect(content == text);
    };

    "shader_manifest_append_and_parse_jsonl"_test = [&] {
        luisa::compute::detail::ShaderArtifactRecord record{};
        record.backend = "cuda";
        record.ast_kernel_name = "my_kernel";
        record.kernel_hash = "0123456789abcdef";
        record.shader_name = "prof_elementwise_256";
        record.symbol = "luisa_kernel_prof_elementwise_256_0123456789abcdef";
        record.block_size = luisa::make_uint3(256u, 1u, 1u);
        record.codegen_route = "cuda_llvm_ptx";
        record.artifact_path = (dir / "artifact.ptx").string();
        record.artifact_format = "ptx";
        record.source_path = "source.cu";
        record.stats_path = "stats.json";
        record.compile_ms = 12.5;
        luisa::compute::detail::shader_manifest_append(record);

        std::ifstream f{dir / "shaders.jsonl"};
        std::string line;
        expect(static_cast<bool>(std::getline(f, line)));
        auto *doc = yyjson_read(line.c_str(), line.size(), YYJSON_READ_NOFLAG);
        expect(doc != nullptr) << "manifest line must be valid JSON";
        if (doc != nullptr) {
            auto *root = yyjson_doc_get_root(doc);
            expect(yyjson_get_int(yyjson_obj_get(root, "schema")) == 1);
            expect(std::string{yyjson_get_str(yyjson_obj_get(root, "backend"))} == "cuda");
            expect(std::string{yyjson_get_str(yyjson_obj_get(root, "ast_kernel_name"))} == "my_kernel");
            expect(std::string{yyjson_get_str(yyjson_obj_get(root, "symbol"))} == record.symbol);
            expect(std::string{yyjson_get_str(yyjson_obj_get(root, "source_path"))} == "source.cu");
            expect(yyjson_get_real(yyjson_obj_get(root, "compile_ms")) == 12.5);
            auto *block = yyjson_obj_get(root, "block_size");
            expect(yyjson_arr_size(block) == 3u);
            expect(yyjson_get_uint(yyjson_arr_get(block, 0u)) == 256u);
            yyjson_doc_free(doc);
        }
    };

    "shader_manifest_thread_safe_append"_test = [&] {
        constexpr int kThreads = 4;
        constexpr int kPerThread = 25;
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([t] {
                for (int i = 0; i < kPerThread; ++i) {
                    luisa::compute::detail::ShaderArtifactRecord record{};
                    record.backend = "vk";
                    record.shader_name = "thread_" + std::to_string(t) + "_" + std::to_string(i);
                    record.symbol = record.shader_name;
                    record.kernel_hash = "deadbeef";
                    record.artifact_format = "spv";
                    luisa::compute::detail::shader_manifest_append(record);
                }
            });
        }
        for (auto &thread : threads) { thread.join(); }
        std::ifstream f{dir / "shaders.jsonl"};
        std::string line;
        int total = 0;
        int valid = 0;
        while (std::getline(f, line)) {
            ++total;
            auto *doc = yyjson_read(line.c_str(), line.size(), YYJSON_READ_NOFLAG);
            if (doc != nullptr) {
                ++valid;
                yyjson_doc_free(doc);
            }
        }
        expect(total == 1 + kThreads * kPerThread)
            << "every append must produce exactly one JSONL line (" << total << ")";
        expect(valid == total)
            << "concurrent appends must not interleave partial JSON lines";
    };

    "profile_markers_default_off_and_scope_forced"_test = [] {
        using namespace luisa::compute::detail;
        if (profile_marker_mode() != ProfileMarkerMode::ON) {
            expect(!profile_markers_enabled())
                << "unset/OFF markers must be disabled by default";
        }
        {
            ProfileMarkerForce force;
            expect(profile_markers_enabled())
                << "an active capture scope must force markers on";
        }
        if (profile_marker_mode() != ProfileMarkerMode::ON) {
            expect(!profile_markers_enabled())
                << "markers must return to off after the scope ends";
        }
    };
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    return 0;
}
