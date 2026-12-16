// Test for BinaryFileStream class
// This test covers:
// - Construction from file path (valid and invalid files)
// - Move constructor and move assignment
// - valid() and operator bool()
// - length() and pos()
// - read() - reading data into buffers
// - read_at() - thread-safe positional reads, bounds/EOF clamping, pos invariance
// - set_pos() - seeking to positions
// - close() - explicit file closing
// - Reading beyond end of file
// - Concurrent read_at() from multiple threads on one path-opened stream
// - Hint overload and empty-file behavior

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <luisa/core/binary_file_stream.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/string.h>
#include "ut/ut.hpp"

using namespace luisa;
using namespace boost::ut;
using namespace boost::ut::literals;

static std::byte binary_stream_test_pattern(uint64_t seed, uint64_t offset) noexcept {
    uint64_t x = offset + seed * 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return static_cast<std::byte>(static_cast<uint8_t>((x ^ (x >> 31)) >> 24));
}

static bool binary_stream_verify_pattern(uint64_t seed, uint64_t offset,
                                         const std::byte *data, size_t size) noexcept {
    for (size_t i = 0u; i < size; ++i) {
        if (data[i] != binary_stream_test_pattern(seed, offset + i)) {
            return false;
        }
    }
    return true;
}

struct BinaryStreamTempPath {
    std::filesystem::path path;

    explicit BinaryStreamTempPath(const char *name) {
        std::error_code ec;
        auto dir = std::filesystem::temp_directory_path(ec);
        if (ec || dir.empty()) { dir = std::filesystem::current_path(ec); }
        static std::atomic<uint64_t> sequence{0u};
#ifdef _WIN32
        const auto pid = static_cast<uint64_t>(::_getpid());
#else
        const auto pid = static_cast<uint64_t>(::getpid());
#endif
        const auto filename = std::string{name} + "_" + std::to_string(pid) + "_" +
                              std::to_string(sequence.fetch_add(1u, std::memory_order_relaxed));
        path = dir / luisa::platform::path_from_narrow(
                         luisa::string_view{filename.data(), filename.size()});
        std::filesystem::remove(path, ec);
    }

    ~BinaryStreamTempPath() noexcept {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    [[nodiscard]] luisa::string narrow() const {
        return luisa::platform::path_to_narrow(path);
    }
};

static bool binary_stream_write_pattern_file(const std::filesystem::path &path,
                                             size_t size, uint64_t seed) noexcept {
    const auto narrow = luisa::platform::path_to_narrow(path);
    FILE *file = std::fopen(narrow.c_str(), "wb");
    if (file == nullptr) { return false; }
    std::vector<std::byte> buffer(64u * 1024u);
    size_t written = 0u;
    bool ok = true;
    while (written < size) {
        const auto chunk = std::min(buffer.size(), size - written);
        for (size_t i = 0u; i < chunk; ++i) {
            buffer[i] = binary_stream_test_pattern(seed, written + i);
        }
        if (std::fwrite(buffer.data(), 1u, chunk, file) != chunk) {
            ok = false;
            break;
        }
        written += chunk;
    }
    if (std::fclose(file) != 0) { ok = false; }
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    return ok;
}

// Helper function to create a test file with known content
static void create_test_file(const char *path, const luisa::vector<std::byte> &content) noexcept {
    FILE *file = std::fopen(path, "wb");
    expect(static_cast<bool>(file != nullptr));
    std::fwrite(content.data(), 1, content.size(), file);
    std::fclose(file);
}

// Helper function to cleanup test file
static void remove_test_file(const char *path) noexcept {
    std::remove(path);
}

static auto test_binary_file_stream_registration = [] {
    "test_binary_file_stream"_test = [] {
        log_level_verbose();

        const char *test_file_path = "test_binary_file_stream.tmp";
        const char *nonexistent_path = "nonexistent_file_xyz.tmp";

        // Prepare test data
        luisa::vector<std::byte> test_data;
        test_data.reserve(256);
        for (int i = 0; i < 256; ++i) {
            test_data.push_back(static_cast<std::byte>(i));
        }

        // Create test file
        create_test_file(test_file_path, test_data);
        LUISA_INFO("Test file created with {} bytes", test_data.size());

        // Test 1: Construction with invalid file path
        {
            LUISA_INFO("Test 1: Construction with invalid file path...");
            BinaryFileStream stream(luisa::string{nonexistent_path});
            expect(static_cast<bool>(!stream.valid()));
            expect(static_cast<bool>(!stream));
            expect(static_cast<bool>(stream.length() == 0));
            expect(static_cast<bool>(stream.pos() == 0));
            LUISA_INFO("Test 1 passed: Invalid file handled correctly");
        }

        // Test 2: Construction with valid file path
        {
            LUISA_INFO("Test 2: Construction with valid file path...");
            BinaryFileStream stream(luisa::string{test_file_path});
            expect(static_cast<bool>(stream.valid()));
            expect(static_cast<bool>(static_cast<bool>(stream)));
            expect(static_cast<bool>(stream.length() == test_data.size()));
            expect(static_cast<bool>(stream.pos() == 0));
            LUISA_INFO("Test 2 passed: Valid file opened correctly, length = {}", stream.length());
        }

        // Test 3: Read full file content
        {
            LUISA_INFO("Test 3: Read full file content...");
            BinaryFileStream stream(luisa::string{test_file_path});
            luisa::vector<std::byte> buffer(test_data.size());
            stream.read(luisa::span<std::byte>(buffer.data(), buffer.size()));

            expect(static_cast<bool>(stream.pos() == test_data.size()));
            expect(static_cast<bool>(std::memcmp(buffer.data(), test_data.data(), test_data.size()) == 0));
            LUISA_INFO("Test 3 passed: Full file read correctly");
        }

        // Test 4: Partial read
        {
            LUISA_INFO("Test 4: Partial read...");
            BinaryFileStream stream(luisa::string{test_file_path});
            const size_t partial_size = 64;
            luisa::vector<std::byte> buffer(partial_size);
            stream.read(luisa::span<std::byte>(buffer.data(), buffer.size()));

            expect(static_cast<bool>(stream.pos() == partial_size));
            expect(static_cast<bool>(std::memcmp(buffer.data(), test_data.data(), partial_size) == 0));
            LUISA_INFO("Test 4 passed: Partial read correctly, pos = {}", stream.pos());
        }

        // Test 5: Multiple sequential reads
        {
            LUISA_INFO("Test 5: Multiple sequential reads...");
            BinaryFileStream stream(luisa::string{test_file_path});
            const size_t chunk_size = 32;
            luisa::vector<std::byte> buffer(chunk_size);

            for (size_t offset = 0; offset < test_data.size(); offset += chunk_size) {
                stream.read(luisa::span<std::byte>(buffer.data(), buffer.size()));
                size_t expected_pos = std::min(offset + chunk_size, test_data.size());
                expect(static_cast<bool>(stream.pos() == expected_pos));
            }
            LUISA_INFO("Test 5 passed: Sequential reads work correctly");
        }

        // Test 6: set_pos - seek to arbitrary position
        {
            LUISA_INFO("Test 6: set_pos - seek to arbitrary position...");
            BinaryFileStream stream(luisa::string{test_file_path});

            // Seek to middle
            stream.set_pos(128);
            expect(static_cast<bool>(stream.pos() == 128));

            std::byte buffer[16];
            stream.read(luisa::span<std::byte>(buffer, 16));
            expect(static_cast<bool>(stream.pos() == 144));
            expect(static_cast<bool>(buffer[0] == static_cast<std::byte>(128)));

            // Seek to beginning
            stream.set_pos(0);
            expect(static_cast<bool>(stream.pos() == 0));

            // Seek to end
            stream.set_pos(test_data.size());
            expect(static_cast<bool>(stream.pos() == test_data.size()));

            LUISA_INFO("Test 6 passed: Seek operations work correctly");
        }

        // Test 7: Read beyond end of file
        {
            LUISA_INFO("Test 7: Read beyond end of file...");
            BinaryFileStream stream(luisa::string{test_file_path});
            stream.set_pos(200);

            // Try to read more than available (only 56 bytes left)
            luisa::vector<std::byte> buffer(100);
            stream.read(luisa::span<std::byte>(buffer.data(), buffer.size()));

            expect(static_cast<bool>(stream.pos() == test_data.size()));
            // The read should only fill available bytes (56 bytes from position 200)
            LUISA_INFO("Test 7 passed: Read beyond EOF handled correctly");
        }

        // Test 8: Move constructor
        {
            LUISA_INFO("Test 8: Move constructor...");
            BinaryFileStream stream1(luisa::string{test_file_path});
            expect(static_cast<bool>(stream1.valid()));

            BinaryFileStream stream2(std::move(stream1));
            expect(static_cast<bool>(!stream1.valid()));
            expect(static_cast<bool>(!stream1));
            expect(static_cast<bool>(stream2.valid()));
            expect(static_cast<bool>(stream2.length() == test_data.size()));
            expect(static_cast<bool>(stream2.pos() == 0));

            luisa::vector<std::byte> moved_buffer(test_data.size());
            stream2.read(luisa::span<std::byte>(moved_buffer.data(), moved_buffer.size()));
            expect(static_cast<bool>(stream2.pos() == test_data.size()));
            expect(static_cast<bool>(std::memcmp(moved_buffer.data(), test_data.data(), test_data.size()) == 0));
            std::byte moved_read_at[8];
            stream2.read_at(0u, luisa::span<std::byte>(moved_read_at, 8u));
            expect(static_cast<bool>(std::memcmp(moved_read_at, test_data.data(), 8u) == 0));

            LUISA_INFO("Test 8 passed: Move constructor works correctly");
        }

        // Test 9: Move assignment
        {
            LUISA_INFO("Test 9: Move assignment...");
            BinaryFileStream stream1(luisa::string{test_file_path});
            BinaryFileStream stream2(luisa::string{test_file_path});
            stream2.set_pos(100);

            stream2 = std::move(stream1);
            expect(static_cast<bool>(!stream1.valid()));
            expect(static_cast<bool>(stream2.valid()));
            expect(static_cast<bool>(stream2.pos() == 0));
            std::byte assigned_buffer[16];
            stream2.read(luisa::span<std::byte>(assigned_buffer, 16u));
            expect(static_cast<bool>(std::memcmp(assigned_buffer, test_data.data(), 16u) == 0));
            stream2.read_at(128u, luisa::span<std::byte>(assigned_buffer, 16u));
            expect(static_cast<bool>(std::memcmp(assigned_buffer, test_data.data() + 128, 16u) == 0));
            expect(static_cast<bool>(stream2.pos() == 16u));

            LUISA_INFO("Test 9 passed: Move assignment works correctly");
        }

        // Test 10: Self-move assignment (should not crash)
        {
            LUISA_INFO("Test 10: Self-move assignment...");
            BinaryFileStream stream(luisa::string{test_file_path});
            stream = std::move(stream);
            // Should still be valid (or at least not crash)
            LUISA_INFO("Test 10 passed: Self-move assignment handled");
        }

        // Test 11: close() explicit call
        {
            LUISA_INFO("Test 11: Explicit close()...");
            BinaryFileStream stream(luisa::string{test_file_path});
            expect(static_cast<bool>(stream.valid()));

            stream.close();
            expect(static_cast<bool>(!stream.valid()));
            expect(static_cast<bool>(stream.length() == 0));
            expect(static_cast<bool>(stream.pos() == 0));

            // Read after close should be safe (no-op)
            std::byte buffer[16];
            stream.read(luisa::span<std::byte>(buffer, 16));

            LUISA_INFO("Test 11 passed: close() works correctly");
        }

        // Test 12: Destructor closes file (implicit test - if we get here without crashes/handles leaks, it works)
        {
            LUISA_INFO("Test 12: Destructor closes file...");
            {
                BinaryFileStream stream(luisa::string{test_file_path});
                expect(static_cast<bool>(stream.valid()));
            }// Destructor called here
            LUISA_INFO("Test 12 passed: Destructor works correctly");
        }

        // Test 13: C stream length and ownership
        {
            LUISA_INFO("Test 13: C stream length and ownership...");
            FILE *file = std::fopen(test_file_path, "rb");
            expect(static_cast<bool>(file != nullptr));

            auto length = luisa::detail::get_c_file_length(file);
            expect(static_cast<bool>(length == test_data.size()));
            expect(static_cast<bool>(std::ftell(file) == 0));

#if defined(_WIN32) && !defined(_DLL)
            // Each /MT module owns its CRT file-descriptor table. Keep this
            // FILE* in the test executable; let luisa-core open its own stream.
            expect(static_cast<bool>(std::fclose(file) == 0));
            BinaryFileStream stream(luisa::string{test_file_path});
#else
            BinaryFileStream stream(file, length);
#endif
            expect(static_cast<bool>(stream.valid()));
            expect(static_cast<bool>(stream.length() == length));

            std::byte buffer[16];
            stream.read(luisa::span<std::byte>(buffer, 16));
            expect(static_cast<bool>(std::memcmp(buffer, test_data.data(), 16) == 0));
            stream.set_pos(128);
            stream.read(luisa::span<std::byte>(buffer, 16));
            expect(static_cast<bool>(std::memcmp(buffer, test_data.data() + 128, 16) == 0));
            expect(static_cast<bool>(stream.pos() == 144));
            stream.read_at(200u, luisa::span<std::byte>(buffer, 16));
            expect(static_cast<bool>(std::memcmp(buffer, test_data.data() + 200, 16) == 0));
            expect(static_cast<bool>(stream.pos() == 144));
            stream.close();
            expect(static_cast<bool>(!stream.valid()));
            expect(static_cast<bool>(stream.length() == 0));
            expect(static_cast<bool>(stream.pos() == 0));
            LUISA_INFO("Test 13 passed: C stream length and ownership work correctly");
        }

        // Test 14: Read with zero-length buffer
        {
            LUISA_INFO("Test 14: Read with zero-length buffer...");
            BinaryFileStream stream(luisa::string{test_file_path});
            stream.read(luisa::span<std::byte>(static_cast<std::byte *>(nullptr), size_t{0}));
            expect(static_cast<bool>(stream.pos() == 0));
            LUISA_INFO("Test 14 passed: Zero-length read handled correctly");
        }

        // Cleanup
        remove_test_file(test_file_path);
        LUISA_INFO("Test file cleaned up");

        LUISA_INFO("All BinaryFileStream tests passed!");
    };

    "test_binary_file_stream_positional_and_concurrent"_test = [] {
        log_level_verbose();

        constexpr size_t file_size = 2u * 1024u * 1024u + 37u;
        constexpr uint64_t seed = 7u;
        BinaryStreamTempPath temp{"luisa_binary_file_stream_pattern"};
        expect(binary_stream_write_pattern_file(temp.path, file_size, seed))
            << "failed to create deterministic temp file";
        const auto path = temp.narrow();

        // Positional reads and cursor invariance.
        {
            BinaryFileStream stream{path};
            expect(stream.valid());
            expect(stream.length() == file_size);
            expect(stream.pos() == 0u);
            std::vector<std::byte> buffer(65536u);
            stream.set_pos(1234u);
            const auto saved_pos = stream.pos();

            stream.read_at(0u, luisa::span<std::byte>(buffer.data(), 4096u));
            expect(stream.pos() == saved_pos);
            expect(binary_stream_verify_pattern(seed, 0u, buffer.data(), 4096u));

            stream.read_at(12345u, luisa::span<std::byte>(buffer.data(), 7777u));
            expect(stream.pos() == saved_pos);
            expect(binary_stream_verify_pattern(seed, 12345u, buffer.data(), 7777u));

            // EOF clamps to remaining bytes and leaves the tail untouched.
            const size_t tail_bytes = 10u;
            const auto tail_offset = file_size - tail_bytes;
            std::fill(buffer.begin(), buffer.begin() + 64, std::byte{0xCD});
            stream.read_at(tail_offset, luisa::span<std::byte>(buffer.data(), 64u));
            expect(stream.pos() == saved_pos);
            expect(binary_stream_verify_pattern(seed, tail_offset, buffer.data(), tail_bytes));
            bool tail_untouched = true;
            for (size_t i = tail_bytes; i < 64u; ++i) {
                if (buffer[i] != std::byte{0xCD}) { tail_untouched = false; }
            }
            expect(tail_untouched);

            // At/past EOF and zero-length reads are no-ops.
            std::fill(buffer.begin(), buffer.begin() + 16, std::byte{0x5A});
            stream.read_at(file_size, luisa::span<std::byte>(buffer.data(), 16u));
            stream.read_at(file_size + 100u, luisa::span<std::byte>(buffer.data(), 16u));
            stream.read_at(0u, luisa::span<std::byte>(static_cast<std::byte *>(nullptr), size_t{0u}));
            expect(stream.pos() == saved_pos);
            expect(buffer[0] == std::byte{0x5A});

            // Sequential read after read_at still follows pos().
            stream.set_pos(1000u);
            stream.read_at(0u, luisa::span<std::byte>(buffer.data(), 128u));
            expect(stream.pos() == 1000u);
            stream.read(luisa::span<std::byte>(buffer.data(), 256u));
            expect(stream.pos() == 1256u);
            expect(binary_stream_verify_pattern(seed, 1000u, buffer.data(), 256u));

            // Reading at EOF is a no-op and does not move pos().
            stream.set_pos(file_size);
            stream.read(luisa::span<std::byte>(buffer.data(), 16u));
            expect(stream.pos() == file_size);

            // Move construction/assignment transfer the platform reader.
            BinaryFileStream moved{std::move(stream)};
            expect(!stream.valid());
            expect(moved.valid());
            expect(moved.length() == file_size);
            moved.set_pos(4096u);
            moved.read(luisa::span<std::byte>(buffer.data(), 128u));
            expect(moved.pos() == 4224u);
            expect(binary_stream_verify_pattern(seed, 4096u, buffer.data(), 128u));
            moved.read_at(8192u, luisa::span<std::byte>(buffer.data(), 128u));
            expect(moved.pos() == 4224u);
            expect(binary_stream_verify_pattern(seed, 8192u, buffer.data(), 128u));

            BinaryFileStream other{path};
            other.set_pos(320u);
            other = std::move(moved);
            expect(!moved.valid());
            expect(moved.length() == 0u && moved.pos() == 0u);
            expect(other.valid() && other.length() == file_size && other.pos() == 4224u);
            other.set_pos(16384u);
            other.read(luisa::span<std::byte>(buffer.data(), 64u));
            expect(other.pos() == 16448u);
            expect(binary_stream_verify_pattern(seed, 16384u, buffer.data(), 64u));

            // Self-move stays usable.
            other = std::move(other);
            expect(other.valid());
            other.read_at(0u, luisa::span<std::byte>(buffer.data(), 64u));
            expect(binary_stream_verify_pattern(seed, 0u, buffer.data(), 64u));

            // Closed streams are safely no-op.
            other.close();
            expect(!other.valid());
            expect(other.length() == 0u && other.pos() == 0u);
            std::fill(buffer.begin(), buffer.begin() + 16, std::byte{0xEE});
            other.read(luisa::span<std::byte>(buffer.data(), 16u));
            other.read_at(0u, luisa::span<std::byte>(buffer.data(), 16u));
            other.set_pos(0u);
            expect(buffer[0] == std::byte{0xEE});
        }

        // Nonexistent path and all hint values.
        {
            BinaryStreamTempPath missing_temp{"luisa_binary_file_stream_missing"};
            BinaryFileStream missing{missing_temp.narrow()};
            expect(!missing.valid());
            std::byte dummy{0x11};
            missing.read_at(0u, luisa::span<std::byte>(&dummy, 1u));
            expect(missing.pos() == 0u);
            for (auto hint : {platform::ConcurrentFileReadHint::Default,
                              platform::ConcurrentFileReadHint::Sequential,
                              platform::ConcurrentFileReadHint::Random}) {
                BinaryFileStream hinted{path, hint};
                expect(hinted.valid());
                expect(hinted.length() == file_size);
                std::vector<std::byte> buffer(100u);
                hinted.set_pos(file_size / 2u);
                hinted.read(luisa::span<std::byte>(buffer.data(), buffer.size()));
                expect(binary_stream_verify_pattern(seed, file_size / 2u, buffer.data(), buffer.size()));
            }
        }

        // Empty file is valid with zero length and no-op reads.
        {
            BinaryStreamTempPath empty_temp{"luisa_binary_file_stream_empty"};
            expect(binary_stream_write_pattern_file(empty_temp.path, 0u, 0u));
            BinaryFileStream empty{empty_temp.narrow()};
            expect(empty.valid());
            expect(empty.length() == 0u);
            expect(empty.pos() == 0u);
            std::byte dummy{0x22};
            empty.read(luisa::span<std::byte>(&dummy, 1u));
            empty.read_at(0u, luisa::span<std::byte>(&dummy, 1u));
            empty.set_pos(0u);
            expect(empty.pos() == 0u);
        }

        // FILE* wrapper read_at fallback (same-module CRT only).
#if !(defined(_WIN32) && !defined(_DLL))
        {
            FILE *file = std::fopen(path.c_str(), "rb");
            expect(file != nullptr);
            if (file != nullptr) {
                const auto length = luisa::detail::get_c_file_length(file);
                BinaryFileStream stream{file, length};
                expect(stream.valid() && stream.length() == file_size);
                std::vector<std::byte> buffer(512u);
                stream.set_pos(100u);
                stream.read_at(20000u, luisa::span<std::byte>(buffer.data(), buffer.size()));
                expect(stream.pos() == 100u);
                expect(binary_stream_verify_pattern(seed, 20000u, buffer.data(), buffer.size()));
                stream.read(luisa::span<std::byte>(buffer.data(), 128u));
                expect(stream.pos() == 228u);
                expect(binary_stream_verify_pattern(seed, 100u, buffer.data(), 128u));
                stream.close();
            }
        }
#endif

        // Concurrent read_at from multiple threads on one shared path-opened stream.
        {
            BinaryFileStream shared{path};
            expect(shared.valid());
            constexpr unsigned thread_count = 8u;
            constexpr unsigned ops_per_thread = 64u;
            const size_t sizes[] = {1u, 37u, 4096u, 65536u};
            std::atomic<size_t> failures{0u};
            std::vector<std::thread> threads;
            threads.reserve(thread_count);
            for (unsigned t = 0u; t < thread_count; ++t) {
                threads.emplace_back([&, t] {
                    std::vector<std::byte> local(65536u);
                    uint64_t state = 0x9e3779b97f4a7c15ull + static_cast<uint64_t>(t) * 0xbf58476d1ce4e5b9ull;
                    for (unsigned i = 0u; i < ops_per_thread; ++i) {
                        state = state * 6364136223846793005ull + 1442695040888963407ull;
                        const auto size = sizes[i & 3u];
                        const auto offset = (state >> 8u) % (file_size - size + 1u);
                        shared.read_at(offset, luisa::span<std::byte>(local.data(), size));
                        if (!binary_stream_verify_pattern(seed, offset, local.data(), size)) {
                            failures.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                });
            }
            for (auto &thread : threads) { thread.join(); }
            expect(failures.load() == 0u) << "concurrent read_at failed verification";
            expect(shared.pos() == 0u);
        }
    };
    return 0;
}();
int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));

}
