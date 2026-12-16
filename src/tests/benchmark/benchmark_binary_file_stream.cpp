// Host-only benchmark for platform-optimized BinaryFileStream file reads.
//
// Workload families:
// - huge: sequential read of one huge file in fixed chunks.
// - fragmented: many files / many fragments, per-file and per-fragment open modes.
// - ordered / unordered: fixed chunk set read in ascending or shuffled order.
// - concurrent: multi-threaded reads with thread-count scaling and four modes:
//   stdio-per-thread, stream-per-thread, stream-shared (read_at), reader-shared.
//
// Backends compared:
// - stdio: fopen + fseek/ftell/fseek length query + fseek/fread (old behavior)
// - stream: path-opened luisa::BinaryFileStream (platform positional reader)
// - reader: raw platform::ConcurrentFileReader (isolates platform call cost)
//
// All reads are verified against a deterministic offset-based pattern in an
// untimed verification pass; any mismatch/read failure returns non-zero.
// Unless explicitly controlled by the caller, the OS file cache is warm for the
// timed rounds (verification and warm-up passes run first), so results are
// warm-OS-cache relative A/B measurements, not cold-cache measurements.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX 1
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN 1
#endif
#include <process.h>
#include <windows.h>
#else
#include <sys/utsname.h>
#include <unistd.h>
#endif

#include <luisa/core/binary_file_stream.h>
#include <luisa/core/platform.h>

#if defined(_WIN32)
#define LUISA_BENCH_FSEEK _fseeki64
#else
#define LUISA_BENCH_FSEEK fseeko
#endif

namespace {

using u64 = uint64_t;
constexpr u64 kKiB = 1024ull;
constexpr u64 kMiB = 1024ull * 1024ull;

u64 now_ns() noexcept {
    using clock = std::chrono::steady_clock;
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            clock::now().time_since_epoch())
            .count());
}

// ---------------------------------------------------------------------------
// Deterministic byte pattern: 64-bit blocks mixed from (seed, block_index).
// Bytes are stored in little-endian lane order so verification is independent
// of host endianness and can compare aligned 64-bit words quickly.
// ---------------------------------------------------------------------------

u64 pattern_word(u64 seed, u64 block) noexcept {
    u64 x = seed + block * 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31u);
}

uint8_t pattern_byte(u64 seed, u64 offset) noexcept {
    return static_cast<uint8_t>(pattern_word(seed, offset >> 3u) >> ((offset & 7u) * 8u));
}

void store_pattern_word(std::byte *dst, u64 word) noexcept {
    for (unsigned i = 0u; i < 8u; ++i) {
        dst[i] = static_cast<std::byte>(static_cast<uint8_t>(word >> (i * 8u)));
    }
}

u64 load_pattern_word(const std::byte *src) noexcept {
    u64 word = 0u;
    for (unsigned i = 0u; i < 8u; ++i) {
        word |= static_cast<u64>(std::to_integer<uint8_t>(src[i])) << (i * 8u);
    }
    return word;
}

struct Failure {
    bool failed = false;
    bool mismatch = false;
    u64 offset = 0u;
    size_t size = 0u;
    unsigned expected = 0u;
    unsigned actual = 0u;
    const char *kind = nullptr;
};

void set_read_failure(Failure &failure, u64 offset, size_t size, const char *kind) noexcept {
    if (!failure.failed) {
        failure.failed = true;
        failure.mismatch = false;
        failure.offset = offset;
        failure.size = size;
        failure.kind = kind;
    }
}

void set_mismatch(Failure &failure, u64 offset, size_t op_size,
                  uint8_t expected, uint8_t actual) noexcept {
    if (!failure.failed) {
        failure.failed = true;
        failure.mismatch = true;
        failure.offset = offset;
        failure.size = op_size;
        failure.expected = expected;
        failure.actual = actual;
        failure.kind = "pattern mismatch";
    }
}

void merge_failure(Failure &dst, const Failure &src) noexcept {
    if (!dst.failed && src.failed) { dst = src; }
}

bool verify_pattern(u64 seed, u64 offset, const std::byte *data, size_t size,
                    Failure *failure) noexcept {
    size_t i = 0u;
    u64 pos = offset;
    while (i < size && (pos & 7u) != 0u) {
        const auto actual = std::to_integer<uint8_t>(data[i]);
        const auto expected = pattern_byte(seed, pos);
        if (actual != expected) {
            if (failure != nullptr) { set_mismatch(*failure, pos, size, expected, actual); }
            return false;
        }
        ++i;
        ++pos;
    }
    while (i + 8u <= size) {
        const auto actual = load_pattern_word(data + i);
        const auto expected = pattern_word(seed, pos >> 3u);
        if (actual != expected) {
            if (failure != nullptr) {
                for (size_t b = 0u; b < 8u; ++b) {
                    const auto a = std::to_integer<uint8_t>(data[i + b]);
                    const auto e = pattern_byte(seed, pos + b);
                    if (a != e) {
                        set_mismatch(*failure, pos + b, size, e, a);
                        break;
                    }
                }
            }
            return false;
        }
        i += 8u;
        pos += 8u;
    }
    while (i < size) {
        const auto actual = std::to_integer<uint8_t>(data[i]);
        const auto expected = pattern_byte(seed, pos);
        if (actual != expected) {
            if (failure != nullptr) { set_mismatch(*failure, pos, size, expected, actual); }
            return false;
        }
        ++i;
        ++pos;
    }
    return true;
}

// Fill with the bitwise complement of the expected pattern. If a read fails or
// is a no-op, the untouched bytes are guaranteed not to match the pattern.
void poison_buffer(u64 seed, u64 offset, std::byte *data, size_t size) noexcept {
    size_t i = 0u;
    u64 pos = offset;
    while (i < size && (pos & 7u) != 0u) {
        data[i] = static_cast<std::byte>(static_cast<uint8_t>(~pattern_byte(seed, pos)));
        ++i;
        ++pos;
    }
    while (i + 8u <= size) {
        store_pattern_word(data + i, ~pattern_word(seed, pos >> 3u));
        i += 8u;
        pos += 8u;
    }
    while (i < size) {
        data[i] = static_cast<std::byte>(static_cast<uint8_t>(~pattern_byte(seed, pos)));
        ++i;
        ++pos;
    }
}

bool write_pattern_file(const std::filesystem::path &path, u64 size, u64 seed,
                        std::string &error) {
    const auto narrow = luisa::platform::path_to_narrow(path);
    FILE *file = std::fopen(narrow.c_str(), "wb");
    if (file == nullptr) {
        error = std::string{"failed to open '"} + narrow.c_str() + "' for writing";
        return false;
    }
    constexpr size_t kBufferBytes = 256u * 1024u;// multiple of 8
    std::vector<std::byte> buffer(kBufferBytes);
    u64 written = 0u;
    bool ok = true;
    while (written < size) {
        const auto chunk = static_cast<size_t>(std::min<u64>(kBufferBytes, size - written));
        const auto full_words = chunk / 8u;
        for (size_t w = 0u; w < full_words; ++w) {
            const auto block = (written >> 3u) + static_cast<u64>(w);
            store_pattern_word(buffer.data() + w * 8u, pattern_word(seed, block));
        }
        for (size_t i = full_words * 8u; i < chunk; ++i) {
            buffer[i] = static_cast<std::byte>(pattern_byte(seed, written + i));
        }
        const auto wrote = std::fwrite(buffer.data(), 1u, chunk, file);
        if (wrote != chunk) {
            error = std::string{"fwrite failed for '"} + narrow.c_str() + "'";
            ok = false;
            break;
        }
        written += chunk;
    }
    if (std::fclose(file) != 0 && ok) {
        error = std::string{"fclose failed for '"} + narrow.c_str() + "'";
        ok = false;
    }
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// File wrappers
// ---------------------------------------------------------------------------

enum class BackendKind { Stdio, Stream, Reader };
enum class HintKind { Default, Sequential, Random };

const char *backend_name(BackendKind backend) noexcept {
    switch (backend) {
        case BackendKind::Stdio: return "stdio";
        case BackendKind::Stream: return "stream";
        case BackendKind::Reader: return "reader";
    }
    return "unknown";
}

const char *hint_name(HintKind hint) noexcept {
    switch (hint) {
        case HintKind::Default: return "default";
        case HintKind::Sequential: return "sequential";
        case HintKind::Random: return "random";
    }
    return "default";
}

luisa::platform::ConcurrentFileReadHint to_platform_hint(HintKind hint) noexcept {
    switch (hint) {
        case HintKind::Sequential:
            return luisa::platform::ConcurrentFileReadHint::Sequential;
        case HintKind::Random:
            return luisa::platform::ConcurrentFileReadHint::Random;
        case HintKind::Default:
        default:
            return luisa::platform::ConcurrentFileReadHint::Default;
    }
}

struct FixtureFile {
    std::filesystem::path path;
    luisa::string narrow;
    u64 size = 0u;
    u64 seed = 0u;
};

struct Fragment {
    u64 offset = 0u;
    size_t size = 0u;
};

struct FragmentedFile {
    FixtureFile file;
    std::vector<Fragment> fragments;
};

bool create_fixture_file(const std::filesystem::path &dir, const char *name,
                         u64 size, u64 seed, FixtureFile &out,
                         std::string &error) {
    const auto filename = luisa::string_view{name, std::strlen(name)};
    out.path = dir / luisa::platform::path_from_narrow(filename);
    out.narrow = luisa::platform::path_to_narrow(out.path);
    out.size = size;
    out.seed = seed;
    return write_pattern_file(out.path, size, seed, error);
}

struct StdioFile {
    ::FILE *file = nullptr;
    u64 length = 0u;

    StdioFile() noexcept = default;
    StdioFile(const StdioFile &) = delete;
    StdioFile &operator=(const StdioFile &) = delete;
    ~StdioFile() { close(); }

    bool open(const luisa::string &path) noexcept {
        close();
        file = std::fopen(path.c_str(), "rb");
        if (file == nullptr) { return false; }
        length = luisa::detail::get_c_file_length(file);
        return true;
    }

    void close() noexcept {
        if (file != nullptr) {
            std::fclose(file);
            file = nullptr;
        }
        length = 0u;
    }

    bool set_pos(u64 pos) noexcept {
        if (file == nullptr) { return false; }
        return LUISA_BENCH_FSEEK(file, static_cast<int64_t>(pos), SEEK_SET) == 0;
    }

    size_t read(void *dst, size_t size) noexcept {
        if (file == nullptr) { return 0u; }
        return std::fread(dst, 1u, size, file);
    }
};

struct ReaderFile {
    luisa::platform::ConcurrentFileReader *reader = nullptr;
    u64 length = 0u;

    ReaderFile() noexcept = default;
    ReaderFile(const ReaderFile &) = delete;
    ReaderFile &operator=(const ReaderFile &) = delete;
    ~ReaderFile() { close(); }

    bool open(const luisa::string &path, HintKind hint) noexcept {
        close();
        reader = luisa::platform::concurrent_file_reader_open_narrow(
            luisa::string_view{path.data(), path.size()},
            to_platform_hint(hint), 0u, &length);
        return reader != nullptr;
    }

    bool read(u64 offset, void *dst, size_t size) noexcept {
        return reader != nullptr &&
               luisa::platform::concurrent_file_reader_read(reader, offset, dst, size);
    }

    void close() noexcept {
        if (reader != nullptr) {
            luisa::platform::concurrent_file_reader_destroy(reader);
            reader = nullptr;
        }
        length = 0u;
    }
};

// ---------------------------------------------------------------------------
// Timed results and common readers
// ---------------------------------------------------------------------------

struct TimedResult {
    u64 elapsed_ns = 0u;
    u64 read_ns = 0u;
    u64 open_ns = 0u;
    u64 total_bytes = 0u;
    u64 ops = 0u;
    u64 failures = 0u;
};

// Check that the verification pass actually covered every intended operation.
Failure finish_verify_failure(Failure failure, const TimedResult &result,
                              u64 expected_bytes, u64 expected_ops) {
    if (!failure.failed && (result.total_bytes != expected_bytes || result.ops != expected_ops)) {
        set_read_failure(failure, 0u, static_cast<size_t>(expected_bytes),
                         "verification incomplete");
    }
    return failure;
}

// ---------------------------------------------------------------------------
// Huge sequential read
// ---------------------------------------------------------------------------

TimedResult run_huge(BackendKind backend, HintKind hint, const FixtureFile &fixture,
                     size_t chunk_bytes, bool verify, Failure &failure) {
    TimedResult result;
    std::vector<std::byte> buffer(chunk_bytes);
    const auto size = fixture.size;
    if (chunk_bytes == 0u || size == 0u) { return result; }

    if (backend == BackendKind::Stdio) {
        const auto t0 = now_ns();
        StdioFile file;
        const auto open_t0 = now_ns();
        const bool opened = file.open(fixture.narrow);
        result.open_ns = now_ns() - open_t0;
        if (!opened) {
            set_read_failure(failure, 0u, 0u, "open failed");
            result.failures++;
            result.elapsed_ns = now_ns() - t0;
            return result;
        }
        if (file.length != size) {
            set_read_failure(failure, 0u, 0u, "length mismatch");
            result.failures++;
            file.close();
            result.elapsed_ns = now_ns() - t0;
            return result;
        }
        const auto read_t0 = now_ns();
        for (u64 offset = 0u; offset < size;) {
            const auto n = static_cast<size_t>(std::min<u64>(chunk_bytes, size - offset));
            if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), n); }
            const auto got = file.read(buffer.data(), n);
            if (got != n) {
                set_read_failure(failure, offset, n, "short read");
                result.failures++;
                break;
            }
            if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), n, &failure)) {
                result.failures++;
                break;
            }
            result.total_bytes += n;
            result.ops++;
            offset += n;
        }
        result.read_ns = now_ns() - read_t0;
        file.close();
        result.elapsed_ns = now_ns() - t0;
        return result;
    }

    if (backend == BackendKind::Stream) {
        const auto t0 = now_ns();
        const auto open_t0 = now_ns();
        luisa::BinaryFileStream stream{fixture.narrow, to_platform_hint(hint)};
        result.open_ns = now_ns() - open_t0;
        if (!stream.valid()) {
            set_read_failure(failure, 0u, 0u, "open failed");
            result.failures++;
            result.elapsed_ns = now_ns() - t0;
            return result;
        }
        if (stream.length() != size) {
            set_read_failure(failure, 0u, 0u, "length mismatch");
            result.failures++;
            stream.close();
            result.elapsed_ns = now_ns() - t0;
            return result;
        }
        const auto read_t0 = now_ns();
        for (u64 offset = 0u; offset < size;) {
            const auto n = static_cast<size_t>(std::min<u64>(chunk_bytes, size - offset));
            if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), n); }
            const auto before = stream.pos();
            stream.read(luisa::span<std::byte>(buffer.data(), n));
            if (stream.pos() != before + n) {
                set_read_failure(failure, offset, n, "short read");
                result.failures++;
                break;
            }
            if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), n, &failure)) {
                result.failures++;
                break;
            }
            result.total_bytes += n;
            result.ops++;
            offset += n;
        }
        result.read_ns = now_ns() - read_t0;
        stream.close();
        result.elapsed_ns = now_ns() - t0;
        return result;
    }

    const auto t0 = now_ns();
    ReaderFile reader;
    const auto open_t0 = now_ns();
    const bool opened = reader.open(fixture.narrow, hint);
    result.open_ns = now_ns() - open_t0;
    if (!opened) {
        set_read_failure(failure, 0u, 0u, "open failed");
        result.failures++;
        result.elapsed_ns = now_ns() - t0;
        return result;
    }
    if (reader.length != size) {
        set_read_failure(failure, 0u, 0u, "length mismatch");
        result.failures++;
        reader.close();
        result.elapsed_ns = now_ns() - t0;
        return result;
    }
    const auto read_t0 = now_ns();
    for (u64 offset = 0u; offset < size;) {
        const auto n = static_cast<size_t>(std::min<u64>(chunk_bytes, size - offset));
        if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), n); }
        if (!reader.read(offset, buffer.data(), n)) {
            set_read_failure(failure, offset, n, "positional read failed");
            result.failures++;
            break;
        }
        if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), n, &failure)) {
            result.failures++;
            break;
        }
        result.total_bytes += n;
        result.ops++;
        offset += n;
    }
    result.read_ns = now_ns() - read_t0;
    reader.close();
    result.elapsed_ns = now_ns() - t0;
    return result;
}

// ---------------------------------------------------------------------------
// Ordered / unordered reads
// ---------------------------------------------------------------------------

TimedResult run_ordered_unordered(BackendKind backend, HintKind hint,
                                  const FixtureFile &fixture,
                                  const std::vector<u64> &offsets,
                                  size_t op_bytes, bool natural_sequential,
                                  bool verify, Failure &failure) {
    TimedResult result;
    std::vector<std::byte> buffer(op_bytes);
    if (op_bytes == 0u || offsets.empty()) { return result; }
    const auto size = fixture.size;

    if (backend == BackendKind::Stdio) {
        const auto t0 = now_ns();
        StdioFile file;
        const auto open_t0 = now_ns();
        const bool opened = file.open(fixture.narrow);
        result.open_ns = now_ns() - open_t0;
        if (!opened) {
            set_read_failure(failure, 0u, 0u, "open failed");
            result.failures++;
            result.elapsed_ns = now_ns() - t0;
            return result;
        }
        if (file.length != size) {
            set_read_failure(failure, 0u, 0u, "length mismatch");
            result.failures++;
            file.close();
            result.elapsed_ns = now_ns() - t0;
            return result;
        }
        const auto read_t0 = now_ns();
        for (const auto offset : offsets) {
            if (!natural_sequential && !file.set_pos(offset)) {
                set_read_failure(failure, offset, op_bytes, "seek failed");
                result.failures++;
                break;
            }
            if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), op_bytes); }
            const auto got = file.read(buffer.data(), op_bytes);
            if (got != op_bytes) {
                set_read_failure(failure, offset, op_bytes, "short read");
                result.failures++;
                break;
            }
            if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), op_bytes, &failure)) {
                result.failures++;
                break;
            }
            result.total_bytes += op_bytes;
            result.ops++;
        }
        result.read_ns = now_ns() - read_t0;
        file.close();
        result.elapsed_ns = now_ns() - t0;
        return result;
    }

    if (backend == BackendKind::Stream) {
        const auto t0 = now_ns();
        const auto open_t0 = now_ns();
        luisa::BinaryFileStream stream{fixture.narrow, to_platform_hint(hint)};
        result.open_ns = now_ns() - open_t0;
        if (!stream.valid()) {
            set_read_failure(failure, 0u, 0u, "open failed");
            result.failures++;
            result.elapsed_ns = now_ns() - t0;
            return result;
        }
        if (stream.length() != size) {
            set_read_failure(failure, 0u, 0u, "length mismatch");
            result.failures++;
            stream.close();
            result.elapsed_ns = now_ns() - t0;
            return result;
        }
        const auto read_t0 = now_ns();
        for (const auto offset : offsets) {
            if (!natural_sequential) { stream.set_pos(static_cast<size_t>(offset)); }
            if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), op_bytes); }
            const auto before = stream.pos();
            stream.read(luisa::span<std::byte>(buffer.data(), op_bytes));
            if (stream.pos() != before + op_bytes) {
                set_read_failure(failure, offset, op_bytes, "short read");
                result.failures++;
                break;
            }
            if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), op_bytes, &failure)) {
                result.failures++;
                break;
            }
            result.total_bytes += op_bytes;
            result.ops++;
        }
        result.read_ns = now_ns() - read_t0;
        stream.close();
        result.elapsed_ns = now_ns() - t0;
        return result;
    }

    const auto t0 = now_ns();
    ReaderFile reader;
    const auto open_t0 = now_ns();
    const bool opened = reader.open(fixture.narrow, hint);
    result.open_ns = now_ns() - open_t0;
    if (!opened) {
        set_read_failure(failure, 0u, 0u, "open failed");
        result.failures++;
        result.elapsed_ns = now_ns() - t0;
        return result;
    }
    if (reader.length != size) {
        set_read_failure(failure, 0u, 0u, "length mismatch");
        result.failures++;
        reader.close();
        result.elapsed_ns = now_ns() - t0;
        return result;
    }
    const auto read_t0 = now_ns();
    for (const auto offset : offsets) {
        if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), op_bytes); }
        if (!reader.read(offset, buffer.data(), op_bytes)) {
            set_read_failure(failure, offset, op_bytes, "positional read failed");
            result.failures++;
            break;
        }
        if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), op_bytes, &failure)) {
            result.failures++;
            break;
        }
        result.total_bytes += op_bytes;
        result.ops++;
    }
    result.read_ns = now_ns() - read_t0;
    reader.close();
    result.elapsed_ns = now_ns() - t0;
    return result;
}

// ---------------------------------------------------------------------------
// Fragmented multi-file reads
// ---------------------------------------------------------------------------

TimedResult run_fragmented(BackendKind backend, HintKind hint, bool per_fragment,
                           const std::vector<FragmentedFile> &files,
                           bool verify, Failure &failure) {
    TimedResult result;
    size_t max_fragment = 0u;
    for (const auto &file : files) {
        for (const auto &fragment : file.fragments) {
            max_fragment = std::max(max_fragment, fragment.size);
        }
    }
    if (max_fragment == 0u) { return result; }
    std::vector<std::byte> buffer(max_fragment);
    const auto t0 = now_ns();

    if (backend == BackendKind::Stdio) {
        if (!per_fragment) {
            for (const auto &file : files) {
                if (failure.failed) { break; }
                const auto open_t0 = now_ns();
                StdioFile handle;
                const bool opened = handle.open(file.file.narrow);
                result.open_ns += now_ns() - open_t0;
                if (!opened) {
                    set_read_failure(failure, 0u, 0u, "open failed");
                    result.failures++;
                    break;
                }
                if (handle.length != file.file.size) {
                    set_read_failure(failure, 0u, 0u, "length mismatch");
                    result.failures++;
                    handle.close();
                    break;
                }
                const auto read_t0 = now_ns();
                for (const auto &fragment : file.fragments) {
                    if (failure.failed) { break; }
                    if (!handle.set_pos(fragment.offset)) {
                        set_read_failure(failure, fragment.offset, fragment.size, "seek failed");
                        result.failures++;
                        break;
                    }
                    if (verify) {
                        poison_buffer(file.file.seed, fragment.offset, buffer.data(), fragment.size);
                    }
                    const auto got = handle.read(buffer.data(), fragment.size);
                    if (got != fragment.size) {
                        set_read_failure(failure, fragment.offset, fragment.size, "short read");
                        result.failures++;
                        break;
                    }
                    if (verify && !verify_pattern(file.file.seed, fragment.offset,
                                                  buffer.data(), fragment.size, &failure)) {
                        result.failures++;
                        break;
                    }
                    result.total_bytes += fragment.size;
                    result.ops++;
                }
                result.read_ns += now_ns() - read_t0;
                handle.close();
            }
        } else {
            for (const auto &file : files) {
                if (failure.failed) { break; }
                for (const auto &fragment : file.fragments) {
                    if (failure.failed) { break; }
                    const auto open_t0 = now_ns();
                    StdioFile handle;
                    const bool opened = handle.open(file.file.narrow);
                    result.open_ns += now_ns() - open_t0;
                    if (!opened) {
                        set_read_failure(failure, fragment.offset, fragment.size, "open failed");
                        result.failures++;
                        break;
                    }
                    const auto read_t0 = now_ns();
                    const bool seek_ok = handle.set_pos(fragment.offset);
                    size_t got = 0u;
                    if (verify) {
                        poison_buffer(file.file.seed, fragment.offset, buffer.data(), fragment.size);
                    }
                    if (seek_ok) { got = handle.read(buffer.data(), fragment.size); }
                    result.read_ns += now_ns() - read_t0;
                    if (!seek_ok) {
                        set_read_failure(failure, fragment.offset, fragment.size, "seek failed");
                        result.failures++;
                        handle.close();
                        break;
                    }
                    if (got != fragment.size) {
                        set_read_failure(failure, fragment.offset, fragment.size, "short read");
                        result.failures++;
                        handle.close();
                        break;
                    }
                    if (verify && !verify_pattern(file.file.seed, fragment.offset,
                                                  buffer.data(), fragment.size, &failure)) {
                        result.failures++;
                        handle.close();
                        break;
                    }
                    result.total_bytes += fragment.size;
                    result.ops++;
                    handle.close();
                }
            }
        }
        result.elapsed_ns = now_ns() - t0;
    } else if (backend == BackendKind::Stream) {
        if (!per_fragment) {
            for (const auto &file : files) {
                if (failure.failed) { break; }
                const auto open_t0 = now_ns();
                luisa::BinaryFileStream stream{file.file.narrow, to_platform_hint(hint)};
                result.open_ns += now_ns() - open_t0;
                if (!stream.valid()) {
                    set_read_failure(failure, 0u, 0u, "open failed");
                    result.failures++;
                    break;
                }
                if (stream.length() != file.file.size) {
                    set_read_failure(failure, 0u, 0u, "length mismatch");
                    result.failures++;
                    stream.close();
                    break;
                }
                const auto read_t0 = now_ns();
                for (const auto &fragment : file.fragments) {
                    if (failure.failed) { break; }
                    stream.set_pos(static_cast<size_t>(fragment.offset));
                    if (verify) {
                        poison_buffer(file.file.seed, fragment.offset, buffer.data(), fragment.size);
                    }
                    const auto before = stream.pos();
                    stream.read(luisa::span<std::byte>(buffer.data(), fragment.size));
                    if (stream.pos() != before + fragment.size) {
                        set_read_failure(failure, fragment.offset, fragment.size, "short read");
                        result.failures++;
                        break;
                    }
                    if (verify && !verify_pattern(file.file.seed, fragment.offset,
                                                  buffer.data(), fragment.size, &failure)) {
                        result.failures++;
                        break;
                    }
                    result.total_bytes += fragment.size;
                    result.ops++;
                }
                result.read_ns += now_ns() - read_t0;
                stream.close();
            }
        } else {
            for (const auto &file : files) {
                if (failure.failed) { break; }
                for (const auto &fragment : file.fragments) {
                    if (failure.failed) { break; }
                    const auto open_t0 = now_ns();
                    luisa::BinaryFileStream stream{file.file.narrow, to_platform_hint(hint)};
                    result.open_ns += now_ns() - open_t0;
                    if (!stream.valid()) {
                        set_read_failure(failure, fragment.offset, fragment.size, "open failed");
                        result.failures++;
                        break;
                    }
                    const auto read_t0 = now_ns();
                    stream.set_pos(static_cast<size_t>(fragment.offset));
                    if (verify) {
                        poison_buffer(file.file.seed, fragment.offset, buffer.data(), fragment.size);
                    }
                    const auto before = stream.pos();
                    stream.read(luisa::span<std::byte>(buffer.data(), fragment.size));
                    const bool pos_ok = stream.pos() == before + fragment.size;
                    result.read_ns += now_ns() - read_t0;
                    if (!pos_ok) {
                        set_read_failure(failure, fragment.offset, fragment.size, "short read");
                        result.failures++;
                        stream.close();
                        break;
                    }
                    if (verify && !verify_pattern(file.file.seed, fragment.offset,
                                                  buffer.data(), fragment.size, &failure)) {
                        result.failures++;
                        stream.close();
                        break;
                    }
                    result.total_bytes += fragment.size;
                    result.ops++;
                    stream.close();
                }
            }
        }
        result.elapsed_ns = now_ns() - t0;
    } else {
        if (!per_fragment) {
            for (const auto &file : files) {
                if (failure.failed) { break; }
                const auto open_t0 = now_ns();
                ReaderFile reader;
                const bool opened = reader.open(file.file.narrow, hint);
                result.open_ns += now_ns() - open_t0;
                if (!opened) {
                    set_read_failure(failure, 0u, 0u, "open failed");
                    result.failures++;
                    break;
                }
                if (reader.length != file.file.size) {
                    set_read_failure(failure, 0u, 0u, "length mismatch");
                    result.failures++;
                    reader.close();
                    break;
                }
                const auto read_t0 = now_ns();
                for (const auto &fragment : file.fragments) {
                    if (failure.failed) { break; }
                    if (verify) {
                        poison_buffer(file.file.seed, fragment.offset, buffer.data(), fragment.size);
                    }
                    if (!reader.read(fragment.offset, buffer.data(), fragment.size)) {
                        set_read_failure(failure, fragment.offset, fragment.size,
                                         "positional read failed");
                        result.failures++;
                        break;
                    }
                    if (verify && !verify_pattern(file.file.seed, fragment.offset,
                                                  buffer.data(), fragment.size, &failure)) {
                        result.failures++;
                        break;
                    }
                    result.total_bytes += fragment.size;
                    result.ops++;
                }
                result.read_ns += now_ns() - read_t0;
                reader.close();
            }
        } else {
            for (const auto &file : files) {
                if (failure.failed) { break; }
                for (const auto &fragment : file.fragments) {
                    if (failure.failed) { break; }
                    const auto open_t0 = now_ns();
                    ReaderFile reader;
                    const bool opened = reader.open(file.file.narrow, hint);
                    result.open_ns += now_ns() - open_t0;
                    if (!opened) {
                        set_read_failure(failure, fragment.offset, fragment.size, "open failed");
                        result.failures++;
                        break;
                    }
                    const auto read_t0 = now_ns();
                    if (verify) {
                        poison_buffer(file.file.seed, fragment.offset, buffer.data(), fragment.size);
                    }
                    const bool read_ok = reader.read(fragment.offset, buffer.data(), fragment.size);
                    result.read_ns += now_ns() - read_t0;
                    if (!read_ok) {
                        set_read_failure(failure, fragment.offset, fragment.size,
                                         "positional read failed");
                        result.failures++;
                        reader.close();
                        break;
                    }
                    if (verify && !verify_pattern(file.file.seed, fragment.offset,
                                                  buffer.data(), fragment.size, &failure)) {
                        result.failures++;
                        reader.close();
                        break;
                    }
                    result.total_bytes += fragment.size;
                    result.ops++;
                    reader.close();
                }
            }
        }
        result.elapsed_ns = now_ns() - t0;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Concurrent multi-thread reads
// ---------------------------------------------------------------------------

enum class ConcMode {
    StdioPerThread,
    StreamPerThread,
    StreamShared,
    ReaderShared
};

const char *conc_mode_name(ConcMode mode) noexcept {
    switch (mode) {
        case ConcMode::StdioPerThread: return "stdio-per-thread";
        case ConcMode::StreamPerThread: return "stream-per-thread";
        case ConcMode::StreamShared: return "stream-shared";
        case ConcMode::ReaderShared: return "reader-shared";
    }
    return "unknown";
}

u64 next_rng(u64 &state) noexcept {
    state ^= state << 13u;
    state ^= state >> 7u;
    state ^= state << 17u;
    return state;
}

std::vector<std::vector<u64>> make_concurrent_offsets(
    size_t threads, size_t ops_per_thread, size_t op_bytes,
    u64 file_size, bool partitioned, u64 seed) {
    std::vector<std::vector<u64>> offsets(threads);
    if (partitioned) {
        const auto partition = file_size / threads;
        for (size_t t = 0u; t < threads; ++t) {
            offsets[t].resize(ops_per_thread);
            const auto begin = partition * t;
            for (size_t i = 0u; i < ops_per_thread; ++i) {
                offsets[t][i] = begin + static_cast<u64>(i) * op_bytes;
            }
        }
        return offsets;
    }
    const auto max_offset = file_size - op_bytes;
    for (size_t t = 0u; t < threads; ++t) {
        offsets[t].resize(ops_per_thread);
        u64 state = seed ^ (0x9e3779b97f4a7c15ull * static_cast<u64>(t + 1u));
        if (state == 0u) { state = 0x123456789abcdef0ull; }
        for (size_t i = 0u; i < ops_per_thread; ++i) {
            offsets[t][i] = next_rng(state) % (max_offset + 1u);
        }
    }
    return offsets;
}

TimedResult run_concurrent(ConcMode mode, HintKind hint, const FixtureFile &fixture,
                           const std::vector<std::vector<u64>> &offsets,
                           size_t op_bytes, bool verify, Failure &failure) {
    TimedResult result;
    const auto threads = offsets.size();
    if (threads == 0u || op_bytes == 0u) { return result; }
    size_t ops_per_thread = offsets[0].size();
    for (const auto &list : offsets) { ops_per_thread = std::max(ops_per_thread, list.size()); }
    const u64 total_ops = static_cast<u64>(threads) * ops_per_thread;
    const u64 total_bytes = total_ops * op_bytes;

    std::vector<std::vector<std::byte>> buffers(
        threads, std::vector<std::byte>(op_bytes));
    std::vector<Failure> thread_failures(threads);
    std::vector<u64> thread_failure_counts(threads, 0u);
    std::vector<u64> thread_open_ns(threads, 0u);
    std::atomic<unsigned> ready{0u};
    std::atomic<bool> start{false};

    auto wait_for_start = [&]() noexcept {
        ready.fetch_add(1u, std::memory_order_release);
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(threads);
    // Shared-handle modes keep their object alive until after all workers join.
    std::unique_ptr<luisa::BinaryFileStream> shared_stream;
    ReaderFile shared_reader;

    if (mode == ConcMode::StdioPerThread) {
        for (size_t t = 0u; t < threads; ++t) {
            workers.emplace_back([&, t]() {
                StdioFile file;
                const auto open_t0 = now_ns();
                const bool opened = file.open(fixture.narrow);
                thread_open_ns[t] = now_ns() - open_t0;
                if (!opened || file.length != fixture.size) {
                    set_read_failure(thread_failures[t], 0u, 0u,
                                     !opened ? "open failed" : "length mismatch");
                    thread_failure_counts[t]++;
                    wait_for_start();
                    return;
                }
                wait_for_start();
                auto &buffer = buffers[t];
                for (size_t i = 0u; i < offsets[t].size(); ++i) {
                    const auto offset = offsets[t][i];
                    if (!file.set_pos(offset)) {
                        set_read_failure(thread_failures[t], offset, op_bytes, "seek failed");
                        thread_failure_counts[t]++;
                        break;
                    }
                    if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), op_bytes); }
                    const auto got = file.read(buffer.data(), op_bytes);
                    if (got != op_bytes) {
                        set_read_failure(thread_failures[t], offset, op_bytes, "short read");
                        thread_failure_counts[t]++;
                        break;
                    }
                    if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), op_bytes,
                                                  &thread_failures[t])) {
                        thread_failure_counts[t]++;
                        break;
                    }
                }
                file.close();
            });
        }
    } else if (mode == ConcMode::StreamPerThread) {
        for (size_t t = 0u; t < threads; ++t) {
            workers.emplace_back([&, t]() {
                const auto open_t0 = now_ns();
                luisa::BinaryFileStream stream{fixture.narrow, to_platform_hint(hint)};
                thread_open_ns[t] = now_ns() - open_t0;
                if (!stream.valid() || stream.length() != fixture.size) {
                    set_read_failure(thread_failures[t], 0u, 0u,
                                     !stream.valid() ? "open failed" : "length mismatch");
                    thread_failure_counts[t]++;
                    wait_for_start();
                    return;
                }
                wait_for_start();
                auto &buffer = buffers[t];
                for (size_t i = 0u; i < offsets[t].size(); ++i) {
                    const auto offset = offsets[t][i];
                    stream.set_pos(static_cast<size_t>(offset));
                    if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), op_bytes); }
                    const auto before = stream.pos();
                    stream.read(luisa::span<std::byte>(buffer.data(), op_bytes));
                    if (stream.pos() != before + op_bytes) {
                        set_read_failure(thread_failures[t], offset, op_bytes, "short read");
                        thread_failure_counts[t]++;
                        break;
                    }
                    if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), op_bytes,
                                                  &thread_failures[t])) {
                        thread_failure_counts[t]++;
                        break;
                    }
                }
                stream.close();
            });
        }
    } else if (mode == ConcMode::StreamShared) {
        const auto open_t0 = now_ns();
        shared_stream.reset(new (std::nothrow)
                                luisa::BinaryFileStream{fixture.narrow, to_platform_hint(hint)});
        result.open_ns = now_ns() - open_t0;
        if (!shared_stream || !shared_stream->valid() || shared_stream->length() != fixture.size) {
            set_read_failure(failure, 0u, 0u,
                             (!shared_stream || !shared_stream->valid())
                                 ? "open failed"
                                 : "length mismatch");
            result.failures++;
            shared_stream.reset();
            return result;
        }
        for (size_t t = 0u; t < threads; ++t) {
            workers.emplace_back([&, t]() {
                wait_for_start();
                auto &buffer = buffers[t];
                for (size_t i = 0u; i < offsets[t].size(); ++i) {
                    const auto offset = offsets[t][i];
                    if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), op_bytes); }
                    shared_stream->read_at(static_cast<size_t>(offset),
                                           luisa::span<std::byte>(buffer.data(), op_bytes));
                    if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), op_bytes,
                                                  &thread_failures[t])) {
                        thread_failure_counts[t]++;
                        break;
                    }
                }
            });
        }
    } else {
        const auto open_t0 = now_ns();
        const bool opened = shared_reader.open(fixture.narrow, hint);
        result.open_ns = now_ns() - open_t0;
        if (!opened || shared_reader.length != fixture.size) {
            set_read_failure(failure, 0u, 0u,
                             !opened ? "open failed" : "length mismatch");
            result.failures++;
            shared_reader.close();
            return result;
        }
        for (size_t t = 0u; t < threads; ++t) {
            workers.emplace_back([&, t]() {
                wait_for_start();
                auto &buffer = buffers[t];
                for (size_t i = 0u; i < offsets[t].size(); ++i) {
                    const auto offset = offsets[t][i];
                    if (verify) { poison_buffer(fixture.seed, offset, buffer.data(), op_bytes); }
                    uint32_t err = 0u;
                    if (!luisa::platform::concurrent_file_reader_read(
                            shared_reader.reader, offset, buffer.data(), op_bytes, &err)) {
                        set_read_failure(thread_failures[t], offset, op_bytes,
                                         "positional read failed");
                        thread_failure_counts[t]++;
                        break;
                    }
                    if (verify && !verify_pattern(fixture.seed, offset, buffer.data(), op_bytes,
                                                  &thread_failures[t])) {
                        thread_failure_counts[t]++;
                        break;
                    }
                }
            });
        }
    }

    while (ready.load(std::memory_order_acquire) < threads) {
        std::this_thread::yield();
    }
    const auto start_t0 = now_ns();
    start.store(true, std::memory_order_release);
    for (auto &worker : workers) { worker.join(); }
    result.elapsed_ns = now_ns() - start_t0;
    result.read_ns = result.elapsed_ns;
    shared_stream.reset();
    shared_reader.close();

    u64 open_sum = result.open_ns;
    u64 total_failures = 0u;
    for (size_t t = 0u; t < threads; ++t) {
        open_sum += thread_open_ns[t];
        total_failures += thread_failure_counts[t];
        merge_failure(failure, thread_failures[t]);
    }
    if (mode == ConcMode::StdioPerThread || mode == ConcMode::StreamPerThread) {
        result.open_ns = open_sum;
    }
    result.failures = total_failures;
    if (!failure.failed) {
        result.total_bytes = total_bytes;
        result.ops = total_ops;
    }
    return result;
}

// ---------------------------------------------------------------------------
// CLI / options
// ---------------------------------------------------------------------------

struct Options {
    std::vector<std::string> workloads;
    std::vector<BackendKind> backends;
    std::vector<HintKind> hints;
    std::vector<ConcMode> conc_modes;
    std::vector<unsigned> threads;
    std::string frag_open_mode = "both";
    std::string conc_pattern = "random";
    u64 huge_mb = 256u;
    u64 huge_chunk_kb = 4096u;
    u64 frag_files = 128u;
    u64 frag_file_kb = 256u;
    u64 frag_fragments = 8u;
    u64 frag_kb = 64u;
    u64 order_file_mb = 256u;
    u64 order_ops = 1024u;
    u64 order_op_kb = 64u;
    u64 conc_file_mb = 128u;
    u64 conc_ops_per_thread = 256u;
    u64 conc_op_kb = 64u;
    unsigned rounds = 5u;
    unsigned warmup = 1u;
    std::string work_dir;
    std::string csv_path;
};

void print_usage(const char *exe) {
    std::printf(
        "Usage: %s [options]\n"
        "\n"
        "Workloads / backends:\n"
        "  --workload <list>            all|huge|fragmented|ordered|unordered|concurrent (default all)\n"
        "  --backend <list>             all|stdio|stream|reader (default all; reader is raw platform reader)\n"
        "  --hint <list>                all|default|sequential|random (default all; applied to stream/reader)\n"
        "  --threads <list>             comma list of thread counts (default 1,2,4,8)\n"
        "  --rounds <n>                 measured rounds per configuration (default 5)\n"
        "  --warmup <n>                 untimed warm-up passes per configuration (default 1)\n"
        "  --verify                     accepted; full verification is always performed and untimed\n"
        "\n"
        "Huge sequential read:\n"
        "  --huge-mb <n>                file size in MiB (default 256)\n"
        "  --huge-chunk-kb <n>          read chunk size in KiB (default 4096)\n"
        "\n"
        "Fragmented multi-file read:\n"
        "  --frag-files <n>             number of files (default 128)\n"
        "  --frag-file-kb <n>           size of each file in KiB (default 256)\n"
        "  --frag-fragments <n>         fragments per file (default 8)\n"
        "  --frag-kb <n>                max large-fragment size in KiB (default 64)\n"
        "  --frag-open-mode <mode>      both|per-file|per-fragment (default both)\n"
        "\n"
        "Ordered / unordered reads:\n"
        "  --order-file-mb <n>          file size in MiB (default 256)\n"
        "  --order-ops <n>              number of operations (default 1024)\n"
        "  --order-op-kb <n>            bytes per operation in KiB (default 64)\n"
        "\n"
        "Concurrent reads:\n"
        "  --conc-file-mb <n>           shared file size in MiB (default 128)\n"
        "  --conc-ops-per-thread <n>    ops per thread (default 256)\n"
        "  --conc-op-kb <n>             bytes per op in KiB (default 64)\n"
        "  --conc-mode <list>           all|stdio-per-thread|stream-per-thread|stream-shared|reader-shared\n"
        "  --conc-pattern <pattern>     random|partitioned (default random)\n"
        "\n"
        "Files / output:\n"
        "  --work-dir <dir>             parent directory for unique temp fixture dir\n"
        "                               (default system temp dir)\n"
        "  --csv <path>                 write per-round raw CSV rows\n"
        "  --help, -h                   show this help\n"
        "\n"
        "CSV columns: label,backend,workload,mode,hint,threads,chunk_bytes,file_count,\n"
        "  total_bytes,round,elapsed_ns,read_ns,open_ns,mb_per_s,ops_per_s,verified,failures,notes\n"
        "Notes:\n"
        "  * Default --workload all --backend all creates ~huge+fragmented+order+conc fixtures\n"
        "    (defaults ~672 MiB total) and runs a bounded warm-cache matrix.\n"
        "  * Verification is always on and runs in an untimed pass before measured rounds.\n"
        "  * Timed numbers are warm-OS-cache relative A/B measurements unless the caller\n"
        "    controls cache state externally; do not treat them as cold-cache results.\n"
        "  * Concurrent elapsed_ns is wall time from the start gate release to thread join\n"
        "    (open/construct happens before the timed region and is reported in open_ns).\n",
        exe);
}

bool parse_u64_arg(const char *text, u64 &value) noexcept {
    if (text == nullptr || *text == '\0') { return false; }
    errno = 0;
    char *end = nullptr;
    const auto parsed = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') { return false; }
    value = static_cast<u64>(parsed);
    return true;
}

std::vector<std::string> split_list(const std::string &text) {
    std::vector<std::string> result;
    size_t begin = 0u;
    while (begin <= text.size()) {
        size_t end = text.find(',', begin);
        if (end == std::string::npos) { end = text.size(); }
        size_t start = begin;
        while (start < end && (text[start] == ' ' || text[start] == '\t')) { ++start; }
        size_t stop = end;
        while (stop > start && (text[stop - 1u] == ' ' || text[stop - 1u] == '\t')) { --stop; }
        if (stop > start) { result.emplace_back(text.substr(start, stop - start)); }
        if (end == text.size()) { break; }
        begin = end + 1u;
    }
    return result;
}

bool parse_list_named(const std::string &text,
                      const std::function<bool(const std::string &)> &add) {
    const auto tokens = split_list(text);
    if (tokens.empty()) { return false; }
    for (const auto &token : tokens) {
        if (!add(token)) { return false; }
    }
    return true;
}

bool parse_options(int argc, char *argv[], Options &opt) {
    auto expand_workload = [&](const std::string &token) -> bool {
        if (token == "all") {
            opt.workloads = {"huge", "fragmented", "ordered", "unordered", "concurrent"};
            return true;
        }
        if (token == "huge" || token == "fragmented" ||
            token == "ordered" || token == "unordered" || token == "concurrent") {
            if (std::find(opt.workloads.begin(), opt.workloads.end(), token) == opt.workloads.end()) {
                opt.workloads.push_back(token);
            }
            return true;
        }
        return false;
    };
    auto expand_backend = [&](const std::string &token) -> bool {
        if (token == "all") {
            opt.backends = {BackendKind::Stdio, BackendKind::Stream, BackendKind::Reader};
            return true;
        }
        if (token == "stdio") { opt.backends.push_back(BackendKind::Stdio); return true; }
        if (token == "stream") { opt.backends.push_back(BackendKind::Stream); return true; }
        if (token == "reader") { opt.backends.push_back(BackendKind::Reader); return true; }
        return false;
    };
    auto expand_hint = [&](const std::string &token) -> bool {
        if (token == "all") {
            opt.hints = {HintKind::Default, HintKind::Sequential, HintKind::Random};
            return true;
        }
        if (token == "default") { opt.hints.push_back(HintKind::Default); return true; }
        if (token == "sequential") { opt.hints.push_back(HintKind::Sequential); return true; }
        if (token == "random") { opt.hints.push_back(HintKind::Random); return true; }
        return false;
    };
    auto expand_conc_mode = [&](const std::string &token) -> bool {
        if (token == "all") {
            opt.conc_modes = {ConcMode::StdioPerThread, ConcMode::StreamPerThread,
                              ConcMode::StreamShared, ConcMode::ReaderShared};
            return true;
        }
        if (token == "stdio-per-thread") { opt.conc_modes.push_back(ConcMode::StdioPerThread); return true; }
        if (token == "stream-per-thread") { opt.conc_modes.push_back(ConcMode::StreamPerThread); return true; }
        if (token == "stream-shared") { opt.conc_modes.push_back(ConcMode::StreamShared); return true; }
        if (token == "reader-shared") { opt.conc_modes.push_back(ConcMode::ReaderShared); return true; }
        return false;
    };

    auto fail_arg = [](const char *message, const std::string &arg) {
        std::fprintf(stderr, "benchmark_binary_file_stream: %s '%s'\n", message, arg.c_str());
        return false;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg{argv[i]};
        auto require_value = [&](const char *option) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "benchmark_binary_file_stream: missing value for %s\n", option);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argc > 0 ? argv[0] : "benchmark_binary_file_stream");
            std::exit(0);
        } else if (arg == "--verify") {
            // Verification is mandatory and always enabled.
        } else if (arg == "--workload") {
            const auto *value = require_value("--workload");
            if (value == nullptr) { return false; }
            opt.workloads.clear();
            if (!parse_list_named(value, expand_workload)) { return fail_arg("invalid --workload", value); }
        } else if (arg == "--backend") {
            const auto *value = require_value("--backend");
            if (value == nullptr) { return false; }
            opt.backends.clear();
            if (!parse_list_named(value, expand_backend)) { return fail_arg("invalid --backend", value); }
        } else if (arg == "--hint") {
            const auto *value = require_value("--hint");
            if (value == nullptr) { return false; }
            opt.hints.clear();
            if (!parse_list_named(value, expand_hint)) { return fail_arg("invalid --hint", value); }
        } else if (arg == "--threads") {
            const auto *value = require_value("--threads");
            if (value == nullptr) { return false; }
            opt.threads.clear();
            const auto tokens = split_list(value);
            if (tokens.empty()) { return fail_arg("invalid --threads", value); }
            for (const auto &token : tokens) {
                u64 parsed = 0u;
                if (!parse_u64_arg(token.c_str(), parsed) || parsed == 0u || parsed > 256u) {
                    return fail_arg("invalid --threads", token);
                }
                opt.threads.push_back(static_cast<unsigned>(parsed));
            }
        } else if (arg == "--conc-mode") {
            const auto *value = require_value("--conc-mode");
            if (value == nullptr) { return false; }
            opt.conc_modes.clear();
            if (!parse_list_named(value, expand_conc_mode)) { return fail_arg("invalid --conc-mode", value); }
        } else if (arg == "--frag-open-mode") {
            const auto *value = require_value("--frag-open-mode");
            if (value == nullptr) { return false; }
            opt.frag_open_mode = value;
            if (opt.frag_open_mode != "both" && opt.frag_open_mode != "per-file" &&
                opt.frag_open_mode != "per-fragment") {
                return fail_arg("invalid --frag-open-mode", value);
            }
        } else if (arg == "--conc-pattern") {
            const auto *value = require_value("--conc-pattern");
            if (value == nullptr) { return false; }
            opt.conc_pattern = value;
            if (opt.conc_pattern != "random" && opt.conc_pattern != "partitioned") {
                return fail_arg("invalid --conc-pattern", value);
            }
        } else if (arg == "--work-dir") {
            const auto *value = require_value("--work-dir");
            if (value == nullptr) { return false; }
            opt.work_dir = value;
        } else if (arg == "--csv") {
            const auto *value = require_value("--csv");
            if (value == nullptr) { return false; }
            opt.csv_path = value;
        } else if (arg == "--huge-mb" || arg == "--huge-chunk-kb" ||
                   arg == "--frag-files" || arg == "--frag-file-kb" ||
                   arg == "--frag-fragments" || arg == "--frag-kb" ||
                   arg == "--order-file-mb" || arg == "--order-ops" ||
                   arg == "--order-op-kb" || arg == "--conc-file-mb" ||
                   arg == "--conc-ops-per-thread" || arg == "--conc-op-kb" ||
                   arg == "--rounds" || arg == "--warmup") {
            const auto *value = require_value(arg.c_str());
            if (value == nullptr) { return false; }
            u64 parsed = 0u;
            if (!parse_u64_arg(value, parsed)) { return fail_arg("invalid numeric value for", arg); }
            if (arg == "--huge-mb") { opt.huge_mb = parsed; }
            else if (arg == "--huge-chunk-kb") { opt.huge_chunk_kb = parsed; }
            else if (arg == "--frag-files") { opt.frag_files = parsed; }
            else if (arg == "--frag-file-kb") { opt.frag_file_kb = parsed; }
            else if (arg == "--frag-fragments") { opt.frag_fragments = parsed; }
            else if (arg == "--frag-kb") { opt.frag_kb = parsed; }
            else if (arg == "--order-file-mb") { opt.order_file_mb = parsed; }
            else if (arg == "--order-ops") { opt.order_ops = parsed; }
            else if (arg == "--order-op-kb") { opt.order_op_kb = parsed; }
            else if (arg == "--conc-file-mb") { opt.conc_file_mb = parsed; }
            else if (arg == "--conc-ops-per-thread") { opt.conc_ops_per_thread = parsed; }
            else if (arg == "--conc-op-kb") { opt.conc_op_kb = parsed; }
            else if (arg == "--rounds") {
                if (parsed == 0u || parsed > 100000u) { return fail_arg("invalid --rounds", value); }
                opt.rounds = static_cast<unsigned>(parsed);
            } else if (arg == "--warmup") {
                if (parsed > 100000u) { return fail_arg("invalid --warmup", value); }
                opt.warmup = static_cast<unsigned>(parsed);
            }
        } else {
            std::fprintf(stderr, "benchmark_binary_file_stream: unknown argument '%s' (use --help)\n", arg.c_str());
            return false;
        }
    }

    if (opt.workloads.empty()) { opt.workloads = {"huge", "fragmented", "ordered", "unordered", "concurrent"}; }
    if (opt.backends.empty()) {
        opt.backends = {BackendKind::Stdio, BackendKind::Stream, BackendKind::Reader};
    }
    if (opt.hints.empty()) {
        opt.hints = {HintKind::Default, HintKind::Sequential, HintKind::Random};
    }
    if (opt.conc_modes.empty()) {
        opt.conc_modes = {ConcMode::StdioPerThread, ConcMode::StreamPerThread,
                          ConcMode::StreamShared, ConcMode::ReaderShared};
    }
    if (opt.threads.empty()) { opt.threads = {1u, 2u, 4u, 8u}; }
    return true;
}

bool workload_selected(const Options &opt, const char *name) {
    return std::find(opt.workloads.begin(), opt.workloads.end(), std::string{name}) != opt.workloads.end();
}

bool checked_mul(u64 a, u64 b, u64 &out) noexcept {
    if (a != 0u && b > std::numeric_limits<u64>::max() / a) { return false; }
    out = a * b;
    return true;
}

bool validate_options(const Options &opt, std::string &error) {
    auto fail = [&](const std::string &message) {
        error = message;
        return false;
    };
    const bool need_huge = workload_selected(opt, "huge");
    const bool need_frag = workload_selected(opt, "fragmented");
    const bool need_order = workload_selected(opt, "ordered") || workload_selected(opt, "unordered");
    const bool need_conc = workload_selected(opt, "concurrent");

    if (need_huge) {
        if (opt.huge_mb == 0u || opt.huge_chunk_kb == 0u) {
            return fail("--huge-mb and --huge-chunk-kb must be > 0");
        }
    }
    if (need_frag) {
        if (opt.frag_files == 0u || opt.frag_file_kb == 0u ||
            opt.frag_fragments == 0u || opt.frag_kb == 0u) {
            return fail("fragmented file/fragment sizes and counts must be > 0");
        }
    }
    if (need_order) {
        if (opt.order_file_mb == 0u || opt.order_ops == 0u || opt.order_op_kb == 0u) {
            return fail("--order-file-mb, --order-ops and --order-op-kb must be > 0");
        }
        u64 file_bytes = 0u, op_bytes = 0u, total = 0u;
        if (!checked_mul(opt.order_file_mb, kMiB, file_bytes) ||
            !checked_mul(opt.order_op_kb, kKiB, op_bytes) ||
            !checked_mul(opt.order_ops, op_bytes, total)) {
            return fail("ordered/unordered size calculation overflow");
        }
        if (total > file_bytes) {
            return fail("--order-ops * --order-op-kb exceeds --order-file-mb");
        }
        if (file_bytes > static_cast<u64>(std::numeric_limits<int64_t>::max())) {
            return fail("order file size exceeds 64-bit file offset range");
        }
    }
    if (need_conc) {
        if (opt.conc_file_mb == 0u || opt.conc_ops_per_thread == 0u || opt.conc_op_kb == 0u) {
            return fail("--conc-file-mb, --conc-ops-per-thread and --conc-op-kb must be > 0");
        }
        u64 file_bytes = 0u, op_bytes = 0u, thread_bytes = 0u;
        if (!checked_mul(opt.conc_file_mb, kMiB, file_bytes) ||
            !checked_mul(opt.conc_op_kb, kKiB, op_bytes) ||
            !checked_mul(opt.conc_ops_per_thread, op_bytes, thread_bytes)) {
            return fail("concurrent size calculation overflow");
        }
        if (op_bytes > file_bytes) {
            return fail("--conc-op-kb exceeds --conc-file-mb");
        }
        if (opt.conc_pattern == "partitioned") {
            for (auto threads : opt.threads) {
                const auto partition = file_bytes / threads;
                if (thread_bytes > partition) {
                    return fail("partitioned concurrent pattern requires --conc-ops-per-thread * --conc-op-kb <= conc_file_mb / threads");
                }
            }
        }
    }
    if (opt.rounds == 0u) { return fail("--rounds must be > 0"); }
    return true;
}

// ---------------------------------------------------------------------------
// CSV / summaries
// ---------------------------------------------------------------------------

void csv_write_field(FILE *file, const std::string &text) {
    bool need_quote = false;
    for (char c : text) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            need_quote = true;
            break;
        }
    }
    if (!need_quote) {
        std::fwrite(text.data(), 1u, text.size(), file);
        return;
    }
    std::fputc('"', file);
    for (char c : text) {
        if (c == '"') { std::fputc('"', file); }
        std::fputc(c, file);
    }
    std::fputc('"', file);
}

void write_csv_header(FILE *file) {
    if (file == nullptr) { return; }
    std::fprintf(file,
                 "label,backend,workload,mode,hint,threads,chunk_bytes,file_count,"
                 "total_bytes,round,elapsed_ns,read_ns,open_ns,mb_per_s,ops_per_s,"
                 "verified,failures,notes\n");
    std::fflush(file);
}

struct Row {
    std::string label;
    std::string backend;
    std::string workload;
    std::string mode;
    std::string hint;
    unsigned threads = 1u;
    u64 chunk_bytes = 0u;
    u64 file_count = 0u;
    u64 total_bytes = 0u;
    unsigned round = 0u;
    TimedResult timed;
    double mb_per_s = 0.0;
    double ops_per_s = 0.0;
    int verified = 1;
    u64 failures = 0u;
    std::string notes;
};

void write_csv_row(FILE *file, const Row &row) {
    if (file == nullptr) { return; }
    csv_write_field(file, row.label);
    std::fputc(',', file);
    csv_write_field(file, row.backend);
    std::fputc(',', file);
    csv_write_field(file, row.workload);
    std::fputc(',', file);
    csv_write_field(file, row.mode);
    std::fputc(',', file);
    csv_write_field(file, row.hint);
    std::fprintf(file, ",%u,%llu,%llu,%llu,%u,%llu,%llu,%llu,%.3f,%.3f,%d,%llu,",
                 row.threads,
                 static_cast<unsigned long long>(row.chunk_bytes),
                 static_cast<unsigned long long>(row.file_count),
                 static_cast<unsigned long long>(row.total_bytes),
                 row.round,
                 static_cast<unsigned long long>(row.timed.elapsed_ns),
                 static_cast<unsigned long long>(row.timed.read_ns),
                 static_cast<unsigned long long>(row.timed.open_ns),
                 row.mb_per_s,
                 row.ops_per_s,
                 row.verified,
                 static_cast<unsigned long long>(row.failures));
    csv_write_field(file, row.notes);
    std::fputc('\n', file);
    std::fflush(file);
}

double median_of(std::vector<double> values) {
    if (values.empty()) { return 0.0; }
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    if ((n & 1u) != 0u) { return values[n / 2u]; }
    return 0.5 * (values[n / 2u - 1u] + values[n / 2u]);
}

struct VariantMeta {
    std::string label;
    std::string backend;
    std::string workload;
    std::string mode;
    std::string hint;
    unsigned threads = 1u;
    u64 chunk_bytes = 0u;
    u64 file_count = 0u;
    u64 total_bytes = 0u;
};

struct RunOutcome {
    TimedResult timed;
    Failure failure;
};

struct Variant {
    VariantMeta meta;
    std::function<RunOutcome()> run;
    std::function<Failure()> verify;
};

void print_failure(const VariantMeta &meta, const Failure &failure, const char *phase) {
    if (failure.mismatch) {
        std::fprintf(stderr,
                     "FAILURE [%s] %s: pattern mismatch at offset %llu (read size %zu): "
                     "expected 0x%02x actual 0x%02x\n",
                     meta.label.c_str(), phase,
                     static_cast<unsigned long long>(failure.offset),
                     failure.size, failure.expected, failure.actual);
    } else {
        std::fprintf(stderr,
                     "FAILURE [%s] %s: %s at offset %llu (read size %zu)\n",
                     meta.label.c_str(), phase,
                     failure.kind != nullptr ? failure.kind : "read failed",
                     static_cast<unsigned long long>(failure.offset),
                     failure.size);
    }
    std::fflush(stderr);
}

std::string make_label(const std::string &workload, const std::string &backend,
                       const std::string &mode, const std::string &hint,
                       unsigned threads, u64 chunk_bytes) {
    char buffer[512];
    std::snprintf(buffer, sizeof(buffer), "%s/%s/%s/%s/t%u/c%llu",
                  workload.c_str(), backend.c_str(), mode.c_str(), hint.c_str(),
                  threads, static_cast<unsigned long long>(chunk_bytes));
    return std::string{buffer};
}

bool run_workload_variants(const Options &opt, const std::string &workload_name,
                           std::vector<Variant> &variants, FILE *csv,
                           std::vector<Row> &all_rows) {
    if (variants.empty()) { return true; }

    // Untimed full verification pass before any measurement.
    for (auto &variant : variants) {
        const auto failure = variant.verify();
        if (failure.failed) {
            print_failure(variant.meta, failure, "verification");
            return false;
        }
    }
    // Untimed warm-up passes.
    for (unsigned w = 0u; w < opt.warmup; ++w) {
        for (auto &variant : variants) {
            const auto outcome = variant.run();
            if (outcome.failure.failed) {
                print_failure(variant.meta, outcome.failure, "warmup");
                return false;
            }
        }
    }

    std::printf("\n=== workload: %s ===\n", workload_name.c_str());
    std::fflush(stdout);

    std::vector<std::vector<Row>> per_variant(variants.size());
    for (unsigned round = 0u; round < opt.rounds; ++round) {
        for (size_t k = 0u; k < variants.size(); ++k) {
            // Rotate backend order every round so cache/thermal ordering does
            // not systematically favor one backend.
            const auto index = (k + round) % variants.size();
            auto &variant = variants[index];
            auto outcome = variant.run();
            if (outcome.failure.failed) {
                print_failure(variant.meta, outcome.failure, "timed run");
                return false;
            }
            const auto &timed = outcome.timed;
            Row row;
            row.label = variant.meta.label;
            row.backend = variant.meta.backend;
            row.workload = variant.meta.workload;
            row.mode = variant.meta.mode;
            row.hint = variant.meta.hint;
            row.threads = variant.meta.threads;
            row.chunk_bytes = variant.meta.chunk_bytes;
            row.file_count = variant.meta.file_count;
            row.total_bytes = timed.total_bytes;
            row.round = round + 1u;
            row.timed = timed;
            const double seconds = timed.elapsed_ns > 0u
                                       ? static_cast<double>(timed.elapsed_ns) / 1e9
                                       : 0.0;
            row.mb_per_s = (seconds > 0.0 && timed.total_bytes > 0u)
                               ? static_cast<double>(timed.total_bytes) / (1024.0 * 1024.0) / seconds
                               : 0.0;
            row.ops_per_s = (seconds > 0.0 && timed.ops > 0u)
                                ? static_cast<double>(timed.ops) / seconds
                                : 0.0;
            row.verified = 1;
            row.failures = timed.failures;
            row.notes = "warm-OS-cache";
            per_variant[index].push_back(row);
            all_rows.push_back(row);
            write_csv_row(csv, row);
        }
    }

    // Console summary: median / min / max per configuration.
    std::printf("%-64s %12s %12s %10s %10s %12s %10s %8s\n",
                "label", "tot_MiB/s", "min..max", "elapsed_ms",
                "read_ms", "ops/s", "open_ms", "verified");
    for (size_t i = 0u; i < variants.size(); ++i) {
        const auto &rows = per_variant[i];
        if (rows.empty()) { continue; }
        std::vector<double> elapsed_ms, read_ms, open_ms, mb_s, ops_s;
        elapsed_ms.reserve(rows.size());
        read_ms.reserve(rows.size());
        open_ms.reserve(rows.size());
        mb_s.reserve(rows.size());
        ops_s.reserve(rows.size());
        for (const auto &row : rows) {
            elapsed_ms.push_back(static_cast<double>(row.timed.elapsed_ns) / 1e6);
            read_ms.push_back(static_cast<double>(row.timed.read_ns) / 1e6);
            open_ms.push_back(static_cast<double>(row.timed.open_ns) / 1e6);
            mb_s.push_back(row.mb_per_s);
            ops_s.push_back(row.ops_per_s);
        }
        const auto mb_med = median_of(mb_s);
        const auto mb_min = *std::min_element(mb_s.begin(), mb_s.end());
        const auto mb_max = *std::max_element(mb_s.begin(), mb_s.end());
        std::printf("%-64s %12.2f %5.1f..%-5.1f %12.3f %10.3f %12.0f %10.3f %8d\n",
                    variants[i].meta.label.c_str(),
                    mb_med, mb_min, mb_max,
                    median_of(elapsed_ms), median_of(read_ms),
                    median_of(ops_s), median_of(open_ms), 1);
        std::fflush(stdout);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Environment / fixture helpers
// ---------------------------------------------------------------------------

std::string os_version_string() {
#if defined(_WIN32)
    struct RtlOsVersionInfoW {
        ULONG size;
        ULONG major;
        ULONG minor;
        ULONG build;
        ULONG platform;
        WCHAR csd[128];
    };
    using RtlGetVersionFn = LONG(WINAPI *)(RtlOsVersionInfoW *);
    RtlOsVersionInfoW info{};
    info.size = sizeof(info);
    if (auto ntdll = ::GetModuleHandleW(L"ntdll.dll")) {
        auto fn = reinterpret_cast<RtlGetVersionFn>(
            ::GetProcAddress(ntdll, "RtlGetVersion"));
        if (fn != nullptr && fn(&info) == 0) {
            char buffer[128];
            std::snprintf(buffer, sizeof(buffer), "Windows %lu.%lu.%lu",
                          static_cast<unsigned long>(info.major),
                          static_cast<unsigned long>(info.minor),
                          static_cast<unsigned long>(info.build));
            return std::string{buffer};
        }
    }
    return "Windows";
#else
    struct utsname info {};
    if (::uname(&info) == 0) {
        return std::string{info.sysname} + " " + info.release + " " + info.version;
    }
    return "POSIX";
#endif
}

std::string pid_string() {
#if defined(_WIN32)
    return std::to_string(static_cast<unsigned long>(::_getpid()));
#else
    return std::to_string(static_cast<unsigned long>(::getpid()));
#endif
}

struct TempDirGuard {
    std::filesystem::path directory;
    std::filesystem::path parent;
    bool created_parent = false;

    ~TempDirGuard() noexcept {
        std::error_code ec;
        if (!directory.empty()) { std::filesystem::remove_all(directory, ec); }
        if (created_parent && !parent.empty()) { std::filesystem::remove(parent, ec); }
    }
};

struct CsvGuard {
    FILE *file = nullptr;
    ~CsvGuard() {
        if (file != nullptr) { std::fclose(file); }
    }
};

template<typename Fn>
void for_each_backend_hint(const Options &opt, Fn &&fn) {
    for (auto backend : opt.backends) {
        if (backend == BackendKind::Stdio) {
            fn(backend, HintKind::Default);
        } else {
            for (auto hint : opt.hints) { fn(backend, hint); }
        }
    }
}

bool create_fragmented_fixture(const Options &opt, const std::filesystem::path &work_dir,
                               std::vector<FragmentedFile> &files, std::string &error) {
    files.resize(static_cast<size_t>(opt.frag_files));
    u64 file_bytes = 0u;
    if (!checked_mul(opt.frag_file_kb, kKiB, file_bytes)) {
        error = "fragmented file size overflow";
        return false;
    }
    u64 frag_max_bytes = 0u;
    if (!checked_mul(opt.frag_kb, kKiB, frag_max_bytes)) {
        error = "fragment size overflow";
        return false;
    }
    const size_t candidate_sizes[4] = {
        static_cast<size_t>(4u * kKiB),
        static_cast<size_t>(8u * kKiB),
        static_cast<size_t>(64u * kKiB),
        static_cast<size_t>(frag_max_bytes),
    };
    for (size_t fi = 0u; fi < files.size(); ++fi) {
        char name[64];
        std::snprintf(name, sizeof(name), "frag_%06zu.bin", fi);
        const u64 seed = 0x1000ull + fi;
        if (!create_fixture_file(work_dir, name, file_bytes, seed,
                                 files[fi].file, error)) {
            return false;
        }
        files[fi].fragments.reserve(static_cast<size_t>(opt.frag_fragments));
        u64 state = 0x123456789abcdef0ull ^
                    (static_cast<u64>(fi + 1u) * 0x9e3779b97f4a7c15ull);
        for (size_t i = 0u; i < static_cast<size_t>(opt.frag_fragments); ++i) {
            size_t size = candidate_sizes[i & 3u];
            if (size > file_bytes) { size = static_cast<size_t>(file_bytes); }
            if (size == 0u) { size = 1u; }
            const u64 max_offset = file_bytes - size;
            const u64 offset = max_offset == 0u ? 0u : next_rng(state) % (max_offset + 1u);
            files[fi].fragments.push_back(Fragment{offset, size});
        }
    }
    return true;
}

} // namespace

int main(int argc, char *argv[]) {
    Options opt;
    if (!parse_options(argc, argv, opt)) { return 2; }

    std::string error;
    if (!validate_options(opt, error)) {
        std::fprintf(stderr, "benchmark_binary_file_stream: %s\n", error.c_str());
        return 2;
    }

    // Determine parent work directory and create a unique temporary subdir.
    std::error_code ec;
    bool created_parent = false;
    std::filesystem::path base_dir;
    if (!opt.work_dir.empty()) {
        base_dir = luisa::platform::path_from_narrow(
            luisa::string_view{opt.work_dir.data(), opt.work_dir.size()});
        if (base_dir.empty()) {
            std::fprintf(stderr, "benchmark_binary_file_stream: invalid --work-dir path\n");
            return 1;
        }
        const bool existed = std::filesystem::exists(base_dir, ec);
        if (!std::filesystem::exists(base_dir, ec)) {
            if (!std::filesystem::create_directories(base_dir, ec)) {
                std::fprintf(stderr, "benchmark_binary_file_stream: cannot create work dir '%s': %s\n",
                             opt.work_dir.c_str(), ec.message().c_str());
                return 1;
            }
            created_parent = !existed;
        }
    } else {
        base_dir = std::filesystem::temp_directory_path(ec);
        if (ec || base_dir.empty()) {
            std::fprintf(stderr, "benchmark_binary_file_stream: cannot resolve temp directory: %s\n",
                         ec.message().c_str());
            return 1;
        }
    }

    const auto unique_tag = pid_string() + "_" +
                            std::to_string(static_cast<unsigned long long>(
                                now_ns()));
    const auto unique_name = std::string{"luisa_bench_binary_file_stream_"} + unique_tag;
    const auto work_dir = base_dir / luisa::platform::path_from_narrow(
                                        luisa::string_view{unique_name.data(), unique_name.size()});
    if (!std::filesystem::create_directories(work_dir, ec)) {
        std::fprintf(stderr, "benchmark_binary_file_stream: cannot create unique work dir: %s\n",
                     ec.message().c_str());
        return 1;
    }
    TempDirGuard work_dir_guard{work_dir, base_dir, created_parent};

    // Estimate fixture disk usage and fail fast if the target volume lacks space.
    u64 fixture_bytes = 0u;
    auto add_fixture = [&](u64 mb, u64 &out) {
        u64 bytes = 0u;
        if (checked_mul(mb, kMiB, bytes)) { fixture_bytes += bytes; }
        out = bytes;
    };
    u64 huge_bytes = 0u, frag_total_bytes = 0u, order_bytes = 0u, conc_bytes = 0u;
    if (workload_selected(opt, "huge")) { add_fixture(opt.huge_mb, huge_bytes); }
    if (workload_selected(opt, "fragmented")) {
        if (checked_mul(opt.frag_files, opt.frag_file_kb, frag_total_bytes) &&
            checked_mul(frag_total_bytes, kKiB, frag_total_bytes)) {
            fixture_bytes += frag_total_bytes;
        }
    }
    if (workload_selected(opt, "ordered") || workload_selected(opt, "unordered")) {
        add_fixture(opt.order_file_mb, order_bytes);
    }
    if (workload_selected(opt, "concurrent")) { add_fixture(opt.conc_file_mb, conc_bytes); }
    if (auto space = std::filesystem::space(base_dir, ec); !ec) {
        constexpr u64 kHeadroom = 64ull * kMiB;
        if (fixture_bytes + kHeadroom > static_cast<u64>(space.available)) {
            std::fprintf(stderr,
                         "benchmark_binary_file_stream: insufficient free space on work volume: "
                         "need ~%.1f MiB (+64 MiB headroom), available %.1f MiB\n",
                         static_cast<double>(fixture_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(space.available) / (1024.0 * 1024.0));
            return 1;
        }
    }

    CsvGuard csv;
    if (!opt.csv_path.empty()) {
        csv.file = std::fopen(opt.csv_path.c_str(), "wb");
        if (csv.file == nullptr) {
            std::fprintf(stderr, "benchmark_binary_file_stream: cannot open CSV '%s'\n",
                         opt.csv_path.c_str());
            return 1;
        }
        write_csv_header(csv.file);
    }

#if defined(NDEBUG)
    constexpr int has_ndebug = 1;
#else
    constexpr int has_ndebug = 0;
#endif
#if defined(_DEBUG)
    constexpr int has_debug_macro = 1;
#else
    constexpr int has_debug_macro = 0;
#endif
    std::printf("=== LuisaCompute BinaryFileStream benchmark ===\n");
    std::printf("build: NDEBUG=%d _DEBUG=%d\n", has_ndebug, has_debug_macro);
    std::printf("OS: %s\n", os_version_string().c_str());
    std::printf("CPU: %s\n", luisa::cpu_name().c_str());
    std::printf("logical cores: %u\n", std::thread::hardware_concurrency());
    std::printf("work_dir: %s\n", luisa::platform::path_to_narrow(work_dir).c_str());
    std::printf("rounds: %u  warmup: %u\n", opt.rounds, opt.warmup);
    std::printf("workloads:");
    for (const auto &name : opt.workloads) { std::printf(" %s", name.c_str()); }
    std::printf("\nbackends:");
    for (auto backend : opt.backends) { std::printf(" %s", backend_name(backend)); }
    std::printf("\nhints:");
    for (auto hint : opt.hints) { std::printf(" %s", hint_name(hint)); }
    std::printf("\nthreads:");
    for (auto threads : opt.threads) { std::printf(" %u", threads); }
    std::printf("\ncache note: verification/warm-up passes run before timed rounds; "
                "results are warm-OS-cache relative A/B measurements.\n");
    std::fflush(stdout);

    // Create selected fixtures up front (fixture creation is not timed).
    FixtureFile huge_fixture;
    std::vector<FragmentedFile> frag_files;
    FixtureFile order_fixture;
    FixtureFile conc_fixture;
    if (workload_selected(opt, "huge")) {
        if (!create_fixture_file(work_dir, "huge.bin", huge_bytes, 1u,
                                 huge_fixture, error)) {
            std::fprintf(stderr, "benchmark_binary_file_stream: fixture creation failed: %s\n",
                         error.c_str());
            return 1;
        }
    }
    if (workload_selected(opt, "fragmented")) {
        if (!create_fragmented_fixture(opt, work_dir, frag_files, error)) {
            std::fprintf(stderr, "benchmark_binary_file_stream: fixture creation failed: %s\n",
                         error.c_str());
            return 1;
        }
    }
    if (workload_selected(opt, "ordered") || workload_selected(opt, "unordered")) {
        if (!create_fixture_file(work_dir, "order.bin", order_bytes, 2u,
                                 order_fixture, error)) {
            std::fprintf(stderr, "benchmark_binary_file_stream: fixture creation failed: %s\n",
                         error.c_str());
            return 1;
        }
    }
    if (workload_selected(opt, "concurrent")) {
        if (!create_fixture_file(work_dir, "concurrent.bin", conc_bytes, 3u,
                                 conc_fixture, error)) {
            std::fprintf(stderr, "benchmark_binary_file_stream: fixture creation failed: %s\n",
                         error.c_str());
            return 1;
        }
    }

    // Ordered/unordered offset lists live for the whole run so variant lambdas
    // can safely capture pointers to them.
    std::vector<u64> ordered_offsets;
    std::vector<u64> unordered_offsets;

    bool ok = true;
    std::vector<Row> all_rows;
    for (const auto &workload : opt.workloads) {
        std::vector<Variant> variants;
        if (workload == "huge") {
            const auto chunk_bytes = static_cast<size_t>(opt.huge_chunk_kb * kKiB);
            for_each_backend_hint(opt, [&](BackendKind backend, HintKind hint) {
                Variant variant;
                variant.meta.workload = "huge";
                variant.meta.backend = backend_name(backend);
                variant.meta.mode = "sequential";
                variant.meta.hint = hint_name(hint);
                variant.meta.threads = 1u;
                variant.meta.chunk_bytes = chunk_bytes;
                variant.meta.file_count = 1u;
                variant.meta.total_bytes = huge_fixture.size;
                variant.meta.label = make_label(variant.meta.workload, variant.meta.backend,
                                                variant.meta.mode, variant.meta.hint,
                                                variant.meta.threads, variant.meta.chunk_bytes);
                const auto *fx = &huge_fixture;
                variant.run = [backend, hint, fx, chunk_bytes]() {
                    Failure failure;
                    RunOutcome outcome;
                    outcome.timed = run_huge(backend, hint, *fx, chunk_bytes, false, failure);
                    outcome.failure = failure;
                    return outcome;
                };
                variant.verify = [backend, hint, fx, chunk_bytes]() {
                    Failure failure;
                    const auto result = run_huge(backend, hint, *fx, chunk_bytes, true, failure);
                    return finish_verify_failure(failure, result, fx->size,
                                                 (fx->size + chunk_bytes - 1u) / chunk_bytes);
                };
                variants.push_back(std::move(variant));
            });
        } else if (workload == "fragmented") {
            const bool per_file = opt.frag_open_mode != "per-fragment";
            const bool per_frag = opt.frag_open_mode != "per-file";
            u64 total_frag_bytes = 0u;
            u64 total_frag_ops = 0u;
            for (const auto &file : frag_files) {
                for (const auto &fragment : file.fragments) {
                    total_frag_bytes += fragment.size;
                    total_frag_ops++;
                }
            }
            auto add_frag_variant = [&](BackendKind backend, HintKind hint, bool per_fragment) {
                Variant variant;
                variant.meta.workload = "fragmented";
                variant.meta.backend = backend_name(backend);
                variant.meta.mode = per_fragment ? "per-fragment" : "per-file";
                variant.meta.hint = hint_name(hint);
                variant.meta.threads = 1u;
                variant.meta.chunk_bytes = opt.frag_kb * kKiB;
                variant.meta.file_count = static_cast<u64>(frag_files.size());
                variant.meta.total_bytes = total_frag_bytes;
                variant.meta.label = make_label(variant.meta.workload, variant.meta.backend,
                                                variant.meta.mode, variant.meta.hint,
                                                variant.meta.threads, variant.meta.chunk_bytes);
                const auto *files = &frag_files;
                variant.run = [backend, hint, per_fragment, files]() {
                    Failure failure;
                    RunOutcome outcome;
                    outcome.timed = run_fragmented(backend, hint, per_fragment, *files,
                                                   false, failure);
                    outcome.failure = failure;
                    return outcome;
                };
                variant.verify = [backend, hint, per_fragment, files,
                                  total_frag_bytes, total_frag_ops]() {
                    Failure failure;
                    const auto result = run_fragmented(backend, hint, per_fragment, *files,
                                                       true, failure);
                    return finish_verify_failure(failure, result, total_frag_bytes,
                                                 total_frag_ops);
                };
                variants.push_back(std::move(variant));
            };
            for_each_backend_hint(opt, [&](BackendKind backend, HintKind hint) {
                if (per_file) { add_frag_variant(backend, hint, false); }
                if (per_frag) { add_frag_variant(backend, hint, true); }
            });
        } else if (workload == "ordered" || workload == "unordered") {
            const auto op_bytes = static_cast<size_t>(opt.order_op_kb * kKiB);
            const auto order_ops = static_cast<size_t>(opt.order_ops);
            ordered_offsets.resize(order_ops);
            for (size_t i = 0u; i < order_ops; ++i) {
                ordered_offsets[i] = static_cast<u64>(i) * op_bytes;
            }
            unordered_offsets = ordered_offsets;
            u64 state = 0x9e3779b97f4a7c15ull;
            for (size_t i = order_ops; i > 1u; --i) {
                const auto j = next_rng(state) % i;
                std::swap(unordered_offsets[i - 1u], unordered_offsets[j]);
            }
            const bool natural_sequential = workload == "ordered";
            const auto *offsets = natural_sequential ? &ordered_offsets : &unordered_offsets;
            const u64 total_bytes = static_cast<u64>(order_ops) * op_bytes;
            const auto *fx = &order_fixture;
            for_each_backend_hint(opt, [&](BackendKind backend, HintKind hint) {
                Variant variant;
                variant.meta.workload = workload;
                variant.meta.backend = backend_name(backend);
                if (natural_sequential) {
                    variant.meta.mode = backend == BackendKind::Reader ? "positional" : "sequential";
                } else {
                    variant.meta.mode = backend == BackendKind::Reader ? "positional" : "set_pos+read";
                }
                variant.meta.hint = hint_name(hint);
                variant.meta.threads = 1u;
                variant.meta.chunk_bytes = op_bytes;
                variant.meta.file_count = 1u;
                variant.meta.total_bytes = total_bytes;
                variant.meta.label = make_label(variant.meta.workload, variant.meta.backend,
                                                variant.meta.mode, variant.meta.hint,
                                                variant.meta.threads, variant.meta.chunk_bytes);
                variant.run = [backend, hint, fx, offsets, op_bytes,
                               natural_sequential]() {
                    Failure failure;
                    RunOutcome outcome;
                    outcome.timed = run_ordered_unordered(
                        backend, hint, *fx, *offsets, op_bytes, natural_sequential,
                        false, failure);
                    outcome.failure = failure;
                    return outcome;
                };
                variant.verify = [backend, hint, fx, offsets, op_bytes,
                                  natural_sequential, total_bytes, order_ops]() {
                    Failure failure;
                    const auto result = run_ordered_unordered(
                        backend, hint, *fx, *offsets, op_bytes, natural_sequential,
                        true, failure);
                    return finish_verify_failure(failure, result, total_bytes,
                                                 static_cast<u64>(order_ops));
                };
                variants.push_back(std::move(variant));
            });
        } else if (workload == "concurrent") {
            const auto op_bytes = static_cast<size_t>(opt.conc_op_kb * kKiB);
            const auto partitioned = opt.conc_pattern == "partitioned";
            for (auto mode : opt.conc_modes) {
                const bool mode_selected =
                    (mode == ConcMode::StdioPerThread &&
                     std::find(opt.backends.begin(), opt.backends.end(), BackendKind::Stdio) != opt.backends.end()) ||
                    ((mode == ConcMode::StreamPerThread || mode == ConcMode::StreamShared) &&
                     std::find(opt.backends.begin(), opt.backends.end(), BackendKind::Stream) != opt.backends.end()) ||
                    (mode == ConcMode::ReaderShared &&
                     std::find(opt.backends.begin(), opt.backends.end(), BackendKind::Reader) != opt.backends.end());
                if (!mode_selected) { continue; }
                const bool uses_hint = mode != ConcMode::StdioPerThread;
                auto add_conc_variant = [&](HintKind hint, unsigned thread_count) {
                    auto offsets = std::make_shared<std::vector<std::vector<u64>>>(
                        make_concurrent_offsets(thread_count,
                                                static_cast<size_t>(opt.conc_ops_per_thread),
                                                op_bytes, conc_fixture.size, partitioned, 0x51ed270b7u));
                    Variant variant;
                    variant.meta.workload = "concurrent";
                    if (mode == ConcMode::StdioPerThread) {
                        variant.meta.backend = "stdio";
                    } else if (mode == ConcMode::ReaderShared) {
                        variant.meta.backend = "reader";
                    } else {
                        variant.meta.backend = "stream";
                    }
                    variant.meta.mode = conc_mode_name(mode);
                    variant.meta.hint = hint_name(hint);
                    variant.meta.threads = thread_count;
                    variant.meta.chunk_bytes = op_bytes;
                    variant.meta.file_count = 1u;
                    variant.meta.total_bytes = static_cast<u64>(thread_count) *
                                               opt.conc_ops_per_thread * op_bytes;
                    variant.meta.label = make_label(variant.meta.workload, variant.meta.backend,
                                                    variant.meta.mode, variant.meta.hint,
                                                    variant.meta.threads, variant.meta.chunk_bytes);
                    const auto *fx = &conc_fixture;
                    const auto expected_ops = static_cast<u64>(thread_count) *
                                              opt.conc_ops_per_thread;
                    variant.run = [mode, hint, fx, offsets, op_bytes]() {
                        Failure failure;
                        RunOutcome outcome;
                        outcome.timed = run_concurrent(mode, hint, *fx, *offsets, op_bytes,
                                                       false, failure);
                        outcome.failure = failure;
                        return outcome;
                    };
                    variant.verify = [mode, hint, fx, offsets, op_bytes,
                                      expected_ops, expected_bytes = variant.meta.total_bytes]() {
                        Failure failure;
                        const auto result = run_concurrent(mode, hint, *fx, *offsets, op_bytes,
                                                           true, failure);
                        return finish_verify_failure(failure, result, expected_bytes,
                                                     expected_ops);
                    };
                    variants.push_back(std::move(variant));
                };
                if (uses_hint) {
                    for (auto hint : opt.hints) {
                        for (auto thread_count : opt.threads) {
                            add_conc_variant(hint, thread_count);
                        }
                    }
                } else {
                    for (auto thread_count : opt.threads) {
                        add_conc_variant(HintKind::Default, thread_count);
                    }
                }
            }
        }
        if (!run_workload_variants(opt, workload, variants, csv.file, all_rows)) {
            ok = false;
            break;
        }
    }

    std::printf("\nbenchmark %s (%zu measured rows)\n",
                ok ? "PASSED" : "FAILED", all_rows.size());
    std::fflush(stdout);
    return ok ? 0 : 1;
}

#undef LUISA_BENCH_FSEEK
