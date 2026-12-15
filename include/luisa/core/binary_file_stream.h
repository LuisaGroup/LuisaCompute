#pragma once

#include <luisa/core/binary_io.h>
#include <luisa/core/platform.h>
#include <cstdio>

namespace luisa {

namespace detail {

#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32)
#define LUISA_FSEEK _fseeki64
#define LUISA_FTELL _ftelli64
#else
#define LUISA_FSEEK fseeko
#define LUISA_FTELL ftello
#endif

/// Byte length of an open C file stream, or 0 on failure.
///
/// Inlined on purpose instead of exported from luisa-core: every module of the
/// runtime links the MSVC CRT statically (lc_win_runtime=MT), and a FILE* - plus
/// the file descriptor behind it - only means something inside the CRT instance
/// that created it. Asking another module to fseek/ftell a foreign stream looks the
/// descriptor up in the wrong table, which trips the UCRT invalid-parameter handler
/// (a fastfail, 0xC0000409, in debug builds) and silently returns a bogus length in
/// release ones. Inline keeps the operations in the caller's own runtime, i.e. in
/// the module that opened the file.
[[nodiscard]] inline size_t get_c_file_length(::FILE *file) noexcept {
    LUISA_FSEEK(file, 0, SEEK_END);
    auto length = LUISA_FTELL(file);
    LUISA_FSEEK(file, 0, SEEK_SET);
    return length < 0 ? 0u : static_cast<size_t>(length);
}

#undef LUISA_FSEEK
#undef LUISA_FTELL

}// namespace detail

/// Read-only binary stream.
///
/// Path-opened streams use the platform positional reader
/// (`platform::ConcurrentFileReader`) when available: it opens the file once,
/// gets its length with one metadata call, applies the requested OS access
/// hint, and serves seek-free positional reads. If the platform open fails,
/// construction falls back to the in-core C `FILE*` path. In both cases the
/// handle is created and consumed inside luisa-core, so a stream handed to
/// another module never carries a foreign descriptor.
///
/// `read()` and `set_pos()` update a shared sequential cursor and are NOT safe
/// for concurrent use on one object. `read_at()` is lock-free and thread-safe
/// when the stream is backed by the platform reader (normal path construction).
/// A FILE*-backed stream (explicit FILE* construction or platform-open fallback)
/// is not synchronized for concurrent use; give each thread its own stream in
/// that case.
class LUISA_CORE_API BinaryFileStream : public BinaryStream {
private:
    ::FILE *_file{nullptr};
    platform::ConcurrentFileReader *_reader{nullptr};
    size_t _length{0u};
    size_t _pos{0u};

public:
    explicit BinaryFileStream(const luisa::string &path) noexcept;
    /// Path constructor with an explicit OS access-pattern hint
    /// (Default / Sequential / Random). `path` keeps the native-narrow encoding
    /// of `std::fopen` (ANSI code page on Windows, raw bytes on POSIX).
    explicit BinaryFileStream(const luisa::string &path,
                              platform::ConcurrentFileReadHint hint) noexcept;
    /// Wraps an already-open stream. The FILE* and the length must come from the
    /// SAME module that will construct this object: `read`/`close` below run inside
    /// luisa-core, and on Windows every module links the MSVC runtime statically
    /// (`lc_win_runtime`), so a descriptor opened elsewhere is not valid there.
    /// Prefer the path constructor.
    explicit BinaryFileStream(::FILE *file, size_t length) noexcept;
    ~BinaryFileStream() noexcept override;
    BinaryFileStream(BinaryFileStream &&another) noexcept;
    BinaryFileStream &operator=(BinaryFileStream &&rhs) noexcept;
    BinaryFileStream(const BinaryFileStream &) noexcept = delete;
    BinaryFileStream &operator=(const BinaryFileStream &) noexcept = delete;
    [[nodiscard]] auto valid() const noexcept { return _reader != nullptr || _file != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }
    [[nodiscard]] size_t length() const noexcept override { return _length; }
    [[nodiscard]] size_t pos() const noexcept override { return _pos; }
    void read(luisa::span<std::byte> dst) noexcept override;
    using BinaryStream::read;//猜猜为啥需要这一行？
    /// Reads up to `dst.size()` bytes at `offset` without changing `pos()`.
    /// Safe for concurrent calls on a platform-backed path-opened stream; on a
    /// FILE*-backed stream this falls back to seek+fread and is NOT synchronized
    /// (single-thread use only). No-op when invalid, `offset >= length()`, or
    /// `dst` is empty.
    void read_at(size_t offset, luisa::span<std::byte> dst) noexcept;
    void set_pos(size_t pos) noexcept;
    void close() noexcept;
};

}// namespace luisa
