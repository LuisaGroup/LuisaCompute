#include <luisa/core/logging.h>
#include <luisa/core/binary_file_stream.h>

namespace luisa {
#if defined(LUISA_PLATFORM_WINDOWS) || defined(_WIN32)
#define LUISA_FSEEK _fseeki64
#define LUISA_FTELL _ftelli64
#else
#define LUISA_FSEEK fseeko
#define LUISA_FTELL ftello
#endif

BinaryFileStream::BinaryFileStream(::FILE *file, size_t length) noexcept
    : _file{file},
      _length{length} {
}

BinaryFileStream::BinaryFileStream(const luisa::string &path) noexcept
    : BinaryFileStream{path, platform::ConcurrentFileReadHint::Default} {}

BinaryFileStream::BinaryFileStream(const luisa::string &path,
                                   platform::ConcurrentFileReadHint hint) noexcept {
    uint64_t size_bytes = 0u;
    _reader = platform::concurrent_file_reader_open_narrow(
        luisa::string_view{path.data(), path.size()}, hint, 0u, &size_bytes);
    if (_reader != nullptr) {
        _length = static_cast<size_t>(size_bytes);
        _pos = 0u;
        return;
    }
    _file = std::fopen(path.c_str(), "rb");
    if (_file) {
        _length = detail::get_c_file_length(_file);
    } else {
        LUISA_VERBOSE("Read file {} failed.", path);
    }
}

BinaryFileStream::~BinaryFileStream() noexcept { close(); }

BinaryFileStream::BinaryFileStream(BinaryFileStream &&another) noexcept
    : _file{another._file},
      _reader{another._reader},
      _length{another._length},
      _pos{another._pos} {
    another._file = nullptr;
    another._reader = nullptr;
    another._length = 0;
    another._pos = 0;
}

BinaryFileStream &BinaryFileStream::operator=(BinaryFileStream &&rhs) noexcept {
    if (&rhs != this) [[likely]] {
        close();
        _file = rhs._file;
        _reader = rhs._reader;
        _length = rhs._length;
        _pos = rhs._pos;
        rhs._file = nullptr;
        rhs._reader = nullptr;
        rhs._length = 0;
        rhs._pos = 0;
    }
    return *this;
}

void BinaryFileStream::read(luisa::span<std::byte> dst) noexcept {
    if (!valid()) [[unlikely]] {
        return;
    }
    if (_pos >= _length || dst.size() == 0u) {
        return;
    }
    auto size = std::min(dst.size(), _length - _pos);
    if (_reader != nullptr) {
        uint32_t err = 0u;
        if (platform::concurrent_file_reader_read(
                _reader, static_cast<uint64_t>(_pos), dst.data(), size, &err)) {
            _pos += size;
        } else {
            LUISA_VERBOSE("Read file failed at offset {} ({} bytes, native error {}).",
                          _pos, size, err);
        }
        return;
    }
    const auto got = std::fread(dst.data(), 1, size, _file);
    _pos += got;
}

void BinaryFileStream::read_at(size_t offset, luisa::span<std::byte> dst) noexcept {
    if (!valid() || offset >= _length || dst.size() == 0u) {
        return;
    }
    auto size = std::min(dst.size(), _length - offset);
    if (_reader != nullptr) {
        uint32_t err = 0u;
        if (!platform::concurrent_file_reader_read(
                _reader, static_cast<uint64_t>(offset), dst.data(), size, &err)) {
            LUISA_VERBOSE("Positional read failed at offset {} ({} bytes, native error {}).",
                          offset, size, err);
        }
        return;
    }
    // FILE*-constructed fallback: please note this seeks the shared C stream and
    // restores the sequential cursor, so it is NOT safe for concurrent use.
    const auto saved_pos = _pos;
    if (LUISA_FSEEK(_file, static_cast<int64_t>(offset), SEEK_SET) == 0) {
        static_cast<void>(std::fread(dst.data(), 1, size, _file));
    }
    static_cast<void>(LUISA_FSEEK(_file, static_cast<int64_t>(saved_pos), SEEK_SET));
}

void BinaryFileStream::close() noexcept {
    if (_reader != nullptr) [[likely]] {
        platform::concurrent_file_reader_destroy(_reader);
        _reader = nullptr;
    }
    if (_file != nullptr) {
        std::fclose(_file);
        _file = nullptr;
    }
    _length = 0;
    _pos = 0;
}

void BinaryFileStream::set_pos(size_t pos) noexcept {
    LUISA_ASSERT(pos <= _length, "Set pos {} out of range {}.", pos, _length);
    if (_reader != nullptr) {
        _pos = pos;
        return;
    }
    if (_file == nullptr) {
        return;
    }
    static_cast<void>(LUISA_FSEEK(_file, static_cast<int64_t>(pos), SEEK_SET));
    _pos = pos;
}

#undef LUISA_FSEEK
#undef LUISA_FTELL

}// namespace luisa
