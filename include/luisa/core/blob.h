#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

#include <luisa/core/dll_export.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>

namespace luisa {

/// Tag type that selects the storage strategy of a @ref Blob.
enum class BlobAllocatorType : uint8_t {
    /// Owned, aligned, heap allocated buffer (may grow / shrink).
    Default,
    /// Fragment carved out of a @ref BlobArena (moves between fragments, never freed by the blob).
    Arena,
    /// Fixed capacity, inline storage, no heap allocation at all.
    Fixed
};

/**
 * @brief A bump (arena) allocator that hands out aligned byte fragments.
 *
 * The arena is lazy: no memory is allocated until the first @ref allocate() call. Fragments
 * are carved from large slabs (blocks), which are never freed individually. @ref reset()
 * rewinds all blocks so that subsequent allocations reuse the slabs without touching the
 * heap again, while @ref release() returns the slabs to the underlying allocator.
 *
 * The arena is not thread-safe; guard it externally if it is shared between threads.
 */
class LUISA_CORE_API BlobArena {

public:
    static constexpr size_t kDefaultBlockSize = 64ull * 1024ull;
    static constexpr size_t kDefaultAlignment = 16u;

private:
    struct Block {
        std::byte *data{nullptr};
        size_t capacity{0u};
        size_t offset{0u};
        size_t alignment{kDefaultAlignment};
    };

private:
    luisa::vector<Block> _blocks;
    size_t _default_block_size{kDefaultBlockSize};
    size_t _next_block_size{kDefaultBlockSize};
    size_t _current_block{0u};
    size_t _used_bytes{0u};
    size_t _capacity_bytes{0u};

public:
    /// @brief Constructs a lazy arena. @p initial_block_size == 0 falls back to @ref kDefaultBlockSize.
    explicit BlobArena(size_t initial_block_size = kDefaultBlockSize) noexcept;
    ~BlobArena() noexcept;
    BlobArena(const BlobArena &) noexcept = delete;
    BlobArena &operator=(const BlobArena &) noexcept = delete;
    BlobArena(BlobArena &&another) noexcept;
    BlobArena &operator=(BlobArena &&another) noexcept;

    /**
     * @brief Allocates @p size bytes aligned to @p alignment (a power of two).
     * @return the aligned fragment, or nullptr if @p size is zero.
     */
    [[nodiscard]] std::byte *allocate(size_t size, size_t alignment = kDefaultAlignment) noexcept;

    /**
     * @brief Tries to grow an in-place fragment, which must be the most recent allocation
     * of the current block.
     * @return true if the fragment now spans @p new_capacity bytes (no copy required).
     */
    [[nodiscard]] bool try_expand_in_place(std::byte *ptr, size_t old_capacity, size_t new_capacity) noexcept;

    /// @brief Rewinds all blocks so that the slabs can be reused without any allocation.
    void reset() noexcept;
    /// @brief Releases every slab back to the underlying allocator.
    void release() noexcept;

    [[nodiscard]] size_t used_bytes() const noexcept { return _used_bytes; }
    [[nodiscard]] size_t capacity_bytes() const noexcept { return _capacity_bytes; }
    [[nodiscard]] size_t block_count() const noexcept { return static_cast<size_t>(_blocks.size()); }
};

/**
 * @brief A binary host memory container (like @c luisa::vector<std::byte>) that
 *        never zero-initializes storage on construction or resize.
 *
 * @tparam AllocType storage strategy, see @ref BlobAllocatorType
 * @tparam FixedCapacity inline capacity, only meaningful for @ref BlobAllocatorType::Fixed
 * @tparam Alignment guaranteed alignment of the storage (power of two, default 16)
 */
template<BlobAllocatorType AllocType = BlobAllocatorType::Default,
         size_t FixedCapacity = 0u,
         size_t Alignment = 16u>
class Blob;

/// @brief A blob owning an aligned heap buffer.
template<size_t FixedCapacity, size_t Alignment>
class Blob<BlobAllocatorType::Default, FixedCapacity, Alignment> {

    static_assert(FixedCapacity == 0u,
                  "The default blob allocator does not support a fixed capacity.");
    static_assert(Alignment != 0u && std::has_single_bit(Alignment),
                  "Blob alignment must be a power of two.");

public:
    using value_type = std::byte;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using pointer = std::byte *;
    using const_pointer = const std::byte *;
    using reference = std::byte &;
    using const_reference = const std::byte &;
    using iterator = std::byte *;
    using const_iterator = const std::byte *;

    static constexpr auto allocator_type = BlobAllocatorType::Default;
    static constexpr auto fixed_capacity = FixedCapacity;
    static constexpr auto default_alignment = Alignment;

private:
    struct alignas(Alignment) AlignedUnit {
        std::byte raw[Alignment];
    };

private:
    std::byte *_data{nullptr};
    size_t _size{0u};
    size_t _capacity{0u};

private:
    [[nodiscard]] static constexpr size_t _units_for(size_t bytes) noexcept {
        return (bytes + Alignment - 1u) / Alignment;
    }
    [[nodiscard]] static constexpr size_t _grown_capacity(size_t capacity, size_t needed) noexcept {
        constexpr auto kMax = std::numeric_limits<size_t>::max();
        if (capacity == 0u || capacity > kMax / 2u) { return needed; }
        return std::max(needed, capacity * 2u);
    }
    [[nodiscard]] static std::byte *_allocate_units(size_t units) noexcept {
        return reinterpret_cast<std::byte *>(luisa::allocate_with_allocator<AlignedUnit>(units));
    }
    static void _deallocate_bytes(std::byte *ptr) noexcept {
        if (ptr != nullptr) {
            luisa::deallocate_with_allocator(reinterpret_cast<AlignedUnit *>(ptr));
        }
    }
    void _grow_to(size_t needed) noexcept {
        if (needed <= _capacity) { return; }
        reserve(_grown_capacity(_capacity, needed));
    }
    /// @brief Offset of ptr inside [data(), data() + size()), or -1 if it does not alias.
    [[nodiscard]] ptrdiff_t _alias_offset(const void *ptr) const noexcept {
        if (_data == nullptr) { return -1; }
        auto p = reinterpret_cast<uintptr_t>(ptr);
        auto begin = reinterpret_cast<uintptr_t>(_data);
        if (p < begin || p >= begin + _size) { return -1; }
        return static_cast<ptrdiff_t>(p - begin);
    }

public:
    Blob() noexcept = default;
    /// @brief Allocates @p size uninitialized bytes.
    explicit Blob(size_t size) noexcept {
        if (size > 0u) {
            reserve(size);
            _size = size;
        }
    }
    /// @brief Allocates @p size bytes and copies @p src into them.
    Blob(const void *src, size_t size) noexcept : Blob{size} {
        if (size > 0u) { std::memcpy(_data, src, size); }
    }
    explicit Blob(luisa::span<const std::byte> bytes) noexcept
        : Blob{bytes.data(), static_cast<size_t>(bytes.size())} {}

    Blob(const Blob &another) noexcept : Blob{static_cast<const void *>(another._data), another._size} {}

    Blob(Blob &&another) noexcept
        : _data{another._data},
          _size{another._size},
          _capacity{another._capacity} {
        another._data = nullptr;
        another._size = 0u;
        another._capacity = 0u;
    }

    Blob &operator=(const Blob &another) noexcept {
        if (this != &another) {
            if (another._size > _capacity) {
                _size = 0u;
                reserve(another._size);
            }
            if (another._size > 0u) { std::memcpy(_data, another._data, another._size); }
            _size = another._size;
        }
        return *this;
    }

    Blob &operator=(Blob &&another) noexcept {
        if (this != &another) {
            _deallocate_bytes(_data);
            _data = another._data;
            _size = another._size;
            _capacity = another._capacity;
            another._data = nullptr;
            another._size = 0u;
            another._capacity = 0u;
        }
        return *this;
    }

    ~Blob() noexcept { _deallocate_bytes(_data); }

    [[nodiscard]] std::byte *data() noexcept { return _data; }
    [[nodiscard]] const std::byte *data() const noexcept { return _data; }
    [[nodiscard]] size_t size() const noexcept { return _size; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size; }
    [[nodiscard]] size_t capacity() const noexcept { return _capacity; }
    [[nodiscard]] bool empty() const noexcept { return _size == 0u; }
    [[nodiscard]] size_t alignment() const noexcept { return Alignment; }

    std::byte &operator[](size_t i) noexcept {
        LUISA_DEBUG_ASSERT(i < _size, "Blob index ({}) out of range (size = {}).", i, _size);
        return _data[i];
    }
    const std::byte &operator[](size_t i) const noexcept {
        LUISA_DEBUG_ASSERT(i < _size, "Blob index ({}) out of range (size = {}).", i, _size);
        return _data[i];
    }
    std::byte &front() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _data[0u];
    }
    const std::byte &front() const noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _data[0u];
    }
    std::byte &back() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _data[_size - 1u];
    }
    const std::byte &back() const noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _data[_size - 1u];
    }

    [[nodiscard]] iterator begin() noexcept { return _data; }
    [[nodiscard]] iterator end() noexcept { return _data + _size; }
    [[nodiscard]] const_iterator begin() const noexcept { return _data; }
    [[nodiscard]] const_iterator end() const noexcept { return _data + _size; }
    [[nodiscard]] const_iterator cbegin() const noexcept { return _data; }
    [[nodiscard]] const_iterator cend() const noexcept { return _data + _size; }

    [[nodiscard]] luisa::span<std::byte> span() noexcept {
        return luisa::span<std::byte>{_data, _size};
    }
    [[nodiscard]] luisa::span<const std::byte> span() const noexcept {
        return luisa::span<const std::byte>{_data, _size};
    }

    [[nodiscard]] luisa::span<std::byte> subspan(size_t offset, size_t count = static_cast<size_t>(-1)) noexcept {
        LUISA_ASSERT(offset <= _size, "Blob subspan offset ({}) out of range (size = {}).", offset, _size);
        if (count == static_cast<size_t>(-1)) {
            count = _size - offset;
        } else {
            LUISA_ASSERT(count <= _size - offset,
                         "Blob subspan count ({}) out of range (size = {}, offset = {}).", count, _size, offset);
        }
        return luisa::span<std::byte>{_data + offset, count};
    }
    [[nodiscard]] luisa::span<const std::byte> subspan(size_t offset, size_t count = static_cast<size_t>(-1)) const noexcept {
        LUISA_ASSERT(offset <= _size, "Blob subspan offset ({}) out of range (size = {}).", offset, _size);
        if (count == static_cast<size_t>(-1)) {
            count = _size - offset;
        } else {
            LUISA_ASSERT(count <= _size - offset,
                         "Blob subspan count ({}) out of range (size = {}, offset = {}).", count, _size, offset);
        }
        return luisa::span<const std::byte>{_data + offset, count};
    }

    explicit operator luisa::span<std::byte>() noexcept { return span(); }
    explicit operator luisa::span<const std::byte>() const noexcept { return span(); }

    template<typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] luisa::span<T> as_span() noexcept {
        LUISA_ASSERT(_size % sizeof(T) == 0u,
                     "Blob size ({}) is not a multiple of the element size ({}).", _size, sizeof(T));
        LUISA_ASSERT(_size == 0u || reinterpret_cast<uintptr_t>(_data) % alignof(T) == 0u,
                     "Blob data is not aligned to the element alignment ({}).", alignof(T));
        return luisa::span<T>{reinterpret_cast<T *>(_data), _size / sizeof(T)};
    }
    template<typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] luisa::span<const T> as_span() const noexcept {
        LUISA_ASSERT(_size % sizeof(T) == 0u,
                     "Blob size ({}) is not a multiple of the element size ({}).", _size, sizeof(T));
        LUISA_ASSERT(_size == 0u || reinterpret_cast<uintptr_t>(_data) % alignof(T) == 0u,
                     "Blob data is not aligned to the element alignment ({}).", alignof(T));
        return luisa::span<const T>{reinterpret_cast<const T *>(_data), _size / sizeof(T)};
    }

    /// @brief Ensures that the blob can hold @p new_capacity bytes without reallocating.
    void reserve(size_t new_capacity) noexcept {
        if (new_capacity <= _capacity) { return; }
        auto units = _units_for(new_capacity);
        auto new_data = _allocate_units(units);
        LUISA_ASSERT(new_data != nullptr, "Failed to allocate {} bytes for the blob.", units * Alignment);
        if (_data != nullptr && _size != 0u) { std::memcpy(new_data, _data, _size); }
        _deallocate_bytes(_data);
        _data = new_data;
        _capacity = units * Alignment;
    }

    /// @brief Resizes the blob, leaving the new bytes uninitialized.
    void resize(size_t new_size) noexcept {
        _grow_to(new_size);
        _size = new_size;
    }
    /// @brief Resizes the blob, filling the new bytes with @p fill_value.
    void resize(size_t new_size, std::byte fill_value) noexcept {
        auto old_size = _size;
        resize(new_size);
        if (new_size > old_size) {
            std::memset(_data + old_size, std::to_integer<int>(fill_value), new_size - old_size);
        }
    }

    /// @brief Grows the blob by @p delta uninitialized bytes and returns the first new byte.
    [[nodiscard]] std::byte *enlarge_by(size_t delta) noexcept {
        auto old_size = _size;
        resize(old_size + delta);
        return _data + old_size;
    }

    void clear() noexcept { _size = 0u; }

    /// @brief Releases the buffer (the blob becomes empty).
    void reset() noexcept {
        _deallocate_bytes(_data);
        _data = nullptr;
        _size = 0u;
        _capacity = 0u;
    }

    void zero() noexcept {
        if (_size > 0u) { std::memset(_data, 0, _size); }
    }

    void fill(std::byte value) noexcept {
        if (_size > 0u) { std::memset(_data, std::to_integer<int>(value), _size); }
    }

    void push_back(std::byte value) noexcept {
        if (_size == _capacity) { _grow_to(_size + 1u); }
        _data[_size++] = value;
    }

    void pop_back() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Cannot pop from an empty blob.");
        _size--;
    }

    void append(const void *src, size_t count) noexcept {
        if (count == 0u) { return; }
        auto alias = _alias_offset(src);
        auto old_size = _size;
        resize(old_size + count);
        if (alias >= 0) {
            std::memmove(_data + old_size, _data + alias, count);
        } else {
            std::memcpy(_data + old_size, src, count);
        }
    }

    void append(luisa::span<const std::byte> bytes) noexcept {
        append(bytes.data(), static_cast<size_t>(bytes.size()));
    }

    void assign(const void *src, size_t count) noexcept {
        if (count == 0u) {
            _size = 0u;
            return;
        }
        auto alias = _alias_offset(src);
        if (count > _capacity) {
            if (alias < 0) { _size = 0u; }
            reserve(count);
        }
        if (alias >= 0) {
            std::memmove(_data, _data + alias, count);
        } else {
            std::memcpy(_data, src, count);
        }
        _size = count;
    }

    void assign(luisa::span<const std::byte> bytes) noexcept {
        assign(bytes.data(), static_cast<size_t>(bytes.size()));
    }

    /// @brief Reallocates the buffer so that the capacity matches the size exactly.
    void shrink_to_fit() noexcept {
        if (_size == 0u) {
            reset();
            return;
        }
        auto units = _units_for(_size);
        if (units * Alignment == _capacity) { return; }
        auto new_data = _allocate_units(units);
        LUISA_ASSERT(new_data != nullptr, "Failed to allocate {} bytes for the blob.", units * Alignment);
        std::memcpy(new_data, _data, _size);
        _deallocate_bytes(_data);
        _data = new_data;
        _capacity = units * Alignment;
    }

    // The comparison operators are hidden friends on purpose: a namespace-scope
    // `operator==` in namespace luisa would shadow (by unqualified lookup) the
    // global-scope vector/DSL comparison templates, e.g. `uint3 == 0u`.
    template<BlobAllocatorType AnotherAllocType, size_t AnotherFixedCapacity, size_t AnotherAlignment>
    [[nodiscard]] friend bool operator==(const Blob &lhs,
                                         const Blob<AnotherAllocType, AnotherFixedCapacity, AnotherAlignment> &rhs) noexcept {
        return lhs.size() == rhs.size() &&
               (lhs.size() == 0u || std::memcmp(lhs.data(), rhs.data(), lhs.size()) == 0);
    }

    template<BlobAllocatorType AnotherAllocType, size_t AnotherFixedCapacity, size_t AnotherAlignment>
    [[nodiscard]] friend bool operator!=(const Blob &lhs,
                                         const Blob<AnotherAllocType, AnotherFixedCapacity, AnotherAlignment> &rhs) noexcept {
        return !(lhs == rhs);
    }
};

/// @brief A blob viewing a fragment of a @ref BlobArena.
template<size_t FixedCapacity, size_t Alignment>
class Blob<BlobAllocatorType::Arena, FixedCapacity, Alignment> {

    static_assert(FixedCapacity == 0u,
                  "The arena blob allocator does not support a fixed capacity.");
    static_assert(Alignment != 0u && std::has_single_bit(Alignment),
                  "Blob alignment must be a power of two.");

public:
    using value_type = std::byte;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using pointer = std::byte *;
    using const_pointer = const std::byte *;
    using reference = std::byte &;
    using const_reference = const std::byte &;
    using iterator = std::byte *;
    using const_iterator = const std::byte *;

    static constexpr auto allocator_type = BlobAllocatorType::Arena;
    static constexpr auto fixed_capacity = FixedCapacity;
    static constexpr auto default_alignment = Alignment;

private:
    BlobArena *_arena{nullptr};
    std::byte *_data{nullptr};
    size_t _size{0u};
    size_t _capacity{0u};
    size_t _alignment{Alignment};

private:
    [[nodiscard]] static constexpr size_t _grown_capacity(size_t capacity, size_t needed) noexcept {
        constexpr auto kMax = std::numeric_limits<size_t>::max();
        if (capacity == 0u || capacity > kMax / 2u) { return needed; }
        return std::max(needed, capacity * 2u);
    }
    void _grow_to(size_t needed) noexcept {
        if (needed <= _capacity) { return; }
        LUISA_ASSERT(_arena != nullptr, "Arena blob is not bound to any BlobArena.");
        if (_arena->try_expand_in_place(_data, _capacity, needed)) {
            _capacity = needed;
            return;
        }
        auto target = _grown_capacity(_capacity, needed);
        auto new_data = _arena->allocate(target, _alignment);
        LUISA_ASSERT(new_data != nullptr, "Failed to allocate {} bytes from the blob arena.", target);
        if (_size != 0u) { std::memcpy(new_data, _data, _size); }
        _data = new_data;
        _capacity = target;
    }
    /// @brief Offset of ptr inside [data(), data() + size()), or -1 if it does not alias.
    [[nodiscard]] ptrdiff_t _alias_offset(const void *ptr) const noexcept {
        if (_data == nullptr) { return -1; }
        auto p = reinterpret_cast<uintptr_t>(ptr);
        auto begin = reinterpret_cast<uintptr_t>(_data);
        if (p < begin || p >= begin + _size) { return -1; }
        return static_cast<ptrdiff_t>(p - begin);
    }

public:
    /// @brief Constructs an unbound (empty) arena blob.
    Blob() noexcept = default;

    explicit Blob(BlobArena &arena, size_t initial_size = 0u, size_t alignment = Alignment) noexcept
        : _arena{&arena}, _alignment{alignment} {
        LUISA_ASSERT(alignment != 0u && std::has_single_bit(alignment),
                     "Blob alignment ({}) must be a power of two.", alignment);
        if (initial_size > 0u) {
            _grow_to(initial_size);
            _size = initial_size;
        }
    }

    Blob(BlobArena &arena, const void *src, size_t size, size_t alignment = Alignment) noexcept
        : Blob{arena, size, alignment} {
        if (size > 0u) { std::memcpy(_data, src, size); }
    }

    Blob(BlobArena &arena, luisa::span<const std::byte> bytes, size_t alignment = Alignment) noexcept
        : Blob{arena, bytes.data(), static_cast<size_t>(bytes.size()), alignment} {}

    Blob(const Blob &another) noexcept
        : _arena{another._arena},
          _alignment{another._alignment} {
        if (another._size > 0u) {
            LUISA_ASSERT(_arena != nullptr, "Arena blob is not bound to any BlobArena.");
            _data = _arena->allocate(another._size, _alignment);
            LUISA_ASSERT(_data != nullptr, "Failed to allocate {} bytes from the blob arena.", another._size);
            std::memcpy(_data, another._data, another._size);
            _size = another._size;
            _capacity = another._size;
        }
    }

    Blob(Blob &&another) noexcept
        : _arena{another._arena},
          _data{another._data},
          _size{another._size},
          _capacity{another._capacity},
          _alignment{another._alignment} {
        another._data = nullptr;
        another._size = 0u;
        another._capacity = 0u;
    }

    Blob &operator=(const Blob &another) noexcept {
        if (this != &another) {
            if (_arena == nullptr) {
                _arena = another._arena;
                _alignment = another._alignment;
            }
            assign(another._data, another._size);
        }
        return *this;
    }

    Blob &operator=(Blob &&another) noexcept {
        if (this != &another) {
            _arena = another._arena;
            _data = another._data;
            _size = another._size;
            _capacity = another._capacity;
            _alignment = another._alignment;
            another._data = nullptr;
            another._size = 0u;
            another._capacity = 0u;
        }
        return *this;
    }

    ~Blob() noexcept = default;

    /// @brief Rebinds the blob to @p arena; the currently viewed fragment is dropped.
    void bind_arena(BlobArena &arena, size_t alignment = Alignment) noexcept {
        LUISA_ASSERT(alignment != 0u && std::has_single_bit(alignment),
                     "Blob alignment ({}) must be a power of two.", alignment);
        _data = nullptr;
        _size = 0u;
        _capacity = 0u;
        _arena = &arena;
        _alignment = alignment;
    }

    [[nodiscard]] BlobArena *arena() const noexcept { return _arena; }

    [[nodiscard]] std::byte *data() noexcept { return _data; }
    [[nodiscard]] const std::byte *data() const noexcept { return _data; }
    [[nodiscard]] size_t size() const noexcept { return _size; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size; }
    [[nodiscard]] size_t capacity() const noexcept { return _capacity; }
    [[nodiscard]] bool empty() const noexcept { return _size == 0u; }
    [[nodiscard]] size_t alignment() const noexcept { return _alignment; }

    std::byte &operator[](size_t i) noexcept {
        LUISA_DEBUG_ASSERT(i < _size, "Blob index ({}) out of range (size = {}).", i, _size);
        return _data[i];
    }
    const std::byte &operator[](size_t i) const noexcept {
        LUISA_DEBUG_ASSERT(i < _size, "Blob index ({}) out of range (size = {}).", i, _size);
        return _data[i];
    }
    std::byte &front() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _data[0u];
    }
    const std::byte &front() const noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _data[0u];
    }
    std::byte &back() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _data[_size - 1u];
    }
    const std::byte &back() const noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _data[_size - 1u];
    }

    [[nodiscard]] iterator begin() noexcept { return _data; }
    [[nodiscard]] iterator end() noexcept { return _data + _size; }
    [[nodiscard]] const_iterator begin() const noexcept { return _data; }
    [[nodiscard]] const_iterator end() const noexcept { return _data + _size; }
    [[nodiscard]] const_iterator cbegin() const noexcept { return _data; }
    [[nodiscard]] const_iterator cend() const noexcept { return _data + _size; }

    [[nodiscard]] luisa::span<std::byte> span() noexcept {
        return luisa::span<std::byte>{_data, _size};
    }
    [[nodiscard]] luisa::span<const std::byte> span() const noexcept {
        return luisa::span<const std::byte>{_data, _size};
    }

    [[nodiscard]] luisa::span<std::byte> subspan(size_t offset, size_t count = static_cast<size_t>(-1)) noexcept {
        LUISA_ASSERT(offset <= _size, "Blob subspan offset ({}) out of range (size = {}).", offset, _size);
        if (count == static_cast<size_t>(-1)) {
            count = _size - offset;
        } else {
            LUISA_ASSERT(count <= _size - offset,
                         "Blob subspan count ({}) out of range (size = {}, offset = {}).", count, _size, offset);
        }
        return luisa::span<std::byte>{_data + offset, count};
    }
    [[nodiscard]] luisa::span<const std::byte> subspan(size_t offset, size_t count = static_cast<size_t>(-1)) const noexcept {
        LUISA_ASSERT(offset <= _size, "Blob subspan offset ({}) out of range (size = {}).", offset, _size);
        if (count == static_cast<size_t>(-1)) {
            count = _size - offset;
        } else {
            LUISA_ASSERT(count <= _size - offset,
                         "Blob subspan count ({}) out of range (size = {}, offset = {}).", count, _size, offset);
        }
        return luisa::span<const std::byte>{_data + offset, count};
    }

    explicit operator luisa::span<std::byte>() noexcept { return span(); }
    explicit operator luisa::span<const std::byte>() const noexcept { return span(); }

    template<typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] luisa::span<T> as_span() noexcept {
        LUISA_ASSERT(_size % sizeof(T) == 0u,
                     "Blob size ({}) is not a multiple of the element size ({}).", _size, sizeof(T));
        LUISA_ASSERT(_size == 0u || reinterpret_cast<uintptr_t>(_data) % alignof(T) == 0u,
                     "Blob data is not aligned to the element alignment ({}).", alignof(T));
        return luisa::span<T>{reinterpret_cast<T *>(_data), _size / sizeof(T)};
    }
    template<typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] luisa::span<const T> as_span() const noexcept {
        LUISA_ASSERT(_size % sizeof(T) == 0u,
                     "Blob size ({}) is not a multiple of the element size ({}).", _size, sizeof(T));
        LUISA_ASSERT(_size == 0u || reinterpret_cast<uintptr_t>(_data) % alignof(T) == 0u,
                     "Blob data is not aligned to the element alignment ({}).", alignof(T));
        return luisa::span<const T>{reinterpret_cast<const T *>(_data), _size / sizeof(T)};
    }

    void reserve(size_t new_capacity) noexcept {
        if (new_capacity <= _capacity) { return; }
        LUISA_ASSERT(_arena != nullptr, "Arena blob is not bound to any BlobArena.");
        if (_arena->try_expand_in_place(_data, _capacity, new_capacity)) {
            _capacity = new_capacity;
            return;
        }
        auto new_data = _arena->allocate(new_capacity, _alignment);
        LUISA_ASSERT(new_data != nullptr, "Failed to allocate {} bytes from the blob arena.", new_capacity);
        if (_size != 0u) { std::memcpy(new_data, _data, _size); }
        _data = new_data;
        _capacity = new_capacity;
    }

    /// @brief Resizes the blob, leaving the new bytes uninitialized.
    void resize(size_t new_size) noexcept {
        _grow_to(new_size);
        _size = new_size;
    }
    /// @brief Resizes the blob, filling the new bytes with @p fill_value.
    void resize(size_t new_size, std::byte fill_value) noexcept {
        auto old_size = _size;
        resize(new_size);
        if (new_size > old_size) {
            std::memset(_data + old_size, std::to_integer<int>(fill_value), new_size - old_size);
        }
    }

    /// @brief Grows the blob by @p delta uninitialized bytes and returns the first new byte.
    [[nodiscard]] std::byte *enlarge_by(size_t delta) noexcept {
        auto old_size = _size;
        resize(old_size + delta);
        return _data + old_size;
    }

    void clear() noexcept { _size = 0u; }

    /// @brief Drops the viewed fragment (the arena still owns the memory).
    void reset() noexcept {
        _data = nullptr;
        _size = 0u;
        _capacity = 0u;
    }

    void zero() noexcept {
        if (_size > 0u) { std::memset(_data, 0, _size); }
    }

    void fill(std::byte value) noexcept {
        if (_size > 0u) { std::memset(_data, std::to_integer<int>(value), _size); }
    }

    void push_back(std::byte value) noexcept {
        if (_size == _capacity) { _grow_to(_size + 1u); }
        _data[_size++] = value;
    }

    void pop_back() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Cannot pop from an empty blob.");
        _size--;
    }

    void append(const void *src, size_t count) noexcept {
        if (count == 0u) { return; }
        auto alias = _alias_offset(src);
        auto old_size = _size;
        resize(old_size + count);
        if (alias >= 0) {
            std::memmove(_data + old_size, _data + alias, count);
        } else {
            std::memcpy(_data + old_size, src, count);
        }
    }

    void append(luisa::span<const std::byte> bytes) noexcept {
        append(bytes.data(), static_cast<size_t>(bytes.size()));
    }

    void assign(const void *src, size_t count) noexcept {
        if (count == 0u) {
            _size = 0u;
            return;
        }
        auto alias = _alias_offset(src);
        if (count > _capacity) {
            if (alias < 0) { _size = 0u; }
            reserve(count);
        }
        if (alias >= 0) {
            std::memmove(_data, _data + alias, count);
        } else {
            std::memcpy(_data, src, count);
        }
        _size = count;
    }

    void assign(luisa::span<const std::byte> bytes) noexcept {
        assign(bytes.data(), static_cast<size_t>(bytes.size()));
    }

    /// @brief No-op, arena fragments are owned by the arena.
    void shrink_to_fit() noexcept {}

    // Hidden friends, see the note in the default specialization.
    template<BlobAllocatorType AnotherAllocType, size_t AnotherFixedCapacity, size_t AnotherAlignment>
    [[nodiscard]] friend bool operator==(const Blob &lhs,
                                         const Blob<AnotherAllocType, AnotherFixedCapacity, AnotherAlignment> &rhs) noexcept {
        return lhs.size() == rhs.size() &&
               (lhs.size() == 0u || std::memcmp(lhs.data(), rhs.data(), lhs.size()) == 0);
    }

    template<BlobAllocatorType AnotherAllocType, size_t AnotherFixedCapacity, size_t AnotherAlignment>
    [[nodiscard]] friend bool operator!=(const Blob &lhs,
                                         const Blob<AnotherAllocType, AnotherFixedCapacity, AnotherAlignment> &rhs) noexcept {
        return !(lhs == rhs);
    }
};

/// @brief A blob with inline storage and no heap allocation at all.
template<size_t FixedCapacity, size_t Alignment>
class Blob<BlobAllocatorType::Fixed, FixedCapacity, Alignment> {

    static_assert(FixedCapacity > 0u,
                  "The fixed blob allocator requires a non-zero capacity.");
    static_assert(Alignment != 0u && std::has_single_bit(Alignment),
                  "Blob alignment must be a power of two.");

public:
    using value_type = std::byte;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using pointer = std::byte *;
    using const_pointer = const std::byte *;
    using reference = std::byte &;
    using const_reference = const std::byte &;
    using iterator = std::byte *;
    using const_iterator = const std::byte *;

    static constexpr auto allocator_type = BlobAllocatorType::Fixed;
    static constexpr auto fixed_capacity = FixedCapacity;
    static constexpr auto default_alignment = Alignment;

private:
    alignas(Alignment) std::byte _storage[FixedCapacity];
    size_t _size{0u};

private:
    void _check_capacity(size_t needed) const noexcept {
        LUISA_ASSERT(needed <= FixedCapacity,
                     "Blob size ({}) exceeds the fixed capacity ({}).", needed, FixedCapacity);
    }
    /// @brief Offset of ptr inside [data(), data() + size()), or -1 if it does not alias.
    [[nodiscard]] ptrdiff_t _alias_offset(const void *ptr) const noexcept {
        auto p = reinterpret_cast<uintptr_t>(ptr);
        auto begin = reinterpret_cast<uintptr_t>(_storage);
        if (p < begin || p >= begin + _size) { return -1; }
        return static_cast<ptrdiff_t>(p - begin);
    }

public:
    Blob() noexcept = default;

    /// @brief Sets the size to @p size, leaving the bytes uninitialized.
    explicit Blob(size_t size) noexcept {
        _check_capacity(size);
        _size = size;
    }

    /// @brief Copies @p size bytes from @p src into the inline storage.
    Blob(const void *src, size_t size) noexcept {
        _check_capacity(size);
        if (size > 0u) { std::memcpy(_storage, src, size); }
        _size = size;
    }

    explicit Blob(luisa::span<const std::byte> bytes) noexcept
        : Blob{bytes.data(), static_cast<size_t>(bytes.size())} {}

    Blob(const Blob &another) noexcept {
        if (another._size > 0u) { std::memcpy(_storage, another._storage, another._size); }
        _size = another._size;
    }

    Blob(Blob &&another) noexcept {
        if (another._size > 0u) { std::memcpy(_storage, another._storage, another._size); }
        _size = another._size;
    }

    Blob &operator=(const Blob &another) noexcept {
        if (this != &another) {
            if (another._size > 0u) { std::memcpy(_storage, another._storage, another._size); }
            _size = another._size;
        }
        return *this;
    }

    Blob &operator=(Blob &&another) noexcept {
        if (this != &another) {
            if (another._size > 0u) { std::memcpy(_storage, another._storage, another._size); }
            _size = another._size;
        }
        return *this;
    }

    ~Blob() noexcept = default;

    [[nodiscard]] std::byte *data() noexcept { return _storage; }
    [[nodiscard]] const std::byte *data() const noexcept { return _storage; }
    [[nodiscard]] size_t size() const noexcept { return _size; }
    [[nodiscard]] size_t size_bytes() const noexcept { return _size; }
    [[nodiscard]] size_t capacity() const noexcept { return FixedCapacity; }
    [[nodiscard]] bool empty() const noexcept { return _size == 0u; }
    [[nodiscard]] size_t alignment() const noexcept { return Alignment; }

    std::byte &operator[](size_t i) noexcept {
        LUISA_DEBUG_ASSERT(i < _size, "Blob index ({}) out of range (size = {}).", i, _size);
        return _storage[i];
    }
    const std::byte &operator[](size_t i) const noexcept {
        LUISA_DEBUG_ASSERT(i < _size, "Blob index ({}) out of range (size = {}).", i, _size);
        return _storage[i];
    }
    std::byte &front() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _storage[0u];
    }
    const std::byte &front() const noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _storage[0u];
    }
    std::byte &back() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _storage[_size - 1u];
    }
    const std::byte &back() const noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Blob is empty.");
        return _storage[_size - 1u];
    }

    [[nodiscard]] iterator begin() noexcept { return _storage; }
    [[nodiscard]] iterator end() noexcept { return _storage + _size; }
    [[nodiscard]] const_iterator begin() const noexcept { return _storage; }
    [[nodiscard]] const_iterator end() const noexcept { return _storage + _size; }
    [[nodiscard]] const_iterator cbegin() const noexcept { return _storage; }
    [[nodiscard]] const_iterator cend() const noexcept { return _storage + _size; }

    [[nodiscard]] luisa::span<std::byte> span() noexcept {
        return luisa::span<std::byte>{_storage, _size};
    }
    [[nodiscard]] luisa::span<const std::byte> span() const noexcept {
        return luisa::span<const std::byte>{_storage, _size};
    }

    [[nodiscard]] luisa::span<std::byte> subspan(size_t offset, size_t count = static_cast<size_t>(-1)) noexcept {
        LUISA_ASSERT(offset <= _size, "Blob subspan offset ({}) out of range (size = {}).", offset, _size);
        if (count == static_cast<size_t>(-1)) {
            count = _size - offset;
        } else {
            LUISA_ASSERT(count <= _size - offset,
                         "Blob subspan count ({}) out of range (size = {}, offset = {}).", count, _size, offset);
        }
        return luisa::span<std::byte>{_storage + offset, count};
    }
    [[nodiscard]] luisa::span<const std::byte> subspan(size_t offset, size_t count = static_cast<size_t>(-1)) const noexcept {
        LUISA_ASSERT(offset <= _size, "Blob subspan offset ({}) out of range (size = {}).", offset, _size);
        if (count == static_cast<size_t>(-1)) {
            count = _size - offset;
        } else {
            LUISA_ASSERT(count <= _size - offset,
                         "Blob subspan count ({}) out of range (size = {}, offset = {}).", count, _size, offset);
        }
        return luisa::span<const std::byte>{_storage + offset, count};
    }

    explicit operator luisa::span<std::byte>() noexcept { return span(); }
    explicit operator luisa::span<const std::byte>() const noexcept { return span(); }

    template<typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] luisa::span<T> as_span() noexcept {
        LUISA_ASSERT(_size % sizeof(T) == 0u,
                     "Blob size ({}) is not a multiple of the element size ({}).", _size, sizeof(T));
        LUISA_ASSERT(_size == 0u || reinterpret_cast<uintptr_t>(_storage) % alignof(T) == 0u,
                     "Blob data is not aligned to the element alignment ({}).", alignof(T));
        return luisa::span<T>{reinterpret_cast<T *>(_storage), _size / sizeof(T)};
    }
    template<typename T>
        requires std::is_trivially_copyable_v<T>
    [[nodiscard]] luisa::span<const T> as_span() const noexcept {
        LUISA_ASSERT(_size % sizeof(T) == 0u,
                     "Blob size ({}) is not a multiple of the element size ({}).", _size, sizeof(T));
        LUISA_ASSERT(_size == 0u || reinterpret_cast<uintptr_t>(_storage) % alignof(T) == 0u,
                     "Blob data is not aligned to the element alignment ({}).", alignof(T));
        return luisa::span<const T>{reinterpret_cast<const T *>(_storage), _size / sizeof(T)};
    }

    void reserve(size_t new_capacity) noexcept {
        _check_capacity(new_capacity);
    }

    /// @brief Resizes the blob, leaving the new bytes uninitialized.
    void resize(size_t new_size) noexcept {
        _check_capacity(new_size);
        _size = new_size;
    }
    /// @brief Resizes the blob, filling the new bytes with @p fill_value.
    void resize(size_t new_size, std::byte fill_value) noexcept {
        _check_capacity(new_size);
        auto old_size = _size;
        _size = new_size;
        if (new_size > old_size) {
            std::memset(_storage + old_size, std::to_integer<int>(fill_value), new_size - old_size);
        }
    }

    /// @brief Grows the blob by @p delta uninitialized bytes and returns the first new byte.
    [[nodiscard]] std::byte *enlarge_by(size_t delta) noexcept {
        auto old_size = _size;
        _check_capacity(old_size + delta);
        _size = old_size + delta;
        return _storage + old_size;
    }

    void clear() noexcept { _size = 0u; }

    /// @brief Sets the size to zero, the inline storage is retained.
    void reset() noexcept { _size = 0u; }

    void zero() noexcept {
        if (_size > 0u) { std::memset(_storage, 0, _size); }
    }

    void fill(std::byte value) noexcept {
        if (_size > 0u) { std::memset(_storage, std::to_integer<int>(value), _size); }
    }

    void push_back(std::byte value) noexcept {
        _check_capacity(_size + 1u);
        _storage[_size++] = value;
    }

    void pop_back() noexcept {
        LUISA_DEBUG_ASSERT(_size > 0u, "Cannot pop from an empty blob.");
        _size--;
    }

    void append(const void *src, size_t count) noexcept {
        if (count == 0u) { return; }
        _check_capacity(_size + count);
        auto alias = _alias_offset(src);
        auto dst = _storage + _size;
        if (alias >= 0) {
            std::memmove(dst, _storage + alias, count);
        } else {
            std::memcpy(dst, src, count);
        }
        _size += count;
    }

    void append(luisa::span<const std::byte> bytes) noexcept {
        append(bytes.data(), static_cast<size_t>(bytes.size()));
    }

    void assign(const void *src, size_t count) noexcept {
        if (count == 0u) {
            _size = 0u;
            return;
        }
        _check_capacity(count);
        auto alias = _alias_offset(src);
        if (alias >= 0) {
            std::memmove(_storage, _storage + alias, count);
        } else {
            std::memcpy(_storage, src, count);
        }
        _size = count;
    }

    void assign(luisa::span<const std::byte> bytes) noexcept {
        assign(bytes.data(), static_cast<size_t>(bytes.size()));
    }

    /// @brief No-op, the storage is inline.
    void shrink_to_fit() noexcept {}

    // Hidden friends, see the note in the default specialization.
    template<BlobAllocatorType AnotherAllocType, size_t AnotherFixedCapacity, size_t AnotherAlignment>
    [[nodiscard]] friend bool operator==(const Blob &lhs,
                                         const Blob<AnotherAllocType, AnotherFixedCapacity, AnotherAlignment> &rhs) noexcept {
        return lhs.size() == rhs.size() &&
               (lhs.size() == 0u || std::memcmp(lhs.data(), rhs.data(), lhs.size()) == 0);
    }

    template<BlobAllocatorType AnotherAllocType, size_t AnotherFixedCapacity, size_t AnotherAlignment>
    [[nodiscard]] friend bool operator!=(const Blob &lhs,
                                         const Blob<AnotherAllocType, AnotherFixedCapacity, AnotherAlignment> &rhs) noexcept {
        return !(lhs == rhs);
    }
};

template<size_t Alignment = 16u>
using DefaultBlob = Blob<BlobAllocatorType::Default, 0u, Alignment>;

template<size_t Alignment = 16u>
using ArenaBlob = Blob<BlobAllocatorType::Arena, 0u, Alignment>;

template<size_t Capacity, size_t Alignment = 16u>
using FixedBlob = Blob<BlobAllocatorType::Fixed, Capacity, Alignment>;

}// namespace luisa