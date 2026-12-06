#include <luisa/core/blob.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

namespace luisa {

BlobArena::BlobArena(size_t initial_block_size) noexcept
    : _default_block_size{initial_block_size == 0u ? kDefaultBlockSize : initial_block_size},
      _next_block_size{_default_block_size} {}

BlobArena::~BlobArena() noexcept { release(); }

BlobArena::BlobArena(BlobArena &&another) noexcept
    : _blocks{std::move(another._blocks)},
      _default_block_size{another._default_block_size},
      _next_block_size{another._next_block_size},
      _current_block{another._current_block},
      _used_bytes{another._used_bytes},
      _capacity_bytes{another._capacity_bytes} {
    another._blocks.clear();
    another._default_block_size = kDefaultBlockSize;
    another._next_block_size = kDefaultBlockSize;
    another._current_block = 0u;
    another._used_bytes = 0u;
    another._capacity_bytes = 0u;
}

BlobArena &BlobArena::operator=(BlobArena &&another) noexcept {
    if (this != &another) {
        release();
        _blocks = std::move(another._blocks);
        _default_block_size = another._default_block_size;
        _next_block_size = another._next_block_size;
        _current_block = another._current_block;
        _used_bytes = another._used_bytes;
        _capacity_bytes = another._capacity_bytes;
        another._blocks.clear();
        another._default_block_size = kDefaultBlockSize;
        another._next_block_size = kDefaultBlockSize;
        another._current_block = 0u;
        another._used_bytes = 0u;
        another._capacity_bytes = 0u;
    }
    return *this;
}

std::byte *BlobArena::allocate(size_t size, size_t alignment) noexcept {
    if (size == 0u) { return nullptr; }
    LUISA_ASSERT(alignment != 0u && std::has_single_bit(alignment),
                 "BlobArena alignment ({}) must be a power of two.", alignment);
    // try the blocks from the current one onwards
    for (auto i = _current_block; i < static_cast<size_t>(_blocks.size()); i++) {
        auto &&blk = _blocks[i];
        auto base = reinterpret_cast<uintptr_t>(blk.data) + blk.offset;
        auto aligned = (base + (alignment - 1u)) & ~(alignment - 1u);
        auto padding = static_cast<size_t>(aligned - base);
        auto available = blk.capacity - blk.offset;
        if (size <= available && padding <= available - size) {
            _current_block = i;
            blk.offset += padding + size;
            _used_bytes += size;
            return reinterpret_cast<std::byte *>(aligned);
        }
    }
    // no block fits, so slab a new one
    constexpr auto kMaxSlabSize = size_t{64ull * 1024ull * 1024ull};
    auto slab_alignment = std::max(alignment, kDefaultAlignment);
    auto min_needed = luisa::align(size, slab_alignment);
    auto slab_cap = luisa::align(std::max(_next_block_size, min_needed), slab_alignment);
    if (min_needed <= _next_block_size) {
        _next_block_size = _next_block_size > kMaxSlabSize / 2u ?
                               kMaxSlabSize :
                               std::min(_next_block_size * 2u, kMaxSlabSize);
    }
    auto ptr = static_cast<std::byte *>(luisa::detail::allocator_allocate(slab_cap, slab_alignment));
    LUISA_ASSERT(ptr != nullptr, "Failed to allocate a blob arena slab of {} bytes.", slab_cap);
    _blocks.push_back(Block{ptr, slab_cap, size, slab_alignment});
    if (slab_cap > size || _blocks.size() == 1u) {
        _current_block = static_cast<size_t>(_blocks.size()) - 1u;
    }
    _capacity_bytes += slab_cap;
    _used_bytes += size;
    return ptr;
}

bool BlobArena::try_expand_in_place(std::byte *ptr, size_t old_capacity, size_t new_capacity) noexcept {
    if (ptr == nullptr) { return false; }
    if (new_capacity <= old_capacity) { return true; }
    if (_current_block < static_cast<size_t>(_blocks.size())) {
        auto &&blk = _blocks[_current_block];
        if (blk.data != nullptr && ptr + old_capacity == blk.data + blk.offset) {
            auto extra = new_capacity - old_capacity;
            if (extra <= blk.capacity - blk.offset) {
                blk.offset += extra;
                _used_bytes += extra;
                return true;
            }
        }
    }
    return false;
}

void BlobArena::reset() noexcept {
    for (auto &&blk : _blocks) { blk.offset = 0u; }
    _current_block = 0u;
    _used_bytes = 0u;
}

void BlobArena::release() noexcept {
    for (auto &&blk : _blocks) {
        if (blk.data != nullptr) {
            luisa::detail::allocator_deallocate(blk.data, blk.alignment);
        }
    }
    _blocks.clear();
    _next_block_size = _default_block_size;
    _current_block = 0u;
    _used_bytes = 0u;
    _capacity_bytes = 0u;
}

}// namespace luisa